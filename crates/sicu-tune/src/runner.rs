//! The hybrid tuning loop: plan from memory, fine-tune, then WSP, every candidate gated.
//!
//! 1. The planner picks the strongest fine-tune mode that fits the memory available now.
//! 2. Fine-tuning learns broad behavior from cached train features; a mode that runs out of
//!    memory hands over to the next one, and to WSP when none is left.
//! 3. WSP hypotheses, fitted on train traces of the (possibly fine-tuned) model, make targeted
//!    fixes on top.
//! 4. Every candidate is written by the same copy-on-write writer, checked for NaN/Inf and
//!    schema, and adopted only through the same validation/holdout gate. `test` is evaluated once
//!    at the end.

use crate::finetune::{finetune_tail, FinetuneConfig, FinetuneOutput, TrainExample};
use crate::gate::{holdout_gate, shortcut_check, GateScores, GateVerdict, ShortcutCheck};
use crate::ir::{WeightEditOp, WeightEditRecipe};
use crate::lora::{train_layer_lora_with_local, LayerLoraOutput, LocalDecision};
use crate::planner::{
    log_plan, plan_from, run_ladder, Attempt, BudgetGuard, MemoryBudget, ModelFootprint, Strategy,
    TrainShape, TuneMode, TunePlan,
};
use crate::probe::load_readout_f32;
use crate::safety::{check_paths, identify_checkpoint, StagingRoot};
use crate::writer::{
    apply_edit_cow, CheckpointEdit, SchemaCheckResult, TensorDeltaStat, TensorUpdates,
};
use crate::wsp::build_wsp_hypotheses;
use anyhow::{Context, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use sicu_bench::{evaluate_all_benchmarks, EvalConfig, GroundingMode, SampleTrace};
use sicu_core::stats::{wilson_95_pct, PairedComparison};
use sicu_core::types::{BenchmarkId, DatasetSplit, ModelEvalSummary};
use sicu_engine::{DecisionEngine, DeviceChoice, EngineOptions, ImageProfile};
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentBackend {
    BuiltinWeightLoop,
    Claude,
    Codex,
    Antigravity,
    Grok,
}

impl AgentBackend {
    pub fn as_str(self) -> &'static str {
        match self {
            AgentBackend::BuiltinWeightLoop => "antigravity-weightloop",
            AgentBackend::Claude => "claude",
            AgentBackend::Codex => "codex",
            AgentBackend::Antigravity => "antigravity",
            AgentBackend::Grok => "grok",
        }
    }
}

#[derive(Debug, Clone)]
pub struct TuneConfig {
    pub strategy: Strategy,
    pub seed: u64,
    /// WSP hypotheses to try.
    pub max_iterations: usize,
    pub max_samples_per_benchmark: Option<usize>,
    pub device: DeviceChoice,
    pub image_profile: ImageProfile,
    pub use_som_overlay: bool,
    pub use_vision: bool,
    pub agent_backend: AgentBackend,
    pub holdout_tolerance_pct: f64,
    pub grounding_mode: GroundingMode,
    pub zoom_weight: f32,
    /// `ZoomShortlist`: most candidates verified, in Stage-1 order.
    pub zoom_shortlist_k: usize,
    /// Zoom modes: Stage-1 top-1 probability that skips verification.
    pub zoom_early_exit: f32,
    /// `ZoomShortlist`: stop verifying once no unverified candidate could win with this margin.
    pub zoom_verify_cap: f32,
    /// Start the fine-tune ladder at this mode (`--mode`) instead of the strongest that fits.
    pub finetune_mode: Option<TuneMode>,
    /// Plan for prompts of this many tokens instead of the default shape (dry runs, reports).
    pub plan_seq_len: Option<u64>,
    /// Plan for screenshots of this many pixels instead of a 4K screen.
    pub plan_max_image_pixels: Option<u64>,
    /// Leave samples without a screenshot out of the score instead of refusing to run.
    pub allow_missing_images: bool,
    pub finetune: FinetuneConfig,
    /// Plan as if this much memory were available, instead of measuring it.
    pub memory_budget_bytes: Option<u64>,
    /// Identity of the produced checkpoint.
    pub edit_id: String,
    /// Score baseline and result once on `test` at the end.
    pub evaluate_test: bool,
    /// Benchmarks to train on and select with.
    pub benchmarks: Vec<BenchmarkId>,
    /// Judge these low-rank recipes (the checkpoints of an earlier `lora` run) instead of
    /// training.
    pub lora_recipes: Vec<PathBuf>,
    /// Merge scales to judge for every layer-LoRA checkpoint: `W + scale * B A`.
    pub merge_scales: Vec<f32>,
    /// Layer LoRA: samples of the final evaluation, for the swapped-instruction check
    /// ([`shortcut_check`]).
    pub shortcut_final_pairs: usize,
    /// Directory that keeps val results between runs of the same checkpoint, procedure, seed and
    /// samples.
    pub val_cache_dir: Option<PathBuf>,
}

impl Default for TuneConfig {
    fn default() -> Self {
        Self {
            strategy: Strategy::Auto,
            seed: 42,
            max_iterations: 4,
            max_samples_per_benchmark: None,
            device: DeviceChoice::Auto,
            image_profile: ImageProfile::FastCpu,
            use_som_overlay: true,
            use_vision: true,
            agent_backend: AgentBackend::BuiltinWeightLoop,
            holdout_tolerance_pct: 0.0,
            grounding_mode: GroundingMode::Standard,
            zoom_weight: 0.60,
            zoom_shortlist_k: 3,
            zoom_early_exit: 0.90,
            zoom_verify_cap: f32::INFINITY,
            finetune_mode: None,
            plan_seq_len: None,
            plan_max_image_pixels: None,
            allow_missing_images: false,
            finetune: FinetuneConfig::default(),
            memory_budget_bytes: None,
            edit_id: "sicu-tune".into(),
            evaluate_test: true,
            benchmarks: BenchmarkId::ALL.to_vec(),
            lora_recipes: Vec::new(),
            merge_scales: vec![1.0],
            shortcut_final_pairs: 0,
            val_cache_dir: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TuneIterationLog {
    pub iteration: usize,
    /// `finetune:<mode>` or `wsp`. Reports written before fine-tuning existed are WSP.
    #[serde(default = "wsp_method")]
    pub method: String,
    pub timestamp_utc: String,
    pub hypothesis: String,
    pub recipe_id: String,
    pub exploration_before_pct: f64,
    /// `None` when the candidate was never evaluated.
    pub exploration_after_pct: Option<f64>,
    pub holdout_before_pct: Option<f64>,
    /// `None` when the holdout was not measured for this candidate.
    pub holdout_after_pct: Option<f64>,
    pub mean_gt_prob_before: f64,
    pub mean_gt_prob_after: Option<f64>,
    pub schema_integrity_passed: bool,
    pub nan_inf_free: bool,
    pub decision: String, // "adopted" | "rolled_back"
    pub reason: String,
    /// What the candidate really changed per tensor after conversion to the stored dtype.
    #[serde(default)]
    pub tensor_deltas: Vec<TensorDeltaStat>,
    /// Paired val outcomes against the baseline under the identical inference procedure.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub only_baseline_correct: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub only_candidate_correct: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mcnemar_p_value: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub val_wilson_low_pct: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub val_wilson_high_pct: Option<f64>,
    /// Swapped-instruction check of a layer-LoRA candidate on val.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shortcut: Option<ShortcutCheck>,
    /// Val accuracy per benchmark of the candidate.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub val_accuracy_pct: Vec<(BenchmarkId, f64)>,
}

fn wsp_method() -> String {
    "wsp".into()
}

#[derive(Debug, Clone)]
pub struct TuneRunOutput {
    pub final_checkpoint_dir: PathBuf,
    /// The WSP part of the result, as a reproducible recipe. Fine-tuned tensors are in the
    /// checkpoint itself.
    pub final_recipe: WeightEditRecipe,
    pub plan: TunePlan,
    /// Fine-tune modes tried, in order.
    pub attempts: Vec<Attempt>,
    /// The fine-tune that completed, adopted or not.
    pub finetune: Option<FinetuneOutput>,
    pub finetune_adopted: bool,
    /// The layer-LoRA run (every epoch), when one completed.
    pub layer_lora: Option<LayerLoraOutput>,
    /// Epoch of `layer_lora` adopted on val.
    pub layer_lora_epoch: Option<usize>,
    /// Checkpoint and merge scale adopted on val, as in the log (`e1-s92-x0.5`).
    pub layer_lora_candidate: Option<String>,
    /// Baseline on `train`; only measured when a tail mode or WSP needs its traces.
    pub baseline_train_summary: Option<ModelEvalSummary>,
    pub baseline_val_summary: ModelEvalSummary,
    /// Baseline on `test`, when `evaluate_test`.
    pub baseline_summary: Option<ModelEvalSummary>,
    pub final_train_summary: Option<ModelEvalSummary>,
    pub final_val_summary: ModelEvalSummary,
    /// Result on `test`, when `evaluate_test`.
    pub final_summary: Option<ModelEvalSummary>,
    pub iterations: Vec<TuneIterationLog>,
    /// Result of checking every tensor of the final checkpoint.
    pub final_check: SchemaCheckResult,
}

/// Bytes of one runtime weight on `device`.
pub fn weight_bytes(device: DeviceChoice) -> u64 {
    match device.resolve() {
        Ok((_, dtype, _)) => dtype.size_in_bytes() as u64,
        Err(_) => 4,
    }
}

/// The plan `TuneRunner::run` would follow for `base_model_dir` now. Loads no weights.
pub fn plan_for(base_model_dir: &Path, cfg: &TuneConfig) -> Result<TunePlan> {
    let fp = ModelFootprint::from_checkpoint(base_model_dir)?;
    let shape = TrainShape {
        weight_bytes: weight_bytes(cfg.device),
        samples: cfg
            .max_samples_per_benchmark
            .map_or(512, |n| (n * cfg.benchmarks.len()) as u64),
        batch: cfg.finetune.batch_size.max(1) as u64,
        lora_rank: cfg.finetune.lora_rank.max(1) as u64,
        scan_chunk: cfg.finetune.layer.scan_chunk.max(1) as u64,
        gpu_pool: matches!(cfg.device.resolve(), Ok((device, ..)) if !device.is_cpu()),
        optimizer: cfg.finetune.layer.optimizer.kind(),
        ..TrainShape::default()
    };
    let shape = TrainShape {
        seq_len: cfg.plan_seq_len.unwrap_or(shape.seq_len),
        max_image_pixels: cfg.plan_max_image_pixels.unwrap_or(shape.max_image_pixels),
        ..shape
    };
    let budget = match cfg.memory_budget_bytes {
        Some(bytes) => MemoryBudget::fixed(bytes),
        None if cfg.device == DeviceChoice::Cuda => {
            MemoryBudget::from_system(&sicu_core::system_memory_with_gpu())
        }
        None => MemoryBudget::from_system(&sicu_core::system_memory()),
    };
    Ok(plan_from(
        cfg.strategy,
        &fp,
        &shape,
        budget,
        cfg.finetune_mode,
    ))
}

fn mean_overall_gt_prob(summary: &ModelEvalSummary) -> f64 {
    let vals: Vec<f64> = summary
        .benchmarks
        .iter()
        .filter_map(|b| b.mean_gt_prob)
        .collect();
    if vals.is_empty() {
        0.0
    } else {
        vals.iter().sum::<f64>() / vals.len() as f64
    }
}

fn scores(summary: &ModelEvalSummary) -> GateScores {
    GateScores {
        overall_pct: summary.overall_evaluated_avg_pct.unwrap_or(0.0),
        holdout_pct: summary.holdout_avg_pct,
        mean_gt_prob: mean_overall_gt_prob(summary),
    }
}

/// Selection state shared by both paths.
struct Selection {
    baseline: GateScores,
    baseline_summary: ModelEvalSummary,
    best: GateScores,
    best_summary: ModelEvalSummary,
    adopted_any: bool,
    iterations: Vec<TuneIterationLog>,
}

impl Selection {
    fn log(
        &mut self,
        method: String,
        hypothesis: String,
        recipe_id: String,
        candidate: Option<(&GateScores, &SchemaCheckResult)>,
        verdict: Option<GateVerdict>,
        reason: String,
        paired: Option<(&PairedComparison, Option<(f64, f64)>)>,
    ) {
        let (after, check) = candidate.unzip();
        let (paired, wilson) = paired.unzip();
        let wilson = wilson.flatten();
        self.iterations.push(TuneIterationLog {
            iteration: self.iterations.len() + 1,
            method,
            timestamp_utc: Utc::now().to_rfc3339(),
            hypothesis,
            recipe_id,
            exploration_before_pct: self.best.overall_pct,
            exploration_after_pct: after.map(|s| s.overall_pct),
            holdout_before_pct: self.best.holdout_pct,
            holdout_after_pct: after.and_then(|s| s.holdout_pct),
            mean_gt_prob_before: self.best.mean_gt_prob,
            mean_gt_prob_after: after.map(|s| s.mean_gt_prob),
            schema_integrity_passed: check.is_some_and(|c| c.mismatched_keys.is_empty()),
            nan_inf_free: check.is_some_and(|c| c.nan_inf_tensors.is_empty()),
            decision: verdict.map_or("rolled_back", |v| v.decision()).to_string(),
            reason,
            tensor_deltas: check.map(|c| c.tensor_deltas.clone()).unwrap_or_default(),
            only_baseline_correct: paired.map(|p| p.only_baseline_correct),
            only_candidate_correct: paired.map(|p| p.only_candidate_correct),
            mcnemar_p_value: paired.map(|p| p.p_value),
            val_wilson_low_pct: wilson.map(|w| w.0),
            val_wilson_high_pct: wilson.map(|w| w.1),
            shortcut: None,
            val_accuracy_pct: Vec::new(),
        });
    }

    /// Gate a written candidate; returns whether it was adopted.
    ///
    /// The candidate must have been evaluated under exactly the baseline's inference procedure
    /// (an error otherwise), must flip at least one val prediction, and must win more paired
    /// samples than it loses; the score gate then decides as before. A failed `shortcut` check
    /// rejects whatever the score gate would adopt.
    #[allow(clippy::too_many_arguments)]
    fn judge(
        &mut self,
        method: String,
        hypothesis: String,
        recipe_id: String,
        check: &SchemaCheckResult,
        summary: ModelEvalSummary,
        tolerance: f64,
        shortcut: Option<ShortcutCheck>,
    ) -> Result<bool> {
        let cand = scores(&summary);
        let paired = self.baseline_summary.compare_with_strict(&summary)?;
        let correct: usize = summary.benchmarks.iter().map(|b| b.correct_count).sum();
        let total: usize = summary.benchmarks.iter().map(|b| b.sample_count).sum();
        let wilson = wilson_95_pct(correct, total);
        let flipped_any = paired.only_baseline_correct + paired.only_candidate_correct > 0;
        let net_gain = paired.only_candidate_correct > paired.only_baseline_correct;
        let gate = holdout_gate(
            &self.baseline,
            &self.best,
            &cand,
            self.adopted_any,
            tolerance,
        );
        let verdict = if gate.adopted() && !(flipped_any && net_gain) {
            GateVerdict::NoGain
        } else if gate.adopted() && shortcut.is_some_and(|s| !s.passed) {
            GateVerdict::ShortcutLearned
        } else {
            gate
        };
        let significance = format!(
            "vs baseline: +{} / -{} pairs, {}, McNemar p={:.4}",
            paired.only_candidate_correct,
            paired.only_baseline_correct,
            paired.verdict,
            paired.p_value
        );
        let reason = match verdict {
            _ if !flipped_any => format!(
                "rejected: edit flipped 0 val predictions ({:.2}%; {significance})",
                cand.overall_pct
            ),
            GateVerdict::Adopt => format!(
                "Val Overall {:.2}% -> {:.2}%, Val Holdout {:?} -> {:?} (adopted on val; {significance})",
                self.best.overall_pct, cand.overall_pct, self.best.holdout_pct, cand.holdout_pct
            ),
            GateVerdict::NoGain => format!(
                "Val Overall did not improve ({:.2}% vs {:.2}%; {significance})",
                cand.overall_pct, self.best.overall_pct
            ),
            GateVerdict::HoldoutRegressed => format!(
                "Val Holdout regressed ({:?} -> {:?}); rolled back",
                self.baseline.holdout_pct, cand.holdout_pct
            ),
            GateVerdict::ShortcutLearned => {
                let s = shortcut.expect("a shortcut verdict has a check");
                format!(
                    "swapped-instruction accuracy rose {:.2}% -> {:.2}% (+{} / -{} pairs, \
                     McNemar p={:.4}, p={:.4} projected to {} pairs); rolled back",
                    s.baseline_pct,
                    s.candidate_pct,
                    s.only_candidate_correct,
                    s.only_baseline_correct,
                    s.p_value,
                    s.projected_p_value,
                    s.projected_pairs
                )
            }
        };
        tracing::info!(
            "tune gate {method} {recipe_id}: {} ({reason})",
            verdict.decision()
        );
        self.log(
            method,
            hypothesis,
            recipe_id,
            Some((&cand, check)),
            Some(verdict),
            reason,
            Some((&paired, wilson)),
        );
        if let Some(last) = self.iterations.last_mut() {
            last.shortcut = shortcut;
            last.val_accuracy_pct = summary
                .benchmarks
                .iter()
                .filter_map(|b| Some((b.benchmark, b.accuracy_pct?)))
                .collect();
        }
        if verdict.adopted() {
            self.adopted_any = true;
            self.best = cand;
            self.best_summary = summary;
        }
        Ok(verdict.adopted())
    }

    /// Log and reject a candidate whose weights are unchanged after dtype rounding.
    fn reject_noop(
        &mut self,
        method: String,
        hypothesis: String,
        recipe_id: String,
        check: &SchemaCheckResult,
    ) {
        self.log(
            method,
            hypothesis,
            recipe_id,
            None,
            None,
            "rejected: weight edit is a no-op after dtype rounding (0 elements changed)".into(),
            None,
        );
        if let Some(last) = self.iterations.last_mut() {
            last.tensor_deltas = check.tensor_deltas.clone();
            last.schema_integrity_passed = check.mismatched_keys.is_empty();
            last.nan_inf_free = check.nan_inf_tensors.is_empty();
        }
    }
}

/// What one fine-tune mode produced.
enum Trained {
    Tail(FinetuneOutput),
    Layer(LayerLoraOutput),
}

/// One layer-LoRA checkpoint at one merge scale, to be judged on val.
struct LoraCandidate {
    /// `e1`, `e1-s92-x0.5`, or a recipe's file name.
    label: String,
    epoch: Option<usize>,
    hypothesis: String,
    ops: Vec<WeightEditOp>,
}

/// `ops` with every low-rank delta scaled by `scale`.
fn scaled_ops(ops: &[WeightEditOp], scale: f32) -> Vec<WeightEditOp> {
    let mut out = ops.to_vec();
    for op in &mut out {
        if let WeightEditOp::LowRankDelta { scale: s, .. } = op {
            *s *= scale;
        }
    }
    out
}

/// A candidate per merge scale of one checkpoint.
fn at_scales(
    label: &str,
    epoch: Option<usize>,
    hypothesis: &str,
    ops: &[WeightEditOp],
    scales: &[f32],
) -> Vec<LoraCandidate> {
    scales
        .iter()
        .map(|&scale| {
            let full = (scale - 1.0).abs() < 1e-6;
            LoraCandidate {
                label: if full {
                    label.to_string()
                } else {
                    format!("{label}-x{scale}")
                },
                epoch,
                hypothesis: format!("{hypothesis}, merge scale {scale}"),
                ops: scaled_ops(ops, scale),
            }
        })
        .collect()
}

/// Read a low-rank recipe written by an earlier layer-LoRA run on the same base.
fn load_lora_recipe(path: &Path, base_model: &str) -> Result<WeightEditRecipe> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read {}", path.display()))?;
    let recipe: WeightEditRecipe =
        serde_json::from_str(&text).with_context(|| format!("{} is no recipe", path.display()))?;
    anyhow::ensure!(
        recipe.base_model == base_model,
        "{} is for {}, not {base_model}",
        path.display(),
        recipe.base_model
    );
    Ok(recipe)
}

/// 64-bit FNV-1a, for names of cache files.
fn fnv1a(text: &str) -> u64 {
    text.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// A cached evaluation, if `path` holds one of this checkpoint under this procedure.
fn cached_summary(path: &Path, checkpoint: &str, procedure: &str) -> Option<ModelEvalSummary> {
    let summary: ModelEvalSummary =
        serde_json::from_str(&std::fs::read_to_string(path).ok()?).ok()?;
    (summary.checkpoint_sha256 == checkpoint && summary.preprocessing_mode == procedure)
        .then_some(summary)
}

pub struct TuneRunner;

impl TuneRunner {
    /// Run the hybrid loop on `base_model_dir` and put the selected checkpoint at `out_dir`.
    ///
    /// - Fine-tuning and WSP hypotheses learn ONLY from `train`.
    /// - Adoption / rollback uses ONLY `val` (never `test`).
    /// - `test` is evaluated ONCE at the end, after selection.
    pub fn run(
        base_model_dir: &Path,
        data_root: &Path,
        out_dir: &Path,
        cfg: &TuneConfig,
    ) -> Result<TuneRunOutput> {
        Self::run_with_local(base_model_dir, data_root, out_dir, cfg, &[])
    }

    /// Fit only the supplied questions. The independent validation splits are still loaded
    /// by the regular runner and each merged candidate goes through all three gates.
    pub fn run_local(
        base_model_dir: &Path,
        data_root: &Path,
        out_dir: &Path,
        cfg: &TuneConfig,
        local: &[LocalDecision],
    ) -> Result<TuneRunOutput> {
        anyhow::ensure!(!local.is_empty(), "no verified local decisions");
        anyhow::ensure!(
            cfg.lora_recipes.is_empty(),
            "local training cannot use existing recipes"
        );
        anyhow::ensure!(
            local.iter().all(|row| row.question.options.len() >= 2
                && row.candidates.len() == row.question.options.len()
                && row.answer < row.question.options.len()
                && sicu_core::screen::screenshot_problem(&row.image).is_none()),
            "local decisions need at least two options and a valid answer index"
        );
        let mut cfg = cfg.clone();
        let local_pixels = local
            .iter()
            .map(|row| u64::from(row.image.width()) * u64::from(row.image.height()))
            .max()
            .unwrap_or_default();
        cfg.plan_max_image_pixels = Some(cfg.plan_max_image_pixels.unwrap_or(0).max(local_pixels));
        cfg.finetune.layer.save_epochs_dir = None;
        cfg.finetune.layer.resume_dir = None;
        cfg.finetune.layer.swapped_cache = None;
        cfg.finetune.layer.swapped_weight = 0.0;
        cfg.strategy = Strategy::Finetune;
        cfg.max_iterations = 0;
        cfg.evaluate_test = false;
        cfg.allow_missing_images = false;
        cfg.holdout_tolerance_pct = 0.0;
        cfg.val_cache_dir = None;
        for group in [
            BenchmarkId::EXPLORATION.as_slice(),
            BenchmarkId::HOLDOUT.as_slice(),
        ] {
            anyhow::ensure!(
                cfg.benchmarks.iter().any(|id| group.contains(id)),
                "local training requires both exploration and holdout validation"
            );
        }
        for &id in &cfg.benchmarks {
            let ds = sicu_bench::load_benchmark_split(
                data_root,
                id,
                cfg.seed,
                Some(DatasetSplit::Val),
                cfg.max_samples_per_benchmark,
            )?;
            let swapped = sicu_bench::swap_benchmark_instructions(&ds.samples);
            anyhow::ensure!(
                !swapped.is_empty()
                    && swapped
                        .iter()
                        .zip(&ds.samples)
                        .all(|(a, b)| a.instruction.trim() != b.instruction.trim()),
                "local training needs distinct val instructions for the {} shortcut check",
                id.slug()
            );
        }
        Self::run_with_local(base_model_dir, data_root, out_dir, &cfg, local)
    }

    fn run_with_local(
        base_model_dir: &Path,
        data_root: &Path,
        out_dir: &Path,
        cfg: &TuneConfig,
        local: &[LocalDecision],
    ) -> Result<TuneRunOutput> {
        // Fail before hours of evaluation, not at the final write.
        check_paths(base_model_dir, out_dir)?;
        let base_model = identify_checkpoint(base_model_dir)?;
        let mut plan = plan_for(base_model_dir, cfg)?;
        if !local.is_empty() {
            plan.finetune_ladder.retain(|mode| mode.is_layer_lora());
            anyhow::ensure!(
                !plan.finetune_ladder.is_empty(),
                "no layer-LoRA mode fits the local training plan"
            );
        }
        log_plan(&plan);

        let eval_cfg = |split: DatasetSplit, traces: bool| EvalConfig {
            seed: cfg.seed,
            max_samples_per_benchmark: cfg.max_samples_per_benchmark,
            use_som_overlay: cfg.use_som_overlay,
            use_vision: cfg.use_vision,
            capture_traces: traces,
            eval_split: Some(split),
            grounding_mode: cfg.grounding_mode,
            zoom_weight: cfg.zoom_weight,
            zoom_shortlist_k: cfg.zoom_shortlist_k,
            zoom_early_exit: cfg.zoom_early_exit,
            zoom_verify_cap: cfg.zoom_verify_cap,
            allow_missing_images: cfg.allow_missing_images,
            swap_instructions: false,
        };
        // The shortcut probe is a single pass, as in the published swapped-instruction arm.
        let swapped_cfg = || EvalConfig {
            grounding_mode: GroundingMode::Standard,
            swap_instructions: true,
            ..eval_cfg(DatasetSplit::Val, false)
        };
        let eng_opts = EngineOptions {
            device: cfg.device,
            image_profile: cfg.image_profile,
            load_vision: cfg.use_vision,
        };
        let evaluate = |dir: &Path, split: DatasetSplit, traces: bool, label: &str| {
            let engine = DecisionEngine::load(dir, eng_opts.clone())?;
            let (summary, tr) = evaluate_all_benchmarks(
                &engine,
                data_root,
                &cfg.benchmarks,
                &eval_cfg(split, traces),
                label,
            )?;
            let hidden = engine.model.cfg.text_config.hidden_size;
            let temp = engine.decision_cfg.temperature;
            anyhow::Ok((summary, tr, hidden, temp))
        };

        // 1. Baseline on VAL. TRAIN (traces + cached tail features) is evaluated only when a tail
        //    mode or WSP actually needs it. TEST is not touched.
        let mut train_cache: Option<(ModelEvalSummary, Vec<SampleTrace>, usize, f32)> = None;
        let train_baseline =
            |cache: &mut Option<(ModelEvalSummary, Vec<SampleTrace>, usize, f32)>| {
                if cache.is_none() {
                    tracing::info!(
                        "tune: evaluating baseline {} on train",
                        base_model_dir.display()
                    );
                    *cache = Some(evaluate(
                        base_model_dir,
                        DatasetSplit::Train,
                        true,
                        &format!("{base_model} (baseline, train)"),
                    )?);
                }
                anyhow::Ok(())
            };
        let evaluate_with = |dir: &Path, eval: &EvalConfig, label: &str| {
            let engine = DecisionEngine::load(dir, eng_opts.clone())?;
            evaluate_all_benchmarks(&engine, data_root, &cfg.benchmarks, eval, label)
                .map(|(summary, _)| summary)
        };
        // Val results, from the cache when it has this checkpoint and procedure. A stopped run
        // then repeats no finished evaluation.
        let val_summary = |dir: &Path, eval: &EvalConfig, label: &str| -> Result<_> {
            let Some(cache) = &cfg.val_cache_dir else {
                return evaluate_with(dir, eval, label);
            };
            let (device, _, _) = cfg.device.resolve()?;
            let fingerprint = sicu_engine::checkpoint_fingerprint(dir)?;
            let procedure = sicu_bench::procedure_string(eval, cfg.image_profile);
            let key = format!(
                "{fingerprint}|{procedure}|{data_root:?}|{}|{:?}|{:?}|{}",
                sicu_engine::accel::status_for(&device).path(),
                cfg.benchmarks,
                cfg.max_samples_per_benchmark,
                cfg.seed
            );
            let path = cache.join(format!("{:016x}.json", fnv1a(&key)));
            if let Some(mut summary) = cached_summary(&path, &fingerprint, &procedure) {
                tracing::info!("tune: {label} read from {}", path.display());
                summary.model_name = label.to_string();
                return Ok(summary);
            }
            let summary = evaluate_with(dir, eval, label)?;
            std::fs::create_dir_all(cache)?;
            std::fs::write(&path, serde_json::to_string(&summary)?)?;
            Ok(summary)
        };
        tracing::info!(
            "tune: evaluating baseline {} on val",
            base_model_dir.display()
        );
        let baseline_val_summary = val_summary(
            base_model_dir,
            &eval_cfg(DatasetSplit::Val, false),
            &format!("{base_model} (baseline, val)"),
        )?;
        let baseline = scores(&baseline_val_summary);
        let mut sel = Selection {
            baseline,
            baseline_summary: baseline_val_summary.clone(),
            best: baseline,
            best_summary: baseline_val_summary.clone(),
            adopted_any: false,
            iterations: Vec::new(),
        };
        let staging_root = StagingRoot::create(out_dir)?;

        // 2. Fine-tune, strongest fitting mode first.
        let mut best_updates: Arc<TensorUpdates> = Arc::default();
        let mut ft_ops: Vec<WeightEditOp> = Vec::new();
        let mut finetune = None;
        let mut finetune_adopted = false;
        let mut layer_lora = None;
        let mut layer_lora_epoch = None;
        let mut layer_lora_candidate = None;
        let mut attempts = Vec::new();
        let mut ft_dir: Option<PathBuf> = None;
        let mut baseline_swapped: Option<ModelEvalSummary> = None;
        if !cfg.lora_recipes.is_empty() || !plan.finetune_ladder.is_empty() {
            let mut examples: Option<Vec<TrainExample>> = None;
            let guard = BudgetGuard::for_process(&plan.budget);
            // Layer LoRA reads its own train samples; cap them like the evaluations.
            let mut ft_cfg = cfg.finetune.clone();
            if ft_cfg.layer.max_samples_per_benchmark.is_none() {
                ft_cfg.layer.max_samples_per_benchmark = cfg.max_samples_per_benchmark;
            }
            let ladder: &[TuneMode] = if cfg.lora_recipes.is_empty() {
                &plan.finetune_ladder
            } else {
                &[]
            };
            let (done, tried) = run_ladder(ladder, |mode| {
                if mode.is_layer_lora() {
                    return train_layer_lora_with_local(
                        base_model_dir,
                        data_root,
                        &cfg.benchmarks,
                        mode,
                        &ft_cfg,
                        &EngineOptions {
                            load_vision: cfg.use_vision || !local.is_empty(),
                            ..eng_opts.clone()
                        },
                        cfg.use_som_overlay,
                        &guard,
                        local,
                    )
                    .map(Trained::Layer);
                }
                if examples.is_none() {
                    train_baseline(&mut train_cache)?;
                    let traces = train_cache.as_ref().map(|c| &c.1[..]).unwrap_or_default();
                    examples = Some(TrainExample::from_traces(traces));
                }
                let examples = examples.as_deref().unwrap_or_default();
                anyhow::ensure!(
                    !examples.is_empty(),
                    "no train trace has a tail input; the tail modes cannot train"
                );
                finetune_tail(base_model_dir, examples, mode, &cfg.finetune, &guard)
                    .map(Trained::Tail)
            })?;
            attempts = tried;
            anyhow::ensure!(
                local.is_empty() || done.is_some(),
                "all local LoRA attempts failed: {attempts:?}"
            );
            let mut judge_stage = |sel: &mut Selection,
                                   probe_shortcut: bool,
                                   label: String,
                                   method: String,
                                   hypothesis: String,
                                   updates: Arc<TensorUpdates>,
                                   ops: Vec<WeightEditOp>|
             -> Result<Option<PathBuf>> {
                let stage = staging_root.path().join(&label);
                let edit = CheckpointEdit {
                    base_model: base_model.clone(),
                    edit_id: label.clone(),
                    updates,
                    ops,
                };
                let check = apply_edit_cow(base_model_dir, &stage, &edit)?;
                let adopted = if check.passed && check.is_weight_noop() {
                    sel.reject_noop(method, hypothesis, label.clone(), &check);
                    false
                } else if check.passed {
                    let val_cfg = eval_cfg(DatasetSplit::Val, false);
                    let val = val_summary(&stage, &val_cfg, &format!("{label} (val)"))?;
                    let shortcut = if probe_shortcut {
                        let base = match &mut baseline_swapped {
                            Some(b) => b,
                            none => none.insert(val_summary(
                                base_model_dir,
                                &swapped_cfg(),
                                &format!("{base_model} (baseline, val, swapped)"),
                            )?),
                        };
                        let name = format!("{label} (val, swapped)");
                        let cand = val_summary(&stage, &swapped_cfg(), &name)?;
                        let pct = |m: &ModelEvalSummary| m.overall_evaluated_avg_pct.unwrap_or(0.0);
                        Some(shortcut_check(
                            pct(base),
                            pct(&cand),
                            &base.compare_with_strict(&cand)?,
                            cfg.shortcut_final_pairs,
                        ))
                    } else {
                        None
                    };
                    sel.judge(
                        method,
                        hypothesis,
                        label.clone(),
                        &check,
                        val,
                        cfg.holdout_tolerance_pct,
                        shortcut,
                    )?
                } else {
                    sel.log(
                        method,
                        hypothesis,
                        label.clone(),
                        None,
                        None,
                        format!(
                            "integrity check failed: {:?} {:?}",
                            check.mismatched_keys, check.nan_inf_tensors
                        ),
                        None,
                    );
                    false
                };
                if adopted {
                    Ok(Some(stage))
                } else {
                    if stage.exists() {
                        staging_root.remove(&stage)?;
                    }
                    Ok(None)
                }
            };
            let mut candidates: Vec<LoraCandidate> = Vec::new();
            let mut lora_method = "finetune:lora".to_string();
            for path in &cfg.lora_recipes {
                let recipe = load_lora_recipe(path, &base_model)?;
                let name = path.file_stem().unwrap_or_default().to_string_lossy();
                let hypothesis = format!("recipe {} ({})", recipe.recipe_id, recipe.description);
                let scales = &cfg.merge_scales;
                candidates.extend(at_scales(&name, None, &hypothesis, &recipe.ops, scales));
            }
            match done {
                Some((mode, Trained::Tail(out))) => {
                    let recipe_id = format!("{}-ft-{}", cfg.edit_id, mode.as_str());
                    let hypothesis = format!(
                        "{} fine-tune of the decision tail: {} params, {} steps, loss {:.4} -> {:.4}",
                        mode.as_str(),
                        out.trainable_params,
                        out.steps,
                        out.losses.first().copied().unwrap_or(f32::NAN),
                        out.losses.last().copied().unwrap_or(f32::NAN)
                    );
                    let updates = Arc::new(out.updates.clone());
                    if let Some(stage) = judge_stage(
                        &mut sel,
                        false,
                        recipe_id,
                        format!("finetune:{}", mode.as_str()),
                        hypothesis,
                        updates.clone(),
                        Vec::new(),
                    )? {
                        finetune_adopted = true;
                        best_updates = updates;
                        ft_dir = Some(stage);
                    }
                    finetune = Some(out);
                }
                Some((mode, Trained::Layer(mut run))) => {
                    // Every checkpoint is a candidate; the val gate keeps the best that helps.
                    lora_method = format!("finetune:{}", mode.as_str());
                    for epoch in &mut run.epochs {
                        let ops = std::mem::take(&mut epoch.ops);
                        let hypothesis = format!(
                            "{} on layers {}..{} (rank {}, {} params), epoch {} step {}: train \
                             loss {:.4}, decision {:.2}%, verify {:.2}%, swapped +{:.4}",
                            mode.as_str(),
                            run.layers.0,
                            run.layers.1,
                            run.rank,
                            run.trainable_params,
                            epoch.epoch,
                            epoch.steps,
                            epoch.mean_loss,
                            epoch.decision_accuracy_pct,
                            epoch.verify_accuracy_pct,
                            epoch.swapped_mean_penalty
                        );
                        candidates.extend(at_scales(
                            &epoch.label(),
                            Some(epoch.epoch),
                            &hypothesis,
                            &ops,
                            &cfg.merge_scales,
                        ));
                    }
                    finetune = Some(FinetuneOutput {
                        mode,
                        losses: run.epochs.iter().map(|e| e.mean_loss as f32).collect(),
                        train_accuracy_before_pct: f64::NAN,
                        train_accuracy_after_pct: run
                            .epochs
                            .last()
                            .map_or(f64::NAN, |e| e.decision_accuracy_pct),
                        trainable_params: run.trainable_params,
                        steps: run.epochs.last().map_or(0, |e| e.steps),
                        learning_rate: run.learning_rate,
                        optimizer: run.optimizer.kind(),
                        updates: TensorUpdates::default(),
                        ops: Vec::new(),
                    });
                    layer_lora = Some(run);
                }
                None => {}
            }
            for candidate in candidates {
                let label = format!(
                    "{}-ft-{}-{}",
                    cfg.edit_id,
                    lora_method.trim_start_matches("finetune:"),
                    candidate.label
                );
                if let Some(stage) = judge_stage(
                    &mut sel,
                    true,
                    label,
                    lora_method.clone(),
                    candidate.hypothesis,
                    Arc::default(),
                    candidate.ops.clone(),
                )? {
                    if let Some(old) = ft_dir.replace(stage) {
                        staging_root.remove(&old)?;
                    }
                    ft_ops = candidate.ops;
                    finetune_adopted = true;
                    layer_lora_epoch = candidate.epoch;
                    layer_lora_candidate = Some(candidate.label);
                }
            }
            if let (Some(out), true) = (&mut finetune, layer_lora.is_some()) {
                out.ops = ft_ops.clone();
            }
        }

        // 3. WSP: targeted fixes fitted on train traces of the current best model.
        let mut best_ops: Vec<WeightEditOp> = Vec::new();
        if plan.run_wsp && cfg.max_iterations > 0 {
            let (traces, readout_dir, hidden, temp): (Vec<SampleTrace>, &Path, usize, f32) =
                match &ft_dir {
                    Some(dir) => {
                        let (_, tr, h, t) = evaluate(
                            dir,
                            DatasetSplit::Train,
                            true,
                            &format!("{} fine-tuned (train)", cfg.edit_id),
                        )?;
                        (tr, dir.as_path(), h, t)
                    }
                    None => {
                        train_baseline(&mut train_cache)?;
                        let (_, tr, h, t) = train_cache.as_mut().expect("evaluated above");
                        (std::mem::take(tr), base_model_dir, *h, *t)
                    }
                };
            let (readout_w, rows, cols) = load_readout_f32(readout_dir)?;
            let hypotheses = build_wsp_hypotheses(
                &traces,
                &readout_w,
                rows,
                cols,
                hidden,
                temp,
                cfg.max_iterations,
            );
            drop(traces);
            for (n, (hypothesis, ops)) in hypotheses.into_iter().enumerate() {
                let recipe_id = format!("{}-wsp-{}", cfg.edit_id, n + 1);
                let stage = staging_root.path().join(format!("wsp_{}", n + 1));
                let edit = CheckpointEdit {
                    base_model: base_model.clone(),
                    edit_id: recipe_id.clone(),
                    updates: best_updates.clone(),
                    ops: ft_ops.iter().cloned().chain(ops.iter().cloned()).collect(),
                };
                let check = match apply_edit_cow(base_model_dir, &stage, &edit) {
                    Ok(c) if c.passed => c,
                    Ok(c) => {
                        sel.log(
                            "wsp".into(),
                            hypothesis,
                            recipe_id,
                            None,
                            None,
                            format!(
                                "edit failed, candidate not evaluated: integrity check failed: \
                                 {:?} {:?}",
                                c.mismatched_keys, c.nan_inf_tensors
                            ),
                            None,
                        );
                        continue;
                    }
                    Err(e) => {
                        sel.log(
                            "wsp".into(),
                            hypothesis,
                            recipe_id,
                            None,
                            None,
                            format!("edit failed, candidate not evaluated: {e:#}"),
                            None,
                        );
                        continue;
                    }
                };
                if check.is_weight_noop() {
                    sel.reject_noop("wsp".into(), hypothesis, recipe_id, &check);
                    staging_root.remove(&stage)?;
                    continue;
                }
                let (val, ..) = evaluate(
                    &stage,
                    DatasetSplit::Val,
                    false,
                    &format!("{recipe_id} (val)"),
                )?;
                if sel.judge(
                    "wsp".into(),
                    hypothesis,
                    recipe_id,
                    &check,
                    val,
                    cfg.holdout_tolerance_pct,
                    None,
                )? {
                    best_ops = ops;
                }
                staging_root.remove(&stage)?;
            }
        }
        drop(staging_root);

        // 4. Materialize the selection from the untouched base in one pass.
        let finetune_mode = finetune
            .as_ref()
            .filter(|_| finetune_adopted)
            .map(|f| f.mode.as_str());
        let description = match (finetune_mode, best_ops.is_empty()) {
            (Some(m), false) => format!(
                "WSP edits applied on top of the {m} fine-tuned weights stored in the checkpoint"
            ),
            (Some(m), true) => {
                format!("No WSP edit adopted; the {m} fine-tune is in the checkpoint")
            }
            (None, _) => "WSP Weight-Edit IR recipe tuned on train and selected on val".into(),
        };
        let final_recipe = WeightEditRecipe::new(
            cfg.edit_id.clone(),
            base_model.clone(),
            description,
            cfg.agent_backend.as_str(),
            best_ops.clone(),
        );
        let final_edit = CheckpointEdit {
            base_model: base_model.clone(),
            edit_id: cfg.edit_id.clone(),
            updates: best_updates,
            ops: ft_ops.into_iter().chain(best_ops).collect(),
        };
        let check = apply_edit_cow(base_model_dir, out_dir, &final_edit)?;
        anyhow::ensure!(
            check.passed,
            "final checkpoint failed the integrity check: {check:?}"
        );

        // 5. Single-shot TEST evaluation (never used for tuning or selection).
        let (baseline_summary, final_train_summary, final_summary) = if cfg.evaluate_test {
            tracing::info!("tune: single-shot evaluation on TEST");
            let engine = DecisionEngine::load(base_model_dir, eng_opts.clone())?;
            // The baseline runs the candidate's exact inference procedure, so the test gap is the
            // effect of the weights alone.
            let base_test_cfg = eval_cfg(DatasetSplit::Test, false);
            let (base_test, _) = evaluate_all_benchmarks(
                &engine,
                data_root,
                &cfg.benchmarks,
                &base_test_cfg,
                &format!("{base_model} (baseline, test)"),
            )?;
            drop(engine);
            let (train, ..) = evaluate(
                out_dir,
                DatasetSplit::Train,
                false,
                &format!("{} (train)", cfg.edit_id),
            )?;
            let (test, ..) = evaluate(
                out_dir,
                DatasetSplit::Test,
                false,
                &format!("{} (test)", cfg.edit_id),
            )?;
            (Some(base_test), Some(train), Some(test))
        } else {
            (None, None, None)
        };

        Ok(TuneRunOutput {
            final_checkpoint_dir: out_dir.to_path_buf(),
            final_recipe,
            plan,
            attempts,
            finetune,
            finetune_adopted,
            layer_lora,
            layer_lora_epoch,
            layer_lora_candidate,
            baseline_train_summary: train_cache.map(|c| c.0),
            baseline_val_summary,
            baseline_summary,
            final_train_summary,
            final_val_summary: sel.best_summary,
            final_summary,
            iterations: sel.iterations,
            final_check: check,
        })
    }
}
