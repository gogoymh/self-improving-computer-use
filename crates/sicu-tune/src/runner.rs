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
use crate::gate::{holdout_gate, GateScores, GateVerdict};
use crate::ir::{WeightEditOp, WeightEditRecipe};
use crate::planner::{
    log_plan, plan, run_ladder, Attempt, BudgetGuard, MemoryBudget, ModelFootprint, Strategy,
    TrainShape, TunePlan,
};
use crate::probe::load_readout_f32;
use crate::safety::{check_paths, identify_checkpoint, StagingRoot};
use crate::writer::{
    apply_edit_cow, CheckpointEdit, SchemaCheckResult, TensorDeltaStat, TensorUpdates,
};
use crate::wsp::build_wsp_hypotheses;
use anyhow::Result;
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
            allow_missing_images: false,
            finetune: FinetuneConfig::default(),
            memory_budget_bytes: None,
            edit_id: "sicu-tune".into(),
            evaluate_test: true,
            benchmarks: BenchmarkId::ALL.to_vec(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TuneIterationLog {
    pub iteration: usize,
    /// `finetune:<full|lora|head>` or `wsp`. Reports written before fine-tuning existed are WSP.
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
    pub baseline_train_summary: ModelEvalSummary,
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
        ..TrainShape::default()
    };
    let budget = match cfg.memory_budget_bytes {
        Some(bytes) => MemoryBudget::fixed(bytes),
        None if cfg.device == DeviceChoice::Cuda => {
            MemoryBudget::from_system(&sicu_core::system_memory_with_gpu())
        }
        None => MemoryBudget::from_system(&sicu_core::system_memory()),
    };
    Ok(plan(cfg.strategy, &fp, &shape, budget))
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
        });
    }

    /// Gate a written candidate; returns whether it was adopted.
    ///
    /// The candidate must have been evaluated under exactly the baseline's inference procedure
    /// (an error otherwise), must flip at least one val prediction, and must win more paired
    /// samples than it loses; the score gate then decides as before.
    fn judge(
        &mut self,
        method: String,
        hypothesis: String,
        recipe_id: String,
        check: &SchemaCheckResult,
        summary: ModelEvalSummary,
        tolerance: f64,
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
        // Fail before hours of evaluation, not at the final write.
        check_paths(base_model_dir, out_dir)?;
        let base_model = identify_checkpoint(base_model_dir)?;
        let plan = plan_for(base_model_dir, cfg)?;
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
            zoom_verify_cap: f32::INFINITY,
            allow_missing_images: cfg.allow_missing_images,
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

        // 1. Baseline on TRAIN (traces + cached tail features) and VAL. TEST is not touched.
        tracing::info!(
            "tune: evaluating baseline {} on train & val",
            base_model_dir.display()
        );
        let (baseline_train_summary, train_traces, hidden_size, base_temp) = evaluate(
            base_model_dir,
            DatasetSplit::Train,
            true,
            &format!("{base_model} (baseline, train)"),
        )?;
        let (baseline_val_summary, ..) = evaluate(
            base_model_dir,
            DatasetSplit::Val,
            false,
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
        let mut finetune = None;
        let mut finetune_adopted = false;
        let mut attempts = Vec::new();
        let mut ft_dir: Option<PathBuf> = None;
        if !plan.finetune_ladder.is_empty() {
            let examples = TrainExample::from_traces(&train_traces);
            if examples.is_empty() {
                tracing::warn!("tune: no train trace has a tail input; skipping fine-tune");
            } else {
                let guard = BudgetGuard::for_process(&plan.budget);
                let (done, tried) = run_ladder(&plan.finetune_ladder, |mode| {
                    finetune_tail(base_model_dir, &examples, mode, &cfg.finetune, &guard)
                })?;
                attempts = tried;
                if let Some((mode, out)) = done {
                    let recipe_id = format!("{}-ft-{}", cfg.edit_id, mode.as_str());
                    let method = format!("finetune:{}", mode.as_str());
                    let hypothesis = format!(
                        "{} fine-tune of the decision tail: {} params, {} steps, loss {:.4} -> {:.4}",
                        mode.as_str(),
                        out.trainable_params,
                        out.steps,
                        out.losses.first().copied().unwrap_or(f32::NAN),
                        out.losses.last().copied().unwrap_or(f32::NAN)
                    );
                    let updates = Arc::new(out.updates.clone());
                    let stage = staging_root.path().join("finetune");
                    let edit = CheckpointEdit {
                        base_model: base_model.clone(),
                        edit_id: recipe_id.clone(),
                        updates: updates.clone(),
                        ops: Vec::new(),
                    };
                    let check = apply_edit_cow(base_model_dir, &stage, &edit)?;
                    if check.passed && check.is_weight_noop() {
                        sel.reject_noop(method, hypothesis, recipe_id, &check);
                    } else if check.passed {
                        let (val, ..) = evaluate(
                            &stage,
                            DatasetSplit::Val,
                            false,
                            &format!("{recipe_id} (val)"),
                        )?;
                        finetune_adopted = sel.judge(
                            method,
                            hypothesis,
                            recipe_id,
                            &check,
                            val,
                            cfg.holdout_tolerance_pct,
                        )?;
                    } else {
                        sel.log(
                            method,
                            hypothesis,
                            recipe_id,
                            None,
                            None,
                            format!(
                                "integrity check failed: {:?} {:?}",
                                check.mismatched_keys, check.nan_inf_tensors
                            ),
                            None,
                        );
                    }
                    if finetune_adopted {
                        best_updates = updates;
                        ft_dir = Some(stage);
                    } else if stage.exists() {
                        staging_root.remove(&stage)?;
                    }
                    finetune = Some(out);
                }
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
                    None => (train_traces, base_model_dir, hidden_size, base_temp),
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
                    ops: ops.clone(),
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
            ops: best_ops,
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
            baseline_train_summary,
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
