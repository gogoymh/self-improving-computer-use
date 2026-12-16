use crate::ir::{TargetFile, WeightEditOp, WeightEditRecipe};
use crate::probe::{
    apply_row_normalize_preview, fit_l2_diagonal_channel_scales, load_readout_f32, truncated_svd,
};
use crate::safety::{check_paths, StagingRoot};
use crate::writer::{apply_recipe_cow, SchemaCheckResult, TensorDeltaStat};
use anyhow::Result;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use wsp_bench::{evaluate_all_benchmarks, EvalConfig, GroundingMode, SampleTrace};
use wsp_core::stats::wilson_95_pct;
use wsp_core::types::{BenchmarkId, DatasetSplit, ModelEvalSummary};
use wsp_engine::{DecisionEngine, DeviceChoice, EngineOptions, ImageProfile};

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
pub struct WspConfig {
    pub seed: u64,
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
    pub zoom_shortlist_k: usize,
    pub zoom_early_exit: f32,
    /// Leave samples without a screenshot out of the score instead of refusing to run.
    pub allow_missing_images: bool,
}

impl Default for WspConfig {
    fn default() -> Self {
        Self {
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
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WspIterationLog {
    pub iteration: usize,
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
    #[serde(default)]
    pub tensor_deltas: Vec<TensorDeltaStat>,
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

#[derive(Debug, Clone)]
pub struct WspRunOutput {
    pub final_checkpoint_dir: PathBuf,
    pub final_recipe: WeightEditRecipe,
    pub baseline_train_summary: ModelEvalSummary,
    pub baseline_val_summary: ModelEvalSummary,
    pub baseline_summary: ModelEvalSummary,
    pub final_train_summary: ModelEvalSummary,
    pub final_val_summary: ModelEvalSummary,
    pub final_summary: ModelEvalSummary,
    pub iterations: Vec<WspIterationLog>,
    /// Result of checking every tensor of the final checkpoint.
    pub final_check: SchemaCheckResult,
}

pub struct WspRunner;

impl WspRunner {
    /// Run the WeightLoop / Scalpel-and-Brush WSP tuning pipeline on `base_model_dir`:
    /// - Hypothesis search uses ONLY `train` traces.
    /// - Edit acceptance / rollback uses ONLY `val` accuracy (never `test`).
    /// - `test` is evaluated ONCE at the very end after final selection.
    pub fn run(
        base_model_dir: &Path,
        data_root: &Path,
        out_v1_dir: &Path,
        cfg: &WspConfig,
    ) -> Result<WspRunOutput> {
        // Fail before hours of evaluation, not at the final write.
        check_paths(base_model_dir, out_v1_dir)?;
        let train_eval_cfg = EvalConfig {
            seed: cfg.seed,
            max_samples_per_benchmark: cfg.max_samples_per_benchmark,
            use_som_overlay: cfg.use_som_overlay,
            use_vision: cfg.use_vision,
            capture_traces: true,
            eval_split: Some(DatasetSplit::Train),
            grounding_mode: cfg.grounding_mode,
            zoom_weight: cfg.zoom_weight,
            zoom_shortlist_k: cfg.zoom_shortlist_k,
            zoom_early_exit: cfg.zoom_early_exit,
            zoom_verify_cap: f32::INFINITY,
            allow_missing_images: cfg.allow_missing_images,
        };
        let val_eval_cfg = EvalConfig {
            seed: cfg.seed,
            max_samples_per_benchmark: cfg.max_samples_per_benchmark,
            use_som_overlay: cfg.use_som_overlay,
            use_vision: cfg.use_vision,
            capture_traces: false,
            eval_split: Some(DatasetSplit::Val),
            grounding_mode: cfg.grounding_mode,
            zoom_weight: cfg.zoom_weight,
            zoom_shortlist_k: cfg.zoom_shortlist_k,
            zoom_early_exit: cfg.zoom_early_exit,
            zoom_verify_cap: f32::INFINITY,
            allow_missing_images: cfg.allow_missing_images,
        };
        let test_eval_cfg = EvalConfig {
            seed: cfg.seed,
            max_samples_per_benchmark: cfg.max_samples_per_benchmark,
            use_som_overlay: cfg.use_som_overlay,
            use_vision: cfg.use_vision,
            capture_traces: false,
            eval_split: Some(DatasetSplit::Test),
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

        // 1. Evaluate baseline on TRAIN (capturing traces) and VAL (for selection gate).
        //    TEST is NOT touched during search or selection.
        tracing::info!(
            "WSP Step 1: Evaluating baseline checkpoint {} on train & val splits",
            base_model_dir.display()
        );
        let base_engine = DecisionEngine::load(base_model_dir, eng_opts.clone())?;
        let (baseline_train_summary, train_traces) = evaluate_all_benchmarks(
            &base_engine,
            data_root,
            &BenchmarkId::ALL,
            &train_eval_cfg,
            "vllm-sr/d3.1-nano (baseline, train)",
        )?;
        let (baseline_val_summary, _) = evaluate_all_benchmarks(
            &base_engine,
            data_root,
            &BenchmarkId::ALL,
            &val_eval_cfg,
            "vllm-sr/d3.1-nano (baseline, val)",
        )?;
        let hidden_size = base_engine.model.cfg.text_config.hidden_size;
        let base_temp = base_engine.decision_cfg.temperature;
        drop(base_engine);

        let baseline_val_overall = baseline_val_summary
            .overall_evaluated_avg_pct
            .unwrap_or(0.0);
        let baseline_val_holdout = baseline_val_summary.holdout_avg_pct;
        let mut best_val_overall = baseline_val_overall;
        let mut best_val_holdout = baseline_val_holdout;
        let mut best_val_gt_prob = mean_overall_gt_prob(&baseline_val_summary);
        let mut best_val_summary = baseline_val_summary.clone();
        let mut best_ops: Vec<WeightEditOp> = Vec::new();
        let mut adopted_any = false;
        let mut iterations = Vec::new();

        // Build WSP hypotheses strictly from TRAIN traces only (never val or test)
        let (readout_w, readout_rows, readout_cols) = load_readout_f32(base_model_dir)?;
        let candidates = build_deep_wsp_hypotheses(
            &train_traces,
            &readout_w,
            readout_rows,
            readout_cols,
            hidden_size,
            base_temp,
            cfg.max_iterations,
        );

        let staging_root = StagingRoot::create(out_v1_dir)?;

        for (idx, (hypothesis, ops)) in candidates.into_iter().enumerate() {
            let iter_no = idx + 1;
            let recipe_id = format!("wsp-v1-iter-{iter_no}");
            let recipe = WeightEditRecipe::new(
                recipe_id.clone(),
                "vllm-sr/d3.1-nano",
                hypothesis.clone(),
                cfg.agent_backend.as_str(),
                ops.clone(),
            );

            let stage_dir = staging_root.path().join(format!("iter_{iter_no}"));
            let applied = match apply_recipe_cow(base_model_dir, &stage_dir, &recipe) {
                Ok(r) if r.passed => Ok(r),
                Ok(r) => Err((
                    r.mismatched_keys.is_empty(),
                    r.nan_inf_tensors.is_empty(),
                    format!(
                        "integrity check failed: {:?} {:?}",
                        r.mismatched_keys, r.nan_inf_tensors
                    ),
                )),
                Err(e) => Err((false, false, format!("{e:#}"))),
            };
            let schema_res = match applied {
                Ok(r) => r,
                Err((schema_ok, finite, why)) => {
                    iterations.push(WspIterationLog {
                        iteration: iter_no,
                        timestamp_utc: Utc::now().to_rfc3339(),
                        hypothesis,
                        recipe_id,
                        exploration_before_pct: best_val_overall,
                        exploration_after_pct: None,
                        holdout_before_pct: best_val_holdout,
                        holdout_after_pct: None,
                        mean_gt_prob_before: best_val_gt_prob,
                        mean_gt_prob_after: None,
                        schema_integrity_passed: schema_ok,
                        nan_inf_free: finite,
                        decision: "rolled_back".to_string(),
                        reason: format!("edit failed, candidate not evaluated: {why}"),
                        tensor_deltas: Vec::new(),
                        only_baseline_correct: None,
                        only_candidate_correct: None,
                        mcnemar_p_value: None,
                        val_wilson_low_pct: None,
                        val_wilson_high_pct: None,
                    });
                    continue;
                }
            };

            // Reject weight edits that are a no-op after dtype conversion / BF16 rounding.
            if schema_res.is_weight_noop() {
                iterations.push(WspIterationLog {
                    iteration: iter_no,
                    timestamp_utc: Utc::now().to_rfc3339(),
                    hypothesis,
                    recipe_id,
                    exploration_before_pct: best_val_overall,
                    exploration_after_pct: None,
                    holdout_before_pct: best_val_holdout,
                    holdout_after_pct: None,
                    mean_gt_prob_before: best_val_gt_prob,
                    mean_gt_prob_after: None,
                    schema_integrity_passed: schema_res.passed,
                    nan_inf_free: schema_res.nan_inf_tensors.is_empty(),
                    decision: "rolled_back".to_string(),
                    reason: "rejected: weight edit is a no-op after dtype rounding (0 elements changed)"
                        .to_string(),
                    tensor_deltas: schema_res.tensor_deltas,
                    only_baseline_correct: None,
                    only_candidate_correct: None,
                    mcnemar_p_value: None,
                    val_wilson_low_pct: None,
                    val_wilson_high_pct: None,
                });
                staging_root.remove(&stage_dir)?;
                continue;
            }

            // Evaluate candidate strictly on VAL split under the IDENTICAL inference procedure
            let cand_engine = DecisionEngine::load(&stage_dir, eng_opts.clone())?;
            let (val_summary, _) = evaluate_all_benchmarks(
                &cand_engine,
                data_root,
                &BenchmarkId::ALL,
                &val_eval_cfg,
                &format!("d3.1-nano-wsp-iter-{iter_no} (val)"),
            )?;
            drop(cand_engine);

            // Strict attribution guard: refuse to compare summaries whose preprocessing_mode differs.
            let paired = baseline_val_summary.compare_with_strict(&val_summary)?;
            let val_correct: usize = val_summary.benchmarks.iter().map(|b| b.correct_count).sum();
            let val_total: usize = val_summary.benchmarks.iter().map(|b| b.sample_count).sum();
            let (wilson_lo, wilson_hi) = wilson_95_pct(val_correct, val_total)
                .map(|(l, h)| (Some(l), Some(h)))
                .unwrap_or((None, None));

            let cand_val_overall = val_summary.overall_evaluated_avg_pct.unwrap_or(0.0);
            let cand_val_holdout = val_summary.holdout_avg_pct;
            let cand_val_gt_prob = mean_overall_gt_prob(&val_summary);

            let flipped_any = paired.only_baseline_correct + paired.only_candidate_correct > 0;
            let paired_net_gain = paired.only_candidate_correct > paired.only_baseline_correct;
            let strictly_beats_baseline =
                flipped_any && paired_net_gain && cand_val_overall > baseline_val_overall + 1e-6;
            let val_improved = strictly_beats_baseline
                && (cand_val_overall > best_val_overall + 1e-6
                    || (adopted_any
                        && (cand_val_overall - best_val_overall).abs() <= 1e-6
                        && cand_val_gt_prob > best_val_gt_prob + 1e-4));

            let holdout_ok = match (baseline_val_holdout, cand_val_holdout) {
                (Some(base_h), Some(curr)) => curr + cfg.holdout_tolerance_pct >= base_h - 1e-6,
                // A holdout that was measured for the baseline but not here cannot be confirmed.
                (Some(_), None) => false,
                (None, _) => true,
            };
            let significance = format!(
                "vs baseline: +{} / -{} pairs, {}, McNemar p={:.4}",
                paired.only_candidate_correct,
                paired.only_baseline_correct,
                paired.verdict,
                paired.p_value
            );

            if val_improved && holdout_ok {
                iterations.push(WspIterationLog {
                    iteration: iter_no,
                    timestamp_utc: Utc::now().to_rfc3339(),
                    hypothesis,
                    recipe_id,
                    exploration_before_pct: best_val_overall,
                    exploration_after_pct: Some(cand_val_overall),
                    holdout_before_pct: best_val_holdout,
                    holdout_after_pct: cand_val_holdout,
                    mean_gt_prob_before: best_val_gt_prob,
                    mean_gt_prob_after: Some(cand_val_gt_prob),
                    schema_integrity_passed: schema_res.passed,
                    nan_inf_free: schema_res.nan_inf_tensors.is_empty(),
                    decision: "adopted".to_string(),
                    reason: format!(
                        "Val Overall {:.2}% -> {:.2}%, Val Holdout {:?} -> {:?} (adopted on val; {significance})",
                        best_val_overall, cand_val_overall, best_val_holdout, cand_val_holdout
                    ),
                    tensor_deltas: schema_res.tensor_deltas,
                    only_baseline_correct: Some(paired.only_baseline_correct),
                    only_candidate_correct: Some(paired.only_candidate_correct),
                    mcnemar_p_value: Some(paired.p_value),
                    val_wilson_low_pct: wilson_lo,
                    val_wilson_high_pct: wilson_hi,
                });
                adopted_any = true;
                best_val_overall = cand_val_overall;
                best_val_holdout = cand_val_holdout;
                best_val_gt_prob = cand_val_gt_prob;
                best_val_summary = val_summary;
                best_ops = ops;
            } else {
                let reason = if !flipped_any {
                    format!(
                        "rejected: edit flipped 0 val predictions ({cand_val_overall:.2}%; {significance})"
                    )
                } else if !val_improved {
                    format!(
                        "Val Overall did not improve ({cand_val_overall:.2}% vs {best_val_overall:.2}%; {significance})"
                    )
                } else {
                    format!(
                        "Val Holdout regressed ({:?} -> {:?}); rolled back",
                        baseline_val_holdout, cand_val_holdout
                    )
                };
                iterations.push(WspIterationLog {
                    iteration: iter_no,
                    timestamp_utc: Utc::now().to_rfc3339(),
                    hypothesis,
                    recipe_id,
                    exploration_before_pct: best_val_overall,
                    exploration_after_pct: Some(cand_val_overall),
                    holdout_before_pct: best_val_holdout,
                    holdout_after_pct: cand_val_holdout,
                    mean_gt_prob_before: best_val_gt_prob,
                    mean_gt_prob_after: Some(cand_val_gt_prob),
                    schema_integrity_passed: schema_res.passed,
                    nan_inf_free: schema_res.nan_inf_tensors.is_empty(),
                    decision: "rolled_back".to_string(),
                    reason,
                    tensor_deltas: schema_res.tensor_deltas,
                    only_baseline_correct: Some(paired.only_baseline_correct),
                    only_candidate_correct: Some(paired.only_candidate_correct),
                    mcnemar_p_value: Some(paired.p_value),
                    val_wilson_low_pct: wilson_lo,
                    val_wilson_high_pct: wilson_hi,
                });
            }
            staging_root.remove(&stage_dir)?;
        }
        drop(staging_root);

        // Materialize final v1 checkpoint using the val-selected best recipe
        let final_recipe = WeightEditRecipe::new(
            "wsp-v1",
            "vllm-sr/d3.1-nano",
            "Adopted WSP-v1 Weight-Edit IR recipe tuned on train and selected on val",
            cfg.agent_backend.as_str(),
            best_ops,
        );
        let check = apply_recipe_cow(base_model_dir, out_v1_dir, &final_recipe)?;
        anyhow::ensure!(
            check.passed,
            "final v1 checkpoint failed schema integrity: {:?}",
            check
        );

        // Final single-shot evaluation on TEST split under the IDENTICAL inference procedure
        tracing::info!("WSP Final Step: Single-shot evaluation on TEST split (identical procedure)");
        let base_engine_test = DecisionEngine::load(base_model_dir, eng_opts.clone())?;
        let (baseline_test_summary, _) = evaluate_all_benchmarks(
            &base_engine_test,
            data_root,
            &BenchmarkId::ALL,
            &test_eval_cfg,
            "vllm-sr/d3.1-nano (baseline, test)",
        )?;
        drop(base_engine_test);

        let final_engine = DecisionEngine::load(out_v1_dir, eng_opts)?;
        let train_no_trace = EvalConfig {
            capture_traces: false,
            ..train_eval_cfg
        };
        let (final_train_summary, _) = evaluate_all_benchmarks(
            &final_engine,
            data_root,
            &BenchmarkId::ALL,
            &train_no_trace,
            "preconquer/computer-use-2b-v1 (train)",
        )?;
        let (final_test_summary, _) = evaluate_all_benchmarks(
            &final_engine,
            data_root,
            &BenchmarkId::ALL,
            &test_eval_cfg,
            "preconquer/computer-use-2b-v1 (test)",
        )?;
        drop(final_engine);

        Ok(WspRunOutput {
            final_checkpoint_dir: out_v1_dir.to_path_buf(),
            final_recipe,
            baseline_train_summary,
            baseline_val_summary,
            baseline_summary: baseline_test_summary,
            final_train_summary,
            final_val_summary: best_val_summary,
            final_summary: final_test_summary,
            iterations,
            final_check: check,
        })
    }
}

#[allow(dead_code)]
fn combine_eval_summaries(
    exp: ModelEvalSummary,
    holdout: ModelEvalSummary,
    model_label: &str,
) -> ModelEvalSummary {
    let mut benchmarks = exp.benchmarks;
    benchmarks.extend(holdout.benchmarks);

    let vals: Vec<f64> = benchmarks.iter().filter_map(|r| r.accuracy_pct).collect();
    let overall_evaluated_avg_pct = if vals.is_empty() {
        None
    } else {
        Some(vals.iter().sum::<f64>() / vals.len() as f64)
    };

    let total_samples: usize = benchmarks.iter().map(|r| r.sample_count).sum();
    let weighted_latency: f64 = benchmarks
        .iter()
        .map(|r| r.avg_latency_ms * r.sample_count as f64)
        .sum();
    let avg_latency_ms = if total_samples > 0 {
        weighted_latency / total_samples as f64
    } else {
        0.0
    };

    ModelEvalSummary {
        model_name: model_label.to_string(),
        model_path: holdout.model_path,
        checkpoint_sha256: holdout.checkpoint_sha256,
        device: holdout.device,
        preprocessing_mode: holdout.preprocessing_mode,
        seed: holdout.seed,
        timestamp_utc: holdout.timestamp_utc,
        dataset_split: holdout.dataset_split,
        exploration_avg_pct: exp.exploration_avg_pct,
        holdout_avg_pct: holdout.holdout_avg_pct,
        overall_evaluated_avg_pct,
        peak_rss_mb: exp.peak_rss_mb.max(holdout.peak_rss_mb),
        avg_latency_ms,
        benchmarks,
    }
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

/// Construct deep WeightLoop / HypoLoop Weight-Edit IR hypotheses spanning both
/// `model.safetensors` (vision merger, late-layer full-attention/MLP, final RMSNorm) and
/// `readout.safetensors` (geometric row-norm debiasing, option-invariant channel scaling,
/// and exact truncated-SVD contrastive readout deltas).
/// Strictly uses Exploration 5 traces only — never peeks at Holdout 3.
fn build_deep_wsp_hypotheses(
    traces: &[SampleTrace],
    readout_w: &[f32],
    readout_rows: usize,
    readout_cols: usize,
    hidden_size: usize,
    base_temp: f32,
    max_iterations: usize,
) -> Vec<(String, Vec<WeightEditOp>)> {
    let mut out = Vec::new();
    let cal_temp = (base_temp * 0.85).clamp(0.5, 2.0);

    // Precompute Exploration-only option-index-invariant L2-regularized channel scales
    let w_norm_0_8_c05 =
        apply_row_normalize_preview(readout_w, readout_rows, readout_cols, 0, 8, 1.0, 0.5);
    let diag_c05_lam25 =
        fit_l2_diagonal_channel_scales(traces, &w_norm_0_8_c05, hidden_size, 25.0, 50, 0.05);
    let norm_shift_c05: Vec<f32> = diag_c05_lam25.iter().map(|&g| g - 1.0).collect();

    let w_norm_0_16_c00 =
        apply_row_normalize_preview(readout_w, readout_rows, readout_cols, 0, 16, 1.0, 0.0);
    let diag_c00_lam25 =
        fit_l2_diagonal_channel_scales(traces, &w_norm_0_16_c00, hidden_size, 25.0, 50, 0.05);

    // Exact truncated rank-8 SVD contrastive delta on readout.safetensors (Exploration only)
    let num_codes = readout_rows.min(255);
    let mut row_grad = vec![0.0f32; num_codes * hidden_size];
    let mut active_count = 0usize;
    for tr in traces {
        if let Some(h) = &tr.last_hidden {
            if h.len() != hidden_size {
                continue;
            }
            let h_norm = h.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
            active_count += 1;
            for c in 0..tr.num_options.min(num_codes) {
                let target = if c == tr.ground_truth_index { 1.0 } else { 0.0 };
                let p = tr.probabilities.get(c).copied().unwrap_or(0.0);
                let err = target - p;
                let row = &mut row_grad[c * hidden_size..(c + 1) * hidden_size];
                for j in 0..hidden_size {
                    row[j] += err * (h[j] / h_norm);
                }
            }
        }
    }
    if active_count > 0 {
        let inv_n = 1.0 / (active_count as f32);
        for x in &mut row_grad {
            *x *= inv_n;
        }
    }
    let svd_rank = 8usize;
    let (u_svd, v_svd) = truncated_svd(&row_grad, num_codes, hidden_size, svd_rank);

    // Precompute Train-only option-index-invariant L2-regularized sparse RMSNorm channel scales
    // (no RowNormalize — preserves base readout geometry while sharpening discriminative channels)
    let diag_raw_lam40 =
        fit_l2_diagonal_channel_scales(traces, readout_w, hidden_size, 40.0, 50, 0.05);
    let sparse_top512 = sparsify_channel_scales(&diag_raw_lam40, 512, 0.15);
    let sparse_top512_shift: Vec<f32> = sparse_top512.iter().map(|&g| g - 1.0).collect();

    let diag_raw_lam80 =
        fit_l2_diagonal_channel_scales(traces, readout_w, hidden_size, 80.0, 50, 0.05);
    let sparse_top256 = sparsify_channel_scales(&diag_raw_lam80, 256, 0.10);
    let sparse_top256_shift: Vec<f32> = sparse_top256.iter().map(|&g| g - 1.0).collect();

    // Hypothesis 1: Train-fitted sparse backbone final RMSNorm channel scalpel (top_k=512, lam=40, clip=0.15)
    // + temperature calibration (0.85).
    out.push((
        "Train-fitted sparse backbone final RMSNorm channel scalpel (top_k=512, lam=40, clip=0.15) + temp (0.85)"
            .to_string(),
        vec![
            WeightEditOp::VectorAffine {
                target_file: TargetFile::Model,
                tensor: "language_model.norm.weight".to_string(),
                scale: sparse_top512.clone(),
                shift: sparse_top512_shift.clone(),
            },
            WeightEditOp::TemperatureSet {
                temperature: cal_temp,
            },
        ],
    ));

    // Hypothesis 2: Conservative sparse RMSNorm channel scalpel (top_k=256, lam=80, clip=0.10) + temp (0.85).
    out.push((
        "Conservative sparse backbone final RMSNorm channel scalpel (top_k=256, lam=80, clip=0.10) + temp (0.85)"
            .to_string(),
        vec![
            WeightEditOp::VectorAffine {
                target_file: TargetFile::Model,
                tensor: "language_model.norm.weight".to_string(),
                scale: sparse_top256,
                shift: sparse_top256_shift,
            },
            WeightEditOp::TemperatureSet {
                temperature: cal_temp,
            },
        ],
    ));

    // Hypothesis 3: Vision Merger gentle boost (1.08x) + sparse RMSNorm channel scalpel (top_k=512, lam=40) + temp (0.85).
    out.push((
        "Vision merger (1.08x) + sparse backbone final RMSNorm scalpel (top_k=512, lam=40) + temp (0.85)"
            .to_string(),
        vec![
            WeightEditOp::Scale {
                target_file: TargetFile::Model,
                tensor: "visual.merger.linear_fc2.weight".to_string(),
                factor: 1.08,
            },
            WeightEditOp::Scale {
                target_file: TargetFile::Model,
                tensor: "visual.merger.linear_fc2.bias".to_string(),
                factor: 1.08,
            },
            WeightEditOp::VectorAffine {
                target_file: TargetFile::Model,
                tensor: "language_model.norm.weight".to_string(),
                scale: sparse_top512,
                shift: sparse_top512_shift,
            },
            WeightEditOp::TemperatureSet {
                temperature: cal_temp,
            },
        ],
    ));

    // Hypothesis 4: Zero-parameter geometric readout debiasing (rows 0..8, center=0.5, norm=1.0)
    // + temperature calibration (0.85). Zero fitted parameters, eliminates early-option bias.
    out.push((
        "Geometric readout debiasing (RowNormalize 0..8, center=0.5, norm=1.0) + temperature (0.85)"
            .to_string(),
        vec![
            WeightEditOp::RowNormalize {
                target_file: TargetFile::Readout,
                tensor: "weight".to_string(),
                row_start: 0,
                row_end: 8,
                norm_alpha: 1.0,
                center_alpha: 0.5,
            },
            WeightEditOp::TemperatureSet {
                temperature: cal_temp,
            },
        ],
    ));

    // Hypothesis 2: Deep Backbone Final RMSNorm (`language_model.norm.weight` in `model.safetensors`)
    // option-invariant L2 diagonal channel weighting (lam=25) + geometric readout debiasing + temp (0.85).
    out.push((
        "Backbone final RMSNorm channel scalpel (L2 lam=25) + readout RowNormalize (0..8, c=0.5) + temp (0.85)"
            .to_string(),
        vec![
            WeightEditOp::VectorAffine {
                target_file: TargetFile::Model,
                tensor: "language_model.norm.weight".to_string(),
                scale: diag_c05_lam25.clone(),
                shift: norm_shift_c05.clone(),
            },
            WeightEditOp::RowNormalize {
                target_file: TargetFile::Readout,
                tensor: "weight".to_string(),
                row_start: 0,
                row_end: 8,
                norm_alpha: 1.0,
                center_alpha: 0.5,
            },
            WeightEditOp::TemperatureSet {
                temperature: cal_temp,
            },
        ],
    ));

    // Hypothesis 3: Vision Merger boost (`visual.merger.linear_fc2` 1.15x) + Final Full-Attention
    // (`layers.23.self_attn.o_proj` 1.12x) in `model.safetensors` + readout debiasing + RMSNorm scalpel.
    out.push((
        "Vision merger (1.15x) + L23 full-attn o_proj (1.12x) + final RMSNorm scalpel + readout RowNormalize"
            .to_string(),
        vec![
            WeightEditOp::Scale {
                target_file: TargetFile::Model,
                tensor: "visual.merger.linear_fc2.weight".to_string(),
                factor: 1.15,
            },
            WeightEditOp::Scale {
                target_file: TargetFile::Model,
                tensor: "visual.merger.linear_fc2.bias".to_string(),
                factor: 1.15,
            },
            WeightEditOp::Scale {
                target_file: TargetFile::Model,
                tensor: "language_model.layers.23.self_attn.o_proj.weight".to_string(),
                factor: 1.12,
            },
            WeightEditOp::VectorAffine {
                target_file: TargetFile::Model,
                tensor: "language_model.norm.weight".to_string(),
                scale: diag_c05_lam25.clone(),
                shift: norm_shift_c05.clone(),
            },
            WeightEditOp::RowNormalize {
                target_file: TargetFile::Readout,
                tensor: "weight".to_string(),
                row_start: 0,
                row_end: 8,
                norm_alpha: 1.0,
                center_alpha: 0.5,
            },
            WeightEditOp::TemperatureSet {
                temperature: cal_temp,
            },
        ],
    ));

    // Hypothesis 4: Vision Merger (1.10x) + L23 Full-Attention (1.10x) + L23 MLP dampen (0.92x)
    // + final RMSNorm scalpel + readout RowNormalize + gentle rank-8 exact SVD contrastive alignment.
    out.push((
        "Vision merger (1.10x) + L23 attn (1.10x) / MLP (0.92x) + RMSNorm scalpel + rank-8 SVD readout"
            .to_string(),
        vec![
            WeightEditOp::Scale {
                target_file: TargetFile::Model,
                tensor: "visual.merger.linear_fc2.weight".to_string(),
                factor: 1.10,
            },
            WeightEditOp::Scale {
                target_file: TargetFile::Model,
                tensor: "visual.merger.linear_fc2.bias".to_string(),
                factor: 1.10,
            },
            WeightEditOp::Scale {
                target_file: TargetFile::Model,
                tensor: "language_model.layers.23.self_attn.o_proj.weight".to_string(),
                factor: 1.10,
            },
            WeightEditOp::Scale {
                target_file: TargetFile::Model,
                tensor: "language_model.layers.23.mlp.down_proj.weight".to_string(),
                factor: 0.92,
            },
            WeightEditOp::VectorAffine {
                target_file: TargetFile::Model,
                tensor: "language_model.norm.weight".to_string(),
                scale: diag_c05_lam25,
                shift: norm_shift_c05,
            },
            WeightEditOp::RowNormalize {
                target_file: TargetFile::Readout,
                tensor: "weight".to_string(),
                row_start: 0,
                row_end: 8,
                norm_alpha: 1.0,
                center_alpha: 0.5,
            },
            WeightEditOp::LowRankDelta {
                target_file: TargetFile::Readout,
                tensor: "weight".to_string(),
                rank: svd_rank,
                scale: 0.08,
                u: u_svd,
                v: v_svd,
            },
            WeightEditOp::TemperatureSet {
                temperature: cal_temp,
            },
        ],
    ));

    // Hypothesis 5: Pure readout geometric norm equalization (rows 0..16, center=0.0, norm=1.0)
    // + option-invariant L2 diagonal ColumnScale (lam=25) + temperature (0.85).
    out.push((
        "Readout RowNormalize (0..16, norm=1.0) + L2 diagonal ColumnScale (lam=25) + temp (0.85)"
            .to_string(),
        vec![
            WeightEditOp::RowNormalize {
                target_file: TargetFile::Readout,
                tensor: "weight".to_string(),
                row_start: 0,
                row_end: 16,
                norm_alpha: 1.0,
                center_alpha: 0.0,
            },
            WeightEditOp::ColumnScale {
                target_file: TargetFile::Readout,
                tensor: "weight".to_string(),
                scales: diag_c00_lam25,
            },
            WeightEditOp::TemperatureSet {
                temperature: cal_temp,
            },
        ],
    ));

    // Hypothesis 6: Vision Merger stronger boost (1.25x) + L19 & L23 Full-Attention boost (1.08x)
    // + geometric readout debiasing (0..16, norm=1.0) + temperature (0.85).
    out.push((
        "Vision merger (1.25x) + L19/L23 full-attn o_proj (1.08x) + readout RowNormalize (0..16)"
            .to_string(),
        vec![
            WeightEditOp::Scale {
                target_file: TargetFile::Model,
                tensor: "visual.merger.linear_fc2.weight".to_string(),
                factor: 1.25,
            },
            WeightEditOp::Scale {
                target_file: TargetFile::Model,
                tensor: "visual.merger.linear_fc2.bias".to_string(),
                factor: 1.25,
            },
            WeightEditOp::Scale {
                target_file: TargetFile::Model,
                tensor: "language_model.layers.19.self_attn.o_proj.weight".to_string(),
                factor: 1.08,
            },
            WeightEditOp::Scale {
                target_file: TargetFile::Model,
                tensor: "language_model.layers.23.self_attn.o_proj.weight".to_string(),
                factor: 1.08,
            },
            WeightEditOp::RowNormalize {
                target_file: TargetFile::Readout,
                tensor: "weight".to_string(),
                row_start: 0,
                row_end: 16,
                norm_alpha: 1.0,
                center_alpha: 0.0,
            },
            WeightEditOp::TemperatureSet {
                temperature: cal_temp,
            },
        ],
    ));

    out.into_iter().take(max_iterations).collect()
}

/// Keep only the top-`top_k` channels with the largest `|scale - 1.0|` deviation,
/// clamping deviations to `[-max_clip, +max_clip]` and setting all other channels to `1.0`.
pub fn sparsify_channel_scales(scales: &[f32], top_k: usize, max_clip: f32) -> Vec<f32> {
    let mut ranked: Vec<(usize, f32)> = scales
        .iter()
        .enumerate()
        .map(|(i, &s)| (i, (s - 1.0).abs()))
        .collect();
    ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let mut out = vec![1.0f32; scales.len()];
    for (idx, _) in ranked.into_iter().take(top_k) {
        let delta = (scales[idx] - 1.0).clamp(-max_clip, max_clip);
        out[idx] = 1.0 + delta;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use wsp_core::types::{BenchmarkResult, BenchmarkRole, BenchmarkStatus};

    fn dummy_bench(id: BenchmarkId, acc: f64, n: usize, lat: f64) -> BenchmarkResult {
        BenchmarkResult {
            benchmark: id,
            display_name: id.display_name().to_string(),
            role: id.role(),
            status: BenchmarkStatus::Evaluated,
            dataset_repo: "test/repo".to_string(),
            split: "test".to_string(),
            seed: 42,
            sample_count: n,
            correct_count: ((acc / 100.0) * n as f64).round() as usize,
            accuracy_pct: Some(acc),
            mean_gt_prob: Some(0.5),
            avg_latency_ms: lat,
            peak_rss_mb: 100.0,
            note: String::new(),
            failure_samples: vec![],
            dataset_split: Some(DatasetSplit::Test),
            stats: None,
        }
    }

    #[test]
    fn test_combine_eval_summaries() {
        let exp = ModelEvalSummary {
            model_name: "exp".into(),
            model_path: "p".into(),
            checkpoint_sha256: "sha".into(),
            device: "metal".into(),
            preprocessing_mode: "som=true".into(),
            seed: 42,
            timestamp_utc: "t1".into(),
            dataset_split: Some(DatasetSplit::Test),
            exploration_avg_pct: Some(60.0),
            holdout_avg_pct: None,
            overall_evaluated_avg_pct: Some(60.0),
            peak_rss_mb: 8500.0,
            avg_latency_ms: 1400.0,
            benchmarks: vec![
                dummy_bench(BenchmarkId::ScreenSpotV2, 60.0, 64, 1400.0),
                dummy_bench(BenchmarkId::ScreenSpotPro, 60.0, 64, 1400.0),
            ],
        };
        let hold = ModelEvalSummary {
            model_name: "hold".into(),
            model_path: "p".into(),
            checkpoint_sha256: "sha".into(),
            device: "metal".into(),
            preprocessing_mode: "som=true".into(),
            seed: 42,
            timestamp_utc: "t2".into(),
            dataset_split: Some(DatasetSplit::Test),
            exploration_avg_pct: None,
            holdout_avg_pct: Some(50.0),
            overall_evaluated_avg_pct: Some(50.0),
            peak_rss_mb: 8600.0,
            avg_latency_ms: 1600.0,
            benchmarks: vec![dummy_bench(BenchmarkId::UiVision, 50.0, 64, 1600.0)],
        };
        let combined = combine_eval_summaries(exp, hold, "combined");
        assert_eq!(combined.model_name, "combined");
        assert_eq!(combined.benchmarks.len(), 3);
        assert_eq!(
            combined.benchmarks[2].role,
            BenchmarkRole::HoldoutGeneralization
        );
        assert_eq!(combined.exploration_avg_pct, Some(60.0));
        assert_eq!(combined.holdout_avg_pct, Some(50.0));
        assert!((combined.overall_evaluated_avg_pct.unwrap() - (170.0 / 3.0)).abs() < 1e-6);
        assert_eq!(combined.peak_rss_mb, 8600.0);
        assert!((combined.avg_latency_ms - (4400.0 / 3.0)).abs() < 1e-6);
    }
}
