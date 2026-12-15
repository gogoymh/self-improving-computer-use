use crate::ir::{TargetFile, WeightEditOp, WeightEditRecipe};
use crate::probe::{
    apply_row_normalize_preview, fit_l2_diagonal_channel_scales, load_readout_f32, truncated_svd,
};
use crate::writer::{apply_recipe_cow, verify_schema_integrity};
use anyhow::Result;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use wsp_bench::{evaluate_all_benchmarks, EvalConfig, SampleTrace};
use wsp_core::types::{BenchmarkId, ModelEvalSummary};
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
    pub exploration_after_pct: f64,
    pub holdout_before_pct: Option<f64>,
    pub holdout_after_pct: Option<f64>,
    pub mean_gt_prob_before: f64,
    pub mean_gt_prob_after: f64,
    pub schema_integrity_passed: bool,
    pub nan_inf_free: bool,
    pub decision: String, // "adopted" | "rolled_back"
    pub reason: String,
}

#[derive(Debug, Clone)]
pub struct WspRunOutput {
    pub final_checkpoint_dir: PathBuf,
    pub final_recipe: WeightEditRecipe,
    pub baseline_summary: ModelEvalSummary,
    pub final_summary: ModelEvalSummary,
    pub iterations: Vec<WspIterationLog>,
}

pub struct WspRunner;

impl WspRunner {
    /// Run the WeightLoop / Scalpel-and-Brush WSP tuning pipeline on `base_model_dir`,
    /// guided by the 5 Exploration benchmarks and verified on the 3 Holdout benchmarks.
    pub fn run(
        base_model_dir: &Path,
        data_root: &Path,
        out_v1_dir: &Path,
        cfg: &WspConfig,
    ) -> Result<WspRunOutput> {
        let eval_cfg = EvalConfig {
            seed: cfg.seed,
            max_samples_per_benchmark: cfg.max_samples_per_benchmark,
            use_som_overlay: cfg.use_som_overlay,
            use_vision: cfg.use_vision,
            capture_traces: true,
        };
        let eng_opts = EngineOptions {
            device: cfg.device,
            image_profile: cfg.image_profile,
            load_vision: cfg.use_vision,
        };

        // 1. Evaluate baseline on all 8 benchmarks and capture hidden-state traces on Exploration 5
        tracing::info!(
            "WSP Step 1: Evaluating baseline checkpoint {}",
            base_model_dir.display()
        );
        let base_engine = DecisionEngine::load(base_model_dir, eng_opts.clone())?;
        let (baseline_summary, all_traces) = evaluate_all_benchmarks(
            &base_engine,
            data_root,
            &BenchmarkId::ALL,
            &eval_cfg,
            "vllm-sr/d3.1-nano (baseline)",
        )?;
        let hidden_size = base_engine.model.cfg.text_config.hidden_size;
        let base_temp = base_engine.decision_cfg.temperature;
        drop(base_engine);

        let exp_traces: Vec<SampleTrace> = all_traces
            .into_iter()
            .filter(|t| t.benchmark.role() == wsp_core::types::BenchmarkRole::Exploration)
            .collect();

        let baseline_exp_pct = baseline_summary.exploration_avg_pct.unwrap_or(0.0);
        let baseline_holdout_pct = baseline_summary.holdout_avg_pct;
        let mut best_exp_pct = baseline_exp_pct;
        let mut best_holdout_pct = baseline_holdout_pct;
        let mut best_gt_prob = mean_exploration_gt_prob(&baseline_summary);
        let mut best_summary = baseline_summary.clone();
        let mut best_ops: Vec<WeightEditOp> = Vec::new();
        let mut adopted_any = false;
        let mut iterations = Vec::new();

        // Load readout weights (strictly from base model, no holdout leakage) for geometric + channel probing
        let (readout_w, readout_rows, readout_cols) = load_readout_f32(base_model_dir)?;
        let candidates = build_deep_wsp_hypotheses(
            &exp_traces,
            &readout_w,
            readout_rows,
            readout_cols,
            hidden_size,
            base_temp,
            cfg.max_iterations,
        );

        let staging_root = out_v1_dir.with_file_name(".wsp_staging");
        if staging_root.exists() {
            let _ = fs::remove_dir_all(&staging_root);
        }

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

            let stage_dir = staging_root.join(format!("iter_{iter_no}"));
            if stage_dir.exists() {
                let _ = fs::remove_dir_all(&stage_dir);
            }

            let schema_res = match apply_recipe_cow(base_model_dir, &stage_dir, &recipe) {
                Ok(r) => r,
                Err(e) => {
                    iterations.push(WspIterationLog {
                        iteration: iter_no,
                        timestamp_utc: Utc::now().to_rfc3339(),
                        hypothesis,
                        recipe_id,
                        exploration_before_pct: best_exp_pct,
                        exploration_after_pct: best_exp_pct,
                        holdout_before_pct: best_holdout_pct,
                        holdout_after_pct: best_holdout_pct,
                        mean_gt_prob_before: best_gt_prob,
                        mean_gt_prob_after: best_gt_prob,
                        schema_integrity_passed: false,
                        nan_inf_free: false,
                        decision: "rolled_back".to_string(),
                        reason: format!("CoW edit failed (NaN/Inf or IO): {e}"),
                    });
                    let _ = fs::remove_dir_all(&stage_dir);
                    continue;
                }
            };

            // Evaluate candidate on Exploration 5 first
            let eval_no_trace = EvalConfig {
                capture_traces: false,
                ..eval_cfg.clone()
            };
            let cand_engine = DecisionEngine::load(&stage_dir, eng_opts.clone())?;
            let (exp_summary, _) = evaluate_all_benchmarks(
                &cand_engine,
                data_root,
                &BenchmarkId::EXPLORATION,
                &eval_no_trace,
                &format!("d3.1-nano-wsp-iter-{iter_no}"),
            )?;
            let cand_exp_pct = exp_summary.exploration_avg_pct.unwrap_or(0.0);
            let cand_gt_prob = mean_exploration_gt_prob(&exp_summary);

            // Strict Top-1 Accuracy adoption gate:
            // Must STRICTLY beat baseline Exploration Avg (5) Top-1 Accuracy (never adopt flat accuracy).
            // Once above baseline, adopt if Exploration Avg strictly improves, or ties best_exp_pct
            // with better mean GT calibration probability (while still > baseline_exp_pct).
            let strictly_beats_baseline = cand_exp_pct > baseline_exp_pct + 1e-6;
            let exp_improved = strictly_beats_baseline
                && (cand_exp_pct > best_exp_pct + 1e-6
                    || (adopted_any
                        && (cand_exp_pct - best_exp_pct).abs() <= 1e-6
                        && cand_gt_prob > best_gt_prob + 1e-4));

            if !exp_improved {
                drop(cand_engine);
                let _ = fs::remove_dir_all(&stage_dir);
                iterations.push(WspIterationLog {
                    iteration: iter_no,
                    timestamp_utc: Utc::now().to_rfc3339(),
                    hypothesis,
                    recipe_id,
                    exploration_before_pct: best_exp_pct,
                    exploration_after_pct: cand_exp_pct,
                    holdout_before_pct: best_holdout_pct,
                    holdout_after_pct: best_holdout_pct,
                    mean_gt_prob_before: best_gt_prob,
                    mean_gt_prob_after: cand_gt_prob,
                    schema_integrity_passed: schema_res.passed,
                    nan_inf_free: schema_res.nan_inf_tensors.is_empty(),
                    decision: "rolled_back".to_string(),
                    reason: format!(
                        "Exploration score did not improve ({cand_exp_pct:.2}% vs {best_exp_pct:.2}%)"
                    ),
                });
                continue;
            }

            // Cross-check on Holdout 3 to prevent overfitting / catastrophic forgetting
            // (reuse already-evaluated Exploration 5 results to avoid redundant forward passes)
            let (holdout_summary, _) = evaluate_all_benchmarks(
                &cand_engine,
                data_root,
                &BenchmarkId::HOLDOUT,
                &eval_no_trace,
                "d3.1-nano-wsp-v1",
            )?;
            drop(cand_engine);

            let full_summary = combine_eval_summaries(exp_summary, holdout_summary, "d3.1-nano-wsp-v1");

            let cand_holdout_pct = full_summary.holdout_avg_pct;
            // Strict Holdout Generalization Gate: must not regress below baseline Holdout Avg (3),
            // and if already adopted a better checkpoint, must not regress below best_holdout_pct
            // unless Exploration accuracy strictly increased while still >= baseline_holdout_pct.
            let holdout_no_base_regression = match (baseline_holdout_pct, cand_holdout_pct) {
                (Some(base_h), Some(curr)) => curr + cfg.holdout_tolerance_pct >= base_h - 1e-6,
                _ => true,
            };
            let holdout_ok = holdout_no_base_regression
                && match (best_holdout_pct, cand_holdout_pct) {
                    (Some(prev), Some(curr)) => {
                        if cand_exp_pct > best_exp_pct + 1e-6 {
                            true
                        } else {
                            curr + cfg.holdout_tolerance_pct >= prev - 1e-6
                        }
                    }
                    _ => true,
                };

            if holdout_ok {
                iterations.push(WspIterationLog {
                    iteration: iter_no,
                    timestamp_utc: Utc::now().to_rfc3339(),
                    hypothesis,
                    recipe_id,
                    exploration_before_pct: best_exp_pct,
                    exploration_after_pct: cand_exp_pct,
                    holdout_before_pct: best_holdout_pct,
                    holdout_after_pct: cand_holdout_pct,
                    mean_gt_prob_before: best_gt_prob,
                    mean_gt_prob_after: cand_gt_prob,
                    schema_integrity_passed: schema_res.passed,
                    nan_inf_free: schema_res.nan_inf_tensors.is_empty(),
                    decision: "adopted".to_string(),
                    reason: format!(
                        "Exploration {:.2}% -> {:.2}%, Holdout {:?} -> {:?} (no regression)",
                        best_exp_pct, cand_exp_pct, best_holdout_pct, cand_holdout_pct
                    ),
                });
                adopted_any = true;
                best_exp_pct = cand_exp_pct;
                best_holdout_pct = cand_holdout_pct;
                best_gt_prob = cand_gt_prob;
                best_summary = full_summary;
                best_ops = ops;
            } else {
                iterations.push(WspIterationLog {
                    iteration: iter_no,
                    timestamp_utc: Utc::now().to_rfc3339(),
                    hypothesis,
                    recipe_id,
                    exploration_before_pct: best_exp_pct,
                    exploration_after_pct: cand_exp_pct,
                    holdout_before_pct: best_holdout_pct,
                    holdout_after_pct: cand_holdout_pct,
                    mean_gt_prob_before: best_gt_prob,
                    mean_gt_prob_after: cand_gt_prob,
                    schema_integrity_passed: schema_res.passed,
                    nan_inf_free: schema_res.nan_inf_tensors.is_empty(),
                    decision: "rolled_back".to_string(),
                    reason: format!(
                        "Holdout regressed ({:?} -> {:?}); rolled back to prevent overfitting",
                        best_holdout_pct, cand_holdout_pct
                    ),
                });
            }
            let _ = fs::remove_dir_all(&stage_dir);
        }

        let _ = fs::remove_dir_all(&staging_root);

        // Materialize final v1 checkpoint using the adopted best recipe
        let final_recipe = WeightEditRecipe::new(
            "wsp-v1",
            "vllm-sr/d3.1-nano",
            "Adopted WSP-v1 Weight-Edit IR recipe verified on exploration + holdout benchmarks",
            cfg.agent_backend.as_str(),
            best_ops,
        );
        if out_v1_dir.exists() {
            let _ = fs::remove_dir_all(out_v1_dir);
        }
        let check = apply_recipe_cow(base_model_dir, out_v1_dir, &final_recipe)?;
        anyhow::ensure!(
            check.passed,
            "final v1 checkpoint failed schema integrity: {:?}",
            check
        );

        // Double-check readout schema integrity explicitly
        let _ = verify_schema_integrity(
            &base_model_dir.join("readout.safetensors"),
            &out_v1_dir.join("readout.safetensors"),
        )?;

        Ok(WspRunOutput {
            final_checkpoint_dir: out_v1_dir.to_path_buf(),
            final_recipe,
            baseline_summary,
            final_summary: best_summary,
            iterations,
        })
    }
}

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
        exploration_avg_pct: exp.exploration_avg_pct,
        holdout_avg_pct: holdout.holdout_avg_pct,
        overall_evaluated_avg_pct,
        peak_rss_mb: exp.peak_rss_mb.max(holdout.peak_rss_mb),
        avg_latency_ms,
        benchmarks,
    }
}

fn mean_exploration_gt_prob(summary: &ModelEvalSummary) -> f64 {
    let vals: Vec<f64> = summary
        .benchmarks
        .iter()
        .filter(|b| b.role == wsp_core::types::BenchmarkRole::Exploration)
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

    // Hypothesis 1: Zero-parameter geometric readout debiasing (rows 0..8, center=0.5, norm=1.0)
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
        assert_eq!(combined.benchmarks[2].role, BenchmarkRole::HoldoutGeneralization);
        assert_eq!(combined.exploration_avg_pct, Some(60.0));
        assert_eq!(combined.holdout_avg_pct, Some(50.0));
        assert!((combined.overall_evaluated_avg_pct.unwrap() - (170.0 / 3.0)).abs() < 1e-6);
        assert_eq!(combined.peak_rss_mb, 8600.0);
        assert!((combined.avg_latency_ms - (4400.0 / 3.0)).abs() < 1e-6);
    }
}
