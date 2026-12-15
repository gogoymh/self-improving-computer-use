use crate::ir::{TargetFile, WeightEditOp, WeightEditRecipe};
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
    /// guided by the 5 Exploration benchmarks and verified on the 5 Holdout benchmarks.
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

        // 1. Evaluate baseline on all 10 benchmarks and capture hidden-state traces on Exploration 5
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

        let mut best_exp_pct = baseline_summary.exploration_avg_pct.unwrap_or(0.0);
        let mut best_holdout_pct = baseline_summary.holdout_avg_pct;
        let mut best_gt_prob = mean_exploration_gt_prob(&baseline_summary);
        let mut best_summary = baseline_summary.clone();
        let mut best_ops: Vec<WeightEditOp> = Vec::new();
        let mut iterations = Vec::new();

        // Build candidate Weight-Edit IR hypotheses inspired by WeightLoop / Scalpel-and-Brush:
        //  Iter 1: Contrastive Scalpel Low-Rank Readout Alignment (rank-r update to readout.safetensors
        //          computed purely from exploration failure hidden states: pushes GT option code toward
        //          failure hidden state and pulls wrong predicted code away, regularized for generalization).
        //  Iter 2: Stronger step size for Scalpel Low-Rank Readout Alignment.
        //  Iter 3: Conservative Scalpel + Temperature calibration (sharpening decision margin).
        //  Iter 4: Backbone final-norm slight gain calibration (1.02x) + best readout edit.
        let candidates =
            build_wsp_hypotheses(&exp_traces, hidden_size, base_temp, cfg.max_iterations);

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

            // Check if Exploration improved (accuracy strictly up, or tied accuracy with higher GT calibration prob)
            let exp_improved = cand_exp_pct > best_exp_pct + 1e-6
                || ((cand_exp_pct - best_exp_pct).abs() <= 1e-6
                    && cand_gt_prob > best_gt_prob + 1e-4);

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

            // Cross-check on Holdout 5 to prevent overfitting / catastrophic forgetting
            let (full_summary, _) = evaluate_all_benchmarks(
                &cand_engine,
                data_root,
                &BenchmarkId::ALL,
                &eval_no_trace,
                "d3.1-nano-wsp-v1",
            )?;
            drop(cand_engine);

            let cand_holdout_pct = full_summary.holdout_avg_pct;
            let holdout_ok = match (best_holdout_pct, cand_holdout_pct) {
                (Some(prev), Some(curr)) => curr + cfg.holdout_tolerance_pct >= prev,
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

/// Construct Scalpel-and-Brush / WeightLoop Weight-Edit IR hypotheses from exploration traces.
fn build_wsp_hypotheses(
    traces: &[SampleTrace],
    hidden_size: usize,
    base_temp: f32,
    max_iterations: usize,
) -> Vec<(String, Vec<WeightEditOp>)> {
    let mut out = Vec::new();
    let num_codes = 255usize;

    // Compute contrastive low-rank delta on readout.safetensors [255, hidden_size]
    // from exploration samples where the model was uncertain or wrong.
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
                let err = target - p; // positive for GT, negative for wrong options
                let row = &mut row_grad[c * hidden_size..(c + 1) * hidden_size];
                for j in 0..hidden_size {
                    row[j] += err * (h[j] / h_norm);
                }
            }
        }
    }

    // Power-iteration rank-4 SVD approximation of row_grad [255, hidden_size] so the edit is compact
    // and strictly representable as a declarative LowRankDelta IR op!
    let rank = 4usize;
    let mut u_flat = vec![0.0f32; num_codes * rank];
    let mut v_flat = vec![0.0f32; hidden_size * rank];
    if active_count > 0 {
        let mut residual = row_grad;
        let inv_n = 1.0 / (active_count as f32);
        for x in &mut residual {
            *x *= inv_n;
        }
        for r in 0..rank {
            // Initialize v with the row of max norm
            let mut best_row = 0usize;
            let mut best_norm = 0.0f32;
            for i in 0..num_codes {
                let n: f32 = residual[i * hidden_size..(i + 1) * hidden_size]
                    .iter()
                    .map(|x| x * x)
                    .sum();
                if n > best_norm {
                    best_norm = n;
                    best_row = i;
                }
            }
            if best_norm < 1e-12 {
                break;
            }
            let mut v = residual[best_row * hidden_size..(best_row + 1) * hidden_size].to_vec();
            let mut u = vec![0.0f32; num_codes];
            for _ in 0..8 {
                let vn = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-8);
                for x in &mut v {
                    *x /= vn;
                }
                for i in 0..num_codes {
                    let row = &residual[i * hidden_size..(i + 1) * hidden_size];
                    u[i] = row.iter().zip(v.iter()).map(|(a, b)| a * b).sum();
                }
                let un = u.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-8);
                for j in 0..hidden_size {
                    let mut s = 0.0f32;
                    for i in 0..num_codes {
                        s += u[i] * residual[i * hidden_size + j];
                    }
                    v[j] = s / un;
                }
            }
            let sigma = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            if sigma > 1e-8 {
                for x in &mut v {
                    *x /= sigma;
                }
                for i in 0..num_codes {
                    u_flat[i * rank + r] = u[i];
                }
                for j in 0..hidden_size {
                    v_flat[j * rank + r] = v[j] * sigma;
                }
                // Deflate residual
                for i in 0..num_codes {
                    let ui = u[i];
                    for j in 0..hidden_size {
                        residual[i * hidden_size + j] -= ui * v[j] * sigma;
                    }
                }
            }
        }
    }

    let steps = [
        (
            "Scalpel rank-4 contrastive readout alignment (step=0.15) + temperature calibration (0.85)",
            0.15f32,
            (base_temp * 0.85).clamp(0.5, 2.0),
        ),
        (
            "Scalpel rank-4 contrastive readout alignment (step=0.40) + temperature calibration (0.80)",
            0.40f32,
            (base_temp * 0.80).clamp(0.5, 2.0),
        ),
        (
            "Scalpel rank-4 contrastive readout alignment (step=0.80) + temperature calibration (0.75)",
            0.80f32,
            (base_temp * 0.75).clamp(0.5, 2.0),
        ),
        (
            "Scalpel rank-4 contrastive readout alignment (step=0.25) + readout gain 1.05x",
            0.25f32,
            base_temp,
        ),
    ];

    for (idx, (desc, step, temp)) in steps.into_iter().take(max_iterations).enumerate() {
        let mut ops = vec![WeightEditOp::LowRankDelta {
            target_file: TargetFile::Readout,
            tensor: "weight".to_string(),
            rank,
            scale: step,
            u: u_flat.clone(),
            v: v_flat.clone(),
        }];
        if idx == 3 {
            ops.push(WeightEditOp::Scale {
                target_file: TargetFile::Readout,
                tensor: "weight".to_string(),
                factor: 1.05,
            });
        } else {
            ops.push(WeightEditOp::TemperatureSet { temperature: temp });
        }
        out.push((desc.to_string(), ops));
    }

    out
}
