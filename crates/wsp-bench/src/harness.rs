use crate::loader::{load_benchmark_dataset, BenchmarkDataset};
use anyhow::Result;
use chrono::Utc;
use std::path::Path;
use wsp_core::prompt::DecisionQuestion;
use wsp_core::som::{render_som_overlay, SomCandidate, SomConfig};
use wsp_core::types::{
    BenchmarkId, BenchmarkResult, BenchmarkRole, BenchmarkStatus, EvalSample, FailureCase,
    ModelEvalSummary,
};
use wsp_engine::DecisionEngine;

#[derive(Debug, Clone)]
pub struct EvalConfig {
    pub seed: u64,
    pub max_samples_per_benchmark: Option<usize>,
    pub use_som_overlay: bool,
    pub use_vision: bool,
    pub capture_traces: bool,
}

impl Default for EvalConfig {
    fn default() -> Self {
        Self {
            seed: 42,
            max_samples_per_benchmark: None,
            use_som_overlay: true,
            use_vision: true,
            capture_traces: false,
        }
    }
}

/// Optional per-sample trace (with last hidden state & logits) used by WSP to analyze failures.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SampleTrace {
    pub sample_id: String,
    pub benchmark: BenchmarkId,
    pub ground_truth_index: usize,
    pub predicted_index: usize,
    pub num_options: usize,
    pub probabilities: Vec<f32>,
    pub logits: Vec<f32>,
    pub last_hidden: Option<Vec<f32>>,
}

/// Convert an `EvalSample` into a `DecisionQuestion` with normalized `[x1, y1, x2, y2]` coordinates
/// and optional Set-of-Marks visual overlay.
pub fn prepare_sample_input(
    sample: &EvalSample,
    base_dir: &Path,
    codes: &[String],
    use_som: bool,
    use_vision: bool,
) -> Result<(DecisionQuestion, Option<image::DynamicImage>)> {
    let mut options = Vec::with_capacity(sample.candidates.len());
    let mut som_cands = Vec::with_capacity(sample.candidates.len());

    for (idx, cand) in sample.candidates.iter().enumerate() {
        let coord_str = cand.bbox.to_1000_str();
        let desc = if cand.label.is_empty() {
            format!("UI element at bbox {coord_str}")
        } else {
            format!("{} at bbox {coord_str}", cand.label)
        };
        options.push((cand.id.clone(), desc));
        if let Some(code) = codes.get(idx) {
            som_cands.push(SomCandidate {
                code: code.clone(),
                label: cand.label.clone(),
                bbox: cand.bbox,
            });
        }
    }

    let state = if sample.state_context.is_empty() {
        format!(
            "Benchmark: {}. Screen UI elements are marked with Set-of-Marks boxes and normalized [0..1000] bounding boxes.",
            sample.benchmark.display_name()
        )
    } else {
        sample.state_context.clone()
    };

    let question = DecisionQuestion {
        state,
        instructions: sample.instruction.clone(),
        options,
    };

    let img = if use_vision {
        if let Some(rel) = &sample.image_path {
            let p = if Path::new(rel).is_absolute() {
                Path::new(rel).to_path_buf()
            } else {
                base_dir.join(rel)
            };
            if p.is_file() {
                let raw = image::ImageReader::open(&p)?
                    .with_guessed_format()?
                    .decode()?;
                if use_som && !som_cands.is_empty() {
                    Some(render_som_overlay(&raw, &som_cands, &SomConfig::default()))
                } else {
                    Some(raw)
                }
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    Ok((question, img))
}

/// Evaluate a single loaded benchmark dataset using `DecisionEngine`.
pub fn evaluate_benchmark(
    engine: &DecisionEngine,
    dataset: &BenchmarkDataset,
    cfg: &EvalConfig,
) -> Result<(BenchmarkResult, Vec<SampleTrace>)> {
    let m = &dataset.manifest;

    // If the benchmark requires an external VM/Docker environment and has no offline step samples,
    // honestly report EnvRequired without fabricating any numbers.
    if m.status == BenchmarkStatus::EnvRequired && dataset.samples.is_empty() {
        return Ok((
            BenchmarkResult {
                benchmark: m.benchmark,
                display_name: m.benchmark.display_name().to_string(),
                role: m.benchmark.role(),
                status: BenchmarkStatus::EnvRequired,
                dataset_repo: m.dataset_repo.clone(),
                split: m.split.clone(),
                seed: m.seed,
                sample_count: 0,
                correct_count: 0,
                accuracy_pct: None,
                mean_gt_prob: None,
                avg_latency_ms: 0.0,
                peak_rss_mb: engine.memory.peak_mb(),
                note: m.note.clone(),
                failure_samples: Vec::new(),
            },
            Vec::new(),
        ));
    }

    let mut correct = 0usize;
    let mut total_latency_ms = 0.0f64;
    let mut total_gt_prob = 0.0f64;
    let mut failures = Vec::new();
    let mut traces = Vec::new();

    for sample in &dataset.samples {
        let (question, img) = prepare_sample_input(
            sample,
            &dataset.base_dir,
            &engine.decision_cfg.codes,
            cfg.use_som_overlay,
            cfg.use_vision,
        )?;
        let out = engine.decide(&question, img.as_ref(), cfg.capture_traces)?;
        total_latency_ms += out.latency_ms;

        let gt = sample
            .ground_truth_index
            .min(sample.candidates.len().saturating_sub(1));
        let gt_prob = out.probabilities.get(gt).copied().unwrap_or(0.0);
        total_gt_prob += gt_prob as f64;

        // Grounding check: exact candidate index match OR predicted candidate center inside target_bbox
        let is_correct = if out.best_index == gt {
            true
        } else if let Some(tb) = sample.target_bbox {
            sample
                .candidates
                .get(out.best_index)
                .map(|c| tb.contains_point(c.bbox.center()))
                .unwrap_or(false)
        } else {
            false
        };

        if is_correct {
            correct += 1;
        } else if failures.len() < 10 {
            let mut sorted = out.probabilities.clone();
            sorted.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
            let top1 = sorted.first().copied().unwrap_or(0.0);
            let top2 = sorted.get(1).copied().unwrap_or(0.0);
            failures.push(FailureCase {
                sample_id: sample.sample_id.clone(),
                instruction: sample.instruction.clone(),
                predicted_index: out.best_index,
                ground_truth_index: gt,
                top1_prob: top1,
                gt_prob,
                margin: top1 - top2,
            });
        }

        if cfg.capture_traces {
            traces.push(SampleTrace {
                sample_id: sample.sample_id.clone(),
                benchmark: m.benchmark,
                ground_truth_index: gt,
                predicted_index: out.best_index,
                num_options: sample.candidates.len(),
                probabilities: out.probabilities,
                logits: out.logits,
                last_hidden: out.last_hidden,
            });
        }
    }

    let n = dataset.samples.len();
    let accuracy_pct = if n > 0 {
        Some((correct as f64 / n as f64) * 100.0)
    } else {
        None
    };
    let mean_gt_prob = if n > 0 {
        Some(total_gt_prob / n as f64)
    } else {
        None
    };
    let avg_latency_ms = if n > 0 {
        total_latency_ms / n as f64
    } else {
        0.0
    };

    Ok((
        BenchmarkResult {
            benchmark: m.benchmark,
            display_name: m.benchmark.display_name().to_string(),
            role: m.benchmark.role(),
            status: m.status,
            dataset_repo: m.dataset_repo.clone(),
            split: m.split.clone(),
            seed: m.seed,
            sample_count: n,
            correct_count: correct,
            accuracy_pct,
            mean_gt_prob,
            avg_latency_ms,
            peak_rss_mb: engine.memory.peak_mb(),
            note: m.note.clone(),
            failure_samples: failures,
        },
        traces,
    ))
}

/// Evaluate a list of benchmarks and aggregate Exploration / Holdout / Overall averages.
pub fn evaluate_all_benchmarks(
    engine: &DecisionEngine,
    data_root: &Path,
    benchmarks: &[BenchmarkId],
    cfg: &EvalConfig,
    model_label: &str,
) -> Result<(ModelEvalSummary, Vec<SampleTrace>)> {
    let mut results = Vec::with_capacity(benchmarks.len());
    let mut all_traces = Vec::new();

    for &id in benchmarks {
        let ds = load_benchmark_dataset(data_root, id, cfg.seed, cfg.max_samples_per_benchmark)?;
        let (res, traces) = evaluate_benchmark(engine, &ds, cfg)?;
        results.push(res);
        all_traces.extend(traces);
    }

    let avg_for = |pred: &dyn Fn(&BenchmarkResult) -> bool| -> Option<f64> {
        let vals: Vec<f64> = results
            .iter()
            .filter(|r| pred(r))
            .filter_map(|r| r.accuracy_pct)
            .collect();
        if vals.is_empty() {
            None
        } else {
            Some(vals.iter().sum::<f64>() / vals.len() as f64)
        }
    };

    let exploration_avg_pct = avg_for(&|r| r.role == BenchmarkRole::Exploration);
    let holdout_avg_pct = avg_for(&|r| r.role != BenchmarkRole::Exploration);
    let overall_evaluated_avg_pct = avg_for(&|_| true);

    let total_samples: usize = results.iter().map(|r| r.sample_count).sum();
    let weighted_latency: f64 = results
        .iter()
        .map(|r| r.avg_latency_ms * r.sample_count as f64)
        .sum();
    let avg_latency_ms = if total_samples > 0 {
        weighted_latency / total_samples as f64
    } else {
        0.0
    };

    let preproc_mode = format!(
        "som={},vision={},profile={:?}",
        cfg.use_som_overlay, cfg.use_vision, engine.image_profile
    );

    Ok((
        ModelEvalSummary {
            model_name: model_label.to_string(),
            model_path: engine.model_dir.display().to_string(),
            checkpoint_sha256: engine.checkpoint_sha256.clone(),
            device: engine.device_name.clone(),
            preprocessing_mode: preproc_mode,
            seed: cfg.seed,
            timestamp_utc: Utc::now().to_rfc3339(),
            exploration_avg_pct,
            holdout_avg_pct,
            overall_evaluated_avg_pct,
            peak_rss_mb: engine.memory.peak_mb(),
            avg_latency_ms,
            benchmarks: results,
        },
        all_traces,
    ))
}
