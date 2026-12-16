use crate::guards::{check_dataset, missing_image, preflight};
use crate::loader::{load_benchmark_split, BenchmarkDataset};
use anyhow::Result;
use chrono::Utc;
use sicu_core::coords::NormalizedBBox;
use sicu_core::prompt::DecisionQuestion;
use sicu_core::som::{
    render_candidate_zoom_grid, render_enhanced_som_overlay, render_single_candidate_crop,
    render_som_overlay, SomCandidate, SomConfig,
};
use sicu_core::stats::{wilson_95_pct, ResultStats, SampleOutcome};
use sicu_core::types::{
    BenchmarkId, BenchmarkResult, BenchmarkRole, DatasetSplit, EvalSample, FailureCase,
    ModelEvalSummary, SplitEvalReport,
};
use sicu_engine::DecisionEngine;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GroundingMode {
    /// Original single-pass Set-of-Marks evaluation (used for all baselines).
    Standard,
    /// PRD 2-stage coarse-to-fine grounding: enhanced full-screen SoM + native-res Candidate Zoom Grid logit fusion.
    ZoomFusion,
    /// PRD 2-stage coarse-to-fine grounding: enhanced full-screen SoM + independent native-res per-candidate binary visual verification.
    ZoomVerify,
}

impl GroundingMode {
    pub fn as_str(self) -> &'static str {
        match self {
            GroundingMode::Standard => "standard",
            GroundingMode::ZoomFusion => "zoom_fusion",
            GroundingMode::ZoomVerify => "zoom_verify",
        }
    }

    /// Parse a mode name; an unknown name is an error rather than a silent `standard`.
    pub fn from_str_name(s: &str) -> Result<Self> {
        Ok(match s.trim().to_ascii_lowercase().as_str() {
            "standard" => Self::Standard,
            "zoom" | "zoom-fusion" | "zoom_fusion" => Self::ZoomFusion,
            "zoom-verify" | "zoom_verify" | "verify" => Self::ZoomVerify,
            _ => anyhow::bail!(
                "unknown grounding mode '{s}' (expected standard, zoom-fusion or zoom-verify)"
            ),
        })
    }
}

#[derive(Debug, Clone)]
pub struct EvalConfig {
    pub seed: u64,
    pub max_samples_per_benchmark: Option<usize>,
    pub use_som_overlay: bool,
    pub use_vision: bool,
    pub capture_traces: bool,
    pub eval_split: Option<DatasetSplit>,
    pub grounding_mode: GroundingMode,
    pub zoom_weight: f32,
    /// Leave samples with a missing screenshot out of the score instead of refusing to run.
    pub allow_missing_images: bool,
}

impl Default for EvalConfig {
    fn default() -> Self {
        Self {
            seed: 42,
            max_samples_per_benchmark: None,
            use_som_overlay: true,
            use_vision: true,
            capture_traces: false,
            eval_split: None,
            grounding_mode: GroundingMode::Standard,
            zoom_weight: 0.75,
            allow_missing_images: false,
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
    /// Input of the last layer's MLP block for the last token, for fine-tuning.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tail_input: Option<Vec<f32>>,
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

fn spatial_region_hint(bbox: NormalizedBBox) -> &'static str {
    if bbox.width() < 1e-4 && bbox.height() < 1e-4 {
        return "none";
    }
    let center = bbox.center();
    let (cx, cy) = (center.x, center.y);
    match (cy < 0.25, cy > 0.75, cx < 0.30, cx > 0.70) {
        (true, _, true, _) => "top-left",
        (true, _, _, true) => "top-right",
        (true, _, _, _) => "top-center",
        (_, true, true, _) => "bottom-left",
        (_, true, _, true) => "bottom-right",
        (_, true, _, _) => "bottom-center",
        (_, _, true, _) => "middle-left",
        (_, _, _, true) => "middle-right",
        _ => "center",
    }
}

type ZoomInputs = (
    DecisionQuestion,
    Option<image::DynamicImage>,
    Option<(DecisionQuestion, image::DynamicImage)>,
    Option<image::DynamicImage>,
);

fn prepare_zoom_fusion_inputs(
    sample: &EvalSample,
    base_dir: &Path,
    codes: &[String],
    use_vision: bool,
    build_zoom_grid: bool,
) -> Result<ZoomInputs> {
    let mut options = Vec::with_capacity(sample.candidates.len());
    let mut zoom_options = Vec::with_capacity(sample.candidates.len());
    let mut som_cands = Vec::with_capacity(sample.candidates.len());

    for (idx, cand) in sample.candidates.iter().enumerate() {
        let coord_str = cand.bbox.to_1000_str();
        let region = spatial_region_hint(cand.bbox);
        let desc = if cand.label.is_empty() {
            format!("UI element ({region}) at bbox {coord_str}")
        } else {
            format!("{} ({region}) at bbox {coord_str}", cand.label)
        };
        options.push((cand.id.clone(), desc));

        let code = codes.get(idx).cloned().unwrap_or_default();
        let z_desc = if cand.bbox.width() < 1e-4 && cand.bbox.height() < 1e-4 {
            cand.label.clone()
        } else if cand.label.is_empty() {
            format!("Zoomed tile {code} ({region}, bbox {coord_str})")
        } else {
            format!(
                "Zoomed tile {code}: {} ({region}, bbox {coord_str})",
                cand.label
            )
        };
        zoom_options.push((cand.id.clone(), z_desc));

        if let Some(c) = codes.get(idx) {
            som_cands.push(SomCandidate {
                code: c.clone(),
                label: cand.label.clone(),
                bbox: cand.bbox,
            });
        }
    }

    let base_state = if sample.state_context.is_empty() {
        format!(
            "Benchmark: {}. Screen UI elements are marked with Set-of-Marks boxes and normalized [0..1000] bounding boxes.",
            sample.benchmark.display_name()
        )
    } else {
        sample.state_context.clone()
    };

    let global_q = DecisionQuestion {
        state: base_state.clone(),
        instructions: sample.instruction.clone(),
        options,
    };

    if !use_vision {
        return Ok((global_q, None, None, None));
    }

    let raw_img = if let Some(rel) = &sample.image_path {
        let p = if Path::new(rel).is_absolute() {
            Path::new(rel).to_path_buf()
        } else {
            base_dir.join(rel)
        };
        if p.is_file() {
            Some(
                image::ImageReader::open(&p)?
                    .with_guessed_format()?
                    .decode()?,
            )
        } else {
            None
        }
    } else {
        None
    };

    if let Some(raw) = raw_img {
        let global_img = if !som_cands.is_empty() {
            render_enhanced_som_overlay(&raw, &som_cands)
        } else {
            raw.clone()
        };
        let zoom_pair = if build_zoom_grid {
            render_candidate_zoom_grid(&raw, &som_cands).map(|grid| {
                let zoom_q = DecisionQuestion {
                    state: format!(
                        "{base_state} The image is a native-resolution candidate zoom grid: each tile is labeled with its option code at the top banner and outlines the exact candidate UI element in red."
                    ),
                    instructions: sample.instruction.clone(),
                    options: zoom_options,
                };
                (zoom_q, grid)
            })
        } else {
            None
        };
        Ok((global_q, Some(global_img), zoom_pair, Some(raw)))
    } else {
        Ok((global_q, None, None, None))
    }
}

fn softmax_and_argmax(logits: &[f32]) -> (Vec<f32>, usize) {
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|&v| (v - max_l).exp()).collect();
    let sum_e: f32 = exps.iter().sum::<f32>().max(1e-12);
    let probs: Vec<f32> = exps.iter().map(|&e| e / sum_e).collect();
    let mut best_index = 0usize;
    for i in 1..probs.len() {
        if probs[i] > probs[best_index] {
            best_index = i;
        }
    }
    (probs, best_index)
}

/// Evaluate a single loaded benchmark dataset using `DecisionEngine`.
pub fn evaluate_benchmark(
    engine: &DecisionEngine,
    dataset: &BenchmarkDataset,
    cfg: &EvalConfig,
) -> Result<(BenchmarkResult, Vec<SampleTrace>)> {
    let m = &dataset.manifest;
    check_dataset(dataset, cfg)?;
    anyhow::ensure!(
        !cfg.use_vision || engine.model.vision.is_some(),
        "vision is on but the model was loaded without its vision encoder"
    );
    let mut stats = ResultStats::default();

    let mut correct = 0usize;
    let mut total_latency_ms = 0.0f64;
    let mut total_gt_prob = 0.0f64;
    let mut failures = Vec::new();
    let mut traces = Vec::new();

    for sample in &dataset.samples {
        if cfg.use_vision && missing_image(sample, &dataset.base_dir).is_some() {
            stats.missing_image_count += 1;
            continue;
        }
        let out = match cfg.grounding_mode {
            GroundingMode::Standard => {
                let (question, img) = prepare_sample_input(
                    sample,
                    &dataset.base_dir,
                    &engine.decision_cfg.codes,
                    cfg.use_som_overlay,
                    cfg.use_vision,
                )?;
                engine.decide(&question, img.as_ref(), cfg.capture_traces)?
            }
            GroundingMode::ZoomFusion => {
                let (global_q, global_img, zoom_pair, _) = prepare_zoom_fusion_inputs(
                    sample,
                    &dataset.base_dir,
                    &engine.decision_cfg.codes,
                    cfg.use_vision,
                    true,
                )?;
                let g_out = engine.decide(&global_q, global_img.as_ref(), cfg.capture_traces)?;
                if let Some((zoom_q, zoom_img)) = zoom_pair {
                    let z_out = engine.decide(&zoom_q, Some(&zoom_img), cfg.capture_traces)?;
                    let wz = cfg.zoom_weight.clamp(0.0, 1.0);
                    let wg = 1.0 - wz;
                    let fused_logits: Vec<f32> = g_out
                        .logits
                        .iter()
                        .zip(z_out.logits.iter())
                        .map(|(&gl, &zl)| wg * gl + wz * zl)
                        .collect();
                    let (probs, best_index) = softmax_and_argmax(&fused_logits);
                    let fused_hidden = match (&g_out.last_hidden, &z_out.last_hidden) {
                        (Some(gh), Some(zh)) if gh.len() == zh.len() => Some(
                            gh.iter()
                                .zip(zh.iter())
                                .map(|(&a, &b)| wg * a + wz * b)
                                .collect(),
                        ),
                        (Some(gh), _) => Some(gh.clone()),
                        (_, Some(zh)) => Some(zh.clone()),
                        _ => None,
                    };
                    sicu_engine::DecisionOutput {
                        best_index,
                        best_key: sample
                            .candidates
                            .get(best_index)
                            .map(|c| c.id.clone())
                            .unwrap_or_default(),
                        probabilities: probs,
                        logits: fused_logits,
                        latency_ms: g_out.latency_ms + z_out.latency_ms,
                        input_tokens: g_out.input_tokens + z_out.input_tokens,
                        last_hidden: fused_hidden,
                        // The tail is trained on the full-screen pass, which every mode runs.
                        tail_input: g_out.tail_input,
                    }
                } else {
                    g_out
                }
            }
            GroundingMode::ZoomVerify => {
                let (global_q, global_img, _, raw_img) = prepare_zoom_fusion_inputs(
                    sample,
                    &dataset.base_dir,
                    &engine.decision_cfg.codes,
                    cfg.use_vision,
                    false,
                )?;
                let g_out = engine.decide(&global_q, global_img.as_ref(), cfg.capture_traces)?;

                // Confidence early-exit: if full-screen SoM is already >=90% confident, skip Stage 2 crops
                let g_top1 = g_out
                    .probabilities
                    .get(g_out.best_index)
                    .copied()
                    .unwrap_or(0.0);
                if g_top1 >= 0.90 {
                    g_out
                } else if let Some(raw) = raw_img {
                    let k = sample.candidates.len();
                    let base_state = if sample.state_context.is_empty() {
                        format!("Desktop GUI ({}).", sample.benchmark.display_name())
                    } else {
                        sample.state_context.clone()
                    };
                    let mut verify_scores = vec![0.0f32; k];
                    let mut is_visual = vec![false; k];
                    let mut total_lat = g_out.latency_ms;
                    let mut total_toks = g_out.input_tokens;

                    for (idx, cand) in sample.candidates.iter().enumerate() {
                        if cand.bbox.width() < 1e-4 && cand.bbox.height() < 1e-4 {
                            continue;
                        }
                        is_visual[idx] = true;
                        let crop = render_single_candidate_crop(&raw, cand.bbox);
                        let region = spatial_region_hint(cand.bbox);
                        let coord_str = cand.bbox.to_1000_str();
                        let label_hint =
                            if cand.label.is_empty() || cand.label.starts_with("UI element ") {
                                String::new()
                            } else {
                                format!(" Element label: {}.", cand.label)
                            };
                        let v_q = DecisionQuestion {
                            state: format!(
                                "{base_state} Close-up crop showing one candidate UI element outlined in a red box at {region} ({coord_str}).{label_hint}"
                            ),
                            instructions: format!(
                                "Target instruction: \"{}\"\nDoes the UI element highlighted inside the red box match this target instruction?",
                                sample.instruction
                            ),
                            options: vec![
                                (
                                    "yes".to_string(),
                                    "Yes, the highlighted UI element inside the red box matches the target.".to_string(),
                                ),
                                (
                                    "no".to_string(),
                                    "No, the highlighted UI element does not match the target.".to_string(),
                                ),
                            ],
                        };
                        let v_out = engine.decide(&v_q, Some(&crop), false)?;
                        total_lat += v_out.latency_ms;
                        total_toks += v_out.input_tokens;
                        verify_scores[idx] = v_out.logits[0] - v_out.logits[1];
                    }

                    let g_mean = g_out.logits.iter().sum::<f32>() / (k.max(1) as f32);
                    let vis_vals: Vec<f32> = verify_scores
                        .iter()
                        .zip(is_visual.iter())
                        .filter(|(_, &vis)| vis)
                        .map(|(&s, _)| s)
                        .collect();
                    let v_mean = if vis_vals.is_empty() {
                        0.0
                    } else {
                        vis_vals.iter().sum::<f32>() / (vis_vals.len() as f32)
                    };
                    let wz = cfg.zoom_weight.clamp(0.0, 1.0);
                    let wg = 1.0 - wz;
                    let fused_logits: Vec<f32> = (0..k)
                        .map(|i| {
                            let gc = g_out.logits[i] - g_mean;
                            if is_visual[i] {
                                let vc = verify_scores[i] - v_mean;
                                wg * gc + wz * vc
                            } else {
                                let max_vis =
                                    vis_vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                                wg * gc + wz * (-max_vis - v_mean)
                            }
                        })
                        .collect();
                    let (probs, best_index) = softmax_and_argmax(&fused_logits);
                    sicu_engine::DecisionOutput {
                        best_index,
                        best_key: sample
                            .candidates
                            .get(best_index)
                            .map(|c| c.id.clone())
                            .unwrap_or_default(),
                        probabilities: probs,
                        logits: fused_logits,
                        latency_ms: total_lat,
                        input_tokens: total_toks,
                        last_hidden: g_out.last_hidden,
                        tail_input: g_out.tail_input,
                    }
                } else {
                    g_out
                }
            }
        };
        total_latency_ms += out.latency_ms;

        let gt = sample.ground_truth_index;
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

        stats.outcomes.push(SampleOutcome {
            sample_id: sample.sample_id.clone(),
            correct: is_correct,
        });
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
                tail_input: out.tail_input,
            });
        }
    }

    let n = stats.outcomes.len();
    if let Some((low, high)) = wilson_95_pct(correct, n) {
        stats.wilson_low_pct = Some(low);
        stats.wilson_high_pct = Some(high);
    }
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
            dataset_split: cfg.eval_split,
            stats: Some(stats),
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
    preflight(data_root, benchmarks, cfg)?;
    let mut results = Vec::with_capacity(benchmarks.len());
    let mut all_traces = Vec::new();

    for &id in benchmarks {
        let ds = load_benchmark_split(
            data_root,
            id,
            cfg.seed,
            cfg.eval_split,
            cfg.max_samples_per_benchmark,
        )?;
        let (res, traces) = evaluate_benchmark(engine, &ds, cfg)?;
        eprintln!(
            "[eval] {} ({:?}, {}): {} ({}/{}) avg_lat={:.0}ms",
            id.slug(),
            cfg.eval_split,
            cfg.grounding_mode.as_str(),
            res.accuracy_pct
                .map_or("not scored".into(), |a| format!("{a:.2}%")),
            res.correct_count,
            res.sample_count,
            res.avg_latency_ms
        );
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

    let preproc_mode = if cfg.grounding_mode != GroundingMode::Standard {
        format!(
            "som={},vision={},profile={:?},grounding={},zoom_w={:.2}",
            cfg.use_som_overlay,
            cfg.use_vision,
            engine.image_profile,
            cfg.grounding_mode.as_str(),
            cfg.zoom_weight
        )
    } else {
        format!(
            "som={},vision={},profile={:?}",
            cfg.use_som_overlay, cfg.use_vision, engine.image_profile
        )
    };

    Ok((
        ModelEvalSummary {
            model_name: model_label.to_string(),
            model_path: engine.model_dir.display().to_string(),
            checkpoint_sha256: engine.checkpoint_sha256()?,
            device: engine.device_name.clone(),
            preprocessing_mode: preproc_mode,
            seed: cfg.seed,
            timestamp_utc: Utc::now().to_rfc3339(),
            dataset_split: cfg.eval_split,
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

/// Evaluate train, val, and test splits separately and return a structured `SplitEvalReport`.
pub fn evaluate_all_splits(
    engine: &DecisionEngine,
    data_root: &Path,
    benchmarks: &[BenchmarkId],
    cfg: &EvalConfig,
    model_label: &str,
) -> Result<SplitEvalReport> {
    let eval_for = |split: DatasetSplit| -> Result<ModelEvalSummary> {
        let split_cfg = EvalConfig {
            eval_split: Some(split),
            capture_traces: false,
            ..cfg.clone()
        };
        let label = format!("{model_label} [{split}]");
        let (summary, _) =
            evaluate_all_benchmarks(engine, data_root, benchmarks, &split_cfg, &label)?;
        Ok(summary)
    };

    let train = eval_for(DatasetSplit::Train)?;
    let val = eval_for(DatasetSplit::Val)?;
    let test = eval_for(DatasetSplit::Test)?;

    Ok(SplitEvalReport {
        schema_version: "sicu-split-eval/1".to_string(),
        model_name: model_label.to_string(),
        seed: cfg.seed,
        train,
        val,
        test,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_grounding_mode_parsing_and_spatial_hints() {
        assert_eq!(
            GroundingMode::from_str_name("standard").unwrap(),
            GroundingMode::Standard
        );
        assert_eq!(
            GroundingMode::from_str_name("zoom-fusion").unwrap(),
            GroundingMode::ZoomFusion
        );
        assert_eq!(
            GroundingMode::from_str_name("zoom-verify").unwrap(),
            GroundingMode::ZoomVerify
        );
        assert!(GroundingMode::from_str_name("zoom-verfy").is_err());
        assert_eq!(GroundingMode::ZoomVerify.as_str(), "zoom_verify");

        assert_eq!(
            spatial_region_hint(NormalizedBBox::new(0.05, 0.05, 0.15, 0.15)),
            "top-left"
        );
        assert_eq!(
            spatial_region_hint(NormalizedBBox::new(0.45, 0.45, 0.55, 0.55)),
            "center"
        );
        assert_eq!(
            spatial_region_hint(NormalizedBBox::new(0.80, 0.80, 0.95, 0.95)),
            "bottom-right"
        );
        assert_eq!(
            spatial_region_hint(NormalizedBBox::new(0.0, 0.0, 0.0, 0.0)),
            "none"
        );
    }
}
