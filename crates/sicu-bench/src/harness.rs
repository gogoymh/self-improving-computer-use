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
    /// Fast 2-stage coarse-to-fine grounding: full-screen SoM + binary visual verification on only the top-k Stage-1 candidates.
    ZoomShortlist,
}

impl GroundingMode {
    pub fn as_str(self) -> &'static str {
        match self {
            GroundingMode::Standard => "standard",
            GroundingMode::ZoomFusion => "zoom_fusion",
            GroundingMode::ZoomVerify => "zoom_verify",
            GroundingMode::ZoomShortlist => "zoom_shortlist",
        }
    }

    /// Parse a mode name; an unknown name is an error rather than a silent `standard`.
    pub fn from_str_name(s: &str) -> Result<Self> {
        Ok(match s.trim().to_ascii_lowercase().as_str() {
            "standard" => Self::Standard,
            "zoom" | "zoom-fusion" | "zoom_fusion" => Self::ZoomFusion,
            "zoom-verify" | "zoom_verify" | "verify" => Self::ZoomVerify,
            "zoom-shortlist" | "zoom_shortlist" | "shortlist" | "short" => Self::ZoomShortlist,
            _ => anyhow::bail!(
                "unknown grounding mode '{s}' (expected standard, zoom-fusion, zoom-verify or zoom-shortlist)"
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
    /// Number of top Stage-1 candidates to verify in `ZoomShortlist` mode.
    pub zoom_shortlist_k: usize,
    /// Stage-1 top-1 probability threshold above which Stage-2 zoom crops are skipped.
    pub zoom_early_exit: f32,
    /// `ZoomShortlist` only: assumed upper bound of a verify margin (yes minus no logit). Candidates are
    /// verified in Stage-1 order, and verification stops as soon as no unverified candidate could still
    /// win with that margin. `f32::INFINITY` verifies exactly `zoom_shortlist_k` candidates.
    pub zoom_verify_cap: f32,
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
            zoom_shortlist_k: 3,
            zoom_early_exit: 0.90,
            zoom_verify_cap: f32::INFINITY,
            allow_missing_images: false,
        }
    }
}

/// One per-(sample, arm) prediction line written by the Rust harness during confirmatory evaluation.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct PredictionRecord {
    pub benchmark: BenchmarkId,
    pub sample_id: String,
    pub arm: String,
    pub correct: bool,
    pub forward_passes: usize,
    pub latency_ms: f64,
}

/// Per-sample evaluation result returned by `evaluate_single_sample`.
#[derive(Debug, Clone)]
pub struct SampleEvalOutcome {
    pub output: sicu_engine::DecisionOutput,
    pub is_correct: bool,
    pub forward_passes: usize,
    /// 0-based rank of ground truth in Stage-1 logits (0 = top-1, 1 = top-2, etc.).
    pub stage1_gt_rank: usize,
}

/// Bounding-box area heuristic mode for anti-shortcut verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoxHeuristic {
    Smallest,
    Largest,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer23_probe: Option<sicu_engine::Layer23Probe>,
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

/// Whether a candidate is a box on the screen, not a "none of these" answer.
pub fn is_visual(cand: &sicu_core::types::CandidateBox) -> bool {
    !(cand.bbox.width() < 1e-4 && cand.bbox.height() < 1e-4)
}

/// Every option the harness counts as correct for `sample`.
pub fn acceptable_options(sample: &EvalSample) -> Vec<usize> {
    (0..sample.candidates.len())
        .filter(|&i| check_sample_correct(sample, i))
        .collect()
}

/// The same question with the options rotated left by `shift`.
pub fn rotate_candidates(sample: &EvalSample, shift: usize) -> EvalSample {
    let mut out = sample.clone();
    let k = out.candidates.len();
    if k > 0 {
        out.candidates.rotate_left(shift % k);
        out.ground_truth_index = (sample.ground_truth_index + k - shift % k) % k;
    }
    out
}

/// The first question of the zoom modes, its image and the screenshot without marks.
pub fn prepare_global_input(
    sample: &EvalSample,
    base_dir: &Path,
    codes: &[String],
) -> Result<(
    DecisionQuestion,
    Option<image::DynamicImage>,
    Option<image::DynamicImage>,
)> {
    let (q, img, _, raw) = prepare_zoom_fusion_inputs(sample, base_dir, codes, true, false)?;
    Ok((q, img, raw))
}

fn check_sample_correct(sample: &EvalSample, best_index: usize) -> bool {
    let gt = sample.ground_truth_index;
    if best_index == gt {
        true
    } else if let Some(tb) = sample.target_bbox {
        sample
            .candidates
            .get(best_index)
            .map(|c| tb.contains_point(c.bbox.center()))
            .unwrap_or(false)
    } else {
        false
    }
}

fn gt_rank_in_logits(logits: &[f32], gt: usize) -> usize {
    let gt_val = logits.get(gt).copied().unwrap_or(f32::NEG_INFINITY);
    logits.iter().filter(|&&v| v > gt_val).count()
}

/// Evaluate a box-size heuristic (`heur_smallest` or `heur_largest`) on one sample (0 forward passes).
pub fn evaluate_heuristic_sample(sample: &EvalSample, mode: BoxHeuristic) -> bool {
    let mut best_idx = 0usize;
    let mut best_area = match mode {
        BoxHeuristic::Smallest => f32::INFINITY,
        BoxHeuristic::Largest => f32::NEG_INFINITY,
    };
    let mut found_visual = false;
    for (idx, cand) in sample.candidates.iter().enumerate() {
        let w = cand.bbox.width();
        let h = cand.bbox.height();
        if w < 1e-4 && h < 1e-4 {
            continue;
        }
        let area = w * h;
        let better = match mode {
            BoxHeuristic::Smallest => area < best_area,
            BoxHeuristic::Largest => area > best_area,
        };
        if !found_visual || better {
            found_visual = true;
            best_area = area;
            best_idx = idx;
        }
    }
    check_sample_correct(sample, best_idx)
}

/// Deterministically rotate instructions across samples in a benchmark so every sample
/// receives a different sample's instruction (for swapped-instruction anti-shortcut testing).
pub fn swap_benchmark_instructions(samples: &[EvalSample]) -> Vec<EvalSample> {
    let n = samples.len();
    if n <= 1 {
        return samples.to_vec();
    }
    samples
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let mut out = s.clone();
            let mut donor = (i + 1) % n;
            // If adjacent sample happens to have the identical instruction, advance until different
            for offset in 1..n {
                let cand = (i + offset) % n;
                if samples[cand].instruction != s.instruction {
                    donor = cand;
                    break;
                }
            }
            out.instruction = samples[donor].instruction.clone();
            out
        })
        .collect()
}

/// Build the binary yes/no verification question for a single candidate crop.
pub fn build_zoom_verify_question(sample: &EvalSample, cand_idx: usize) -> DecisionQuestion {
    let cand = &sample.candidates[cand_idx];
    let base_state = if sample.state_context.is_empty() {
        format!("Desktop GUI ({}).", sample.benchmark.display_name())
    } else {
        sample.state_context.clone()
    };
    let region = spatial_region_hint(cand.bbox);
    let coord_str = cand.bbox.to_1000_str();
    let label_hint = if cand.label.is_empty() || cand.label.starts_with("UI element ") {
        String::new()
    } else {
        format!(" Element label: {}.", cand.label)
    };
    DecisionQuestion {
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
    }
}

/// With `WSP_VERIFY_DUMP=<file>` set, append each verified sample's Stage-1 logits and verify margins
/// as one JSON line, so shortlist settings can be chosen offline on val without rerunning the model.
fn dump_verify_scores(
    sample: &EvalSample,
    stage1_logits: &[f32],
    verify_scores: &[f32],
    verified: &[bool],
) -> Result<()> {
    use std::io::Write;
    let Some(path) = std::env::var_os("WSP_VERIFY_DUMP") else {
        return Ok(());
    };
    let line = serde_json::json!({
        "benchmark": sample.benchmark,
        "sample_id": sample.sample_id,
        "stage1_logits": stage1_logits,
        "verify": verify_scores
            .iter()
            .zip(verified)
            .map(|(&v, &done)| done.then_some(v))
            .collect::<Vec<_>>(),
        "visual": sample
            .candidates
            .iter()
            .map(|c| !(c.bbox.width() < 1e-4 && c.bbox.height() < 1e-4))
            .collect::<Vec<_>>(),
        "correct": (0..sample.candidates.len())
            .map(|i| check_sample_correct(sample, i))
            .collect::<Vec<_>>(),
    });
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)?;
    writeln!(f, "{line}")?;
    Ok(())
}

/// Evaluate a single sample under `cfg`, returning output, correctness, and exact forward pass count.
pub fn evaluate_single_sample(
    engine: &DecisionEngine,
    sample: &EvalSample,
    base_dir: &Path,
    cfg: &EvalConfig,
) -> Result<SampleEvalOutcome> {
    let (out, forward_passes, stage1_gt_rank) = match cfg.grounding_mode {
        GroundingMode::Standard => {
            let (question, img) = prepare_sample_input(
                sample,
                base_dir,
                &engine.decision_cfg.codes,
                cfg.use_som_overlay,
                cfg.use_vision,
            )?;
            let o = engine.decide(&question, img.as_ref(), cfg.capture_traces)?;
            let rank = gt_rank_in_logits(&o.logits, sample.ground_truth_index);
            (o, 1usize, rank)
        }
        GroundingMode::ZoomFusion => {
            let (global_q, global_img, zoom_pair, _) = prepare_zoom_fusion_inputs(
                sample,
                base_dir,
                &engine.decision_cfg.codes,
                cfg.use_vision,
                true,
            )?;
            let g_out = engine.decide(&global_q, global_img.as_ref(), cfg.capture_traces)?;
            let rank = gt_rank_in_logits(&g_out.logits, sample.ground_truth_index);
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
                let o = sicu_engine::DecisionOutput {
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
                    option_hiddens: g_out.option_hiddens,
                    layer23_probe: g_out.layer23_probe,
                    tail_input: g_out.tail_input,
                };
                (o, 2usize, rank)
            } else {
                (g_out, 1usize, rank)
            }
        }
        GroundingMode::ZoomVerify | GroundingMode::ZoomShortlist => {
            let (global_q, global_img, _, raw_img) = prepare_zoom_fusion_inputs(
                sample,
                base_dir,
                &engine.decision_cfg.codes,
                cfg.use_vision,
                false,
            )?;
            let g_out = engine.decide(&global_q, global_img.as_ref(), cfg.capture_traces)?;
            let rank = gt_rank_in_logits(&g_out.logits, sample.ground_truth_index);

            let g_top1 = g_out
                .probabilities
                .get(g_out.best_index)
                .copied()
                .unwrap_or(0.0);
            if g_top1 >= cfg.zoom_early_exit {
                (g_out, 1usize, rank)
            } else if let Some(raw) = raw_img {
                let k = sample.candidates.len();
                // Determine which visual candidates to verify
                let mut visual_indices: Vec<usize> = sample
                    .candidates
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| !(c.bbox.width() < 1e-4 && c.bbox.height() < 1e-4))
                    .map(|(i, _)| i)
                    .collect();

                let to_verify: Vec<usize> = if cfg.grounding_mode == GroundingMode::ZoomShortlist {
                    visual_indices.sort_by(|&a, &b| {
                        let la = g_out.logits.get(a).copied().unwrap_or(f32::NEG_INFINITY);
                        let lb = g_out.logits.get(b).copied().unwrap_or(f32::NEG_INFINITY);
                        lb.partial_cmp(&la).unwrap_or(std::cmp::Ordering::Equal)
                    });
                    visual_indices.truncate(cfg.zoom_shortlist_k.max(1));
                    visual_indices
                } else {
                    visual_indices
                };

                let mut verify_scores = vec![0.0f32; k];
                let mut verified = vec![false; k];
                let mut total_lat = g_out.latency_ms;
                let mut total_toks = g_out.input_tokens;
                let mut passes = 1usize;
                let wz = cfg.zoom_weight.clamp(0.0, 1.0);
                let wg = 1.0 - wz;
                let bounded = cfg.grounding_mode == GroundingMode::ZoomShortlist
                    && cfg.zoom_verify_cap.is_finite();
                let mut best_fused = f32::NEG_INFINITY;

                for &idx in &to_verify {
                    // `to_verify` is in Stage-1 order in shortlist mode, so `idx` has the highest
                    // Stage-1 logit left: once even a capped margin cannot lift it, nothing can.
                    if bounded && best_fused >= wg * g_out.logits[idx] + wz * cfg.zoom_verify_cap {
                        break;
                    }
                    verified[idx] = true;
                    let crop = render_single_candidate_crop(&raw, sample.candidates[idx].bbox);
                    let v_q = build_zoom_verify_question(sample, idx);
                    let v_out = engine.decide(&v_q, Some(&crop), false)?;
                    total_lat += v_out.latency_ms;
                    total_toks += v_out.input_tokens;
                    passes += 1;
                    verify_scores[idx] = v_out.logits[0] - v_out.logits[1];
                    best_fused = best_fused.max(wg * g_out.logits[idx] + wz * verify_scores[idx]);
                }
                if cfg.grounding_mode == GroundingMode::ZoomVerify {
                    dump_verify_scores(sample, &g_out.logits, &verify_scores, &verified)?;
                }

                let vis_vals: Vec<f32> = verify_scores
                    .iter()
                    .zip(verified.iter())
                    .filter(|(_, &vis)| vis)
                    .map(|(&s, _)| s)
                    .collect();
                let v_mean = if vis_vals.is_empty() {
                    0.0
                } else {
                    vis_vals.iter().sum::<f32>() / (vis_vals.len() as f32)
                };
                let max_vis = vis_vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let g_mean = g_out.logits.iter().sum::<f32>() / (k.max(1) as f32);

                let fused_logits: Vec<f32> = (0..k)
                    .map(|i| {
                        let gc = g_out.logits[i] - g_mean;
                        let is_visual_cand = !(sample.candidates[i].bbox.width() < 1e-4
                            && sample.candidates[i].bbox.height() < 1e-4);
                        if verified[i] {
                            let vc = verify_scores[i] - v_mean;
                            wg * gc + wz * vc
                        } else if !is_visual_cand {
                            // Non-visual refusal candidate
                            wg * gc + wz * (-max_vis - v_mean)
                        } else {
                            // Unverified visual candidate in shortlist mode: keep below verified set
                            let min_vis = vis_vals.iter().copied().fold(f32::INFINITY, f32::min);
                            wg * gc + wz * (min_vis - v_mean - 2.0)
                        }
                    })
                    .collect();
                let (probs, best_index) = softmax_and_argmax(&fused_logits);
                let o = sicu_engine::DecisionOutput {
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
                    option_hiddens: g_out.option_hiddens,
                    layer23_probe: g_out.layer23_probe,
                    tail_input: g_out.tail_input,
                };
                (o, passes, rank)
            } else {
                (g_out, 1usize, rank)
            }
        }
    };

    let is_correct = check_sample_correct(sample, out.best_index);
    Ok(SampleEvalOutcome {
        output: out,
        is_correct,
        forward_passes,
        stage1_gt_rank,
    })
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
        let outcome = evaluate_single_sample(engine, sample, &dataset.base_dir, cfg)?;
        let out = outcome.output;
        let is_correct = outcome.is_correct;
        total_latency_ms += out.latency_ms;

        let gt = sample.ground_truth_index;
        let gt_prob = out.probabilities.get(gt).copied().unwrap_or(0.0);
        total_gt_prob += gt_prob as f64;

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
                layer23_probe: out.layer23_probe,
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

    let preproc_mode = match cfg.grounding_mode {
        GroundingMode::Standard => format!(
            "som={},vision={},profile={:?}",
            cfg.use_som_overlay, cfg.use_vision, engine.image_profile
        ),
        GroundingMode::ZoomShortlist => format!(
            "som={},vision={},profile={:?},grounding={},zoom_w={:.2},zoom_k={},early_exit={:.2},verify_cap={}",
            cfg.use_som_overlay,
            cfg.use_vision,
            engine.image_profile,
            cfg.grounding_mode.as_str(),
            cfg.zoom_weight,
            cfg.zoom_shortlist_k,
            cfg.zoom_early_exit,
            cfg.zoom_verify_cap
        ),
        GroundingMode::ZoomVerify | GroundingMode::ZoomFusion => format!(
            "som={},vision={},profile={:?},grounding={},zoom_w={:.2},early_exit={:.2}",
            cfg.use_som_overlay,
            cfg.use_vision,
            engine.image_profile,
            cfg.grounding_mode.as_str(),
            cfg.zoom_weight,
            cfg.zoom_early_exit
        ),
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
        assert_eq!(
            GroundingMode::from_str_name("zoom-shortlist").unwrap(),
            GroundingMode::ZoomShortlist
        );
        assert!(GroundingMode::from_str_name("zoom-verfy").is_err());
        assert_eq!(GroundingMode::ZoomVerify.as_str(), "zoom_verify");
        assert_eq!(GroundingMode::ZoomShortlist.as_str(), "zoom_shortlist");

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

    #[test]
    fn test_box_heuristics_and_instruction_swap() {
        use sicu_core::types::CandidateBox;
        let s1 = EvalSample {
            sample_id: "s1".into(),
            benchmark: BenchmarkId::ScreenSpotV2,
            instruction: "Click A".into(),
            state_context: String::new(),
            image_path: None,
            target_bbox: None,
            candidates: vec![
                CandidateBox {
                    id: "c0".into(),
                    label: "small".into(),
                    bbox: NormalizedBBox::new(0.1, 0.1, 0.15, 0.15),
                },
                CandidateBox {
                    id: "c1".into(),
                    label: "large".into(),
                    bbox: NormalizedBBox::new(0.2, 0.2, 0.6, 0.6),
                },
            ],
            ground_truth_index: 0,
            metadata: serde_json::Value::Null,
            dataset_split: Some(DatasetSplit::Confirm),
        };
        let mut s2 = s1.clone();
        s2.sample_id = "s2".into();
        s2.instruction = "Click B".into();
        s2.ground_truth_index = 1;

        assert!(evaluate_heuristic_sample(&s1, BoxHeuristic::Smallest));
        assert!(!evaluate_heuristic_sample(&s1, BoxHeuristic::Largest));
        assert!(!evaluate_heuristic_sample(&s2, BoxHeuristic::Smallest));
        assert!(evaluate_heuristic_sample(&s2, BoxHeuristic::Largest));

        let swapped = swap_benchmark_instructions(&[s1.clone(), s2.clone()]);
        assert_eq!(swapped[0].instruction, "Click B");
        assert_eq!(swapped[1].instruction, "Click A");
    }
}
