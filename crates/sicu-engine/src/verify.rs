//! Zoom verification, shared by the benchmark harness and the MCP server.
//!
//! Stage 1 asks once over the whole screenshot with every candidate marked. Stage 2 crops the
//! screenshot around single candidates and asks a yes/no question about each; the yes-minus-no
//! margins are fused with the Stage-1 logits. `Full` verifies every visual candidate,
//! `Shortlist` verifies in Stage-1 order and stops as soon as no unverified candidate could still
//! win with a margin of `verify_cap`.
//!
//! There is one copy of this procedure on purpose: a score measured by the harness only holds for
//! the server if both run the same code (MEMORY.md rule 6).

use crate::image_prep::ImageProfile;
use crate::runtime::{DecisionEngine, DecisionOutput};
use anyhow::Result;
use image::DynamicImage;
use sicu_core::coords::NormalizedBBox;
use sicu_core::prompt::DecisionQuestion;
use sicu_core::som::{render_enhanced_som_overlay, render_single_candidate_crop, SomCandidate};
use sicu_core::types::CandidateBox;

/// Anything that answers a multiple-choice question with one logit per option.
pub trait Scorer {
    fn score(
        &mut self,
        question: &DecisionQuestion,
        image: Option<&DynamicImage>,
        capture_hidden: bool,
    ) -> Result<DecisionOutput>;
}

impl Scorer for &DecisionEngine {
    fn score(
        &mut self,
        question: &DecisionQuestion,
        image: Option<&DynamicImage>,
        capture_hidden: bool,
    ) -> Result<DecisionOutput> {
        self.decide(question, image, capture_hidden)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerifyMode {
    /// Verify every visual candidate.
    Full,
    /// Verify in Stage-1 order, at most `shortlist_k`, bounded by `verify_cap`.
    Shortlist,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VerifySettings {
    pub mode: VerifyMode,
    /// Weight of the verification margins against the Stage-1 logits, in `[0, 1]`.
    pub zoom_weight: f32,
    /// `Shortlist` only: the most candidates verified.
    pub shortlist_k: usize,
    /// Stage-1 top-1 probability at or above which nothing is verified; above 1 never exits.
    pub early_exit: f32,
    /// `Shortlist` only: assumed upper bound of a verify margin; `f32::INFINITY` verifies exactly
    /// `shortlist_k` candidates.
    pub verify_cap: f32,
}

impl VerifySettings {
    /// The shortlist chosen on val in the v2 experiment (`reports/wsp-v2-report.json`,
    /// `shortlist_val_tuning.chosen`).
    pub const SHORTLIST_V2: Self = Self {
        mode: VerifyMode::Shortlist,
        zoom_weight: 0.70,
        shortlist_k: 8,
        early_exit: 1.01,
        verify_cap: 0.75,
    };

    /// Full verification as measured in the v2 experiment (`arm_definitions.full`).
    pub const FULL_V2: Self = Self {
        mode: VerifyMode::Full,
        zoom_weight: 0.75,
        shortlist_k: usize::MAX,
        early_exit: 1.01,
        verify_cap: f32::INFINITY,
    };

    pub fn grounding_name(&self) -> &'static str {
        match self.mode {
            VerifyMode::Full => "zoom_verify",
            VerifyMode::Shortlist => "zoom_shortlist",
        }
    }

    /// The `preprocessing_mode` string of reports; scores and gate thresholds are only comparable
    /// between equal strings.
    pub fn procedure(&self, som: bool, vision: bool, profile: ImageProfile) -> String {
        let base = single_procedure(som, vision, profile);
        match self.mode {
            VerifyMode::Shortlist => format!(
                "{base},grounding={},zoom_w={:.2},zoom_k={},early_exit={:.2},verify_cap={}",
                self.grounding_name(),
                self.zoom_weight,
                self.shortlist_k,
                self.early_exit,
                self.verify_cap
            ),
            VerifyMode::Full => format!(
                "{base},grounding={},zoom_w={:.2},early_exit={:.2}",
                self.grounding_name(),
                self.zoom_weight,
                self.early_exit
            ),
        }
    }
}

/// The `preprocessing_mode` string of a single Set-of-Marks pass.
pub fn single_procedure(som: bool, vision: bool, profile: ImageProfile) -> String {
    format!("som={som},vision={vision},profile={profile:?}")
}

/// A candidate with a box this small in both directions is a "none of these" answer, not a place
/// on the screen. Boxes with NaN, inverted or out-of-range corners count as not visual too.
pub fn is_visual_bbox(bbox: NormalizedBBox) -> bool {
    let finite = [bbox.x1, bbox.y1, bbox.x2, bbox.y2]
        .iter()
        .all(|v| v.is_finite());
    finite && !(bbox.width() < 1e-4 && bbox.height() < 1e-4)
}

/// Coarse screen position of a box, as words for the prompt.
pub fn spatial_region_hint(bbox: NormalizedBBox) -> &'static str {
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

/// Probabilities of `logits` and the index of the largest (the first one on ties).
pub fn softmax_and_argmax(logits: &[f32]) -> (Vec<f32>, usize) {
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

/// Stage-1 options: label, coarse position and box of every candidate.
pub fn global_options(candidates: &[CandidateBox]) -> Vec<(String, String)> {
    candidates
        .iter()
        .map(|cand| {
            let coord_str = cand.bbox.to_1000_str();
            let region = spatial_region_hint(cand.bbox);
            let desc = if cand.label.is_empty() {
                format!("UI element ({region}) at bbox {coord_str}")
            } else {
                format!("{} ({region}) at bbox {coord_str}", cand.label)
            };
            (cand.id.clone(), desc)
        })
        .collect()
}

/// Marks of the candidates that have an answer code.
pub fn global_marks(candidates: &[CandidateBox], codes: &[String]) -> Vec<SomCandidate> {
    candidates
        .iter()
        .zip(codes)
        .map(|(cand, code)| SomCandidate {
            code: code.clone(),
            label: cand.label.clone(),
            bbox: cand.bbox,
        })
        .collect()
}

/// The Stage-1 image: the screenshot with the enhanced marks, or as it is without marks.
pub fn global_image(raw: &DynamicImage, marks: &[SomCandidate]) -> DynamicImage {
    if marks.is_empty() {
        raw.clone()
    } else {
        render_enhanced_som_overlay(raw, marks)
    }
}

/// The yes/no question about one candidate's close-up crop.
pub fn verify_question(state: &str, instruction: &str, cand: &CandidateBox) -> DecisionQuestion {
    let region = spatial_region_hint(cand.bbox);
    let coord_str = cand.bbox.to_1000_str();
    let label_hint = if cand.label.is_empty() || cand.label.starts_with("UI element ") {
        String::new()
    } else {
        format!(" Element label: {}.", cand.label)
    };
    DecisionQuestion {
        state: format!(
            "{state} Close-up crop showing one candidate UI element outlined in a red box at {region} ({coord_str}).{label_hint}"
        ),
        instructions: format!(
            "Target instruction: \"{instruction}\"\nDoes the UI element highlighted inside the red box match this target instruction?"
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

pub struct VerifyRequest<'a> {
    /// Screen description of the Stage-1 question.
    pub global_state: &'a str,
    /// Screen description that starts each yes/no question.
    pub verify_state: &'a str,
    pub instruction: &'a str,
    /// Candidates in option order; a box of zero size is a "none of these" answer.
    pub candidates: &'a [CandidateBox],
    /// Answer codes of the model; candidates beyond them are not marked.
    pub codes: &'a [String],
    /// The screenshot without marks. Without it only Stage 1 runs, from text.
    pub screenshot: Option<&'a DynamicImage>,
    pub capture_hidden: bool,
}

#[derive(Debug, Clone)]
pub struct Verified {
    /// Fused probabilities and logits; Stage-1's hidden states.
    pub output: DecisionOutput,
    pub forward_passes: usize,
    pub stage1_logits: Vec<f32>,
    /// Yes-minus-no margin of each candidate, 0 where not verified.
    pub verify_scores: Vec<f32>,
    pub verified: Vec<bool>,
    /// The answer is Stage 1's alone: early exit, no screenshot or no visual candidate.
    pub stage1_only: bool,
}

/// Decide with zoom verification. Crops are made and scored one at a time, so memory stays flat
/// however many candidates are verified.
pub fn verify_decide(
    scorer: &mut dyn Scorer,
    req: &VerifyRequest<'_>,
    settings: &VerifySettings,
) -> Result<Verified> {
    let k = req.candidates.len();
    anyhow::ensure!(k > 0, "there are no candidates to verify");
    let global_q = DecisionQuestion {
        state: req.global_state.to_string(),
        instructions: req.instruction.to_string(),
        options: global_options(req.candidates),
    };
    let marks = global_marks(req.candidates, req.codes);
    let global_img = req.screenshot.map(|raw| global_image(raw, &marks));
    let g_out = scorer.score(&global_q, global_img.as_ref(), req.capture_hidden)?;
    drop(global_img);
    anyhow::ensure!(
        g_out.logits.len() == k,
        "the model answered for {} of {k} options",
        g_out.logits.len()
    );
    let stage1_logits = g_out.logits.clone();
    let stage1_only = |g_out: DecisionOutput, why: &str| {
        tracing::debug!("verify: stage 1 only ({why})");
        Verified {
            output: g_out,
            forward_passes: 1,
            stage1_logits: stage1_logits.clone(),
            verify_scores: vec![0.0; k],
            verified: vec![false; k],
            stage1_only: true,
        }
    };

    let g_top1 = g_out
        .probabilities
        .get(g_out.best_index)
        .copied()
        .unwrap_or(0.0);
    if g_top1 >= settings.early_exit {
        return Ok(stage1_only(g_out, "early exit"));
    }
    let Some(raw) = req.screenshot else {
        return Ok(stage1_only(g_out, "no screenshot"));
    };
    let mut visual_indices: Vec<usize> = (0..k)
        .filter(|&i| is_visual_bbox(req.candidates[i].bbox))
        .collect();
    if visual_indices.is_empty() {
        return Ok(stage1_only(g_out, "no visual candidate"));
    }
    let to_verify: Vec<usize> = if settings.mode == VerifyMode::Shortlist {
        visual_indices.sort_by(|&a, &b| {
            let la = g_out.logits.get(a).copied().unwrap_or(f32::NEG_INFINITY);
            let lb = g_out.logits.get(b).copied().unwrap_or(f32::NEG_INFINITY);
            lb.partial_cmp(&la).unwrap_or(std::cmp::Ordering::Equal)
        });
        visual_indices.truncate(settings.shortlist_k.max(1));
        visual_indices
    } else {
        visual_indices
    };

    let mut verify_scores = vec![0.0f32; k];
    let mut verified = vec![false; k];
    let mut total_lat = g_out.latency_ms;
    let mut total_toks = g_out.input_tokens;
    let mut passes = 1usize;
    let wz = settings.zoom_weight.clamp(0.0, 1.0);
    let wg = 1.0 - wz;
    let bounded = settings.mode == VerifyMode::Shortlist && settings.verify_cap.is_finite();
    let mut best_fused = f32::NEG_INFINITY;

    for &idx in &to_verify {
        // `to_verify` is in Stage-1 order in shortlist mode, so `idx` has the highest Stage-1
        // logit left: once even a capped margin cannot lift it, nothing can.
        if bounded && best_fused >= wg * g_out.logits[idx] + wz * settings.verify_cap {
            break;
        }
        verified[idx] = true;
        let crop = render_single_candidate_crop(raw, req.candidates[idx].bbox);
        let v_q = verify_question(req.verify_state, req.instruction, &req.candidates[idx]);
        let v_out = scorer.score(&v_q, Some(&crop), false)?;
        anyhow::ensure!(
            v_out.logits.len() == 2,
            "the yes/no question got {} logits",
            v_out.logits.len()
        );
        total_lat += v_out.latency_ms;
        total_toks += v_out.input_tokens;
        passes += 1;
        verify_scores[idx] = v_out.logits[0] - v_out.logits[1];
        best_fused = best_fused.max(wg * g_out.logits[idx] + wz * verify_scores[idx]);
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
            if verified[i] {
                let vc = verify_scores[i] - v_mean;
                wg * gc + wz * vc
            } else if !is_visual_bbox(req.candidates[i].bbox) {
                // A "none of these" answer: as unlikely as the best verified candidate is likely.
                wg * gc + wz * (-max_vis - v_mean)
            } else {
                // Unverified visual candidate in shortlist mode: keep below the verified set.
                let min_vis = vis_vals.iter().copied().fold(f32::INFINITY, f32::min);
                wg * gc + wz * (min_vis - v_mean - 2.0)
            }
        })
        .collect();
    let (probs, best_index) = softmax_and_argmax(&fused_logits);
    tracing::debug!(
        "verify: {} of {k} candidates verified in {passes} passes, best {best_index}",
        verified.iter().filter(|&&v| v).count()
    );
    let output = DecisionOutput {
        best_index,
        best_key: req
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
    Ok(Verified {
        output,
        forward_passes: passes,
        stage1_logits,
        verify_scores,
        verified,
        stage1_only: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn procedure_strings_match_the_reports() {
        // These strings are in reports/wsp-v2-report.json; the gate calibration keys on them.
        let p = ImageProfile::FastCpu;
        assert_eq!(
            VerifySettings::SHORTLIST_V2.procedure(true, true, p),
            "som=true,vision=true,profile=FastCpu,grounding=zoom_shortlist,zoom_w=0.70,zoom_k=8,early_exit=1.01,verify_cap=0.75"
        );
        assert_eq!(
            VerifySettings::FULL_V2.procedure(true, true, p),
            "som=true,vision=true,profile=FastCpu,grounding=zoom_verify,zoom_w=0.75,early_exit=1.01"
        );
        assert_eq!(
            single_procedure(true, true, p),
            "som=true,vision=true,profile=FastCpu"
        );
    }

    #[test]
    fn bbox_guard_bad_boxes_are_not_visual() {
        let nan = NormalizedBBox {
            x1: f32::NAN,
            y1: 0.1,
            x2: 0.5,
            y2: 0.5,
        };
        let inf = NormalizedBBox {
            x1: 0.1,
            y1: 0.1,
            x2: f32::INFINITY,
            y2: 0.5,
        };
        let inverted = NormalizedBBox {
            x1: 0.6,
            y1: 0.6,
            x2: 0.2,
            y2: 0.2,
        };
        for b in [nan, inf, inverted, NormalizedBBox::new(0.3, 0.3, 0.3, 0.3)] {
            assert!(!is_visual_bbox(b), "{b:?}");
        }
        assert!(is_visual_bbox(NormalizedBBox::new(0.1, 0.1, 0.2, 0.2)));
    }
}
