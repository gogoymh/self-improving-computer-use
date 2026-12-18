//! One way to decide for every tool: choose, ask for absolute evidence, pass the gate.
//!
//! Probabilities only compare the candidates with each other. When the right element is not among
//! them, the best of the wrong ones still gets a high probability, and a single candidate always
//! gets 1.0. So a choice that passes the gate is also asked about by itself, "is this element what
//! the instruction asks for, yes or no", and that answer has a limit of its own.
//!
//! Live choices always use the current image. Diagnostic callers can probe the text-first path.

use crate::backend::Backend;
use crate::decide::{decide, verifier_candidates, Candidate, Decision, Request, Verify};
use crate::gate::CONSERVATIVE_EVIDENCE;
use anyhow::Result;
use image::DynamicImage;
use sicu_core::prompt::DecisionQuestion;
use sicu_core::som::render_single_candidate_crop;
use sicu_engine::verify::verify_question;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

/// The best candidate is not what the instruction asks for, as far as the model can tell.
pub const NO_MATCH: &str = "no_matching_element";
/// Another candidate has the same id, so acting on the id could hit that one.
pub const AMBIGUOUS_ID: &str = "ambiguous_id";

/// Where a screenshot comes from; it is only asked for when it is needed.
pub type Picture<'a> = dyn FnMut() -> Result<Option<Arc<DynamicImage>>> + 'a;

pub struct Judge<'a> {
    pub state: &'a str,
    pub instruction: &'a str,
    pub candidates: &'a [Candidate],
    pub mark: bool,
    pub rotations: usize,
    /// `None`: by name first if the candidates have names, then as [`Request::verify`].
    pub verify: Option<Verify>,
    /// Index of a candidate that stands for "nothing to do", which no element can show.
    pub nothing: Option<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    /// The close-up of the element.
    Zoom,
    /// Its name.
    Text,
}

#[derive(Debug, Clone)]
pub struct Judged {
    pub decision: Decision,
    /// Yes-minus-no logit margin for the chosen candidate; `None` if the gate stopped it before.
    pub evidence: Option<f32>,
    /// Why this must not be acted on, if it must not.
    pub reason: Option<&'static str>,
    /// The names were not enough and the screenshot was looked at.
    pub escalated: bool,
}

/// Whether the candidates can be told apart by name: at least half of them have one.
pub fn are_named(candidates: &[Candidate]) -> bool {
    let named = candidates.iter().filter(|c| c.is_named()).count();
    named > 0 && 2 * named >= candidates.len()
}

/// The yes/no question about the name of an element.
pub fn evidence_question(state: &str, instruction: &str, name: &str) -> DecisionQuestion {
    DecisionQuestion {
        state: state.to_string(),
        instructions: format!(
            "Instruction: \"{instruction}\". Is \"{name}\" the right element to use for this \
             instruction?"
        ),
        options: vec![
            ("yes".into(), "Yes, it does exactly this".into()),
            ("no".into(), "No, it does something else".into()),
        ],
    }
}

/// How much the model is for the chosen candidate when it is asked about that one alone.
pub fn evidence(
    backend: &mut dyn Backend,
    judge: &Judge<'_>,
    d: &mut Decision,
    image: Option<&DynamicImage>,
) -> Result<(f32, Source)> {
    let best = d.best();
    if let Some(margin) = d.zoomed.get(best).copied().flatten() {
        return Ok((margin, Source::Zoom));
    }
    let start = Instant::now();
    let c = &judge.candidates[best];
    let by_name = d.verify == Some(Verify::Text);
    let (answer, source) = match (image, c.normalized_bbox()) {
        (Some(image), Some(bbox)) if !by_name => {
            let state = match judge.state.trim() {
                "" => "Desktop GUI.",
                _ => judge.state,
            };
            let crop = render_single_candidate_crop(image, bbox);
            let boxed = &verifier_candidates(judge.candidates, &[best])[0];
            let question = verify_question(state, judge.instruction, boxed);
            (backend.decide(&question, Some(&crop))?, Source::Zoom)
        }
        _ => {
            let question = evidence_question(judge.state, judge.instruction, c.name());
            (backend.decide(&question, image)?, Source::Text)
        }
    };
    anyhow::ensure!(
        answer.logits.len() == 2,
        "the yes/no question got {} answers",
        answer.logits.len()
    );
    d.forward_passes += 1;
    d.input_tokens += answer.input_tokens;
    d.latency_ms += start.elapsed().as_secs_f64() * 1e3;
    Ok((answer.logits[0] - answer.logits[1], source))
}

fn shares_id(candidates: &[Candidate], best: usize) -> bool {
    let c = &candidates[best];
    !c.id.is_empty()
        && candidates
            .iter()
            .any(|o| o.id == c.id && (o.label != c.label || o.bbox != c.bbox))
}

/// Pass `d` through the gate and, if it gets through, ask for the evidence.
fn gated(
    backend: &mut dyn Backend,
    judge: &Judge<'_>,
    mut d: Decision,
    image: Option<&DynamicImage>,
    cancel: &AtomicBool,
) -> Result<Judged> {
    let best = d.best();
    let mut margin = None;
    let mut reason = d.doubt();
    if reason.is_none() && shares_id(judge.candidates, best) {
        reason = Some(AMBIGUOUS_ID);
    }
    if reason.is_none() && judge.nothing != Some(best) {
        anyhow::ensure!(!cancel.load(Ordering::Relaxed), "cancelled");
        let (m, source) = evidence(backend, judge, &mut d, image)?;
        // The limit was chosen for the kind of evidence that the procedure normally has.
        let usual = if d.verify == Some(Verify::Text) {
            Source::Text
        } else {
            Source::Zoom
        };
        let limit = if source == usual {
            d.gate.min_evidence
        } else {
            d.gate.min_evidence.max(CONSERVATIVE_EVIDENCE)
        };
        margin = Some(m);
        if m.is_nan() || m < limit {
            reason = Some(NO_MATCH);
        }
    }
    Ok(Judged {
        decision: d,
        evidence: margin,
        reason,
        escalated: false,
    })
}

pub fn judge(
    backend: &mut dyn Backend,
    judge: &Judge<'_>,
    picture: &mut Picture<'_>,
    cancel: &AtomicBool,
) -> Result<Judged> {
    let request = |image, verify| Request {
        state: judge.state,
        instruction: judge.instruction,
        candidates: judge.candidates,
        image,
        mark: judge.mark,
        rotations: judge.rotations,
        verify,
    };
    let text_first = judge.verify.is_none() && judge.rotations == 1 && are_named(judge.candidates);
    let mut by_name = None;
    if text_first || judge.verify == Some(Verify::Text) {
        let d = decide(backend, &request(None, Some(Verify::Text)), cancel)?;
        let judged = gated(backend, judge, d, None, cancel)?;
        if judged.reason.is_none() || !text_first {
            return Ok(judged);
        }
        tracing::debug!("judge: names are not enough ({:?})", judged.reason);
        by_name = Some(judged);
    }
    let image = picture()?;
    let image = image.as_deref();
    if let (Some(judged), None) = (&by_name, image) {
        return Ok(judged.clone());
    }
    let d = decide(backend, &request(image, judge.verify), cancel)?;
    let mut judged = gated(backend, judge, d, image, cancel)?;
    if let Some(text) = by_name {
        judged.escalated = true;
        judged.decision.forward_passes += text.decision.forward_passes;
        judged.decision.input_tokens += text.decision.input_tokens;
        judged.decision.latency_ms += text.decision.latency_ms;
    }
    Ok(judged)
}

/// Judge a live action from a snapshot. A legacy text preference disables zoom but keeps vision.
pub fn judge_visual(
    backend: &mut dyn Backend,
    judge: &Judge<'_>,
    image: &DynamicImage,
    cancel: &AtomicBool,
) -> Result<Judged> {
    let verify = match judge.verify {
        Some(Verify::Text) => Some(Verify::Off),
        other => other,
    };
    let d = decide(
        backend,
        &Request {
            state: judge.state,
            instruction: judge.instruction,
            candidates: judge.candidates,
            image: Some(image),
            mark: judge.mark,
            rotations: judge.rotations,
            verify,
        },
        cancel,
    )?;
    gated(backend, judge, d, Some(image), cancel)
}
