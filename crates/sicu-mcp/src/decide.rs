//! Decisions over any number of candidates, with zoom verification and a confidence gate.

use crate::backend::{Backend, BackendScorer};
use crate::driver::Element;
use crate::gate::Gate;
use anyhow::Result;
use image::DynamicImage;
use serde::{Deserialize, Serialize};
use sicu_core::coords::NormalizedBBox;
use sicu_core::prompt::DecisionQuestion;
use sicu_core::screen::bbox_from_1000;
use sicu_core::som::{render_som_overlay, SomCandidate, SomConfig};
use sicu_core::types::CandidateBox;
use sicu_engine::verify::{single_procedure, verify_decide, VerifyRequest, VerifySettings};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

pub const MAX_CANDIDATES: usize = 20_000;
/// Group size of the first round when the candidates do not fit into one question.
const GROUP: usize = 100;
/// The set-of-marks overlay is unreadable with more boxes than this.
const MAX_MARKS: usize = 255;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Candidate {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub label: String,
    /// `[x1, y1, x2, y2]` in thousandths of the screen.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bbox: Option<[f32; 4]>,
}

impl From<&Element> for Candidate {
    fn from(e: &Element) -> Self {
        Self {
            id: e.id.clone(),
            label: e.label.clone(),
            bbox: e.bbox,
        }
    }
}

impl Candidate {
    /// The checked box; `None` without one. Call [`check_candidates`] first.
    pub fn normalized_bbox(&self) -> Option<NormalizedBBox> {
        self.bbox.and_then(|b| bbox_from_1000(b).ok())
    }

    /// Center of the candidate box, in the same thousandths as the supplied box.
    pub(crate) fn point(&self) -> Option<[f32; 2]> {
        let center = self.normalized_bbox()?.center();
        Some([center.x * 1000.0, center.y * 1000.0])
    }

    /// What the element is called: its label, or its id without one.
    pub fn name(&self) -> &str {
        if self.label.trim().is_empty() {
            &self.id
        } else {
            &self.label
        }
    }

    /// The label says what the element is, not only that it is one.
    pub fn is_named(&self) -> bool {
        self.label.chars().any(char::is_alphanumeric)
            && !self
                .label
                .trim_start()
                .to_lowercase()
                .starts_with("ui element")
    }

    /// Option text in the wording the model was evaluated with.
    fn describe(&self) -> String {
        match (self.label.is_empty(), self.normalized_bbox()) {
            (_, None) => self.label.clone(),
            (true, Some(b)) => format!("UI element at bbox {}", b.to_1000_str()),
            (false, Some(b)) => format!("{} at bbox {}", self.label, b.to_1000_str()),
        }
    }
}

/// Every box must be a real place on the screen: an error names the first bad one and why.
pub fn check_candidates(candidates: &[Candidate]) -> Result<()> {
    for (i, c) in candidates.iter().enumerate() {
        if let Some(b) = c.bbox {
            if let Err(why) = bbox_from_1000(b) {
                anyhow::bail!("candidate {i} ('{}'): {why}", c.id);
            }
        }
    }
    Ok(())
}

/// Zoom verification of a decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Verify {
    /// One Set-of-Marks pass (and rotations).
    Off,
    /// One pass over the names of the elements, without the screenshot.
    Text,
    /// Verify candidates in Stage-1 order until none left could win (v2 settings, val-chosen).
    Shortlist,
    /// Verify every visual candidate.
    Full,
}

impl Verify {
    pub fn settings(self) -> Option<VerifySettings> {
        match self {
            Verify::Off | Verify::Text => None,
            Verify::Shortlist => Some(VerifySettings::SHORTLIST_V2),
            Verify::Full => Some(VerifySettings::FULL_V2),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Verify::Off => "off",
            Verify::Text => "text",
            Verify::Shortlist => "shortlist",
            Verify::Full => "full",
        }
    }
}

pub struct Request<'a> {
    pub state: &'a str,
    pub instruction: &'a str,
    pub candidates: &'a [Candidate],
    pub image: Option<&'a DynamicImage>,
    /// Draw the candidates' boxes and codes on the screenshot.
    pub mark: bool,
    /// Ask this many times with the options rotated and average, against option-order bias.
    pub rotations: usize,
    /// `None`: shortlist verification when there is a screenshot and a box, marks are on and no
    /// rotations are asked for; otherwise off.
    pub verify: Option<Verify>,
}

impl Request<'_> {
    /// The verification this request gets.
    pub fn effective_verify(&self) -> Result<Verify> {
        let possible = self.image.is_some()
            && self
                .candidates
                .iter()
                .any(|c| c.normalized_bbox().is_some());
        match self.verify {
            None if possible && self.mark && self.rotations == 1 => Ok(Verify::Shortlist),
            None | Some(Verify::Off) => Ok(Verify::Off),
            Some(Verify::Text) => Ok(Verify::Text),
            Some(v) => {
                anyhow::ensure!(
                    possible,
                    "verify '{}' needs a screenshot and at least one candidate bbox",
                    v.as_str()
                );
                anyhow::ensure!(
                    self.rotations == 1,
                    "verify '{}' cannot be combined with rotations; pass verify: \"off\"",
                    v.as_str()
                );
                Ok(v)
            }
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct Decision {
    /// One probability per candidate; they sum to one.
    pub probabilities: Vec<f32>,
    /// Candidate indices, best first.
    pub ranking: Vec<usize>,
    pub forward_passes: usize,
    pub input_tokens: usize,
    pub latency_ms: f64,
    /// Yes-minus-no logit margins of the zoom verifier, per candidate; `None` where it did not
    /// look. Unlike the probabilities they do not depend on the other candidates.
    pub zoomed: Vec<Option<f32>>,
    /// Best candidate in the final shortlist before zoom verification.
    pub before_verification: Option<usize>,
    /// The verification it was made with.
    pub verify: Option<Verify>,
    /// `preprocessing_mode` string of the procedure, the key of its gate calibration.
    pub procedure: String,
    pub gate: Gate,
}

impl Decision {
    pub fn best(&self) -> usize {
        self.ranking[0]
    }

    pub fn top1(&self) -> f32 {
        self.probabilities[self.ranking[0]]
    }

    pub fn margin(&self) -> f32 {
        let second = self.ranking.get(1).map_or(0.0, |&i| self.probabilities[i]);
        self.top1() - second
    }

    /// Why this decision is not safe to act on, if it is not, by the gate of its procedure.
    pub fn doubt(&self) -> Option<&'static str> {
        self.gate.doubt(self.top1(), self.margin())
    }

    pub fn verify_name(&self) -> &'static str {
        self.verify.unwrap_or(Verify::Off).as_str()
    }
}

fn rank(probabilities: &[f32]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..probabilities.len()).collect();
    order.sort_by(|&a, &b| probabilities[b].total_cmp(&probabilities[a]));
    order
}

/// Decide. More candidates than one question holds are first decided in groups, then between the
/// group winners; a candidate's probability is that of its group's winner in the final times its
/// own share within the group. Verification applies to the one question, or with groups to the
/// final round only.
pub fn decide(
    backend: &mut dyn Backend,
    request: &Request<'_>,
    cancel: &AtomicBool,
) -> Result<Decision> {
    let start = Instant::now();
    let n = request.candidates.len();
    anyhow::ensure!(n > 0, "there are no candidates to choose from");
    anyhow::ensure!(
        n <= MAX_CANDIDATES,
        "{n} candidates; the limit is {MAX_CANDIDATES}"
    );
    anyhow::ensure!(
        (1..=8).contains(&request.rotations),
        "rotations must be between 1 and 8"
    );
    check_candidates(request.candidates)?;
    let verify = request.effective_verify()?;
    let settings = verify.settings();
    let codes = backend.codes()?;
    anyhow::ensure!(
        codes.len() >= 2,
        "the backend needs at least 2 answer codes (got {})",
        codes.len()
    );
    let mut out = Decision::default();
    let all: Vec<usize> = (0..n).collect();
    let grouped = n > codes.len();
    let size = GROUP.min(codes.len());
    let mut round_count = 0usize;
    let last_round =
        |backend: &mut dyn Backend, members: &[usize], out: &mut Decision| match &settings {
            Some(s) => verified(backend, request, &codes, members, s, cancel, out),
            None => ask(backend, request, &codes, members, cancel, out),
        };
    out.probabilities = if !grouped {
        last_round(backend, &all, &mut out)?
    } else {
        let mut current = all;
        let mut rounds: Vec<Vec<Vec<f32>>> = Vec::new();
        while current.len() > codes.len() {
            let mut round_shares = Vec::with_capacity(current.len().div_ceil(size));
            let mut winners = Vec::with_capacity(current.len().div_ceil(size));
            for group in current.chunks(size) {
                if group.len() == 1 {
                    winners.push(group[0]);
                    round_shares.push(vec![1.0]);
                } else {
                    let p = ask(backend, request, &codes, group, cancel, &mut out)?;
                    winners.push(group[rank(&p)[0]]);
                    round_shares.push(p);
                }
            }
            rounds.push(round_shares);
            current = winners;
        }
        round_count = rounds.len();
        let mut probs = last_round(backend, &current, &mut out)?;
        for round_shares in rounds.into_iter().rev() {
            let mut expanded = Vec::new();
            for (winner_prob, local) in probs.iter().zip(round_shares) {
                for p in local {
                    expanded.push(p * winner_prob);
                }
            }
            probs = expanded;
        }
        probs
    };
    out.ranking = rank(&out.probabilities);
    out.zoomed.resize(n, None);
    out.latency_ms = start.elapsed().as_secs_f64() * 1e3;
    let profile = backend.image_profile();
    let vision = request.image.is_some();
    let mut procedure = match &settings {
        Some(s) => s.procedure(true, vision, profile),
        None if verify == Verify::Text => TEXT_PROCEDURE.to_string(),
        None => {
            let som = request.mark && vision && request.candidates.iter().any(|c| c.bbox.is_some());
            let mut p = single_procedure(som, vision, profile);
            if request.rotations > 1 {
                p.push_str(&format!(",rotations={}", request.rotations));
            }
            p
        }
    };
    if grouped {
        procedure.push_str(&format!(",groups_of={size}"));
        if round_count > 1 {
            procedure.push_str(&format!(",rounds={}", round_count + 1));
        }
    }
    out.gate = backend.gate(&procedure);
    out.procedure = procedure;
    out.verify = Some(verify);
    tracing::debug!(
        "decide: {n} candidates, verify {}, {} passes, {:.0} ms, top1 {:.3}",
        verify.as_str(),
        out.forward_passes,
        out.latency_ms,
        out.top1()
    );
    Ok(out)
}

/// Procedure name of a [`Verify::Text`] pass; a change of its wording needs a new name and a new
/// calibration.
pub const TEXT_PROCEDURE: &str = "text=v1,options=labels";

/// Default screen descriptions of the verifier's questions when the caller gives none.
const GLOBAL_STATE: &str =
    "Screen UI elements are marked with Set-of-Marks boxes and normalized [0..1000] bounding boxes.";
const VERIFY_STATE: &str = "Desktop GUI.";

/// The candidates of `members` as the verifier takes them: option key, label and box (a zero box
/// for a candidate without one, which the verifier treats as a "none of these" answer).
pub fn verifier_candidates(candidates: &[Candidate], members: &[usize]) -> Vec<CandidateBox> {
    members
        .iter()
        .enumerate()
        .map(|(position, &i)| {
            let c = &candidates[i];
            CandidateBox {
                id: if c.id.is_empty() {
                    format!("option_{position}")
                } else {
                    c.id.clone()
                },
                label: c.label.clone(),
                bbox: c
                    .normalized_bbox()
                    .unwrap_or(NormalizedBBox::new(0.0, 0.0, 0.0, 0.0)),
            }
        })
        .collect()
}

/// Probabilities of the candidates in `members` by the shared zoom verifier, the code the
/// benchmark harness scores.
fn verified(
    backend: &mut dyn Backend,
    request: &Request<'_>,
    codes: &[String],
    members: &[usize],
    settings: &VerifySettings,
    cancel: &AtomicBool,
    cost: &mut Decision,
) -> Result<Vec<f32>> {
    anyhow::ensure!(!cancel.load(Ordering::Relaxed), "cancelled");
    let boxes = verifier_candidates(request.candidates, members);
    let state = request.state.trim();
    let req = VerifyRequest {
        global_state: if state.is_empty() {
            GLOBAL_STATE
        } else {
            request.state
        },
        verify_state: if state.is_empty() {
            VERIFY_STATE
        } else {
            request.state
        },
        instruction: request.instruction,
        candidates: &boxes,
        codes,
        screenshot: request.image,
        capture_hidden: false,
    };
    let mut scorer = BackendScorer::new(backend, Some(cancel));
    let v = verify_decide(&mut scorer, &req, settings)?;
    cost.forward_passes += v.forward_passes;
    cost.input_tokens += v.output.input_tokens;
    cost.before_verification = Some(members[rank(&v.stage1_logits)[0]]);
    cost.zoomed = vec![None; request.candidates.len()];
    for (position, &i) in members.iter().enumerate() {
        cost.zoomed[i] = v.verified[position].then_some(v.verify_scores[position]);
    }
    Ok(v.output.probabilities)
}

/// Probabilities of the candidates in `members`, averaged over the requested rotations.
fn ask(
    backend: &mut dyn Backend,
    request: &Request<'_>,
    codes: &[String],
    members: &[usize],
    cancel: &AtomicBool,
    cost: &mut Decision,
) -> Result<Vec<f32>> {
    let n = members.len();
    let by_name = request.verify == Some(Verify::Text);
    let turns = request.rotations.min(n);
    let mut sum = vec![0f32; n];
    for turn in 0..turns {
        anyhow::ensure!(!cancel.load(Ordering::Relaxed), "cancelled");
        let shift = turn * n / turns;
        let order: Vec<usize> = (0..n).map(|i| (i + shift) % n).collect();
        let options = order
            .iter()
            .enumerate()
            .map(|(position, &i)| {
                let c = &request.candidates[members[i]];
                if by_name {
                    return (c.name().to_string(), String::new());
                }
                let key = if c.id.is_empty() {
                    format!("option_{position}")
                } else {
                    c.id.clone()
                };
                (key, c.describe())
            })
            .collect();
        let question = DecisionQuestion {
            state: request.state.to_string(),
            instructions: request.instruction.to_string(),
            options,
        };
        let marks: Vec<SomCandidate> = order
            .iter()
            .zip(codes)
            .filter_map(|(&i, code)| {
                let c = &request.candidates[members[i]];
                Some(SomCandidate {
                    code: code.clone(),
                    label: c.label.clone(),
                    bbox: c.normalized_bbox()?,
                })
            })
            .collect();
        let image = request.image.filter(|_| !by_name);
        let marked = image
            .filter(|_| request.mark && !marks.is_empty() && marks.len() <= MAX_MARKS)
            .map(|img| render_som_overlay(img, &marks, &SomConfig::default()));
        let answer = backend.decide(&question, marked.as_ref().or(image))?;
        anyhow::ensure!(
            answer.probabilities.len() == n,
            "the model answered for {} of {n} options",
            answer.probabilities.len()
        );
        for (&i, p) in order.iter().zip(&answer.probabilities) {
            sum[i] += p / turns as f32;
        }
        cost.forward_passes += 1;
        cost.input_tokens += answer.input_tokens;
    }
    Ok(sum)
}
