//! Decisions over any number of candidates, with a confidence gate.

use crate::backend::Backend;
use anyhow::Result;
use image::DynamicImage;
use serde::{Deserialize, Serialize};
use sicu_core::coords::NormalizedBBox;
use sicu_core::prompt::DecisionQuestion;
use sicu_core::som::{render_som_overlay, SomCandidate, SomConfig};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

/// The gate below which a decision goes back to the caller. On 512 training samples of
/// d3.1-nano, 79 of the 82 decisions above it were right.
pub const MIN_TOP1: f32 = 0.70;
pub const MIN_MARGIN: f32 = 0.15;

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

impl Candidate {
    pub fn normalized_bbox(&self) -> Option<NormalizedBBox> {
        self.bbox.map(|[x1, y1, x2, y2]| {
            NormalizedBBox::new(x1 / 1000.0, y1 / 1000.0, x2 / 1000.0, y2 / 1000.0)
        })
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

pub struct Request<'a> {
    pub state: &'a str,
    pub instruction: &'a str,
    pub candidates: &'a [Candidate],
    pub image: Option<&'a DynamicImage>,
    /// Draw the candidates' boxes and codes on the screenshot.
    pub mark: bool,
    /// Ask this many times with the options rotated and average, against option-order bias.
    pub rotations: usize,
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

    /// Why this decision is not safe to act on, if it is not.
    pub fn doubt(&self) -> Option<&'static str> {
        // Written so that NaN counts as doubt.
        if !matches!(self.top1().partial_cmp(&MIN_TOP1), Some(o) if o.is_ge()) {
            Some("low_confidence")
        } else if !matches!(self.margin().partial_cmp(&MIN_MARGIN), Some(o) if o.is_ge()) {
            Some("low_margin")
        } else {
            None
        }
    }
}

fn rank(probabilities: &[f32]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..probabilities.len()).collect();
    order.sort_by(|&a, &b| probabilities[b].total_cmp(&probabilities[a]));
    order
}

/// Decide. More candidates than one question holds are first decided in groups, then between the
/// group winners; a candidate's probability is that of its group's winner in the final times its
/// own share within the group.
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
    let codes = backend.codes()?;
    let mut out = Decision::default();
    let all: Vec<usize> = (0..n).collect();
    out.probabilities = if n <= codes.len() {
        ask(backend, request, &codes, &all, cancel, &mut out)?
    } else {
        let mut local = Vec::with_capacity(n);
        let mut winners = Vec::new();
        for group in all.chunks(GROUP.min(codes.len())) {
            let p = ask(backend, request, &codes, group, cancel, &mut out)?;
            winners.push(group[rank(&p)[0]]);
            local.extend(p);
        }
        anyhow::ensure!(winners.len() <= codes.len(), "too many candidates");
        let last = ask(backend, request, &codes, &winners, cancel, &mut out)?;
        let size = GROUP.min(codes.len());
        local
            .iter()
            .enumerate()
            .map(|(i, p)| p * last[i / size])
            .collect()
    };
    out.ranking = rank(&out.probabilities);
    out.latency_ms = start.elapsed().as_secs_f64() * 1e3;
    Ok(out)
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
        let marked = request
            .image
            .filter(|_| request.mark && !marks.is_empty() && marks.len() <= MAX_MARKS)
            .map(|img| render_som_overlay(img, &marks, &SomConfig::default()));
        let answer = backend.decide(&question, marked.as_ref().or(request.image))?;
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
