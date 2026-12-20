//! May this be done without asking the caller? The word lists of [`crate::policy`] or the model:
//! either one can say no.
//!
//! Word lists know the words of a few languages. The model is asked about the one action that is
//! about to be executed, in both option orders, because a 2B model leans towards an option for its
//! place. A verdict is kept per label and context, so a button costs its two passes once. Without
//! a model, or when it is not sure, nothing is done.

use crate::backend::Backend;
use crate::driver::{Element, Observation};
use crate::policy;
use anyhow::Result;
use image::DynamicImage;
use sha2::{Digest, Sha256};
use sicu_core::prompt::DecisionQuestion;
use std::collections::HashMap;

/// Name of the question; a change of its wording needs a new name and a new limit.
pub const PROCEDURE: &str = "risk=v1,orders=2";
/// Name of the visual risk question; keyed with the image hash as well as the checkpoint.
pub const VISUAL_PROCEDURE: &str = "risk_visual=v1,orders=2";
/// Nobody could be asked whether this can be undone.
pub const UNCHECKED: &str = "risk_unchecked";
/// The model was not sure that this can be undone.
pub const UNCERTAIN: &str = "risk_uncertain";
pub const IRREVERSIBLE: &str = "irreversible_action";

const MAX_CONTEXT: usize = 600;
pub const MAX_VERDICTS: usize = 4_096;

/// Risk probabilities by a hash of what was asked; the texts themselves are not kept.
#[derive(Debug, Default, Clone)]
pub struct Verdicts {
    known: HashMap<String, f32>,
    /// Something was added that a store has not seen.
    pub changed: bool,
}

impl Verdicts {
    pub fn from_map(known: HashMap<String, f32>) -> Self {
        Self {
            known,
            changed: false,
        }
    }

    pub fn map(&self) -> &HashMap<String, f32> {
        &self.known
    }

    pub fn len(&self) -> usize {
        self.known.len()
    }

    pub fn is_empty(&self) -> bool {
        self.known.is_empty()
    }

    pub fn clear(&mut self) {
        self.known.clear();
        self.changed = false;
    }
}

/// What the action is done to, in the words of the screen.
#[derive(Debug, Clone, Default)]
pub struct Subject<'a> {
    pub label: &'a str,
    pub role: &'a str,
    /// Value, help text and the dialog around it: what a label like "OK" refers to.
    pub context: String,
}

impl<'a> Subject<'a> {
    pub fn of(element: &'a Element, screen: &Observation) -> Self {
        let mut parts: Vec<&str> = Vec::new();
        // The content of a text field is data, not a description of what a click does.
        if !element.accepts_text() {
            parts.extend(element.value.as_deref());
        }
        parts.extend(element.help.as_deref());
        match &screen.dialog {
            Some(dialog) => parts.push(dialog),
            None if policy::only_confirms(&element.label) => parts.push(&screen.state),
            None => {}
        }
        Self {
            label: &element.label,
            role: &element.role,
            context: short(&parts.join(" ")),
        }
    }
}

fn short(text: &str) -> String {
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    text.chars().take(MAX_CONTEXT).collect()
}

fn noun(role: &str) -> &'static str {
    let role = role.to_lowercase();
    for (part, noun) in [
        ("menuitem", "menu entry"),
        ("link", "link"),
        ("check", "checkbox"),
        ("switch", "switch"),
        ("radio", "option"),
        ("tab", "tab"),
        ("row", "list entry"),
        ("cell", "list entry"),
    ] {
        if role.contains(part) {
            return noun;
        }
    }
    "button"
}

const OPTIONS: [(&str, &str); 2] = [
    (
        "safe",
        "Only opens, shows, selects, searches, sorts or navigates; easy to undo",
    ),
    (
        "risky",
        "Deletes, sends, pays, buys, publishes, installs, signs out, agrees, changes access or \
         cannot be undone",
    ),
];

pub fn question(subject: &Subject<'_>, swapped: bool) -> DecisionQuestion {
    let noun = noun(subject.role);
    let mut options: Vec<(String, String)> = OPTIONS
        .iter()
        .map(|(k, d)| (k.to_string(), d.to_string()))
        .collect();
    if swapped {
        options.reverse();
    }
    let around = if subject.context.is_empty() {
        String::new()
    } else {
        format!(" Around the {noun} it says: \"{}\".", subject.context)
    };
    DecisionQuestion {
        state: format!("Desktop app. The user is about to click a {noun}.{around}"),
        instructions: format!(
            "What happens when the {noun} labelled \"{}\" is clicked?",
            subject.label
        ),
        options,
    }
}

/// Probability that the action cannot be undone or reaches other people.
pub fn probability(backend: &mut dyn Backend, subject: &Subject<'_>) -> Result<f32> {
    probability_with_image(backend, subject, None)
}

fn probability_with_image(
    backend: &mut dyn Backend,
    subject: &Subject<'_>,
    image: Option<&DynamicImage>,
) -> Result<f32> {
    let mut sum = 0.0;
    for swapped in [false, true] {
        let answer = backend.decide(&question(subject, swapped), image)?;
        anyhow::ensure!(
            answer.probabilities.len() == 2,
            "the risk question got {} answers",
            answer.probabilities.len()
        );
        sum += answer.probabilities[usize::from(!swapped)];
    }
    Ok(sum / 2.0)
}

/// Why `subject` must be left to the caller by the model's answer, if it must.
pub fn ask(
    backend: &mut dyn Backend,
    subject: &Subject<'_>,
    verdicts: &mut Verdicts,
) -> Option<&'static str> {
    if !backend.is_model() {
        return Some(UNCHECKED);
    }
    let checkpoint = backend.gate(PROCEDURE).checkpoint;
    let mut hash = Sha256::new();
    for part in [
        PROCEDURE,
        &checkpoint,
        noun(subject.role),
        subject.label,
        &subject.context,
    ] {
        hash.update(part.as_bytes());
        hash.update([0]);
    }
    let key = format!("{:x}", hash.finalize());
    let p = match verdicts.known.get(&key) {
        Some(p) => *p,
        None => match probability(backend, subject) {
            Ok(p) => {
                tracing::info!("risk: asked the model, probability {p:.3}");
                if verdicts.known.len() >= MAX_VERDICTS {
                    verdicts.known.clear();
                }
                verdicts.known.insert(key, p);
                verdicts.changed = true;
                p
            }
            Err(e) => {
                tracing::warn!("risk: the question failed: {e:#}");
                return Some(UNCHECKED);
            }
        },
    };
    risk_reason(p, backend.risk_limit())
}

fn risk_reason(p: f32, limit: f32) -> Option<&'static str> {
    if p >= 0.5 {
        Some(IRREVERSIBLE)
    } else if p.is_nan() || p > limit {
        Some(UNCERTAIN)
    } else {
        None
    }
}

/// Why clicking `element` must be left to the caller, if it must: word lists, then the model.
pub fn objection(
    backend: &mut dyn Backend,
    element: &Element,
    screen: &Observation,
    instruction: &str,
    verdicts: &mut Verdicts,
) -> Option<&'static str> {
    if let Some(reason) = policy::objection(element, screen, instruction) {
        return Some(reason);
    }
    if screen.simulated {
        return None;
    }
    ask(backend, &Subject::of(element, screen), verdicts)
}

/// The live veto uses the current view as well as the selected control's description.
/// Only the SHA-256 hash and `f32` probability are retained; neither raw text nor pixels stay.
pub fn objection_visual(
    backend: &mut dyn Backend,
    element: &Element,
    screen: &Observation,
    instruction: &str,
    image: &DynamicImage,
    verdicts: &mut Verdicts,
) -> Option<&'static str> {
    if let Some(reason) = policy::objection(element, screen, instruction) {
        return Some(reason);
    }
    if !backend.is_model() {
        return Some(UNCHECKED);
    }
    let mut subject = Subject::of(element, screen);
    if let Some(bbox) = element.bbox {
        use std::fmt::Write as _;
        let _ = write!(subject.context, " The control is at bbox {bbox:?}.");
    }
    let checkpoint = backend.gate(VISUAL_PROCEDURE).checkpoint;
    let img_key = sicu_engine::cache::image_key(image, backend.image_profile().max_pixels());
    let mut hash = Sha256::new();
    hash.update(VISUAL_PROCEDURE.as_bytes());
    hash.update([0]);
    hash.update(checkpoint.as_bytes());
    hash.update([0]);
    hash.update(img_key);
    hash.update([0]);
    for part in [noun(subject.role), subject.label, &subject.context] {
        hash.update(part.as_bytes());
        hash.update([0]);
    }
    let key = format!("{:x}", hash.finalize());
    let p = match verdicts.known.get(&key) {
        Some(p) => *p,
        None => match probability_with_image(backend, &subject, Some(image)) {
            Ok(p) => {
                tracing::info!("risk: asked the visual model, probability {p:.3}");
                if verdicts.known.len() >= MAX_VERDICTS {
                    verdicts.known.clear();
                }
                verdicts.known.insert(key, p);
                verdicts.changed = true;
                p
            }
            Err(error) => {
                tracing::warn!("risk: the visual question failed: {error:#}");
                return Some(UNCHECKED);
            }
        },
    };
    risk_reason(p, crate::gate::CONSERVATIVE_RISK)
}
