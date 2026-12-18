//! Convert confirmed, masked clicks to text-only training questions.

use crate::{policy, trace::Trace};
use chrono::{DateTime, Utc};
use sha2::{Digest, Sha256};
use sicu_core::prompt::DecisionQuestion;
use sicu_tune::lora::LocalDecision;
use std::collections::{BTreeMap, HashSet};

pub(crate) const DEFAULT_MIN: usize = 50;
pub(crate) const MAX_BATCH: usize = 1000;

pub(crate) struct Example {
    pub key: String,
    pub at: DateTime<Utc>,
    pub input: LocalDecision,
}

fn question(trace: Trace) -> Option<Example> {
    let click = trace.verified_click?;
    let state = trace.state?;
    if trace.source != "cu_run_task"
        || click.driver != "external"
        || !trace.local
        || trace.reason.is_some()
        || !(2..=100).contains(&trace.options.len())
        || trace.candidates != trace.options.len()
        || trace.options.get(click.option_index)? != &trace.choice
        || trace.instruction.trim().is_empty()
    {
        return None;
    }
    let mut bytes = state.len() + trace.instruction.len();
    let mut labels = HashSet::new();
    for label in &trace.options {
        bytes += label.len();
        if !label.chars().any(char::is_alphanumeric)
            || !labels.insert(
                label
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
                    .to_lowercase(),
            )
        {
            return None;
        }
    }
    if bytes > 4096
        || [&state, &trace.instruction]
            .into_iter()
            .chain(&trace.options)
            .any(|s| policy::is_private_text(s) || crate::trace::mask(s) != *s)
    {
        return None;
    }
    let mut sorted: Vec<_> = trace.options.iter().collect();
    sorted.sort_unstable();
    let key = serde_json::to_vec(&(&state, &trace.instruction, sorted)).ok()?;
    Some(Example {
        key: format!("{:x}", Sha256::digest(key)),
        at: trace.at_utc,
        input: LocalDecision {
            question: DecisionQuestion {
                state,
                instructions: trace.instruction,
                options: trace
                    .options
                    .into_iter()
                    .map(|label| (label, String::new()))
                    .collect(),
            },
            answer: click.option_index,
        },
    })
}

/// Keep the first copy even if a later run sees the same options in a different order.
pub(crate) fn pending(
    traces: Vec<Trace>,
    consumed: &BTreeMap<String, DateTime<Utc>>,
) -> Vec<Example> {
    let mut seen: BTreeMap<String, Option<Example>> = BTreeMap::new();
    for example in traces.into_iter().filter_map(question) {
        if consumed.contains_key(&example.key) {
            continue;
        }
        let entry = seen.entry(example.key.clone());
        use std::collections::btree_map::Entry;
        match entry {
            Entry::Vacant(slot) => {
                slot.insert(Some(example));
            }
            Entry::Occupied(mut slot) => {
                let selected = &example.input.question.options[example.input.answer].0;
                if slot.get().as_ref().is_some_and(|prev| {
                    &prev.input.question.options[prev.input.answer].0 != selected
                }) {
                    slot.insert(None);
                }
            }
        }
    }
    let mut rows: Vec<_> = seen.into_values().flatten().collect();
    rows.sort_by_key(|row| row.at);
    rows
}
