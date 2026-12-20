//! Steps that were confirmed once, replayed when the same screen comes back.
//!
//! A step is kept only after `expect` became true because of the action. The next time the same
//! app shows the same elements and the same instruction, the target is used without the model.
//! The risk check and the look right before the action still run. A failure deletes the memory.
//! Memories live in the state directory, masked like traces, and expire after 30 days.

use crate::driver::{Element, Observation};
use crate::state::StateDir;
use crate::trace::mask;
use anyhow::Result;
use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};

const FILE: &str = "experience.json";
const TTL_DAYS: i64 = 30;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Lesson {
    app: String,
    structure: String,
    instruction: String,
    label: String,
    role: String,
    at_utc: DateTime<Utc>,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct Book {
    lessons: Vec<Lesson>,
}

/// Confirmed steps of one state directory.
#[derive(Debug, Default)]
pub struct Experience {
    lessons: Vec<Lesson>,
    dirty: bool,
}

/// Times and ticking counters are not part of what a screen is.
fn calm(text: &str) -> String {
    let mut out = String::new();
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if chars[i].is_ascii_digit() {
            let start = i;
            while i < chars.len() && (chars[i].is_ascii_digit() || chars[i] == ':') {
                i += 1;
            }
            let token: String = chars[start..i].iter().collect();
            if token.contains(':') && token.chars().any(|c| c.is_ascii_digit()) {
                continue;
            }
            out.push_str(&token);
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// What the screen offers, apart from ids and clocks: the same window comes back with new ids.
pub fn structure(screen: &Observation) -> String {
    let mut parts: Vec<String> = screen
        .elements
        .iter()
        .map(|e| format!("{}:{}", mask(&e.role), mask(&calm(&e.label))))
        .collect();
    parts.sort();
    parts.join("\n")
}

fn app_of(screen: &Observation) -> String {
    screen.app.as_deref().map(mask).unwrap_or_default()
}

impl Experience {
    pub fn load(state: &StateDir) -> Result<Self> {
        let path = state.file(FILE)?;
        let lessons = if path.exists() {
            let text = std::fs::read_to_string(&path)?;
            let book: Book = serde_json::from_str(&text).unwrap_or_default();
            let cutoff = Utc::now() - Duration::days(TTL_DAYS);
            book.lessons
                .into_iter()
                .filter(|l| l.at_utc >= cutoff)
                .collect()
        } else {
            Vec::new()
        };
        Ok(Self {
            lessons,
            dirty: false,
        })
    }

    pub fn save(&mut self, state: &StateDir) -> Result<()> {
        if !self.dirty {
            return Ok(());
        }
        let bytes = serde_json::to_vec(&Book {
            lessons: self.lessons.clone(),
        })?;
        let _lock = state.lock()?;
        state.replace(FILE, &bytes)?;
        self.dirty = false;
        Ok(())
    }

    /// The element to use without the model, when this exact screen and instruction worked before.
    pub fn recall<'a>(&self, screen: &'a Observation, instruction: &str) -> Option<&'a Element> {
        let app = app_of(screen);
        let structure = structure(screen);
        let instruction = mask(instruction);
        let lesson = self
            .lessons
            .iter()
            .find(|l| l.app == app && l.structure == structure && l.instruction == instruction)?;
        let hits: Vec<&Element> = screen
            .elements
            .iter()
            .filter(|e| mask(&e.label) == lesson.label && e.role == lesson.role)
            .collect();
        (hits.len() == 1).then(|| hits[0])
    }

    pub fn remember(&mut self, screen: &Observation, instruction: &str, element: &Element) {
        if crate::policy::is_private_screen(screen)
            || policy_private(&screen.state)
            || screen.dialog.as_deref().is_some_and(policy_private)
            || screen.app.as_deref().is_some_and(policy_private)
            || screen.window.as_deref().is_some_and(policy_private)
            || screen.elements.iter().any(|e| {
                e.sensitive
                    || policy_private(&e.label)
                    || e.value.as_deref().is_some_and(policy_private)
                    || e.help.as_deref().is_some_and(policy_private)
            })
            || policy_private(instruction)
            || policy_private(&element.label)
            || element.value.as_deref().is_some_and(policy_private)
        {
            return;
        }
        let app = app_of(screen);
        let structure = structure(screen);
        let instruction = mask(instruction);
        let label = mask(&element.label);
        if policy_private(&instruction) || policy_private(&label) {
            return;
        }
        self.lessons.retain(|l| {
            !(l.app == app && l.structure == structure && l.instruction == instruction)
        });
        self.lessons.push(Lesson {
            app,
            structure,
            instruction,
            label,
            role: element.role.clone(),
            at_utc: Utc::now(),
        });
        self.dirty = true;
        tracing::info!("experience: kept a confirmed step");
    }

    pub fn forget(&mut self, screen: &Observation, instruction: &str) {
        let app = app_of(screen);
        let structure = structure(screen);
        let instruction = mask(instruction);
        let before = self.lessons.len();
        self.lessons.retain(|l| {
            !(l.app == app && l.structure == structure && l.instruction == instruction)
        });
        if self.lessons.len() != before {
            self.dirty = true;
            tracing::info!("experience: forgot a step after it failed");
        }
    }
}

fn policy_private(text: &str) -> bool {
    crate::policy::is_private_text(text)
}
