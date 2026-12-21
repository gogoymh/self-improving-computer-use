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

/// The screen, app and instruction a lesson is about.
type Key = (String, String, String);

impl Lesson {
    fn key(&self) -> Key {
        (
            self.app.clone(),
            self.structure.clone(),
            self.instruction.clone(),
        )
    }
}

/// What this session changed, replayed onto the record on disk when it is saved.
#[derive(Debug, Clone)]
enum Change {
    Keep(Lesson),
    Forget(Key, DateTime<Utc>),
}

/// Confirmed steps of one state directory.
#[derive(Debug, Default)]
pub struct Experience {
    lessons: Vec<Lesson>,
    changes: Vec<Change>,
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
        Ok(Self {
            lessons: read(state)?,
            changes: Vec::new(),
        })
    }

    /// Write this session's changes. Under the lock the record is read again and only what this
    /// session kept or forgot is replayed onto it, so steps that other sessions saved since this
    /// one loaded stay. For the same screen and instruction the later confirmation wins.
    pub fn save(&mut self, state: &StateDir) -> Result<()> {
        if self.changes.is_empty() {
            return Ok(());
        }
        let _lock = state.lock()?;
        let mut lessons = read(state)?;
        let ours = self.changes.len();
        for change in self.changes.drain(..) {
            match change {
                Change::Keep(lesson) => {
                    let key = lesson.key();
                    let newer = lessons
                        .iter()
                        .any(|l| l.key() == key && l.at_utc > lesson.at_utc);
                    if !newer {
                        lessons.retain(|l| l.key() != key);
                        lessons.push(lesson);
                    }
                }
                Change::Forget(key, at) => {
                    lessons.retain(|l| !(l.key() == key && l.at_utc <= at));
                }
            }
        }
        state.replace(
            FILE,
            &serde_json::to_vec(&Book {
                lessons: lessons.clone(),
            })?,
        )?;
        tracing::info!(
            changes = ours,
            lessons = lessons.len(),
            "experience: merged this session's changes into the saved record"
        );
        self.lessons = lessons;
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
        let lesson = Lesson {
            app,
            structure,
            instruction,
            label,
            role: element.role.clone(),
            at_utc: Utc::now(),
        };
        self.lessons.push(lesson.clone());
        self.changes.push(Change::Keep(lesson));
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
            self.changes
                .push(Change::Forget((app, structure, instruction), Utc::now()));
            tracing::info!("experience: forgot a step after it failed");
        }
    }
}

/// The unexpired lessons on disk.
fn read(state: &StateDir) -> Result<Vec<Lesson>> {
    let path = state.file(FILE)?;
    if !path.exists() {
        return Ok(Vec::new());
    }
    let text = std::fs::read_to_string(&path)?;
    let book: Book = serde_json::from_str(&text).unwrap_or_default();
    let cutoff = Utc::now() - Duration::days(TTL_DAYS);
    Ok(book
        .lessons
        .into_iter()
        .filter(|l| l.at_utc >= cutoff)
        .collect())
}

fn policy_private(text: &str) -> bool {
    crate::policy::is_private_text(text)
}
