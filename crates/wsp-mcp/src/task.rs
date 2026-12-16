//! `cu_run_task`: observe, decide, act, verify, until done or until the caller is needed.

use crate::backend::Backend;
use crate::decide::{decide, Candidate, Decision, Request};
use crate::driver::{Action, Driver, Element, Observation};
use crate::policy;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

pub const MAX_STEPS: usize = 50;
pub const MAX_SECONDS: u64 = 600;
const DRIVER_TIMEOUT: Duration = Duration::from_secs(15);
const DONE: &str = "task_done";

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Step {
    pub instruction: String,
    /// Text the screen must show after the action.
    #[serde(default)]
    pub expect: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Task {
    pub goal: String,
    /// One action each. Without steps the goal itself is asked again on every screen until the
    /// model is sure that it is reached.
    #[serde(default)]
    pub steps: Vec<Step>,
    /// Text to type, by element id or label.
    #[serde(default)]
    pub inputs: BTreeMap<String, String>,
    #[serde(default = "default_steps")]
    pub max_steps: usize,
    #[serde(default = "default_seconds")]
    pub max_seconds: u64,
    #[serde(default = "one")]
    pub rotations: usize,
    /// Run on the built-in simulated GUI even if the server has a driver.
    #[serde(default)]
    pub simulated: bool,
}

fn default_steps() -> usize {
    15
}

fn default_seconds() -> u64 {
    120
}

pub fn one() -> usize {
    1
}

#[derive(Debug, Clone, Serialize)]
pub struct Executed {
    pub step: usize,
    pub action: &'static str,
    pub target: String,
    pub label: String,
    pub probability: f32,
    pub margin: f32,
}

/// What the server would have done, for the caller to judge.
#[derive(Debug, Clone, Serialize)]
pub struct Proposal {
    pub target: String,
    pub label: String,
    pub probability: f32,
    pub margin: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct Outcome {
    /// `completed` or `handed_back`.
    pub status: &'static str,
    /// Why the task was handed back.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    pub executed: Vec<Executed>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub proposal: Option<Proposal>,
    /// Index of the plan step to continue with.
    pub next_step: usize,
    pub forward_passes: usize,
    pub input_tokens: usize,
    pub elapsed_ms: f64,
}

/// Called for every decision of the loop, with the screen it was made on.
pub type OnDecision<'a> = dyn FnMut(&Observation, &str, &str, &Decision, Option<&str>) + 'a;

struct Stop {
    reason: &'static str,
    detail: Option<String>,
    proposal: Option<Proposal>,
}

impl Stop {
    fn new(reason: &'static str) -> Self {
        Self {
            reason,
            detail: None,
            proposal: None,
        }
    }

    fn because(reason: &'static str, detail: impl std::fmt::Display) -> Self {
        Self {
            detail: Some(detail.to_string()),
            ..Self::new(reason)
        }
    }
}

pub fn open_image(path: &Path) -> Result<image::DynamicImage> {
    let mut reader = image::ImageReader::open(path)
        .with_context(|| format!("failed to open image {}", path.display()))?
        .with_guessed_format()?;
    reader.limits(image_limits());
    Ok(reader.decode()?)
}

/// Enough for any screenshot, too small for a decompression bomb.
pub fn image_limits() -> image::Limits {
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(16_384);
    limits.max_image_height = Some(16_384);
    limits.max_alloc = Some(1 << 30);
    limits
}

struct Loop<'a> {
    backend: &'a mut dyn Backend,
    driver: &'a mut dyn Driver,
    task: &'a Task,
    cancel: &'a AtomicBool,
    on_decision: &'a mut OnDecision<'a>,
    deadline: Instant,
    executed: Vec<Executed>,
    next_step: usize,
    forward_passes: usize,
    input_tokens: usize,
}

impl Loop<'_> {
    fn remaining(&self) -> Result<Duration, Stop> {
        if self.cancel.load(Ordering::Relaxed) {
            return Err(Stop::new("cancelled"));
        }
        let left = self.deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(Stop::new("time_limit"));
        }
        Ok(left.min(DRIVER_TIMEOUT))
    }

    fn observe(&mut self) -> Result<Observation, Stop> {
        let timeout = self.remaining()?;
        self.driver
            .observe(timeout)
            .map_err(|e| Stop::because("driver_error", format!("{e:#}")))
    }

    fn input_for(&self, element: &Element) -> Option<&String> {
        let inputs = &self.task.inputs;
        inputs
            .get(&element.id)
            .or_else(|| inputs.get(&element.label))
    }

    /// Choose the element for `instruction`; `None` means the model says the goal is reached.
    fn choose<'o>(
        &mut self,
        screen: &'o Observation,
        instruction: &str,
        may_finish: bool,
    ) -> Result<Option<(&'o Element, f32, f32)>, Stop> {
        if policy::is_private_screen(screen) {
            return Err(Stop::new("sensitive_screen"));
        }
        if screen.elements.is_empty() {
            return Err(Stop::new("no_elements"));
        }
        let mut candidates: Vec<Candidate> =
            screen.elements.iter().map(Element::candidate).collect();
        if may_finish {
            candidates.push(Candidate {
                id: DONE.into(),
                label: "Nothing more to do, the goal is already reached".into(),
                bbox: None,
            });
        }
        let engine_error = |e: anyhow::Error| Stop::because("engine_error", format!("{e:#}"));
        let image = match &screen.image_path {
            Some(path) => Some(open_image(path).map_err(engine_error)?),
            None => None,
        };
        let request = Request {
            state: &screen.state,
            instruction,
            candidates: &candidates,
            image: image.as_ref(),
            mark: true,
            rotations: self.task.rotations,
        };
        let decision = decide(self.backend, &request, self.cancel);
        self.remaining()?; // a cancelled or late decision is not an engine error
        let decision = decision.map_err(engine_error)?;
        self.forward_passes += decision.forward_passes;
        self.input_tokens += decision.input_tokens;

        let best = decision.best();
        let element = screen.elements.get(best);
        let objection = decision
            .doubt()
            .or_else(|| element.and_then(|e| policy::objection(e, screen, instruction)))
            .or_else(|| {
                let e = element?;
                (e.accepts_text() && self.input_for(e).is_none()).then_some("needs_input")
            });
        let label = &candidates[best].label;
        (self.on_decision)(screen, instruction, label, &decision, objection);
        let (probability, margin) = (decision.top1(), decision.margin());
        if let Some(reason) = objection {
            return Err(Stop {
                proposal: Some(Proposal {
                    target: candidates[best].id.clone(),
                    label: label.clone(),
                    probability,
                    margin,
                }),
                ..Stop::new(reason)
            });
        }
        Ok(element.map(|e| (e, probability, margin)))
    }

    fn run(&mut self) -> Result<(), Stop> {
        let planned = !self.task.steps.is_empty();
        let mut seen: HashMap<String, usize> = HashMap::new();
        let mut screen = self.observe()?;
        loop {
            let step = self.task.steps.get(self.next_step);
            if planned && step.is_none() {
                return Ok(());
            }
            if self.executed.len() >= self.task.max_steps {
                return Err(Stop::new("step_limit"));
            }
            let instruction = step.map_or(&self.task.goal, |s| &s.instruction).clone();
            let expect = step.and_then(|s| s.expect.clone());

            let Some((element, probability, margin)) =
                self.choose(&screen, &instruction, !planned)?
            else {
                return Ok(());
            };
            // The same choice on the same screen again: the task goes round in circles.
            let place = format!("{screen:?} {}", element.id);
            let visits = seen.entry(place).or_default();
            *visits += 1;
            if *visits > 2 {
                return Err(Stop::new("loop_detected"));
            }

            // The screen may have changed while the model was thinking.
            let now = self.observe()?;
            if now != screen {
                screen = now;
                continue;
            }
            let (kind, action) = match self.input_for(element) {
                Some(text) if element.accepts_text() => (
                    "type",
                    Action::Type {
                        target: element.id.clone(),
                        text: text.clone(),
                    },
                ),
                _ => (
                    "click",
                    Action::Click {
                        target: element.id.clone(),
                    },
                ),
            };
            let timeout = self.remaining()?;
            self.driver
                .act(&action, timeout)
                .map_err(|e| Stop::because("driver_error", format!("{e:#}")))?;
            self.executed.push(Executed {
                step: self.executed.len() + 1,
                action: kind,
                target: element.id.clone(),
                label: element.label.clone(),
                probability,
                margin,
            });

            let after = self.observe()?;
            if after == screen {
                return Err(Stop::new("no_screen_change"));
            }
            if let Some(text) = expect {
                let wanted = text.to_lowercase();
                let shown = after.state.to_lowercase().contains(&wanted)
                    || after
                        .elements
                        .iter()
                        .any(|e| e.label.to_lowercase().contains(&wanted));
                if !shown {
                    return Err(Stop::because(
                        "expectation_failed",
                        format!("the screen does not show '{text}'"),
                    ));
                }
            }
            if planned {
                self.next_step += 1;
            }
            screen = after;
        }
    }
}

pub fn run_task<'a>(
    backend: &'a mut dyn Backend,
    driver: &'a mut dyn Driver,
    task: &'a Task,
    cancel: &'a AtomicBool,
    on_decision: &'a mut OnDecision<'a>,
) -> Result<Outcome> {
    anyhow::ensure!(!task.goal.trim().is_empty(), "goal is empty");
    anyhow::ensure!(
        (1..=MAX_STEPS).contains(&task.max_steps),
        "max_steps must be between 1 and {MAX_STEPS}"
    );
    anyhow::ensure!(
        (1..=MAX_SECONDS).contains(&task.max_seconds),
        "max_seconds must be between 1 and {MAX_SECONDS}"
    );
    let start = Instant::now();
    let mut run = Loop {
        backend,
        driver,
        task,
        cancel,
        on_decision,
        deadline: start + Duration::from_secs(task.max_seconds),
        executed: Vec::new(),
        next_step: 0,
        forward_passes: 0,
        input_tokens: 0,
    };
    let stop = run.run().err();
    let (reason, detail, proposal) = match stop {
        Some(s) => (Some(s.reason), s.detail, s.proposal),
        None => (None, None, None),
    };
    Ok(Outcome {
        status: if reason.is_none() {
            "completed"
        } else {
            "handed_back"
        },
        reason,
        detail,
        executed: run.executed,
        proposal,
        next_step: run.next_step,
        forward_passes: run.forward_passes,
        input_tokens: run.input_tokens,
        elapsed_ms: start.elapsed().as_secs_f64() * 1e3,
    })
}
