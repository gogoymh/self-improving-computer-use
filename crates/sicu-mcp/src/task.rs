//! `cu_run_task`: observe, decide, act, verify, until done or until the caller is needed.

use crate::backend::Backend;
use crate::decide::{Candidate, Decision, Verify};
use crate::driver::{usable, Action, Driver, Element, Observation};
use crate::experience::Experience;
use crate::gate::Gate;
use crate::judge::{self, Judge};
use crate::policy;
use crate::risk;
use anyhow::Result;
use base64::Engine as _;
use image::DynamicImage;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

pub const MAX_STEPS: usize = 50;
pub const MAX_SECONDS: u64 = 600;
const DRIVER_TIMEOUT: Duration = Duration::from_secs(15);
const DONE: &str = "task_done";

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Step {
    pub instruction: String,
    pub(crate) action: Option<crate::coordinate::Input>,
    pub(crate) capture_id: Option<String>,
    pub(crate) target: Option<crate::coordinate::Target>,
    /// Text the screen must show after the action.
    #[serde(default)]
    pub expect: Option<String>,
}

impl Step {
    pub(crate) fn normalized_expect(&self) -> Option<&str> {
        self.expect.as_deref().filter(|s| !s.trim().is_empty())
    }

    pub(crate) fn has_orphan_geometry(&self) -> bool {
        self.action.is_none() && (self.target.is_some() || self.capture_id.is_some())
    }
}

#[derive(Clone, Deserialize)]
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
    /// Zoom verification of element choices; default: shortlist when a screenshot has boxes.
    #[serde(default)]
    pub verify: Option<Verify>,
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
    /// `completed`, `completed_unverified` or `handed_back`.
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
    #[serde(skip)]
    pub(crate) verified_clicks: Vec<VerifiedClick>,
}

#[derive(Debug, Clone)]
pub(crate) struct VerifiedClick {
    pub decision: usize,
    pub choice: usize,
    pub visual: crate::trace::VisualInput,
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

/// Decode a screenshot within the size limits; see `sicu_core::screen`.
pub fn open_image(path: &Path) -> Result<image::DynamicImage> {
    sicu_core::screen::open_screenshot(path)
}

pub use sicu_core::screen::image_limits;

/// How long to keep looking after an action before calling the screen unchanged.
const SETTLE: Duration = Duration::from_millis(1_000);

struct Loop<'a> {
    backend: &'a mut dyn Backend,
    driver: &'a mut dyn Driver,
    task: &'a Task,
    cancel: &'a AtomicBool,
    on_decision: &'a mut OnDecision<'a>,
    memory: Option<&'a mut Experience>,
    verdicts: &'a mut risk::Verdicts,
    collect_visual: bool,
    deadline: Instant,
    executed: Vec<Executed>,
    next_step: usize,
    forward_passes: usize,
    input_tokens: usize,
    /// An `expect` became true because of an action.
    confirmed: bool,
    decisions: usize,
    verified_clicks: Vec<VerifiedClick>,
}

/// A clock is not a change of the screen. A number without a colon stays: it can be a badge.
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
            if token.contains(':') {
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
        Ok(self.look(false)?.0)
    }

    /// Decode the pixels before another observation can overwrite the driver's snapshot.
    fn look(
        &mut self,
        visual: bool,
    ) -> Result<(Observation, crate::driver::Dropped, Option<DynamicImage>), Stop> {
        let timeout = self.remaining()?;
        let raw = if visual {
            self.driver.observe_visual(timeout)
        } else {
            self.driver.observe(timeout)
        };
        let mut raw = raw.map_err(|e| Stop::because("driver_error", format!("{e:#}")))?;
        raw.sensitive |= policy::is_private_screen(&raw);
        if !self.collect_visual
            || (!raw.learning_regions.is_empty()
                && (private_observation(&raw)
                    || raw.elements.iter().any(|e| {
                        [
                            Some(e.label.as_str()),
                            e.value.as_deref(),
                            e.help.as_deref(),
                        ]
                        .into_iter()
                        .flatten()
                        .any(|text| {
                            crate::trace::mask(text) != text || policy::is_private_text(text)
                        })
                    })))
        {
            raw.learning_regions.clear();
        }
        let path = raw.image_path.take();
        let encoded = raw.image_base64.take();
        let image = if visual && !raw.sensitive && !raw.simulated {
            let load = || -> Result<DynamicImage> {
                match (encoded, path) {
                    (Some(encoded), None) => {
                        let bytes = base64::engine::general_purpose::STANDARD.decode(encoded)?;
                        sicu_core::screen::decode_screenshot(&bytes)
                    }
                    (None, Some(path)) => open_image(&path),
                    (None, None) => {
                        anyhow::bail!("the driver returned no image with this observation")
                    }
                    _ => anyhow::bail!("the observation returned two images"),
                }
            };
            Some(load().map_err(|e| Stop::because("image_unavailable", format!("{e:#}")))?)
        } else {
            None
        };
        let (screen, dropped) = usable(raw);
        Ok((screen, dropped, image))
    }

    fn input_for(&self, element: &Element) -> Option<&String> {
        let inputs = &self.task.inputs;
        inputs
            .get(&element.id)
            .or_else(|| inputs.get(&element.label))
    }

    fn note(
        &mut self,
        screen: &Observation,
        instruction: &str,
        label: &str,
        decision: &Decision,
        objection: Option<&str>,
    ) {
        (self.on_decision)(screen, instruction, label, decision, objection);
        self.decisions += 1;
    }

    fn remembered(&mut self, screen: &Observation, instruction: &str) -> Option<Element> {
        let element = self
            .memory
            .as_ref()
            .and_then(|m| m.recall(screen, instruction))?
            .clone();
        if let Some(reason) =
            risk::objection(self.backend, &element, screen, instruction, self.verdicts)
        {
            tracing::info!("experience: replay refused ({reason})");
            return None;
        }
        tracing::info!("experience: replay without the model");
        Some(element)
    }

    fn forget(&mut self, screen: &Observation, instruction: &str) {
        if let Some(memory) = self.memory.as_mut() {
            memory.forget(screen, instruction);
        }
    }

    /// Choose the element for `instruction`; `None` means the model says the goal is reached.
    fn choose(
        &mut self,
        screen: &Observation,
        instruction: &str,
        may_finish: bool,
        image: Option<&DynamicImage>,
    ) -> Result<Option<(Element, f32, f32)>, Stop> {
        if policy::is_private_screen(screen) {
            return Err(Stop::new("sensitive_screen"));
        }
        if screen.elements.is_empty() {
            return Err(Stop::new("no_elements"));
        }
        if let Some(element) = screen
            .simulated
            .then(|| self.remembered(screen, instruction))
            .flatten()
        {
            let decision = Decision {
                probabilities: vec![1.0],
                ranking: vec![0],
                verify: Some(Verify::Text),
                procedure: "experience".into(),
                gate: Gate::legacy("experience"),
                ..Decision::default()
            };
            self.note(screen, instruction, &element.label, &decision, None);
            return Ok(Some((element, 1.0, 1.0)));
        }
        let mut candidates: Vec<Candidate> = screen.elements.iter().map(Candidate::from).collect();
        if may_finish {
            candidates.push(Candidate {
                id: DONE.into(),
                label: "Nothing more to do, the goal is already reached".into(),
                bbox: None,
            });
        }
        let nothing = may_finish.then_some(candidates.len() - 1);
        let engine_error = |e: anyhow::Error| Stop::because("engine_error", format!("{e:#}"));
        let request = Judge {
            state: &screen.state,
            instruction,
            candidates: &candidates,
            mark: true,
            rotations: self.task.rotations,
            verify: self.task.verify,
            nothing,
        };
        let judged = match image {
            Some(image) => judge::judge_visual(self.backend, &request, image, self.cancel),
            None => judge::judge(self.backend, &request, &mut || Ok(None), self.cancel),
        };
        self.remaining()?;
        let judged = judged.map_err(engine_error)?;
        self.forward_passes += judged.decision.forward_passes;
        self.input_tokens += judged.decision.input_tokens;

        let best = judged.decision.best();
        let element = screen.elements.get(best).cloned();
        let objection = judged
            .reason
            .or_else(|| {
                element.as_ref().and_then(|e| match image {
                    Some(image) => risk::objection_visual(
                        self.backend,
                        e,
                        screen,
                        instruction,
                        image,
                        self.verdicts,
                    ),
                    None => policy::objection(e, screen, instruction),
                })
            })
            .or_else(|| {
                let e = element.as_ref()?;
                (e.accepts_text() && self.input_for(e).is_none()).then_some("needs_input")
            });
        let label = candidates[best].label.clone();
        self.note(screen, instruction, &label, &judged.decision, objection);
        let (probability, margin) = (judged.decision.top1(), judged.decision.margin());
        if let Some(reason) = objection {
            return Err(Stop {
                proposal: Some(Proposal {
                    target: candidates[best].id.clone(),
                    label,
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
        let (mut screen, dropped, mut image) = self.look(true)?;
        if screen.elements.is_empty() {
            return Err(Stop::because("no_elements", dropped.to_string()));
        }
        loop {
            let step = self.task.steps.get(self.next_step);
            if planned && step.is_none() {
                return Ok(());
            }
            if self.executed.len() >= self.task.max_steps {
                return Err(Stop::new("step_limit"));
            }
            let instruction = step.map_or(&self.task.goal, |s| &s.instruction).clone();
            let expect = step.and_then(|s| s.normalized_expect().map(str::to_string));

            let Some((mut element, probability, margin)) =
                self.choose(&screen, &instruction, !planned, image.as_ref())?
            else {
                return Ok(());
            };
            // The same choice on the same screen again: the task goes round in circles.
            let place = format!("{} {}", calm(&screen.state), calm(&element.label));
            let visits = seen.entry(place).or_default();
            *visits += 1;
            if *visits > 2 {
                self.forget(&screen, &instruction);
                return Err(Stop::new("loop_detected"));
            }

            // Compare the image and the entire actionable observation before using its handles.
            let (now, dropped_now, now_image) = self.look(true)?;
            if now.sensitive {
                return Err(Stop::new("sensitive_screen"));
            }
            if now.elements.is_empty() {
                return Err(Stop::because("no_elements", dropped_now.to_string()));
            }
            if !screen.simulated && (screen != now || image != now_image) {
                return Err(Stop::new("screen_changed"));
            }
            match relocate(&element, &now) {
                Some(same) => element = same,
                None => {
                    screen = now;
                    image = now_image;
                    continue;
                }
            }
            let (kind, action) = match self.input_for(&element) {
                Some(text) if element.accepts_text() => {
                    if refused_text(now.app.as_deref(), &element, text) {
                        return Err(Stop::because(
                            "unsafe_text",
                            "a line break or control character would submit or clear this field",
                        ));
                    }
                    (
                        "type",
                        Action::Type {
                            target: element.id.clone(),
                            text: text.clone(),
                        },
                    )
                }
                _ => (
                    "click",
                    Action::Click {
                        target: element.id.clone(),
                    },
                ),
            };
            let before = now;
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

            let after = self.settle(&before)?;
            let fresh = expect
                .as_ref()
                .is_some_and(|text| shows(&after, text) && !shows(&before, text));
            if let Some(text) = &expect {
                if !fresh && !shows(&after, text) {
                    self.forget(&before, &instruction);
                    return Err(Stop::because(
                        "expectation_failed",
                        format!("the screen does not show '{text}'"),
                    ));
                }
            }
            if !fresh && !changed(&before, &after) {
                self.forget(&before, &instruction);
                return Err(Stop::new("no_screen_change"));
            }
            if fresh {
                self.confirmed = true;
            }
            if fresh && !private_observation(&before) && !private_observation(&after) {
                if self.collect_visual && kind == "click" && planned {
                    if let Some((choice, visual)) = image.as_ref().and_then(|image| {
                        let choice = screen.elements.iter().position(|e| e.id == element.id)?;
                        let visual = crate::learning::prepare_visual(&screen, image, choice)?;
                        Some((choice, visual))
                    }) {
                        self.verified_clicks.push(VerifiedClick {
                            decision: self.decisions - 1,
                            choice,
                            visual,
                        });
                    }
                }
                if before.simulated {
                    if let Some(memory) = self.memory.as_mut() {
                        memory.remember(&before, &instruction, &element);
                    }
                }
            }
            if planned {
                self.next_step += 1;
                if self.next_step == self.task.steps.len() {
                    return Ok(());
                }
            }
            if after.simulated {
                screen = after;
                image = None;
            } else {
                (screen, _, image) = self.look(true)?;
            }
        }
    }

    /// Look again until the action shows, or for [`SETTLE`].
    fn settle(&mut self, before: &Observation) -> Result<Observation, Stop> {
        let limit = Instant::now() + SETTLE;
        let mut last = self.observe()?;
        while !changed(before, &last) && Instant::now() < limit {
            std::thread::sleep(Duration::from_millis(40));
            self.remaining()?;
            last = self.observe()?;
        }
        Ok(last)
    }
}

pub(crate) struct ElementStepSuccess {
    pub action: &'static str,
    pub target: String,
    pub label: String,
    pub probability: f32,
    pub margin: f32,
    pub verification: &'static str,
    pub forward_passes: usize,
    pub input_tokens: usize,
}

pub(crate) struct ElementStepStop {
    pub reason: &'static str,
    pub detail: Option<String>,
    pub proposal: Option<Proposal>,
    pub executed: Option<Executed>,
    pub unknown_dispatch: bool,
    pub forward_passes: usize,
    pub input_tokens: usize,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_single_element_step<'a>(
    backend: &'a mut dyn Backend,
    driver: &'a mut dyn Driver,
    task: &'a Task,
    step: &'a Step,
    step_number: usize,
    deadline: Instant,
    cancel: &'a AtomicBool,
    verdicts: &'a mut risk::Verdicts,
    seen: &mut HashMap<String, usize>,
    on_decision: &'a mut OnDecision<'a>,
) -> std::result::Result<ElementStepSuccess, ElementStepStop> {
    let mut runner = Loop {
        backend,
        driver,
        task,
        cancel,
        on_decision,
        memory: None,
        verdicts,
        collect_visual: false,
        deadline,
        executed: Vec::new(),
        next_step: 0,
        forward_passes: 0,
        input_tokens: 0,
        confirmed: false,
        decisions: 0,
        verified_clicks: Vec::new(),
    };
    let to_stop = |s: Stop,
                   runner: &Loop<'_>,
                   executed: Option<Executed>,
                   unknown_dispatch: bool| ElementStepStop {
        reason: s.reason,
        detail: s.detail,
        proposal: s.proposal,
        executed,
        unknown_dispatch,
        forward_passes: runner.forward_passes,
        input_tokens: runner.input_tokens,
    };
    let (mut screen, dropped, mut image) = match runner.look(true) {
        Ok(found) => found,
        Err(s) => return Err(to_stop(s, &runner, None, false)),
    };
    if screen.elements.is_empty() {
        return Err(to_stop(
            Stop::because("no_elements", dropped.to_string()),
            &runner,
            None,
            false,
        ));
    }
    let instruction = &step.instruction;
    let expect = step.normalized_expect();
    loop {
        let chosen = match runner.choose(&screen, instruction, false, image.as_ref()) {
            Ok(Some(chosen)) => chosen,
            Ok(None) => {
                return Err(to_stop(Stop::new("no_elements"), &runner, None, false));
            }
            Err(s) => return Err(to_stop(s, &runner, None, false)),
        };
        let (mut element, probability, margin) = chosen;
        let place = format!("{} {}", calm(&screen.state), calm(&element.label));
        let visits = seen.entry(place).or_default();
        *visits += 1;
        if *visits > 2 {
            return Err(to_stop(Stop::new("loop_detected"), &runner, None, false));
        }
        let (now, dropped_now, now_image) = match runner.look(true) {
            Ok(found) => found,
            Err(s) => return Err(to_stop(s, &runner, None, false)),
        };
        if now.sensitive {
            return Err(to_stop(Stop::new("sensitive_screen"), &runner, None, false));
        }
        if now.elements.is_empty() {
            return Err(to_stop(
                Stop::because("no_elements", dropped_now.to_string()),
                &runner,
                None,
                false,
            ));
        }
        if !screen.simulated && (screen != now || image != now_image) {
            return Err(to_stop(Stop::new("screen_changed"), &runner, None, false));
        }
        match relocate(&element, &now) {
            Some(same) => element = same,
            None => {
                screen = now;
                image = now_image;
                continue;
            }
        }
        let (kind, action) = match runner.input_for(&element) {
            Some(text) if element.accepts_text() => {
                if refused_text(now.app.as_deref(), &element, text) {
                    return Err(to_stop(
                        Stop::because(
                            "unsafe_text",
                            "a line break or control character would submit or clear this field",
                        ),
                        &runner,
                        None,
                        false,
                    ));
                }
                (
                    "type",
                    Action::Type {
                        target: element.id.clone(),
                        text: text.clone(),
                    },
                )
            }
            _ => (
                "click",
                Action::Click {
                    target: element.id.clone(),
                },
            ),
        };
        let before = now;
        let timeout = match runner.remaining() {
            Ok(t) => t,
            Err(s) => return Err(to_stop(s, &runner, None, false)),
        };
        if let Err(e) = runner.driver.act(&action, timeout) {
            return Err(to_stop(
                Stop::because("driver_error", format!("{e:#}")),
                &runner,
                None,
                true,
            ));
        }
        let done = Executed {
            step: step_number,
            action: kind,
            target: element.id.clone(),
            label: element.label.clone(),
            probability,
            margin,
        };
        let after = match runner.settle(&before) {
            Ok(after) => after,
            Err(s) => return Err(to_stop(s, &runner, Some(done), false)),
        };
        let fresh = expect.is_some_and(|text| shows(&after, text) && !shows(&before, text));
        if let Some(text) = expect {
            if !fresh && !shows(&after, text) {
                return Err(to_stop(
                    Stop::because(
                        "expectation_failed",
                        format!("the screen does not show '{text}'"),
                    ),
                    &runner,
                    Some(done),
                    false,
                ));
            }
        }
        if !fresh && !changed(&before, &after) {
            return Err(to_stop(
                Stop::new("no_screen_change"),
                &runner,
                Some(done),
                false,
            ));
        }
        return Ok(ElementStepSuccess {
            action: kind,
            target: element.id,
            label: element.label,
            probability,
            margin,
            verification: if fresh { "matched" } else { "screen_changed" },
            forward_passes: runner.forward_passes,
            input_tokens: runner.input_tokens,
        });
    }
}

pub fn run_task<'a>(
    backend: &'a mut dyn Backend,
    driver: &'a mut dyn Driver,
    task: &'a Task,
    cancel: &'a AtomicBool,
    on_decision: &'a mut OnDecision<'a>,
) -> Result<Outcome> {
    run_task_remembering(backend, driver, task, cancel, on_decision, None)
}

/// As [`run_task`], and read and write confirmed steps in `memory`.
pub fn run_task_remembering<'a>(
    backend: &'a mut dyn Backend,
    driver: &'a mut dyn Driver,
    task: &'a Task,
    cancel: &'a AtomicBool,
    on_decision: &'a mut OnDecision<'a>,
    memory: Option<&'a mut Experience>,
) -> Result<Outcome> {
    run_task_collecting(backend, driver, task, cancel, on_decision, memory, false)
}

pub(crate) fn run_task_collecting<'a>(
    backend: &'a mut dyn Backend,
    driver: &'a mut dyn Driver,
    task: &'a Task,
    cancel: &'a AtomicBool,
    on_decision: &'a mut OnDecision<'a>,
    memory: Option<&'a mut Experience>,
    collect_visual: bool,
) -> Result<Outcome> {
    let mut verdicts = risk::Verdicts::default();
    run_task_with_verdicts(
        backend,
        driver,
        task,
        cancel,
        on_decision,
        memory,
        &mut verdicts,
        collect_visual,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_task_with_verdicts<'a>(
    backend: &'a mut dyn Backend,
    driver: &'a mut dyn Driver,
    task: &'a Task,
    cancel: &'a AtomicBool,
    on_decision: &'a mut OnDecision<'a>,
    memory: Option<&'a mut Experience>,
    verdicts: &'a mut risk::Verdicts,
    collect_visual: bool,
) -> Result<Outcome> {
    validate(task)?;
    anyhow::ensure!(
        !task.steps.iter().any(|step| step.action.is_some()
            || step.capture_id.is_some()
            || step.target.is_some()),
        "coordinate steps require the MCP coordinate runner"
    );
    let start = Instant::now();
    let mut run = Loop {
        backend,
        driver,
        task,
        cancel,
        on_decision,
        memory,
        verdicts,
        collect_visual,
        deadline: start + Duration::from_secs(task.max_seconds),
        executed: Vec::new(),
        next_step: 0,
        forward_passes: 0,
        input_tokens: 0,
        confirmed: false,
        decisions: 0,
        verified_clicks: Vec::new(),
    };
    let stop = run.run().err();
    let (reason, detail, proposal) = match stop {
        Some(s) => (Some(s.reason), s.detail, s.proposal),
        None => (None, None, None),
    };
    Ok(Outcome {
        status: if reason.is_some() {
            "handed_back"
        } else if run.confirmed {
            "completed"
        } else {
            "completed_unverified"
        },
        reason,
        detail,
        executed: run.executed,
        proposal,
        next_step: run.next_step,
        forward_passes: run.forward_passes,
        input_tokens: run.input_tokens,
        elapsed_ms: start.elapsed().as_secs_f64() * 1e3,
        verified_clicks: run.verified_clicks,
    })
}

pub(crate) fn validate(task: &Task) -> Result<()> {
    anyhow::ensure!(!task.goal.trim().is_empty(), "goal is empty");
    anyhow::ensure!(
        (1..=MAX_STEPS).contains(&task.max_steps),
        "max_steps must be between 1 and {MAX_STEPS}"
    );
    anyhow::ensure!(
        (1..=MAX_SECONDS).contains(&task.max_seconds),
        "max_seconds must be between 1 and {MAX_SECONDS}"
    );
    Ok(())
}

pub(crate) fn private_observation(screen: &Observation) -> bool {
    policy::is_private_screen(screen)
        || policy::is_private_text(&screen.state)
        || screen
            .dialog
            .as_deref()
            .is_some_and(policy::is_private_text)
        || screen.elements.iter().any(|e| {
            policy::is_private_text(&e.label)
                || e.value.as_deref().is_some_and(policy::is_private_text)
        })
}

/// The same control after a refresh: the same id and name, or the only control of that name.
fn relocate(wanted: &Element, screen: &Observation) -> Option<Element> {
    let same = |e: &Element| calm(&e.label) == calm(&wanted.label) && e.role == wanted.role;
    if let Some(kept) = screen
        .elements
        .iter()
        .find(|e| e.id == wanted.id && same(e))
    {
        return Some(kept.clone());
    }
    let hits: Vec<&Element> = screen.elements.iter().filter(|e| same(e)).collect();
    (hits.len() == 1).then(|| hits[0].clone())
}

/// Whether `text` is on the screen. Page text matches as a phrase. A control matches only when its
/// whole label is that text, so "Open report" does not already show "Report".
pub(crate) fn shows(screen: &Observation, text: &str) -> bool {
    let wanted = text.to_lowercase();
    let phrase = |s: &str| s.to_lowercase().contains(&wanted);
    phrase(&screen.state)
        || screen.dialog.as_deref().is_some_and(phrase)
        || screen
            .elements
            .iter()
            .any(|e| e.label.to_lowercase() == wanted || e.value.as_deref().is_some_and(phrase))
}

/// What counts as the screen having changed. A clock token (digits and a colon) does not.
pub(crate) fn changed(before: &Observation, after: &Observation) -> bool {
    fn body(screen: &Observation) -> String {
        let mut rows: Vec<String> = screen
            .elements
            .iter()
            .map(|e| {
                format!(
                    "{}|{}|{}|{}|{}",
                    e.role,
                    calm(&e.label),
                    calm(e.value.as_deref().unwrap_or("")),
                    u8::from(e.enabled),
                    e.checked
                        .map(|c| u8::from(c).to_string())
                        .unwrap_or_default()
                )
            })
            .collect();
        rows.sort();
        format!(
            "{}\n{}\n{}",
            calm(&screen.state),
            calm(screen.dialog.as_deref().unwrap_or("")),
            rows.join("\n")
        )
    }
    body(before) != body(after)
}

/// A line break submits a single-line field and a terminal. Other control characters are never
/// typed: an escape sequence can clear the screen.
fn refused_text(app: Option<&str>, element: &Element, text: &str) -> bool {
    let terminal = app.is_some_and(|name| name.eq_ignore_ascii_case("terminal"));
    let line_break = |c: char| matches!(c, '\n' | '\r' | '\u{2028}' | '\u{2029}' | '\u{0085}');
    text.chars().any(|c| {
        if line_break(c) {
            return terminal || !element.is_multiline();
        }
        c.is_control() && c != '\t'
    })
}
