//! Coordinate tasks use short-lived paired captures and never enter trace or learning storage.

use crate::backend::Backend;
use crate::decide::{Candidate, Decision, Verify};
use crate::driver::{CoordinateAction, CoordinateResult, Driver, Element, Observation};
use crate::judge::{self, Judge};
use crate::{locate, policy, risk, task};
use base64::Engine as _;
use image::DynamicImage;
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use sicu_core::gui::{desktop_point, CoordinateInput, Direction};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

const CAPTURE_AGE: Duration = Duration::from_secs(30);
const IO_TIMEOUT: Duration = Duration::from_secs(15);

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Target {
    pub point: Option<[f32; 2]>,
    pub bbox: Option<[f32; 4]>,
    /// The originating detector can veto execution.
    pub act: Option<bool>,
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Destination {
    pub instruction: String,
    pub target: Option<Target>,
}

#[derive(Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub(crate) enum Input {
    Click,
    DoubleClick,
    RightClick,
    Type { text: String },
    PressKey { key: String },
    Scroll { direction: Direction, amount: f32 },
    Drag { to: Destination },
}

pub(crate) struct CaptureLease {
    pub id: String,
    digest: [u8; 32],
    acquired: Instant,
}

struct View {
    screen: Observation,
    image: DynamicImage,
    bytes: Vec<u8>,
    acquired: Instant,
}

type Failure = &'static str;

fn observation_error(error: anyhow::Error) -> Failure {
    if let Some(reason) = error.downcast_ref::<crate::driver::Refused>() {
        return match reason.0.as_str() {
            "permission_denied" => "permission_denied",
            "unsupported" => "unsupported",
            "screen_changed" => "screen_changed",
            _ => "driver_refused",
        };
    }
    "driver_error"
}

impl View {
    fn read(driver: &mut dyn Driver, timeout: Duration) -> Result<Self, Failure> {
        let acquired = Instant::now();
        let mut screen = driver
            .observe_coordinates(timeout)
            .map_err(observation_error)?;
        if task::private_observation(&screen) {
            return Err("sensitive_screen");
        }
        let bytes = match (screen.image_base64.take(), screen.image_path.take()) {
            (Some(data), None) => base64::engine::general_purpose::STANDARD
                .decode(data)
                .map_err(|_| "image_unavailable")?,
            (None, Some(path)) => {
                // Share the screenshot size and decoding limits of the element path.
                let image = task::open_image(&path).map_err(|_| "image_unavailable")?;
                let mut png = std::io::Cursor::new(Vec::new());
                image
                    .write_to(&mut png, image::ImageFormat::Png)
                    .map_err(|_| "image_unavailable")?;
                png.into_inner()
            }
            _ => return Err("image_unavailable"),
        };
        let image =
            sicu_core::screen::decode_screenshot(&bytes).map_err(|_| "image_unavailable")?;
        if screen.surface_id.as_ref().is_none_or(String::is_empty)
            || !screen
                .capture_bounds
                .is_some_and(|bounds| desktop_point(bounds, [0.0; 2]).is_some())
        {
            return Err("capture_geometry_unavailable");
        }
        screen.learning_regions.clear();
        Ok(Self {
            screen,
            image,
            bytes,
            acquired,
        })
    }

    fn digest(&self) -> [u8; 32] {
        let mut hash = Sha256::new();
        hash.update(serde_json::to_vec(&self.screen).expect("observation is serializable"));
        hash.update(self.image.width().to_le_bytes());
        hash.update(self.image.height().to_le_bytes());
        hash.update(self.image.as_bytes());
        hash.finalize().into()
    }
}

pub(crate) fn capture(
    driver: &mut dyn Driver,
    id: String,
) -> Result<(CaptureLease, Value), Failure> {
    let view = View::read(driver, IO_TIMEOUT)?;
    let lease = CaptureLease {
        digest: view.digest(),
        acquired: view.acquired,
        id,
    };
    let response = json!({
        "capture_id": lease.id,
        "image_base64": base64::engine::general_purpose::STANDARD.encode(view.bytes),
    });
    Ok((lease, response))
}

fn geometry(target: &Target) -> Result<([f32; 2], [f32; 4]), Failure> {
    if target.act == Some(false) {
        return Err("act_false");
    }
    let valid = |v: &f32| (0.0..=1000.0).contains(v);
    match (target.point, target.bbox) {
        (point, Some([x1, y1, x2, y2]))
            if [x1, y1, x2, y2].iter().all(valid) && x1 < x2 && y1 < y2 =>
        {
            let point = point.unwrap_or([(x1 + x2) / 2.0, (y1 + y2) / 2.0]);
            if !(x1..=x2).contains(&point[0]) || !(y1..=y2).contains(&point[1]) {
                return Err("invalid_coordinate");
            }
            Ok((point, [x1, y1, x2, y2]))
        }
        (Some([x, y]), None) if [x, y].iter().all(valid) => Ok((
            [x, y],
            [
                (x - 15.0).max(0.0),
                (y - 15.0).max(0.0),
                (x + 15.0).min(1000.0),
                (y + 15.0).min(1000.0),
            ],
        )),
        _ => Err("invalid_coordinate"),
    }
}

fn contains([x1, y1, x2, y2]: [f32; 4], [x, y]: [f32; 2]) -> bool {
    (x1..=x2).contains(&x) && (y1..=y2).contains(&y)
}

fn validate_press_key(key: &str) -> Result<(), Failure> {
    if key.is_empty()
        || key.len() > 48
        || key
            .chars()
            .any(|c| c.is_control() || matches!(c, '\u{2028}' | '\u{2029}'))
    {
        return Err("invalid_input");
    }
    // A single printable non-control character (including a single space) is safe local typing.
    if key.chars().count() == 1 {
        return Ok(());
    }
    let trimmed = key.trim();
    if trimmed.is_empty() {
        return Err("invalid_input");
    }
    let lower = trimmed.to_lowercase();
    let (mods_str, raw_key) = if let Some(rest) = lower.strip_suffix("++") {
        if rest.is_empty() {
            return Err("invalid_input");
        }
        (rest, "+")
    } else if let Some((mods, k)) = lower.rsplit_once('+') {
        if mods.is_empty() || k.trim().is_empty() {
            return Err("invalid_input");
        }
        (mods, k.trim())
    } else {
        ("", lower.as_str())
    };
    let (mut command, mut control, mut option, mut shift) = (false, false, false, false);
    if !mods_str.is_empty() {
        for m in mods_str.split('+') {
            match m.trim() {
                "" => return Err("invalid_input"),
                "cmd" | "command" | "meta" | "super" | "win" => command = true,
                "ctrl" | "control" => control = true,
                "alt" | "option" | "opt" => option = true,
                "shift" => shift = true,
                _ => return Err("invalid_input"),
            }
        }
    }
    let normalized = match raw_key {
        "esc" | "escape" => "escape",
        "enter" | "return" => "return",
        "del" | "delete" | "backspace" => "delete",
        "tab" => "tab",
        "space" => "space",
        "up" | "arrowup" => "up",
        "down" | "arrowdown" => "down",
        "left" | "arrowleft" => "left",
        "right" | "arrowright" => "right",
        "home" => "home",
        "end" => "end",
        "pageup" | "pgup" | "page_up" => "pageup",
        "pagedown" | "pgdn" | "page_down" => "pagedown",
        "f1" | "f2" | "f3" | "f4" | "f5" | "f6" | "f7" | "f8" | "f9" | "f10" | "f11" | "f12"
        | "f13" | "f14" | "f15" | "f16" | "f17" | "f18" | "f19" | "f20" | "f21" | "f22" | "f23"
        | "f24" | "insert" | "ins" | "forwarddelete" | "capslock" | "printscreen" | "prtsc"
        | "clear" | "help" | "menu" | "eject" | "power" => raw_key,
        single if single.chars().count() == 1 => single,
        _ => return Err("invalid_input"),
    };
    let allowed = match (normalized, command, control, option, shift) {
        ("a", true, false, false, false) | ("a", false, true, false, false) => true,
        ("z", true, false, false, _) | ("z", false, true, false, _) => true,
        ("escape", false, false, false, false) => true,
        ("tab", false, false, false, _) => true,
        ("delete", false, false, false, false) => true,
        ("space", false, false, false, false) => true,
        ("up" | "down" | "left" | "right", false, false, false, _) => true,
        ("home" | "end", false, false, false, _) => true,
        ("pageup" | "pagedown", false, false, false, false) => true,
        (single, false, false, false, false) if single.chars().count() == 1 => true,
        _ => false,
    };
    if allowed {
        Ok(())
    } else {
        Err("irreversible_action")
    }
}

fn checked_target(
    backend: &mut dyn Backend,
    view: &View,
    instruction: &str,
    target: Option<&Target>,
    kind: &str,
    verdicts: &mut risk::Verdicts,
    cancel: &AtomicBool,
) -> Result<[f32; 2], Failure> {
    if instruction.trim().is_empty() {
        return Err("missing_target_instruction");
    }
    let (point, bbox) = match target {
        Some(target) => geometry(target)?,
        None => {
            let found = locate::locate_with(
                backend,
                &locate::LocateRequest {
                    state: &view.screen.state,
                    instruction,
                    image: &view.image,
                    verify: Verify::Shortlist,
                },
                cancel,
                locate::Strategy::Tile,
                locate::MAX_PROPOSALS,
            )
            .map_err(|_| "engine_error")?;
            if let Some(reason) = found.doubt() {
                return Err(reason);
            }
            geometry(&Target {
                bbox: Some(found.bbox),
                point: Some(found.point),
                act: None,
            })?
        }
    };
    let hits: Vec<_> = view
        .screen
        .elements
        .iter()
        .filter(|e| e.bbox.is_some_and(|bounds| contains(bounds, point)))
        .collect();
    if hits.iter().any(|e| !e.enabled) {
        return Err("disabled_target");
    }
    let subject = Element {
        label: instruction.into(),
        bbox: Some(bbox),
        ..Element::default()
    };
    for element in hits
        .iter()
        .copied()
        .filter(|e| !e.label.is_empty())
        .chain([&subject])
    {
        if let Some(reason) = policy::objection(element, &view.screen, instruction) {
            return Err(reason);
        }
    }
    if view.screen.simulated && !backend.is_model() {
        // A trusted simulated driver can label fixture regions for the keyword verifier.
        let found = hits
            .iter()
            .find(|e| !e.label.is_empty())
            .ok_or("no_matching_element")?;
        let evidence = backend
            .decide(
                &judge::evidence_question(&view.screen.state, instruction, &found.label),
                Some(&view.image),
            )
            .map_err(|_| "engine_error")?;
        if evidence.probabilities[0] < 0.90 {
            return Err("low_confidence");
        }
    } else {
        if !backend.is_model() {
            return Err("risk_unchecked");
        }
        let candidates = [Candidate {
            id: "coordinate".into(),
            label: String::new(),
            bbox: Some(bbox),
        }];
        let request = Judge {
            state: &view.screen.state,
            instruction,
            candidates: &candidates,
            mark: true,
            rotations: 1,
            verify: Some(Verify::Off),
            nothing: None,
        };
        let mut decision = Decision {
            ranking: vec![0],
            verify: Some(Verify::Off),
            ..Decision::default()
        };
        // The binary visual match is the confidence signal for an external proposal.
        let (margin, _) = judge::evidence(backend, &request, &mut decision, Some(&view.image))
            .map_err(|_| "engine_error")?;
        let gate = backend.gate("coordinate_target=visual_evidence_v1");
        let probability = 1.0 / (1.0 + (-margin).exp());
        if let Some(reason) = gate.doubt(probability, 2.0 * probability - 1.0) {
            return Err(reason);
        }
        if !margin.is_finite() || margin < gate.min_evidence {
            return Err("no_matching_element");
        }
        let label = hits
            .iter()
            .map(|e| e.label.as_str())
            .find(|label| !label.is_empty());
        let risk_subject = Element {
            label: format!("{kind} at {}", label.unwrap_or("the marked coordinate")),
            ..subject
        };
        if let Some(reason) = risk::objection_visual(
            backend,
            &risk_subject,
            &view.screen,
            instruction,
            &view.image,
            verdicts,
        ) {
            return Err(reason);
        }
    }
    Ok(point)
}

struct Run<'a> {
    driver: &'a mut dyn Driver,
    backend: &'a mut dyn Backend,
    lease: &'a mut Option<CaptureLease>,
    verdicts: &'a mut risk::Verdicts,
    cancel: &'a AtomicBool,
    deadline: Instant,
}

impl Run<'_> {
    fn remaining(&self) -> Result<Duration, Failure> {
        if self.cancel.load(Ordering::Relaxed) {
            return Err("cancelled");
        }
        let left = self.deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err("time_limit");
        }
        Ok(left.min(IO_TIMEOUT))
    }

    fn read(&mut self) -> Result<View, Failure> {
        let timeout = self.remaining()?;
        View::read(self.driver, timeout)
    }

    fn step(&mut self, step: &task::Step, report: &mut Value) -> Result<(), Failure> {
        let action = step.action.as_ref().ok_or("mixed_step_types")?;
        let kind = match action {
            Input::Click => "click",
            Input::DoubleClick => "double_click",
            Input::RightClick => "right_click",
            Input::Type { .. } => "type",
            Input::PressKey { .. } => "press_key",
            Input::Scroll { .. } => "scroll",
            Input::Drag { .. } => "drag",
        };
        report["action"] = json!(kind);
        let targets = [
            step.target.as_ref(),
            match action {
                Input::Drag { to } => to.target.as_ref(),
                _ => None,
            },
        ];
        for target in targets.into_iter().flatten() {
            geometry(target)?;
        }
        if targets.iter().any(|target| target.is_some()) && step.capture_id.is_none() {
            return Err("capture_required");
        }
        let lease = if let Some(id) = &step.capture_id {
            let lease = self
                .lease
                .as_ref()
                .filter(|lease| lease.id == *id)
                .ok_or("stale_capture")?;
            if lease.acquired.elapsed() > CAPTURE_AGE {
                return Err("stale_capture");
            }
            Some((lease.digest, lease.acquired))
        } else {
            None
        };
        let view = self.read()?;
        let digest = view.digest();
        if lease.is_some_and(|(expected, _)| expected != digest) {
            return Err("screen_changed");
        }
        match action {
            Input::Type { text } => {
                if text.is_empty()
                    || text.len() > 4096
                    || text
                        .chars()
                        .any(|c| c.is_control() || matches!(c, '\u{2028}' | '\u{2029}'))
                {
                    return Err("unsafe_text");
                }
            }
            Input::PressKey { key } => validate_press_key(key)?,
            Input::Scroll { amount, .. } if !(0.01..=5.0).contains(amount) => {
                return Err("invalid_input");
            }
            _ => {}
        }
        let point = checked_target(
            self.backend,
            &view,
            &step.instruction,
            step.target.as_ref(),
            kind,
            self.verdicts,
            self.cancel,
        );
        self.remaining()?;
        let point = point?;
        let input = match action {
            Input::Click => CoordinateInput::Click,
            Input::DoubleClick => CoordinateInput::DoubleClick,
            Input::RightClick => CoordinateInput::RightClick,
            Input::Type { text } => CoordinateInput::Type { text: text.clone() },
            Input::PressKey { key } => CoordinateInput::PressKey { key: key.clone() },
            Input::Scroll { direction, amount } => CoordinateInput::Scroll {
                direction: *direction,
                amount: *amount,
            },
            Input::Drag { to } => {
                let destination = checked_target(
                    self.backend,
                    &view,
                    &to.instruction,
                    to.target.as_ref(),
                    kind,
                    self.verdicts,
                    self.cancel,
                );
                self.remaining()?;
                CoordinateInput::Drag {
                    destination: destination?,
                }
            }
        };
        let now = self.read()?;
        if digest != now.digest() {
            return Err("screen_changed");
        }
        if view.acquired.elapsed() > CAPTURE_AGE
            || lease.is_some_and(|(_, acquired)| acquired.elapsed() > CAPTURE_AGE)
        {
            return Err("stale_capture");
        }
        let timeout = self.remaining()?;
        if timeout < Duration::from_millis(750) {
            return Err("time_limit");
        }
        // Consume the lease before dispatch, including an uncertain delivery or partial action.
        *self.lease = None;
        report["execution"] = json!("unknown");
        let result = self
            .driver
            .act_at(
                &CoordinateAction {
                    surface_id: now.screen.surface_id.clone().expect("paired surface"),
                    bounds: now.screen.capture_bounds.expect("paired bounds"),
                    point,
                    input,
                },
                timeout,
            )
            .map_err(observation_error)?;
        let reason = match result {
            CoordinateResult::Executed => {
                report["execution"] = json!("executed");
                None
            }
            CoordinateResult::PartialFocusFailed => {
                report["execution"] = json!("partial");
                Some("focus_failed")
            }
            CoordinateResult::FocusFailed => Some("focus_failed"),
            CoordinateResult::ScreenChanged => Some("screen_changed"),
            CoordinateResult::PermissionDenied => Some("permission_denied"),
            CoordinateResult::SensitiveTarget => Some("sensitive_target"),
            CoordinateResult::Unsupported => Some("unsupported"),
            CoordinateResult::InvalidInput => Some("invalid_input"),
        };
        if let Some(reason) = reason {
            if result_is_refusal(result) {
                report["execution"] = json!("withheld");
            } else {
                report["verification"] = json!("unverified");
                if let Ok(timeout) = self.remaining() {
                    let _ = View::read(self.driver, timeout);
                }
            }
            return Err(reason);
        }

        report["verification"] = json!("unverified");
        let settle_deadline = Instant::now() + Duration::from_millis(750);
        loop {
            let after = self.read().map_err(|reason| match reason {
                "screen_changed" => "screen_changed_after_action",
                other => other,
            })?;
            self.remaining()?;
            if after.screen.surface_id != now.screen.surface_id {
                return Err("screen_changed_after_action");
            }
            let changed = task::changed(&now.screen, &after.screen) || now.image != after.image;
            let expect = step.normalized_expect();
            match expect {
                Some(expect)
                    if task::shows(&after.screen, expect) && !task::shows(&now.screen, expect) =>
                {
                    report["verification"] = json!("matched");
                    return Ok(());
                }
                None if changed => {
                    report["verification"] = json!("screen_changed");
                    return Ok(());
                }
                _ if Instant::now() >= settle_deadline => {
                    report["verification"] = json!("failed");
                    return Err(if expect.is_some() {
                        "expectation_failed"
                    } else {
                        "no_screen_change"
                    });
                }
                _ => std::thread::sleep(Duration::from_millis(40)),
            }
        }
    }
}

fn result_is_refusal(result: CoordinateResult) -> bool {
    !matches!(
        result,
        CoordinateResult::Executed | CoordinateResult::PartialFocusFailed
    )
}

pub(crate) fn run_task(
    backend: &mut dyn Backend,
    driver: &mut dyn Driver,
    task: &task::Task,
    lease: &mut Option<CaptureLease>,
    verdicts: &mut risk::Verdicts,
    cancel: &AtomicBool,
) -> anyhow::Result<Value> {
    task::validate(task)?;
    let mut run = Run {
        driver,
        backend,
        lease,
        verdicts,
        cancel,
        deadline: Instant::now() + Duration::from_secs(task.max_seconds),
    };
    let mut executed = Vec::new();
    let mut steps = Vec::new();
    let mut next_step = 0;
    let mut reason = None;
    for (index, step) in task.steps.iter().enumerate() {
        if index >= task.max_steps {
            reason = Some("step_limit");
            break;
        }
        let mut report =
            json!({"step": index + 1, "execution": "withheld", "verification": "not_run"});
        if step.action.is_none() {
            reason = Some("invalid_input");
            steps.push(report);
            break;
        }
        reason = run.step(step, &mut report).err();
        if report["execution"] != "withheld" {
            // Even an unknown dispatch must never be automatically replayed.
            next_step = index + 1;
        }
        if report["execution"] == "executed" {
            executed.push(report.clone());
        }
        steps.push(report);
        if reason.is_some() {
            break;
        }
    }
    let status = if reason.is_some() {
        "handed_back"
    } else if steps.iter().all(|step| step["verification"] == "matched") {
        "completed"
    } else {
        "completed_unverified"
    };
    Ok(
        json!({"status": status, "reason": reason, "next_step": next_step,
              "driver": "external", "executed": executed, "steps": steps}),
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_mixed_task<'a>(
    backend: &'a mut dyn Backend,
    driver: &'a mut dyn Driver,
    task: &'a task::Task,
    lease: &'a mut Option<CaptureLease>,
    verdicts: &'a mut risk::Verdicts,
    cancel: &'a AtomicBool,
    on_element_decision: &'a mut task::OnDecision<'a>,
) -> anyhow::Result<Value> {
    task::validate(task)?;
    let start = Instant::now();
    let deadline = start + Duration::from_secs(task.max_seconds);
    let mut executed = Vec::new();
    let mut steps = Vec::new();
    let mut next_step = 0usize;
    let mut reason: Option<&'static str> = None;
    let mut detail: Option<String> = None;
    let mut proposal: Option<task::Proposal> = None;
    let mut forward_passes = 0usize;
    let mut input_tokens = 0usize;
    let mut confirmed = false;
    let mut seen = std::collections::HashMap::new();

    for (index, step) in task.steps.iter().enumerate() {
        if index >= task.max_steps {
            reason = Some("step_limit");
            break;
        }
        if step.has_orphan_geometry() {
            steps.push(
                json!({"step": index + 1, "execution": "withheld", "verification": "not_run"}),
            );
            reason = Some("invalid_input");
            break;
        }
        if step.action.is_some() {
            let mut report =
                json!({"step": index + 1, "execution": "withheld", "verification": "not_run"});
            let mut run = Run {
                driver,
                backend,
                lease,
                verdicts,
                cancel,
                deadline,
            };
            reason = run.step(step, &mut report).err();
            if report["execution"] != "withheld" {
                next_step = index + 1;
            }
            if report["execution"] == "executed" {
                executed.push(report.clone());
            }
            if report["verification"] == "matched" {
                confirmed = true;
            }
            steps.push(report);
            if reason.is_some() {
                break;
            }
        } else {
            // An element step invalidates any coordinate capture lease immediately.
            *lease = None;
            match task::run_single_element_step(
                backend,
                driver,
                task,
                step,
                index + 1,
                deadline,
                cancel,
                verdicts,
                &mut seen,
                on_element_decision,
            ) {
                Ok(done) => {
                    forward_passes += done.forward_passes;
                    input_tokens += done.input_tokens;
                    if done.verification == "matched" {
                        confirmed = true;
                    }
                    let report = json!({
                        "step": index + 1,
                        "action": done.action,
                        "target": done.target,
                        "label": done.label,
                        "probability": done.probability,
                        "margin": done.margin,
                        "execution": "executed",
                        "verification": done.verification,
                    });
                    executed.push(report.clone());
                    steps.push(report);
                    next_step = index + 1;
                }
                Err(stop) => {
                    forward_passes += stop.forward_passes;
                    input_tokens += stop.input_tokens;
                    reason = Some(stop.reason);
                    detail = stop.detail;
                    proposal = stop.proposal;
                    if let Some(done) = stop.executed {
                        let report = json!({
                            "step": index + 1,
                            "action": done.action,
                            "target": done.target,
                            "label": done.label,
                            "probability": done.probability,
                            "margin": done.margin,
                            "execution": "executed",
                            "verification": "failed",
                        });
                        executed.push(report.clone());
                        steps.push(report);
                        next_step = index + 1;
                    } else if stop.unknown_dispatch {
                        steps.push(json!({
                            "step": index + 1,
                            "execution": "unknown",
                            "verification": "unverified",
                        }));
                        next_step = index + 1;
                    } else {
                        steps.push(json!({
                            "step": index + 1,
                            "execution": "withheld",
                            "verification": "not_run",
                        }));
                    }
                    break;
                }
            }
        }
    }

    let status = if reason.is_some() {
        "handed_back"
    } else if confirmed {
        "completed"
    } else {
        "completed_unverified"
    };
    let mut out = json!({
        "status": status,
        "reason": reason,
        "next_step": next_step,
        "driver": "external",
        "executed": executed,
        "steps": steps,
        "forward_passes": forward_passes,
        "input_tokens": input_tokens,
        "elapsed_ms": start.elapsed().as_secs_f64() * 1e3,
    });
    if let Some(d) = detail {
        out["detail"] = json!(d);
    }
    if let Some(p) = proposal {
        out["proposal"] = serde_json::to_value(p)?;
    }
    Ok(out)
}
