//! The tools an MCP client sees.

use crate::backend::Backend;
use crate::decide::{decide, Candidate, Decision, Request, Verify};
use crate::driver::{Driver, Element, Observation, SimDriver, SubprocessDriver};
use crate::experience::Experience;
use crate::gate::Gate;
use crate::judge::{self, Judge};
use crate::locate::{
    locate_with, locate_with_detector, BboxDetector, LocateRequest, Strategy as ProposalStrategy,
    MAX_PROPOSALS,
};
use crate::policy;
use crate::risk;
use crate::state::{valid_name, StateDir};
use crate::task::{one, open_image, run_task_with_verdicts, Task};
use crate::trace::{Trace, TraceLog, TTL_DAYS};
use anyhow::{Context, Result};
use base64::Engine as _;
use image::DynamicImage;
use serde::de::DeserializeOwned;
use serde::Deserialize;
use serde_json::{json, Value};
use sicu_core::types::DatasetSplit;
use sicu_engine::verify::{single_procedure, VerifySettings};
use sicu_engine::{DeviceChoice, OptimizerKind};
use sicu_tune::{plan_for, FinetuneConfig, Strategy, TuneConfig, TuneRunner, WeightEditRecipe};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Duration;

const MAX_QUESTIONS: usize = 64;

/// Tool names from before the `tune_*` rename; still called, no longer listed.
pub const LEGACY_NAMES: [&str; 3] = ["wsp_status", "wsp_apply", "wsp_rollback"];

#[derive(Default)]
struct Counters {
    decisions: usize,
    local: usize,
    saved_tokens: usize,
}

impl Counters {
    fn rate(&self) -> Option<f64> {
        (self.decisions > 0).then(|| self.local as f64 / self.decisions as f64)
    }
}

pub struct Tools {
    backend: Box<dyn Backend>,
    state: StateDir,
    base_model_dir: Option<PathBuf>,
    data_root: PathBuf,
    driver_command: Vec<String>,
    driver: Option<SubprocessDriver>,
    session: Counters,
    device: DeviceChoice,
    local_tune_auto: Option<usize>,
    collect_visual: bool,
    coordinate_capture: Option<crate::coordinate::CaptureLease>,
    capture_serial: u64,
    bbox_detector: Option<BboxDetector>,
    verdicts: risk::Verdicts,
}

#[derive(Deserialize, Default)]
struct Screen {
    #[serde(default)]
    state: String,
    #[serde(default)]
    image_path: Option<PathBuf>,
    #[serde(default)]
    image_base64: Option<String>,
    #[serde(default)]
    diagnostic: bool,
}

impl Screen {
    fn image(&self) -> Result<Option<DynamicImage>> {
        match (&self.image_path, &self.image_base64) {
            (None, None) => Ok(None),
            (Some(_), Some(_)) => anyhow::bail!("give image_path or image_base64, not both"),
            (Some(path), None) => open_image(path).map(Some),
            (None, Some(data)) => {
                let data = data.rsplit_once(";base64,").map_or(data.as_str(), |d| d.1);
                let bytes = base64::engine::general_purpose::STANDARD
                    .decode(data.trim())
                    .context("image_base64 is not valid base64")?;
                sicu_core::screen::decode_screenshot(&bytes).map(Some)
            }
        }
    }
}

#[derive(Deserialize)]
struct Question {
    instruction: String,
    candidates: Vec<Candidate>,
    #[serde(default = "one")]
    rotations: usize,
    #[serde(default)]
    verify: Option<Verify>,
}

#[derive(Deserialize)]
struct DecideArgs {
    #[serde(flatten)]
    screen: Screen,
    #[serde(flatten)]
    question: Question,
    #[serde(default = "yes")]
    mark: bool,
    #[serde(default = "three")]
    top_k: usize,
}

#[derive(Deserialize)]
struct BatchArgs {
    #[serde(flatten)]
    screen: Screen,
    questions: Vec<Question>,
    #[serde(default = "yes")]
    mark: bool,
}

#[derive(Deserialize)]
struct VerifyArgs {
    #[serde(flatten)]
    screen: Screen,
    claim: String,
    #[serde(default = "one")]
    rotations: usize,
}

#[derive(Deserialize)]
struct ActionArgs {
    #[serde(flatten)]
    screen: Screen,
    goal: String,
    elements: Vec<Element>,
    #[serde(default = "one")]
    rotations: usize,
    #[serde(default)]
    verify: Option<Verify>,
}

#[derive(Deserialize)]
struct LocateArgs {
    #[serde(flatten)]
    screen: Screen,
    instruction: String,
    #[serde(default)]
    proposal_strategy: Option<ProposalStrategy>,
    proposal_budget: Option<usize>,
    verify: Option<Verify>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TargetArgs {
    app: String,
}

#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct ObserveArgs {
    #[serde(default)]
    simulated: bool,
}

#[derive(Deserialize)]
struct RecordArgs {
    instruction: String,
    #[serde(default)]
    state: Option<String>,
    choice: String,
    #[serde(default)]
    candidates: usize,
    #[serde(default)]
    success: Option<bool>,
}

#[derive(Deserialize)]
struct PurgeArgs {
    #[serde(default)]
    all: bool,
}

#[derive(Deserialize)]
struct InspectArgs {
    #[serde(default)]
    file: Option<String>,
    #[serde(default)]
    filter: Option<String>,
    #[serde(default = "fifty")]
    limit: usize,
}

#[derive(Deserialize)]
struct ApplyArgs {
    #[serde(default)]
    recipe: Option<Value>,
    #[serde(default)]
    recipe_path: Option<PathBuf>,
    #[serde(default)]
    activate: bool,
}

/// Mode names of `tune_plan` and `tune_run`.
const MODES: [&str; 6] = ["lora", "lora_back", "tail_full", "tail_lora", "head", "wsp"];

#[derive(Deserialize)]
struct PlanArgs {
    #[serde(default)]
    strategy: Option<String>,
    /// First fine-tune mode to try (`lora`, `lora_back`, `tail_full`, `tail_lora`, `head`, `wsp`).
    #[serde(default)]
    mode: Option<String>,
    /// Optimizer of layer LoRA: `adamw` (default) or `muon`.
    #[serde(default)]
    optimizer: Option<String>,
    #[serde(default)]
    memory_budget_gb: Option<f64>,
    #[serde(default = "eight")]
    max_samples: usize,
}

#[derive(Deserialize)]
struct TuneArgs {
    #[serde(flatten)]
    plan: PlanArgs,
    #[serde(default)]
    name: Option<String>,
    #[serde(default = "four")]
    max_iterations: usize,
    #[serde(default = "three")]
    epochs: usize,
    #[serde(default = "yes")]
    vision: bool,
    #[serde(default)]
    allow_missing_images: bool,
    #[serde(default)]
    benchmarks: Option<String>,
    #[serde(default)]
    activate: bool,
    #[serde(default)]
    local: bool,
    #[serde(default)]
    min_examples: Option<usize>,
}

#[derive(Deserialize)]
struct RollbackArgs {
    #[serde(default)]
    to: Option<String>,
}

#[derive(Deserialize)]
struct BenchArgs {
    #[serde(default)]
    benchmarks: Option<String>,
    #[serde(default)]
    split: Option<String>,
    #[serde(default = "eight")]
    max_samples: usize,
    #[serde(default = "yes")]
    vision: bool,
    #[serde(default)]
    allow_missing_images: bool,
}

fn yes() -> bool {
    true
}
fn three() -> usize {
    3
}
fn four() -> usize {
    4
}
fn eight() -> usize {
    8
}
fn fifty() -> usize {
    50
}

fn parse<T: DeserializeOwned>(args: &Value) -> Result<T> {
    serde_json::from_value(args.clone()).map_err(|e| anyhow::anyhow!("invalid arguments: {e}"))
}

/// Two decimals; an `f32` would print as 0.15000000596.
fn no_image() -> Value {
    json!({"act": false, "reason": "image_unavailable", "detail": "provide a current screenshot"})
}

fn round(x: f32) -> f64 {
    (f64::from(x) * 100.0).round() / 100.0
}

/// What a large model would have read for this decision: the screen once.
fn saved_tokens(d: &Decision) -> usize {
    d.input_tokens / d.forward_passes.max(1)
}

fn describe(candidates: &[Candidate], d: &Decision, doubt: Option<&str>, top_k: usize) -> Value {
    let entry = |i: usize| {
        json!({"index": i, "id": candidates[i].id, "label": candidates[i].label,
               "probability": d.probabilities[i], "bbox": candidates[i].bbox,
               "point": candidates[i].point()})
    };
    let top: Vec<Value> = d.ranking.iter().take(top_k).map(|&i| entry(i)).collect();
    json!({
        "choice": entry(d.best()),
        "act": doubt.is_none(),
        "reason": doubt,
        "margin": d.margin(),
        "ranking": top,
        "candidates": candidates.len(),
        "forward_passes": d.forward_passes,
        "latency_ms": d.latency_ms.round(),
        "verify": d.verify_name(),
        "gate": gate_word(&d.gate),
    })
}

/// How a decision was gated, in one word; `cu_status` explains a conservative gate.
fn gate_word(g: &Gate) -> &'static str {
    if g.calibrated {
        "calibrated"
    } else if g.checkpoint == crate::gate::DEMO {
        "demo"
    } else {
        "conservative"
    }
}

fn gate_json(g: &Gate) -> Value {
    json!({"procedure": g.procedure, "checkpoint": crate::gate::short(&g.checkpoint),
           "calibrated": g.calibrated, "min_probability": round(g.min_top1),
           "min_margin": round(g.min_margin), "warning": g.warning})
}

impl Tools {
    pub fn new(
        mut backend: Box<dyn Backend>,
        state: StateDir,
        base_model_dir: Option<PathBuf>,
        data_root: PathBuf,
        driver_command: Vec<String>,
    ) -> Result<Self> {
        // Serve the checkpoint that was active last time, if it still belongs to this base model.
        let active = state.active()?;
        if let (Some(name), Some(base)) = (active.current(), &base_model_dir) {
            let base = sicu_tune::identify_checkpoint(base).unwrap_or_default();
            if state.belongs_to(name, &base) {
                backend.switch_checkpoint(Some(state.checkpoint(name)?));
            } else {
                tracing::warn!("checkpoint {name} is gone or of another model; using the base");
                state.set_active(&Default::default())?;
            }
        }
        Ok(Self {
            backend,
            state,
            base_model_dir,
            data_root,
            driver_command,
            driver: None,
            session: Counters::default(),
            device: DeviceChoice::Auto,
            local_tune_auto: None,
            collect_visual: false,
            coordinate_capture: None,
            capture_serial: 0,
            bbox_detector: None,
            verdicts: risk::Verdicts::default(),
        })
    }

    /// Switch the served checkpoint and drop all cached risk verdicts for the old weights.
    pub fn switch_checkpoint(&mut self, dir: Option<PathBuf>) {
        self.backend.switch_checkpoint(dir);
        self.verdicts.clear();
    }

    pub fn cached_verdicts(&self) -> usize {
        self.verdicts.len()
    }

    fn take_healthy_driver(&mut self) -> Result<SubprocessDriver> {
        match self.driver.take() {
            Some(driver) if !driver.is_broken() => Ok(driver),
            _ => SubprocessDriver::start(&self.driver_command),
        }
    }

    /// The device tuning runs evaluate on; the server's `--device`.
    pub fn set_device(&mut self, device: DeviceChoice) {
        self.device = device;
    }

    pub(crate) fn set_local_tune_auto(&mut self, threshold: Option<usize>) {
        self.local_tune_auto = threshold;
    }

    pub fn set_bbox_detector(&mut self, detector: BboxDetector) {
        self.bbox_detector = Some(detector);
    }

    pub fn set_collect_visual(&mut self, collect_visual: bool) {
        self.collect_visual = collect_visual;
    }

    pub fn call(&mut self, name: &str, args: &Value, cancel: &AtomicBool) -> Result<Value> {
        match name {
            "cu_decide" => {
                let a: DecideArgs = parse(args)?;
                let image = a.screen.image()?;
                let top_k = a.top_k.min(100);
                self.question(
                    "cu_decide",
                    &a.screen.state,
                    image.as_ref(),
                    &a.question,
                    a.mark,
                    top_k,
                    true,
                    a.screen.diagnostic,
                    cancel,
                )
            }
            "cu_rank" => {
                let mut a: DecideArgs = parse(args)?;
                if args["top_k"].is_null() {
                    a.top_k = 10;
                }
                let image = a.screen.image()?;
                let out = self.question(
                    "cu_rank",
                    &a.screen.state,
                    image.as_ref(),
                    &a.question,
                    a.mark,
                    a.top_k.min(1_000),
                    false,
                    true,
                    cancel,
                )?;
                Ok(
                    json!({"ranking": out["ranking"], "candidates": out["candidates"],
                          "forward_passes": out["forward_passes"], "latency_ms": out["latency_ms"]}),
                )
            }
            "cu_decide_batch" => self.batch(&parse(args)?, cancel),
            "cu_verify" => self.verify(&parse(args)?, cancel),
            "cu_choose_action" => self.choose_action(&parse(args)?, cancel),
            "cu_run_task" => self.run_task(
                &parse(args).map_err(|_| anyhow::anyhow!("invalid cu_run_task arguments"))?,
                cancel,
            ),
            "cu_capture" => self.capture(),
            "cu_target" => self.target(&parse(args)?),
            "cu_observe" => self.observe_screen(&parse(args)?),
            "cu_locate" => self.locate(&parse(args)?, cancel),
            "cu_record_trace" => {
                let a: RecordArgs = parse(args)?;
                let stored = TraceLog::new(&self.state).record(Trace {
                    source: "caller".into(),
                    instruction: a.instruction,
                    state: a.state,
                    choice: a.choice,
                    candidates: a.candidates,
                    success: a.success,
                    ..Trace::default()
                })?;
                let why = (!stored).then_some("password or payment screen");
                Ok(json!({"stored": stored, "reason": why}))
            }
            "cu_trace_purge" => {
                let a: PurgeArgs = parse(args)?;
                let deleted = TraceLog::new(&self.state).purge(a.all)?;
                Ok(json!({"deleted": deleted}))
            }
            "cu_status" => self.status(),
            "wsp_inspect" => self.inspect(&parse(args)?),
            // The `wsp_*` names are kept for clients configured before the rename.
            "tune_status" | "wsp_status" => self.tune_status(),
            "tune_apply" | "wsp_apply" => self.apply(&parse(args)?),
            "tune_rollback" | "wsp_rollback" => self.rollback(&parse(args)?),
            "tune_plan" => self.tune_plan(&parse(args)?),
            "tune_run" => {
                let a: TuneArgs = parse(args)?;
                if a.local {
                    return self.tune_local(&a, args.get("max_samples").is_some(), cancel);
                }
                self.tune_run(&a)
            }
            "bench_eval" => self.bench(&parse(args)?),
            _ => anyhow::bail!("unknown tool '{name}'"),
        }
    }

    /// Count a decision and write it to the trace log. A full disk must not fail the decision.
    fn log(&mut self, trace: Trace) {
        self.session.decisions += 1;
        if trace.local {
            self.session.local += 1;
            self.session.saved_tokens += trace.saved_tokens;
        }
        if let Err(e) = TraceLog::new(&self.state).record(trace) {
            tracing::warn!("trace was not stored: {e:#}");
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn question(
        &mut self,
        tool: &str,
        state: &str,
        image: Option<&DynamicImage>,
        q: &Question,
        mark: bool,
        top_k: usize,
        // Ask whether the chosen element is what the instruction names. Ranking leaves this off.
        evidence: bool,
        diagnostic: bool,
        cancel: &AtomicBool,
    ) -> Result<Value> {
        let (d, judged) = if evidence {
            let request = Judge {
                state,
                instruction: &q.instruction,
                candidates: &q.candidates,
                mark,
                rotations: q.rotations,
                verify: q.verify,
                nothing: None,
            };
            let judged = if diagnostic {
                let mut picture = || Ok(image.cloned().map(Arc::new));
                judge::judge(self.backend.as_mut(), &request, &mut picture, cancel)?
            } else if let Some(image) = image {
                judge::judge_visual(self.backend.as_mut(), &request, image, cancel)?
            } else {
                anyhow::ensure!(
                    !q.candidates.is_empty(),
                    "there are no candidates to choose from"
                );
                crate::decide::check_candidates(&q.candidates)?;
                return Ok(no_image());
            };
            (judged.decision, judged.reason)
        } else {
            let request = Request {
                state,
                instruction: &q.instruction,
                candidates: &q.candidates,
                image,
                mark,
                rotations: q.rotations,
                verify: q.verify,
            };
            (decide(self.backend.as_mut(), &request, cancel)?, None)
        };
        let chosen = &q.candidates[d.best()];
        let label = if chosen.label.is_empty() {
            chosen.id.clone()
        } else {
            chosen.label.clone()
        };
        let element = Element {
            id: chosen.id.clone(),
            label: label.clone(),
            bbox: chosen.bbox,
            ..Element::default()
        };
        let screen = Observation {
            state: state.into(),
            elements: vec![element.clone()],
            ..Observation::default()
        };
        let mut doubt = judged
            .or_else(|| d.doubt())
            .or_else(|| policy::objection(&element, &screen, &q.instruction));
        if doubt.is_none() && evidence && self.backend.is_model() {
            doubt = if diagnostic {
                risk::objection(
                    self.backend.as_mut(),
                    &element,
                    &screen,
                    &q.instruction,
                    &mut self.verdicts,
                )
            } else {
                image.and_then(|image| {
                    risk::objection_visual(
                        self.backend.as_mut(),
                        &element,
                        &screen,
                        &q.instruction,
                        image,
                        &mut self.verdicts,
                    )
                })
            };
        }
        // The state is not logged, but it can tell that this is a private screen.
        if policy::is_private_text(state) {
            self.session.decisions += 1;
            self.session.local += usize::from(doubt.is_none());
        } else {
            self.log(Trace {
                source: tool.into(),
                instruction: q.instruction.clone(),
                choice: label.clone(),
                candidates: q.candidates.len(),
                options: q
                    .candidates
                    .iter()
                    .take(400)
                    .map(|c| {
                        if c.label.is_empty() {
                            c.id.clone()
                        } else {
                            c.label.clone()
                        }
                    })
                    .collect(),
                probability: Some(d.top1()),
                margin: Some(d.margin()),
                local: doubt.is_none(),
                reason: doubt.map(str::to_string),
                saved_tokens: saved_tokens(&d),
                ..Trace::default()
            });
        }
        Ok(describe(&q.candidates, &d, doubt, top_k))
    }

    fn batch(&mut self, a: &BatchArgs, cancel: &AtomicBool) -> Result<Value> {
        anyhow::ensure!(
            (1..=MAX_QUESTIONS).contains(&a.questions.len()),
            "between 1 and {MAX_QUESTIONS} questions are allowed"
        );
        let image = a.screen.image()?;
        // Without boxes on it the screenshot is the same for all questions and is encoded once.
        let results: Vec<Value> = a
            .questions
            .iter()
            .map(|q| {
                self.question(
                    "cu_decide_batch",
                    &a.screen.state,
                    image.as_ref(),
                    q,
                    a.mark,
                    3,
                    true,
                    a.screen.diagnostic,
                    cancel,
                )
                .unwrap_or_else(|e| {
                    json!({"act": false, "reason": "engine_error",
                                           "error": format!("{e:#}")})
                })
            })
            .collect();
        Ok(json!({"results": results}))
    }

    fn verify(&mut self, a: &VerifyArgs, cancel: &AtomicBool) -> Result<Value> {
        let image = a.screen.image()?;
        let option = |id: &str, label: &str| Candidate {
            id: id.into(),
            label: label.into(),
            bbox: None,
        };
        let candidates = [
            option("yes", "Yes, the screen shows that this is true"),
            option("no", "No, the screen does not show this"),
        ];
        let instruction = format!("Is this true on the current screen? {}", a.claim);
        let request = Request {
            state: &a.screen.state,
            instruction: &instruction,
            candidates: &candidates,
            image: image.as_ref(),
            mark: false,
            rotations: a.rotations,
            verify: Some(Verify::Off),
        };
        let d = decide(self.backend.as_mut(), &request, cancel)?;
        let holds = d.best() == 0;
        Ok(json!({
            "holds": holds,
            "certain": d.doubt().is_none(),
            "reason": d.doubt(),
            "probability_true": d.probabilities[0],
            "forward_passes": d.forward_passes,
            "latency_ms": d.latency_ms.round(),
        }))
    }

    fn choose_action(&mut self, a: &ActionArgs, cancel: &AtomicBool) -> Result<Value> {
        const KINDS: [(&str, &str); 7] = [
            ("click", "Click an element on this screen"),
            ("type", "Type text into a field on this screen"),
            ("scroll_down", "Scroll down to see more"),
            ("scroll_up", "Scroll up"),
            ("go_back", "Go back to the previous screen"),
            ("wait", "Wait, the screen is still loading"),
            ("done", "Nothing more to do, the goal is already reached"),
        ];
        let image = a.screen.image()?;
        let observation = Observation {
            state: a.screen.state.clone(),
            elements: a.elements.clone(),
            ..Observation::default()
        };
        if policy::is_private_screen(&observation) {
            return Ok(json!({"act": false, "reason": "sensitive_screen"}));
        }
        if image.is_none() && !a.screen.diagnostic {
            return Ok(no_image());
        }
        let fields: Vec<&Element> = a.elements.iter().filter(|e| e.accepts_text()).collect();
        let kinds: Vec<Candidate> = KINDS
            .iter()
            .filter(|(id, _)| match *id {
                "click" => !a.elements.is_empty(),
                "type" => !fields.is_empty(),
                _ => true,
            })
            .map(|(id, label)| Candidate {
                id: (*id).into(),
                label: (*label).into(),
                bbox: None,
            })
            .collect();
        let judge_one = |tools: &mut Self,
                         instruction: &str,
                         candidates: &[Candidate],
                         mark: bool,
                         verify: Option<Verify>| {
            let request = Judge {
                state: &a.screen.state,
                instruction,
                candidates,
                mark,
                rotations: a.rotations,
                verify,
                nothing: None,
            };
            if a.screen.diagnostic {
                let mut picture = || Ok(image.as_ref().cloned().map(Arc::new));
                judge::judge(tools.backend.as_mut(), &request, &mut picture, cancel)
            } else {
                judge::judge_visual(
                    tools.backend.as_mut(),
                    &request,
                    image.as_ref().context("missing action image")?,
                    cancel,
                )
            }
        };
        let question = format!("Goal: {}. What kind of action is next?", a.goal);
        let kind = judge_one(self, &question, &kinds, false, Some(Verify::Off))?;
        let action = kinds[kind.decision.best()].id.clone();
        let kind_doubt = kind.reason.or_else(|| kind.decision.doubt());
        let action_json = describe(&kinds, &kind.decision, kind_doubt, 3);
        let targets: Vec<&Element> = match action.as_str() {
            "click" => a.elements.iter().collect(),
            "type" => fields,
            _ => {
                return Ok(json!({"action": action, "act": kind_doubt.is_none(),
                                 "reason": kind_doubt, "action_decision": action_json}))
            }
        };
        let candidates: Vec<Candidate> = targets.iter().map(|e| (*e).into()).collect();
        let target = judge_one(self, &a.goal, &candidates, true, a.verify)?;
        let element = targets[target.decision.best()];
        let mut reason = kind_doubt
            .or(target.reason)
            .or_else(|| target.decision.doubt())
            .or_else(|| policy::objection(element, &observation, &a.goal));
        if reason.is_none() && self.backend.is_model() && !observation.simulated {
            reason = if a.screen.diagnostic {
                risk::objection(
                    self.backend.as_mut(),
                    element,
                    &observation,
                    &a.goal,
                    &mut self.verdicts,
                )
            } else {
                image.as_ref().and_then(|image| {
                    risk::objection_visual(
                        self.backend.as_mut(),
                        element,
                        &observation,
                        &a.goal,
                        image,
                        &mut self.verdicts,
                    )
                })
            };
        }
        self.log(Trace {
            source: "cu_choose_action".into(),
            instruction: a.goal.clone(),
            choice: format!("{action} {}", element.label),
            candidates: candidates.len(),
            options: candidates.iter().map(|c| c.label.clone()).collect(),
            probability: Some(target.decision.top1()),
            margin: Some(target.decision.margin()),
            local: reason.is_none(),
            reason: reason.map(str::to_string),
            saved_tokens: saved_tokens(&target.decision),
            ..Trace::default()
        });
        Ok(json!({
            "action": action,
            "target": {"id": element.id, "label": element.label, "bbox": element.bbox,
                       "point": candidates[target.decision.best()].point()},
            "act": reason.is_none(),
            "reason": reason,
            "action_decision": action_json,
            "target_decision": describe(&candidates, &target.decision, reason, 3),
        }))
    }

    fn target(&mut self, a: &TargetArgs) -> Result<Value> {
        let trimmed = a.app.trim();
        anyhow::ensure!(!trimmed.is_empty(), "app must not be empty");
        anyhow::ensure!(
            a.app.chars().count() <= 256,
            "app must be at most 256 characters"
        );
        anyhow::ensure!(
            !a.app.chars().any(char::is_control),
            "app must not contain control characters"
        );
        // Never allow a previous app's coordinate capture to be reused after targeting a new app.
        self.coordinate_capture = None;
        if self.driver_command.is_empty() {
            return Ok(json!({"ok": false, "reason": "no_driver"}));
        }
        let mut driver = match self.take_healthy_driver() {
            Ok(driver) => driver,
            Err(e) => {
                return Ok(
                    json!({"ok": false, "reason": "driver_error", "detail": format!("{e:#}")}),
                );
            }
        };
        match driver.target(trimmed, Duration::from_secs(15)) {
            Ok(()) => {
                if !driver.is_broken() {
                    self.driver = Some(driver);
                }
                Ok(json!({"ok": true, "app": trimmed}))
            }
            Err(e) => {
                // Leave self.driver cleared after a driver error so the next call spawns cleanly.
                let reason = if e.downcast_ref::<crate::driver::Refused>().is_some() {
                    "driver_refused"
                } else {
                    "driver_error"
                };
                Ok(json!({"ok": false, "reason": reason, "detail": format!("{e:#}")}))
            }
        }
    }

    fn observe_screen(&mut self, a: &ObserveArgs) -> Result<Value> {
        let obs = if a.simulated {
            SimDriver::default().observe(Duration::from_secs(15))?
        } else if self.driver_command.is_empty() {
            return Ok(json!({"ok": false, "reason": "no_driver", "elements": []}));
        } else {
            let mut driver = match self.take_healthy_driver() {
                Ok(driver) => driver,
                Err(e) => {
                    self.coordinate_capture = None;
                    return Ok(json!({
                        "ok": false,
                        "reason": "driver_error",
                        "detail": format!("{e:#}"),
                        "elements": [],
                    }));
                }
            };
            match driver.observe(Duration::from_secs(15)) {
                Ok(obs) => {
                    if !driver.is_broken() {
                        self.driver = Some(driver);
                    }
                    obs
                }
                Err(e) => {
                    self.coordinate_capture = None;
                    return Ok(json!({
                        "ok": false,
                        "reason": "driver_error",
                        "detail": format!("{e:#}"),
                        "elements": [],
                    }));
                }
            }
        };
        if policy::is_private_screen(&obs) || crate::task::private_observation(&obs) {
            return Ok(json!({
                "sensitive": true,
                "reason": "sensitive_screen",
                "elements": [],
            }));
        }
        let mask_text = crate::trace::mask;
        let elements: Vec<Value> = obs
            .elements
            .iter()
            .filter(|e| !e.sensitive)
            .map(|e| {
                let bbox = e.bbox.filter(|b| b.iter().all(|v| v.is_finite()));
                json!({
                    "id": mask_text(&e.id),
                    "label": mask_text(&e.label),
                    "role": mask_text(&e.role),
                    "bbox": bbox,
                    "enabled": e.enabled,
                    "checked": e.checked,
                })
            })
            .collect();
        Ok(json!({
            "sensitive": false,
            "app": obs.app.as_deref().map(mask_text),
            "window": obs.window.as_deref().map(mask_text),
            "state": mask_text(&obs.state),
            "dialog": obs.dialog.as_deref().map(mask_text),
            "elements": elements,
        }))
    }

    fn capture(&mut self) -> Result<Value> {
        self.coordinate_capture = None;
        if self.driver_command.is_empty() {
            return Ok(json!({"act": false, "reason": "no_driver"}));
        }
        let mut driver = self.take_healthy_driver()?;
        self.capture_serial += 1;
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?;
        let id = format!("{:x}-{:x}", now.as_nanos(), self.capture_serial);
        match crate::coordinate::capture(&mut driver, id) {
            Ok((lease, response)) => {
                self.coordinate_capture = Some(lease);
                if !driver.is_broken() {
                    self.driver = Some(driver);
                }
                Ok(response)
            }
            Err(reason) => {
                if reason != "driver_error" && !driver.is_broken() {
                    self.driver = Some(driver);
                }
                Ok(json!({"act": false, "reason": reason}))
            }
        }
    }

    fn run_task(&mut self, task: &Task, cancel: &AtomicBool) -> Result<Value> {
        let mut simulated = SimDriver::default();
        let use_driver = !task.simulated && !self.driver_command.is_empty();
        let mut external = None;
        if use_driver {
            external = Some(self.take_healthy_driver()?);
        } else if !task.simulated {
            return Ok(json!({
                "status": "handed_back", "reason": "no_driver", "executed": [],
                "detail": "the server was started without --driver-cmd; \
                           pass simulated: true to try the built-in simulated screen",
            }));
        }
        let any_coord = task
            .steps
            .iter()
            .any(|s| s.action.is_some() || s.target.is_some() || s.capture_id.is_some());
        let all_coord = !task.steps.is_empty() && task.steps.iter().all(|s| s.action.is_some());
        if any_coord {
            let Some(mut driver) = external else {
                return Ok(
                    json!({"status": "handed_back", "reason": "no_coordinate_driver", "executed": []}),
                );
            };
            let outcome = if all_coord {
                crate::coordinate::run_task(
                    self.backend.as_mut(),
                    &mut driver,
                    task,
                    &mut self.coordinate_capture,
                    &mut self.verdicts,
                    cancel,
                )?
            } else {
                let mut element_traces = Vec::new();
                let mut on_decision = |screen: &Observation,
                                       instruction: &str,
                                       label: &str,
                                       d: &Decision,
                                       why: Option<&str>| {
                    let private = crate::task::private_observation(screen);
                    element_traces.push((
                        private,
                        Trace {
                            source: "cu_run_task".into(),
                            instruction: instruction.into(),
                            choice: label.into(),
                            candidates: screen.elements.len(),
                            options: screen
                                .elements
                                .iter()
                                .take(400)
                                .map(|e| e.label.clone())
                                .collect(),
                            probability: Some(d.top1()),
                            margin: Some(d.margin()),
                            local: why.is_none(),
                            reason: why.map(str::to_string),
                            saved_tokens: saved_tokens(d),
                            ..Trace::default()
                        },
                    ));
                };
                let outcome = crate::coordinate::run_mixed_task(
                    self.backend.as_mut(),
                    &mut driver,
                    task,
                    &mut self.coordinate_capture,
                    &mut self.verdicts,
                    cancel,
                    &mut on_decision,
                )?;
                let success = match outcome["status"].as_str() {
                    Some("completed") => Some(true),
                    Some("handed_back") => Some(false),
                    _ => None,
                };
                for (private, mut trace) in element_traces {
                    trace.success = success;
                    if private {
                        self.session.decisions += 1;
                        self.session.local += usize::from(trace.local);
                    } else {
                        self.log(trace);
                    }
                }
                outcome
            };
            if outcome["reason"] != "driver_error" && !driver.is_broken() {
                self.driver = Some(driver);
            } else {
                self.coordinate_capture = None;
            }
            return Ok(outcome);
        }
        self.coordinate_capture = None;
        let mut traces = Vec::new();
        let mut trace_states = Vec::new();
        let mut on_decision = |screen: &Observation,
                               instruction: &str,
                               label: &str,
                               d: &Decision,
                               why: Option<&str>| {
            let private = crate::task::private_observation(screen);
            trace_states.push(screen.state.clone());
            traces.push((
                private,
                Trace {
                    source: "cu_run_task".into(),
                    instruction: instruction.into(),
                    choice: label.into(),
                    candidates: screen.elements.len(),
                    options: screen
                        .elements
                        .iter()
                        .take(400)
                        .map(|e| e.label.clone())
                        .collect(),
                    probability: Some(d.top1()),
                    margin: Some(d.margin()),
                    local: why.is_none(),
                    reason: why.map(str::to_string),
                    saved_tokens: saved_tokens(d),
                    ..Trace::default()
                },
            ));
        };
        let driver: &mut dyn Driver = match &mut external {
            Some(driver) => driver,
            None => &mut simulated,
        };
        let mut memory = match Experience::load(&self.state) {
            Ok(memory) => memory,
            Err(e) => {
                tracing::warn!("experience was not read: {e:#}");
                Experience::default()
            }
        };
        let outcome = run_task_with_verdicts(
            self.backend.as_mut(),
            driver,
            task,
            cancel,
            &mut on_decision,
            Some(&mut memory),
            &mut self.verdicts,
            use_driver && self.collect_visual,
        )?;
        if let Err(e) = memory.save(&self.state) {
            tracing::warn!("experience was not stored: {e:#}");
        }
        // After an error the driver's state is unknown: start a new one next time.
        if outcome.reason != Some("driver_error")
            && external.as_ref().is_none_or(|d| !d.is_broken())
        {
            self.driver = external;
        }
        let success = match outcome.status {
            "completed" => Some(true),
            "handed_back" => Some(false),
            _ => None,
        };
        if use_driver {
            let code_count = if outcome.verified_clicks.is_empty() {
                0
            } else {
                self.backend.codes().map_or(0, |codes| codes.len())
            };
            for click in &outcome.verified_clicks {
                if let (Some((private, trace)), Some(state)) = (
                    traces.get_mut(click.decision),
                    trace_states.get(click.decision),
                ) {
                    if !*private && trace.candidates <= code_count.min(100) {
                        trace.state = Some(state.clone());
                        trace.visual = Some(click.visual.clone());
                        trace.verified_click = Some(crate::trace::VerifiedClick {
                            option_index: click.choice,
                            driver: "external".into(),
                        });
                    }
                }
            }
        }
        for (private, mut trace) in traces {
            trace.success = success;
            if private {
                self.session.decisions += 1;
                self.session.local += usize::from(trace.local);
            } else {
                self.log(trace);
            }
        }
        let mut out = serde_json::to_value(&outcome)?;
        out["driver"] = json!(if use_driver { "external" } else { "simulated" });
        if let Some(min) = self
            .local_tune_auto
            .filter(|_| use_driver && !outcome.verified_clicks.is_empty())
        {
            let args = parse(&json!({"local": true, "min_examples": min, "activate": true}))?;
            out["local_tune"] = match self.tune_local(&args, false, cancel) {
                Ok(result) => result,
                Err(error) => json!({"status": "error", "reason": format!("{error:#}")}),
            };
        }
        Ok(out)
    }

    /// `cu_locate`: a click point without candidate boxes.
    fn locate(&mut self, a: &LocateArgs, cancel: &AtomicBool) -> Result<Value> {
        let image = a
            .screen
            .image()?
            .context("cu_locate needs a screenshot: give image_path or image_base64")?;
        let request = LocateRequest {
            state: &a.screen.state,
            instruction: &a.instruction,
            image: &image,
            verify: a.verify.unwrap_or(Verify::Shortlist),
        };
        let strategy = a.proposal_strategy.unwrap_or(ProposalStrategy::Tile);
        let budget = a.proposal_budget.unwrap_or(MAX_PROPOSALS);
        let found = if strategy == ProposalStrategy::Bbox {
            let detector = self
                .bbox_detector
                .as_ref()
                .context("start the server with --screen-bbox-checkpoint <path>")?;
            locate_with_detector(self.backend.as_mut(), &request, cancel, budget, detector)?
        } else {
            locate_with(self.backend.as_mut(), &request, cancel, strategy, budget)?
        };
        // The experimental procedures have no safety calibration. Never turn
        // even a high-confidence diagnostic prediction into permission to act.
        let diagnostic = strategy != ProposalStrategy::Tile || budget != MAX_PROPOSALS;
        let doubt = found.doubt().or(diagnostic.then_some("diagnostic_only"));
        let choice = format!("point {:?}", found.point);
        if policy::is_private_text(&a.screen.state) {
            self.session.decisions += 1;
            self.session.local += usize::from(doubt.is_none());
        } else {
            self.log(Trace {
                source: "cu_locate".into(),
                instruction: a.instruction.clone(),
                choice,
                candidates: found.proposals,
                probability: Some(found.confidence),
                margin: Some(found.margin),
                local: doubt.is_none(),
                reason: doubt.map(str::to_string),
                ..Trace::default()
            });
        }
        let selected_trace = found.trace.get(found.selected);
        Ok(json!({
            "point": found.point,
            "diagnostic": diagnostic,
            "procedure": found.procedure,
            "gate_reason": found.doubt(),
            "proposal_source": selected_trace.map(|t| t.source.as_str()),
            "detector_confidence": selected_trace.and_then(|t| t.detector_confidence),
            "bbox": found.bbox,
            "act": doubt.is_none(),
            "reason": doubt,
            "confidence": found.confidence,
            "margin": found.margin,
            "levels": found.levels,
            "proposals": found.proposals,
            "forward_passes": found.forward_passes,
            "latency_ms": found.latency_ms.round(),
            "gate": gate_word(&found.gate),
        }))
    }

    /// What the configured driver can do. A missing permission is reported, never fatal.
    fn driver_diagnosis(&mut self) -> Option<Value> {
        if self.driver_command.is_empty() {
            return None;
        }
        let timeout = Duration::from_secs(5);
        let mut driver = match self.take_healthy_driver() {
            Ok(driver) => driver,
            Err(e) => return Some(json!({"ok": false, "error": format!("{e:#}")})),
        };
        match driver.diagnose(timeout) {
            Ok(report) => {
                if !driver.is_broken() {
                    self.driver = Some(driver);
                }
                Some(report)
            }
            Err(e) => {
                self.coordinate_capture = None;
                Some(json!({"ok": false, "error": format!("{e:#}")}))
            }
        }
    }

    fn status(&mut self) -> Result<Value> {
        let traces = TraceLog::new(&self.state).read()?;
        let decided: Vec<&Trace> = traces.iter().filter(|t| t.source != "caller").collect();
        let stored = Counters {
            decisions: decided.len(),
            local: decided.iter().filter(|t| t.local).count(),
            saved_tokens: decided
                .iter()
                .filter(|t| t.local)
                .map(|t| t.saved_tokens)
                .sum(),
        };
        // The gates of the default procedures on the served checkpoint.
        let profile = self.backend.image_profile();
        let verified = self
            .backend
            .gate(&VerifySettings::SHORTLIST_V2.procedure(true, true, profile));
        let single = self.backend.gate(&single_procedure(true, true, profile));
        let warning = verified.warning.clone().or_else(|| single.warning.clone());
        let gates = json!({"verified": gate_json(&verified), "single_pass": gate_json(&single)});
        let diagnosis = self.driver_diagnosis();
        let show = |c: &Counters| {
            json!({"decisions": c.decisions, "handled_locally": c.local,
                   "local_handling_rate": c.rate(), "estimated_saved_tokens": c.saved_tokens})
        };
        Ok(json!({
            "version": env!("CARGO_PKG_VERSION"),
            "model": self.backend.status(),
            "active_checkpoint": self.state.active()?.current().unwrap_or("base"),
            "gate": gates,
            "warning": warning,
            "driver": if self.driver_command.is_empty() { "simulated only" } else { "external" },
            "diagnosis": diagnosis,
            "state_dir": self.state.root(),
            "session": show(&self.session),
            "stored_traces": {"count": traces.len(), "ttl_days": TTL_DAYS, "totals": show(&stored)},
            "estimate_note": "saved tokens = input tokens of the decisions handled locally",
        }))
    }

    fn base(&self) -> Result<&PathBuf> {
        self.base_model_dir
            .as_ref()
            .context("the server was started without --model-dir")
    }

    fn inspect(&self, a: &InspectArgs) -> Result<Value> {
        let file = match a.file.as_deref().unwrap_or("readout") {
            "readout" => "readout.safetensors",
            "model" => "model.safetensors",
            other => anyhow::bail!("file is '{other}', expected readout or model"),
        };
        let dir = match self.state.active()?.current() {
            Some(name) => self.state.checkpoint(name)?,
            None => self.base()?.clone(),
        };
        let stats = sicu_tune::inspect_safetensors(&dir.join(file), a.filter.as_deref())?;
        let shown: Vec<_> = stats.iter().take(a.limit.min(1_000)).collect();
        Ok(json!({"file": file, "matching_tensors": stats.len(), "tensors": shown}))
    }

    fn tune_config(&self, a: &PlanArgs) -> Result<TuneConfig> {
        let mut finetune = FinetuneConfig::default();
        if let Some(name) = &a.optimizer {
            finetune.layer.optimizer = OptimizerKind::from_str_name(name)?.config();
        }
        Ok(TuneConfig {
            finetune,
            strategy: Strategy::from_str_name(a.strategy.as_deref().unwrap_or("auto"))?,
            finetune_mode: a
                .mode
                .as_deref()
                .map(sicu_tune::TuneMode::from_str_name)
                .transpose()?,
            max_samples_per_benchmark: Some(a.max_samples.max(1)),
            device: self.device,
            memory_budget_bytes: a
                .memory_budget_gb
                .map(|gb| (gb.max(0.0) * 1024.0 * 1024.0 * 1024.0) as u64),
            // `test` stays untouched; score it on purpose with bench_eval.
            evaluate_test: false,
            ..TuneConfig::default()
        })
    }

    /// The memory plan the self-improvement loop would follow now. Reads no weights.
    fn tune_plan(&self, a: &PlanArgs) -> Result<Value> {
        let plan = plan_for(self.base()?, &self.tune_config(a)?)?;
        Ok(
            json!({"chosen": plan.chosen, "reason": plan.reason, "summary": plan.summary(),
                  "plan": plan}),
        )
    }

    fn tune_local(&mut self, a: &TuneArgs, cap_val: bool, cancel: &AtomicBool) -> Result<Value> {
        use crate::learning::{pending, DEFAULT_MIN, MAX_BATCH};
        use std::sync::atomic::Ordering;

        let min = a.min_examples.unwrap_or(DEFAULT_MIN);
        anyhow::ensure!(
            (1..=MAX_BATCH).contains(&min),
            "min_examples must be between 1 and {MAX_BATCH}"
        );
        let _run_lock = self.state.tuning_lock()?;
        let cutoff = chrono::Utc::now() - chrono::Duration::days(TTL_DAYS);
        let (mut active, mut examples) = {
            let _lock = self.state.lock()?;
            let log = TraceLog::new(&self.state);
            log.expire()?;
            let mut active = self.state.active()?;
            active.consumed.retain(|_, at| *at >= cutoff);
            let examples = pending(log.read()?, &active.consumed);
            (active, examples)
        };
        if examples.len() < min {
            return Ok(
                json!({"status": "insufficient_examples", "pending": examples.len(), "required": min, "activated": false}),
            );
        }
        anyhow::ensure!(!cancel.load(Ordering::Relaxed), "cancelled");
        examples.truncate(MAX_BATCH);
        let name = a
            .name
            .clone()
            .unwrap_or_else(|| format!("local-{}", chrono::Utc::now().format("%Y%m%d-%H%M%S-%9f")));
        anyhow::ensure!(
            name != "base" && valid_name(&name),
            "invalid local checkpoint name"
        );
        let root = self.base()?.clone();
        let root_base = sicu_tune::identify_checkpoint(&root)?;
        let base = match active.current() {
            Some(name) => {
                anyhow::ensure!(
                    self.state.belongs_to(name, &root_base),
                    "active checkpoint {name} is missing or belongs to another base"
                );
                self.state.checkpoint(name)?
            }
            None => root,
        };
        anyhow::ensure!(
            name != root_base,
            "checkpoint name matches the original model identity"
        );
        let out = self.state.checkpoint(&name)?;
        anyhow::ensure!(
            out.symlink_metadata().is_err(),
            "checkpoint {name} already exists"
        );
        let plan = self.tune_config(&a.plan)?;
        anyhow::ensure!(
            plan.strategy != Strategy::Wsp,
            "local training needs layer LoRA"
        );
        let cfg = TuneConfig {
            max_samples_per_benchmark: cap_val.then_some(a.plan.max_samples.max(1)),
            use_vision: a.vision,
            image_profile: self.backend.image_profile(),
            plan_max_image_pixels: None,
            finetune: FinetuneConfig {
                epochs: a.epochs.clamp(1, 50),
                ..plan.finetune
            },
            edit_id: name.clone(),
            benchmarks: match &a.benchmarks {
                Some(spec) => sicu_bench::parse_benchmark_list(spec)?,
                None => sicu_core::types::BenchmarkId::ALL.to_vec(),
            },
            ..plan
        };
        let stage = sicu_tune::safety::StagingRoot::create(&out)?;
        let candidate = stage.path().join("result");
        let input = examples
            .iter()
            .map(|ex| ex.train_input())
            .collect::<Result<Vec<_>>>()?;
        // Drop the resident inference model before loading training weights. The backend
        // still points at the baseline until a batch is accepted and activated.
        self.switch_checkpoint(Some(base.clone()));
        let run = TuneRunner::run_local(&base, &self.data_root, &candidate, &cfg, &input)?;
        let _lock = self.state.lock()?;
        let live: BTreeMap<_, _> = pending(TraceLog::new(&self.state).read()?, &active.consumed)
            .into_iter()
            .map(|ex| (ex.key, ex.at))
            .collect();
        if examples.iter().any(|ex| live.get(&ex.key) != Some(&ex.at)) {
            return Ok(json!({"status": "records_changed", "activated": false}));
        }
        anyhow::ensure!(!cancel.load(Ordering::Relaxed), "cancelled");
        let improved = run.finetune_adopted;
        let activated = a.activate && improved;
        let result = json!({
            "status": if improved { "accepted" } else { "rejected" },
            "checkpoint": improved.then_some(&name),
            "baseline": active.current().unwrap_or("base"),
            "trained_examples": input.len(),
            "finetune_attempts": run.attempts,
            "finetune": run.finetune.as_ref().map(|f| json!({
                "mode": f.mode, "steps": f.steps, "losses": f.losses
            })),
            "val_overall_pct": [run.baseline_val_summary.overall_evaluated_avg_pct,
                                run.final_val_summary.overall_evaluated_avg_pct],
            "steps": run.iterations,
            "activated": activated
        });
        let processed_at = chrono::Utc::now();
        active
            .consumed
            .extend(examples.into_iter().map(|ex| (ex.key, processed_at)));
        active.local_run = Some(result.clone());
        if improved {
            std::fs::rename(&candidate, &out)?;
        }
        if activated {
            active.history.push(Some(name));
        }
        if let Err(error) = self.state.save_active(&active) {
            if improved {
                sicu_tune::remove_owned_dir(&out)?;
            }
            return Err(error);
        }
        if activated {
            self.switch_checkpoint(Some(out));
        }
        Ok(result)
    }

    /// Run the hybrid loop on local `train`/`val` data and keep the result as a checkpoint.
    fn tune_run(&mut self, a: &TuneArgs) -> Result<Value> {
        let _run_lock = self.state.tuning_lock()?;
        let name = a
            .name
            .clone()
            .unwrap_or_else(|| format!("tune-{}", chrono::Utc::now().format("%Y%m%d-%H%M%S")));
        anyhow::ensure!(
            valid_name(&name) && name != "base",
            "name '{name}' cannot be a checkpoint name"
        );
        let mut active = self.state.active()?;
        anyhow::ensure!(
            active.current() != Some(&name),
            "checkpoint {name} is being served; roll back first"
        );
        let plan = self.tune_config(&a.plan)?;
        let cfg = TuneConfig {
            max_iterations: a.max_iterations.min(16),
            use_vision: a.vision,
            allow_missing_images: a.allow_missing_images,
            finetune: FinetuneConfig {
                epochs: a.epochs.clamp(1, 50),
                ..plan.finetune
            },
            edit_id: name.clone(),
            benchmarks: match &a.benchmarks {
                Some(spec) => sicu_bench::parse_benchmark_list(spec)?,
                None => sicu_core::types::BenchmarkId::ALL.to_vec(),
            },
            ..plan
        };
        let probe = sicu_bench::EvalConfig {
            max_samples_per_benchmark: cfg.max_samples_per_benchmark,
            use_vision: cfg.use_vision,
            allow_missing_images: cfg.allow_missing_images,
            ..sicu_bench::EvalConfig::default()
        };
        sicu_bench::preflight(&self.data_root, &cfg.benchmarks, &probe)?;
        let out = self.state.checkpoint(&name)?;
        let run = TuneRunner::run(self.base()?, &self.data_root, &out, &cfg)?;
        let improved = run.iterations.iter().any(|it| it.decision == "adopted");
        let activated = a.activate && improved;
        if activated {
            active.history.push(Some(name.clone()));
            self.state.set_active(&active)?;
            self.switch_checkpoint(Some(out));
        }
        let steps: Vec<Value> = run
            .iterations
            .iter()
            .map(|it| json!({"method": it.method, "decision": it.decision, "reason": it.reason}))
            .collect();
        Ok(json!({
            "checkpoint": name,
            "plan": {"chosen": run.plan.chosen, "reason": run.plan.reason},
            "finetune_attempts": run.attempts,
            "finetune": run.finetune.as_ref().map(|f| json!({
                "mode": f.mode, "optimizer": f.optimizer, "losses": f.losses, "adopted": run.finetune_adopted})),
            "val_overall_pct": [run.baseline_val_summary.overall_evaluated_avg_pct,
                                run.final_val_summary.overall_evaluated_avg_pct],
            "steps": steps,
            "improved": improved,
            "activated": activated,
            "note": "selected on val only; test was not used",
        }))
    }

    fn tune_status(&self) -> Result<Value> {
        let active = self.state.active()?;
        let checkpoints: Vec<Value> = self
            .state
            .checkpoints()
            .into_iter()
            .map(|(name, base)| json!({"name": name, "base_model": base}))
            .collect();
        let base = match &self.base_model_dir {
            Some(dir) => Some(sicu_tune::identify_checkpoint(dir)?),
            None => None,
        };
        let cutoff = chrono::Utc::now() - chrono::Duration::days(TTL_DAYS);
        let consumed = active
            .consumed
            .iter()
            .filter(|(_, at)| **at >= cutoff)
            .map(|(key, at)| (key.clone(), *at))
            .collect();
        let pending_count =
            crate::learning::pending(TraceLog::new(&self.state).read()?, &consumed).len();
        Ok(json!({
            "base_model": base,
            "active": active.current().unwrap_or("base"),
            "history": active.history,
            "checkpoints": checkpoints,
            "local_tune_auto_min_examples": self.local_tune_auto,
            "last_local_run": active.local_run,
            "pending_local_examples": pending_count,

        }))
    }

    fn apply(&mut self, a: &ApplyArgs) -> Result<Value> {
        let _run_lock = self.state.tuning_lock()?;
        let recipe: WeightEditRecipe = match (&a.recipe, &a.recipe_path) {
            (Some(recipe), None) => serde_json::from_value(recipe.clone())?,
            (None, Some(path)) => serde_json::from_str(
                &std::fs::read_to_string(path)
                    .with_context(|| format!("failed to read {}", path.display()))?,
            )?,
            _ => anyhow::bail!("give either recipe or recipe_path"),
        };
        let name = recipe.recipe_id.clone();
        anyhow::ensure!(
            valid_name(&name) && name != "base",
            "recipe_id '{name}' cannot be a checkpoint name"
        );
        let mut active = self.state.active()?;
        anyhow::ensure!(
            active.current() != Some(&name),
            "checkpoint {name} is being served; roll back first"
        );
        let out = self.state.checkpoint(&name)?;
        let check = sicu_tune::apply_recipe_cow(self.base()?, &out, &recipe)?;
        anyhow::ensure!(
            check.passed,
            "rejected: tensors with NaN or Inf: {:?}, mismatched: {:?}",
            check.nan_inf_tensors,
            check.mismatched_keys
        );
        if a.activate {
            active.history.push(Some(name.clone()));
            self.state.set_active(&active)?;
            self.switch_checkpoint(Some(out));
        }
        Ok(json!({
            "checkpoint": name, "tensors_checked": check.total_tensors, "activated": a.activate,
            "note": "integrity was checked, accuracy was not: compare with bench_eval",
        }))
    }

    fn rollback(&mut self, a: &RollbackArgs) -> Result<Value> {
        let _run_lock = self.state.tuning_lock()?;
        let mut active = self.state.active()?;
        let before = active.current().unwrap_or("base").to_string();
        match a.to.as_deref() {
            None => {
                active.history.pop();
            }
            Some("base") => active.history.clear(),
            Some(name) => {
                let base = sicu_tune::identify_checkpoint(self.base()?)?;
                anyhow::ensure!(
                    self.state.belongs_to(name, &base),
                    "there is no checkpoint '{name}' of this base model"
                );
                active.history.push(Some(name.into()));
            }
        }
        let now = active.current().map(str::to_string);
        let dir = match &now {
            Some(name) => Some(self.state.checkpoint(name)?),
            None => self.base_model_dir.clone(),
        };
        if before != now.as_deref().unwrap_or("base") {
            self.state.set_active(&active)?;
            self.switch_checkpoint(dir);
        }
        Ok(json!({"before": before, "active": now.as_deref().unwrap_or("base")}))
    }

    fn bench(&mut self, a: &BenchArgs) -> Result<Value> {
        let list = match &a.benchmarks {
            Some(spec) => sicu_bench::parse_benchmark_list(spec)?,
            None => sicu_core::types::BenchmarkId::ALL.to_vec(),
        };
        let split = a.split.as_deref().unwrap_or("val");
        let cfg = sicu_bench::EvalConfig {
            max_samples_per_benchmark: Some(a.max_samples.max(1)),
            use_vision: a.vision,
            allow_missing_images: a.allow_missing_images,
            eval_split: Some(
                DatasetSplit::from_str_name(split)
                    .with_context(|| format!("split is '{split}', expected train, val or test"))?,
            ),
            ..sicu_bench::EvalConfig::default()
        };
        sicu_bench::preflight(&self.data_root, &list, &cfg)?;
        let label = self.state.active()?.current().unwrap_or("base").to_string();
        let engine = self.backend.engine()?;
        let (summary, _) =
            sicu_bench::evaluate_all_benchmarks(engine, &self.data_root, &list, &cfg, &label)?;
        let results: BTreeMap<String, Value> = summary
            .benchmarks
            .iter()
            .map(|r| {
                let s = r.stats.as_ref();
                let value = json!({
                    "accuracy_pct": r.accuracy_pct, "samples": r.sample_count,
                    "wilson_95_pct": s.map(|s| [s.wilson_low_pct, s.wilson_high_pct]),
                    "missing_images": s.map(|s| s.missing_image_count),
                });
                (format!("{:?}", r.benchmark), value)
            })
            .collect();
        Ok(
            json!({"checkpoint": label, "split": split, "results": results,
                  "note": "choice between at most 8 candidates, not the official metrics"}),
        )
    }
}

fn schema(required: &[&str], properties: Value) -> Value {
    json!({"type": "object", "properties": properties, "required": required})
}

/// `base` with the members of `more` added.
fn with(mut base: Value, more: Value) -> Value {
    if let (Some(a), Value::Object(b)) = (base.as_object_mut(), more) {
        a.extend(b);
    }
    base
}

/// `tools/list`. The texts are short on purpose: they cost the client tokens in every session.
pub fn list() -> Value {
    let string = |d: &str| json!({"type": "string", "description": d});
    let flag = |d: &str| json!({"type": "boolean", "description": d});
    let count = |d: &str, max: usize| json!({"type": "integer", "minimum": 1, "maximum": max, "description": d});
    let bbox = json!({"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4,
                      "description": "[x1,y1,x2,y2], 0-1000 of the screen"});
    let candidates = json!({"type": "array", "minItems": 1, "maxItems": crate::decide::MAX_CANDIDATES,
        "items": {"type": "object", "properties":
            {"id": {"type": "string"}, "label": {"type": "string"}, "bbox": bbox}}});
    let element = json!({"type": "object", "required": ["id"], "properties": {
        "id": {"type": "string"}, "label": {"type": "string"}, "bbox": bbox,
        "role": string("button, link, textbox, password, ..."), "sensitive": {"type": "boolean"}}});
    let rotations = count(
        "Average over this many option orders. Costs that many times the passes",
        8,
    );
    let screen = json!({
        "state": string("Screen in words: window title, visible text"),
        "image_path": string("Screenshot file (PNG, JPEG, WebP)"),
        "image_base64": string("Screenshot, instead of image_path"),
        "diagnostic": flag("Use legacy offline decision scoring, including text-only inputs"),
    });
    let verify = json!({"type": "string", "enum": ["off", "shortlist", "full"],
        "description": "Zoom verification of boxes on the screenshot (default shortlist when \
                        there is a screenshot with boxes and no rotations; off: one pass)"});
    let question = json!({"instruction": string("What to find or decide"),
                          "candidates": candidates, "rotations": rotations, "verify": verify});
    let mark = flag("Draw candidate boxes on the screenshot (default true)");
    let decide = with(
        with(screen.clone(), question.clone()),
        json!({"mark": mark, "top_k": count("Ranking length", 1_000)}),
    );
    let target = schema(
        &[],
        json!({
            "point": {"type": "array", "items": {"type": "number", "minimum": 0, "maximum": 1000},
                      "minItems": 2, "maxItems": 2},
            "bbox": bbox, "act": flag("False vetoes execution")}),
    );
    let action = |kind: &str, fields: &[&str], properties: Value| {
        let required = ["type"]
            .into_iter()
            .chain(fields.iter().copied())
            .collect::<Vec<_>>();
        schema(
            &required,
            with(json!({"type": {"const": kind}}), properties),
        )
    };
    let coordinate_action = json!({"oneOf": [
        action("click", &[], json!({})),
        action("double_click", &[], json!({})),
        action("right_click", &[], json!({})),
        action("type", &["text"], json!({"text": string("Text to enter in the focused field")})),
        action("press_key", &["key"], json!({"key": string("Key or chord, e.g. cmd+a")})),
        action("scroll", &["direction", "amount"], json!({
            "direction": {"enum": ["up", "down", "left", "right"]},
            "amount": {"type": "number", "minimum": 0.01, "maximum": 5, "description": "Pages"}
        })),
        action("drag", &["to"], json!({"to": schema(&["instruction"], json!({
            "instruction": string("What to drop onto"), "target": target
        }))}))
    ]});
    let read = json!({"readOnlyHint": true, "openWorldHint": false});
    let write = json!({"readOnlyHint": false, "destructiveHint": false, "openWorldHint": false});
    let destroy = json!({"readOnlyHint": false, "destructiveHint": true, "openWorldHint": false});
    let tool = |name: &str, description: &str, input: Value, hints: &Value| json!({"name": name, "description": description, "inputSchema": input, "annotations": hints});
    json!([
        tool(
            "cu_decide",
            "Choose one of 1-20000 candidates on a current screenshot. act=false means: \
              decide yourself, reason says why.",
            schema(&["instruction", "candidates"], decide.clone()),
            &read
        ),
        tool(
            "cu_decide_batch",
            "Up to 64 questions about one screen. mark=false is fastest: the \
              screenshot is then encoded once.",
            schema(
                &["questions"],
                with(
                    screen.clone(),
                    json!({"mark": mark,
                "questions": {"type": "array", "minItems": 1, "maxItems": MAX_QUESTIONS,
                    "items": schema(&["instruction", "candidates"], question)}})
                )
            ),
            &read
        ),
        tool(
            "cu_verify",
            "Is a claim about the screen true? certain=false means: check yourself.",
            schema(
                &["claim"],
                with(
                    screen.clone(),
                    json!({"claim": {"type": "string"}, "rotations": rotations})
                )
            ),
            &read
        ),
        tool(
            "cu_rank",
            "Rank candidates and return the best top_k.",
            schema(&["instruction", "candidates"], decide),
            &read
        ),
        tool(
            "cu_choose_action",
            "Next action towards a goal: first its kind, then its target. \
              Nothing is executed.",
            schema(
                &["goal", "elements"],
                with(
                    screen.clone(),
                    json!({"goal": {"type": "string"},
                "elements": {"type": "array", "items": element}, "rotations": rotations,
                "verify": verify})
                )
            ),
            &read
        ),
        tool(
            "cu_capture",
            "Capture the configured coordinate driver's current view and return a short-lived capture_id.",
            schema(&[], json!({})),
            &read
        ),
        tool(
            "cu_target",
            "Switch the configured external screen driver to another application and clear any active coordinate capture.",
            schema(
                &["app"],
                json!({"app": {"type": "string", "minLength": 1, "maxLength": 256,
                               "description": "Application name to target"}})
            ),
            &write
        ),
        tool(
            "cu_observe",
            "Observe the current screen safely: hides sensitive screens and strips field values.",
            schema(
                &[],
                json!({"simulated": flag("Observe the built-in simulated screen")})
            ),
            &read
        ),
        tool(
            "cu_run_task",
            "Run a task on the screen: observe, decide, act, verify. Hands back \
              with a reason when unsure, when nothing changes, or before anything irreversible or \
              sensitive.",
            schema(
                &["goal"],
                json!({
                "goal": {"type": "string"},
                "steps": {"type": "array", "description": "Plan, one action each (recommended)",
                    "items": schema(&["instruction"], json!({"instruction": {"type": "string"},
                        "expect": string("Text that must newly appear after the action"),
                        "capture_id": string("Current cu_capture ID, required with supplied geometry"),
                        "target": target, "action": coordinate_action}))},
                "inputs": {"type": "object", "additionalProperties": {"type": "string"},
                           "description": "Text to type, by element id or label"},
                "max_steps": count("Default 15", crate::task::MAX_STEPS),
                "max_seconds": count("Default 120", crate::task::MAX_SECONDS as usize),
                "rotations": rotations,
                "verify": verify,
                "simulated": flag("Use the built-in simulated screen")})
            ),
            &destroy
        ),
        tool(
            "cu_locate",
            "Click point for an instruction on a screenshot, without candidate boxes: \
              zooms in tile by tile, then verifies element proposals. act=false means: \
              check yourself.",
            schema(
                &["instruction"],
                with(
                    screen.clone(),
                    json!({"instruction": string("What to click"), "verify": verify,
                    "proposal_strategy":{"type":"string","enum":["tile","beam","screen","icons","bbox"],
                        "description":"Default tile. Multi-threshold two-tile beam (beam), full-screen OCR + edges (screen), local OmniParser (icons), and the native screen bbox checkpoint (bbox, --screen-bbox-checkpoint) are diagnostic only."},
                    "proposal_budget":{"type":"integer","minimum":2,"maximum":48,
                        "description":"Default 48. Other budgets are diagnostic only."}})
                )
            ),
            &read
        ),
        tool(
            "cu_record_trace",
            "Store what you chose yourself, for later tuning. Masked; password \
              and payment screens are not stored.",
            schema(
                &["instruction", "choice"],
                json!({"instruction": {"type": "string"},
                "state": {"type": "string"}, "choice": {"type": "string"},
                "candidates": {"type": "integer", "minimum": 0},
                "success": {"type": "boolean"}})
            ),
            &write
        ),
        tool(
            "cu_trace_purge",
            "Delete expired traces, or all.",
            schema(&[], json!({"all": {"type": "boolean"}})),
            &destroy
        ),
        tool(
            "cu_status",
            "Model, memory, caches, local-handling rate, estimated saved tokens.",
            schema(&[], json!({})),
            &read
        ),
        tool(
            "wsp_inspect",
            "Tensor statistics of the served checkpoint.",
            schema(
                &[],
                json!({"file": {"type": "string", "enum": ["readout", "model"]},
                "filter": string("Part of the tensor name"), "limit": count("Default 50", 1_000)})
            ),
            &read
        ),
        tool(
            "tune_status",
            "Base model, tuned checkpoints and which one is served.",
            schema(&[], json!({})),
            &read
        ),
        tool(
            "tune_plan",
            "Memory plan for self-improvement: which mode fits now (lora on every text layer, \
              lora_back on the last quarter, tail_full, tail_lora or head fine-tune of the \
              decision tail, else WSP) and the estimated peak of each. Trains nothing.",
            schema(
                &[],
                json!({"strategy": {"type": "string", "enum": ["auto", "finetune", "wsp"]},
                "mode": {"type": "string", "enum": MODES,
                         "description": "Start the ladder at this mode"},
                "optimizer": {"type": "string", "enum": OptimizerKind::NAMES,
                              "description": "Optimizer of lora and lora_back (default adamw)"},
                "memory_budget_gb": {"type": "number", "minimum": 0},
                "max_samples": count("Per benchmark (default 8)", 10_000)})
            ),
            &read
        ),
        tool(
            "tune_run",
            "Improve the model on local train data: fine-tune if memory allows, then WSP; \
              every candidate must beat the base on val or is rolled back. Saves a checkpoint \
              in the state directory; the base model is never changed.",
            schema(
                &[],
                json!({"strategy": {"type": "string", "enum": ["auto", "finetune", "wsp"]},
                "mode": {"type": "string", "enum": MODES,
                         "description": "Start the ladder at this mode"},
                "optimizer": {"type": "string", "enum": OptimizerKind::NAMES,
                              "description": "Optimizer of lora and lora_back (default adamw)"},
                "local": flag("Fit only verified local clicks (default false)"),
                "min_examples": count("New verified local examples required (default 50)", 1000),
                "name": string("Checkpoint name (defaults to a timestamp)"),
                "benchmarks": string("Comma-separated names (default all)"),
                "memory_budget_gb": {"type": "number", "minimum": 0},
                "max_samples": count("Per benchmark (default 8)", 10_000),
                "max_iterations": count("WSP hypotheses (default 4)", 16),
                "epochs": count("Fine-tune epochs (default 3)", 50),
                "vision": {"type": "boolean"},
                "allow_missing_images": {"type": "boolean"},
                "activate": flag("Serve it if anything was adopted (default false)")})
            ),
            &write
        ),
        tool(
            "tune_apply",
            "Build an edited checkpoint from a Weight-Edit recipe in the state \
              directory. The base model is never changed.",
            schema(
                &[],
                json!({"recipe": {"type": "object"}, "recipe_path": {"type": "string"},
                "activate": flag("Serve it from now on (default false)")})
            ),
            &write
        ),
        tool(
            "tune_rollback",
            "Serve the previous checkpoint, or the one named in 'to' (or 'base').",
            schema(&[], json!({"to": {"type": "string"}})),
            &write
        ),
        tool(
            "bench_eval",
            "Score the served checkpoint on local benchmark data.",
            schema(
                &[],
                json!({"benchmarks": string("Comma-separated names (default all)"),
                "split": {"type": "string", "enum": ["train", "val", "test"]},
                "max_samples": count("Per benchmark (default 8)", 10_000),
                "vision": {"type": "boolean"},
                "allow_missing_images": {"type": "boolean"}})
            ),
            &read
        ),
    ])
}
