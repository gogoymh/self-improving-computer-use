//! What answers a multiple-choice question: the real engine, or a keyword matcher for demos.

use crate::gate::{self, Book, Gate};
use anyhow::{Context, Result};
use image::DynamicImage;
use serde_json::{json, Value};
use sicu_core::prompt::DecisionQuestion;
use sicu_engine::{DecisionEngine, DecisionOutput, EngineOptions, ImageProfile, Scorer};
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

pub struct Answer {
    /// One probability per option.
    pub probabilities: Vec<f32>,
    /// One logit per option; the probabilities are their softmax.
    pub logits: Vec<f32>,
    pub input_tokens: usize,
    pub latency_ms: f64,
}

pub trait Backend: Send {
    /// Answer codes in option order; their number limits the options of one pass.
    fn codes(&mut self) -> Result<Vec<String>>;
    fn decide(
        &mut self,
        question: &DecisionQuestion,
        image: Option<&DynamicImage>,
    ) -> Result<Answer>;
    /// Use another checkpoint from the next question on.
    fn switch_checkpoint(&mut self, dir: Option<PathBuf>);
    fn status(&self) -> Value;
    /// Resolution profile of screenshots; part of every procedure string.
    fn image_profile(&self) -> ImageProfile;
    /// The confidence gate of decisions made by `procedure` on the served checkpoint.
    fn gate(&mut self, procedure: &str) -> Gate;
    /// The highest risk probability of a harmless action, see [`crate::risk`].
    fn risk_limit(&mut self) -> f32 {
        gate::CONSERVATIVE_RISK
    }
    /// `false` if the answers do not come from a model that understands the question.
    fn is_model(&self) -> bool {
        true
    }
    /// The loaded engine, for evaluation.
    fn engine(&mut self) -> Result<&DecisionEngine> {
        anyhow::bail!("this server runs without a model")
    }
}

/// The decision model. It is loaded by the first question and then stays resident.
pub struct EngineBackend {
    model_dir: Option<PathBuf>,
    options: EngineOptions,
    engine: Option<DecisionEngine>,
    decision_calls: u64,
    gates: Book,
    /// Fingerprint of `model_dir`, computed once per checkpoint.
    fingerprint: Option<String>,
    /// Gates resolved for the served checkpoint, by procedure.
    resolved: std::collections::HashMap<String, Gate>,
}

impl EngineBackend {
    pub fn new(model_dir: Option<PathBuf>, options: EngineOptions, gates: Book) -> Self {
        Self {
            model_dir,
            options,
            engine: None,
            decision_calls: 0,
            gates,
            fingerprint: None,
            resolved: Default::default(),
        }
    }

    /// Attempts to answer a question, including calls that returned an error.
    pub fn decision_calls(&self) -> u64 {
        self.decision_calls
    }

    /// Full-content fingerprint of the served checkpoint (seconds for a 4 GB model, then kept).
    pub fn fingerprint(&mut self) -> Result<String> {
        if let Some(f) = &self.fingerprint {
            return Ok(f.clone());
        }
        let dir = self
            .model_dir
            .as_ref()
            .context("no model: start the server with --model-dir <checkpoint>")?;
        let start = Instant::now();
        let f = sicu_engine::checkpoint_fingerprint(dir)?;
        tracing::info!(
            "checkpoint {} fingerprint {} in {:.1}s",
            dir.display(),
            gate::short(&f),
            start.elapsed().as_secs_f64()
        );
        self.fingerprint = Some(f.clone());
        Ok(f)
    }

    fn load(&mut self) -> Result<&DecisionEngine> {
        if self.engine.is_none() {
            let dir = self
                .model_dir
                .as_ref()
                .context("no model: start the server with --model-dir <checkpoint>")?;
            tracing::info!("loading model from {}", dir.display());
            self.engine = Some(DecisionEngine::load(dir, self.options.clone())?);
        }
        self.engine.as_ref().context("engine is loaded")
    }
}

impl Backend for EngineBackend {
    fn codes(&mut self) -> Result<Vec<String>> {
        Ok(self.load()?.decision_cfg.codes.clone())
    }

    fn decide(
        &mut self,
        question: &DecisionQuestion,
        image: Option<&DynamicImage>,
    ) -> Result<Answer> {
        self.decision_calls += 1;
        let engine = self.load()?;
        anyhow::ensure!(
            image.is_none() || engine.model.vision.is_some(),
            "this checkpoint has no vision encoder"
        );
        let out = engine.decide(question, image, false)?;
        anyhow::ensure!(
            out.probabilities.iter().all(|p| p.is_finite()),
            "the model returned a non-finite probability"
        );
        Ok(Answer {
            probabilities: out.probabilities,
            logits: out.logits,
            input_tokens: out.input_tokens,
            latency_ms: out.latency_ms,
        })
    }

    fn switch_checkpoint(&mut self, dir: Option<PathBuf>) {
        tracing::info!("serving checkpoint {:?} from the next question on", dir);
        self.model_dir = dir;
        self.engine = None;
        self.fingerprint = None;
        self.resolved.clear();
    }

    fn image_profile(&self) -> ImageProfile {
        self.options.image_profile
    }

    fn gate(&mut self, procedure: &str) -> Gate {
        if let Some(g) = self.resolved.get(procedure) {
            return g.clone();
        }
        match self.fingerprint() {
            Ok(f) => {
                let g = self.gates.resolve(procedure, &f);
                self.resolved.insert(procedure.to_string(), g.clone());
                g
            }
            Err(e) => Gate {
                warning: Some(format!("checkpoint fingerprint failed: {e:#}")),
                ..Gate::conservative(procedure, "unknown")
            },
        }
    }

    fn risk_limit(&mut self) -> f32 {
        let known = self.fingerprint().ok();
        let limit = known.and_then(|f| self.gates.risk_limit(crate::risk::PROCEDURE, &f));
        limit.unwrap_or(gate::CONSERVATIVE_RISK)
    }

    fn status(&self) -> Value {
        let accel = match &self.engine {
            Some(e) => sicu_engine::accel::status_for(&e.model.device),
            None => sicu_engine::accel::status_for_choice(self.options.device),
        };
        json!({
            "kind": "engine",
            "model_dir": self.model_dir,
            "loaded": self.engine.is_some(),
            "device": self.engine.as_ref().map(|e| &e.device_name),
            "accelerator": {"path": accel.path(), "reason": accel.reason},
            "peak_rss_mb": self.engine.as_ref().map(|e| e.memory.peak_mb().round()),
            "cache": self.engine.as_ref().map(|e| e.cache_stats()),
        })
    }

    fn engine(&mut self) -> Result<&DecisionEngine> {
        self.load()
    }
}

/// Picks the option that shares the most words with the instruction. It lets people try the tools
/// and the task loop without downloading a model, and makes the tests deterministic.
#[derive(Default)]
pub struct KeywordBackend {
    decisions: u64,
}

/// Label and instruction of an evidence question (see `judge::evidence_question`).
fn quoted_label_and_instruction(question: &DecisionQuestion) -> Option<(&str, &str)> {
    let rest = question.instructions.strip_prefix("Instruction: \"")?;
    let (instruction, rest) = rest.split_once("\". Is \"")?;
    Some((rest.rsplit_once("\" the right")?.0, instruction))
}

fn words(text: &str) -> HashSet<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| {
            (w.len() > 1 || w.bytes().all(|b| b.is_ascii_digit()))
                && !matches!(*w, "the" | "to" | "at" | "bbox" | "click" | "on")
        })
        .map(str::to_string)
        .collect()
}

impl Backend for KeywordBackend {
    fn codes(&mut self) -> Result<Vec<String>> {
        Ok((0..255).map(|i| format!("#{i}")).collect())
    }

    fn decide(
        &mut self,
        question: &DecisionQuestion,
        _image: Option<&DynamicImage>,
    ) -> Result<Answer> {
        self.decisions += 1;
        if let Some((label, instruction)) = quoted_label_and_instruction(question) {
            let yes = !words(label).is_disjoint(&words(instruction));
            let logits = if yes { vec![6.0, 0.0] } else { vec![0.0, 6.0] };
            return Ok(Answer {
                probabilities: sicu_engine::verify::softmax_and_argmax(&logits).0,
                logits,
                input_tokens: question.state.len() / 4,
                latency_ms: 0.0,
            });
        }
        let wanted = words(&question.instructions);
        let scores: Vec<f32> = question
            .options
            .iter()
            .map(|(key, desc)| {
                let label = desc.split(" at bbox ").next().unwrap_or(desc);
                let have = words(&format!("{key} {label}"));
                let shared = have.intersection(&wanted).count() as f32;
                (6.0 * shared).exp()
            })
            .collect();
        let total: f32 = scores.iter().sum();
        Ok(Answer {
            probabilities: scores.iter().map(|s| s / total).collect(),
            logits: scores.iter().map(|s| s.ln()).collect(),
            input_tokens: question.state.len() / 4,
            latency_ms: 0.0,
        })
    }

    fn switch_checkpoint(&mut self, _dir: Option<PathBuf>) {}

    fn image_profile(&self) -> ImageProfile {
        ImageProfile::FastCpu
    }

    /// Word matching is no model to calibrate; the demo keeps the old single-pass thresholds.
    fn gate(&mut self, procedure: &str) -> Gate {
        Gate::legacy(procedure)
    }

    /// Word matching cannot tell what a button does.
    fn is_model(&self) -> bool {
        false
    }

    fn status(&self) -> Value {
        json!({"kind": "keyword-demo", "loaded": true, "decisions": self.decisions,
               "note": "word matching for demos, not the decision model"})
    }
}

/// A backend as the shared verifier's scorer; a set cancel flag stops it before the next pass.
pub struct BackendScorer<'a> {
    backend: &'a mut dyn Backend,
    cancel: Option<&'a AtomicBool>,
}

impl<'a> BackendScorer<'a> {
    pub fn new(backend: &'a mut dyn Backend, cancel: Option<&'a AtomicBool>) -> Self {
        Self { backend, cancel }
    }
}

impl Scorer for BackendScorer<'_> {
    fn score(
        &mut self,
        question: &DecisionQuestion,
        image: Option<&DynamicImage>,
        _capture_hidden: bool,
    ) -> Result<DecisionOutput> {
        if let Some(cancel) = self.cancel {
            anyhow::ensure!(!cancel.load(Ordering::Relaxed), "cancelled");
        }
        let a = self.backend.decide(question, image)?;
        anyhow::ensure!(
            a.logits.len() == question.options.len() && a.probabilities.len() == a.logits.len(),
            "the model answered for {} of {} options",
            a.logits.len(),
            question.options.len()
        );
        let best_index = (0..a.probabilities.len()).fold(0, |b, i| {
            if a.probabilities[i] > a.probabilities[b] {
                i
            } else {
                b
            }
        });
        Ok(DecisionOutput {
            best_index,
            best_key: question
                .options
                .get(best_index)
                .map(|o| o.0.clone())
                .unwrap_or_default(),
            probabilities: a.probabilities,
            logits: a.logits,
            latency_ms: a.latency_ms,
            input_tokens: a.input_tokens,
            last_hidden: None,
            option_hiddens: Vec::new(),
            layer23_probe: None,
            tail_input: None,
        })
    }
}
