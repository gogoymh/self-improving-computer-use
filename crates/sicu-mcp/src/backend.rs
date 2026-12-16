//! What answers a multiple-choice question: the real engine, or a keyword matcher for demos.

use anyhow::{Context, Result};
use image::DynamicImage;
use serde_json::{json, Value};
use sicu_core::prompt::DecisionQuestion;
use sicu_engine::{DecisionEngine, EngineOptions};
use std::collections::HashSet;
use std::path::PathBuf;

pub struct Answer {
    /// One probability per option.
    pub probabilities: Vec<f32>,
    pub input_tokens: usize,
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
}

impl EngineBackend {
    pub fn new(model_dir: Option<PathBuf>, options: EngineOptions) -> Self {
        Self {
            model_dir,
            options,
            engine: None,
        }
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
            input_tokens: out.input_tokens,
        })
    }

    fn switch_checkpoint(&mut self, dir: Option<PathBuf>) {
        self.model_dir = dir;
        self.engine = None;
    }

    fn status(&self) -> Value {
        json!({
            "kind": "engine",
            "model_dir": self.model_dir,
            "loaded": self.engine.is_some(),
            "device": self.engine.as_ref().map(|e| &e.device_name),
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
            input_tokens: question.state.len() / 4,
        })
    }

    fn switch_checkpoint(&mut self, _dir: Option<PathBuf>) {}

    fn status(&self) -> Value {
        json!({"kind": "keyword-demo", "loaded": true, "decisions": self.decisions,
               "note": "word matching for demos, not the decision model"})
    }
}
