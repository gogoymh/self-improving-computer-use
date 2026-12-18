//! A model and a screen that tests script.
#![allow(dead_code)]

use anyhow::Result;
use base64::Engine as _;
use image::{DynamicImage, GenericImageView};
use serde_json::{json, Value};
use sicu_core::prompt::DecisionQuestion;
use sicu_mcp::backend::{Answer, Backend};
use sicu_mcp::decide::Decision;
use sicu_mcp::driver::{Action, Driver, Observation};
use sicu_mcp::gate::Gate;
use sicu_mcp::task::{run_task, Outcome, Task};
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

/// Knows which label is right, says so with certainty, and finds every button harmless unless
/// told otherwise: whatever stops a task run with it is not the model.
#[derive(Default)]
pub struct Oracle {
    /// Labels that are the right answer when they are offered.
    pub right: Vec<String>,
    /// Texts that make a risk question answer "risky".
    pub risky: Vec<String>,
    /// Every question that was asked.
    pub asked: Vec<DecisionQuestion>,
    pub images: Vec<Option<(u32, u32)>>,
}

impl Oracle {
    pub fn knows(right: &[&str]) -> Self {
        Self {
            right: right.iter().map(|s| s.to_string()).collect(),
            ..Self::default()
        }
    }
}

impl Backend for Oracle {
    fn codes(&mut self) -> Result<Vec<String>> {
        Ok((0..255).map(|i| i.to_string()).collect())
    }

    fn decide(&mut self, q: &DecisionQuestion, image: Option<&DynamicImage>) -> Result<Answer> {
        self.asked.push(q.clone());
        self.images.push(image.map(GenericImageView::dimensions));
        let keys: Vec<&str> = q.options.iter().map(|o| o.0.as_str()).collect();
        let names = |text: &str| self.right.iter().any(|r| text.contains(r.as_str()));
        let all = format!("{} {}", q.state, q.instructions);
        let at = |key: &str| keys.iter().position(|k| *k == key).unwrap();
        let best = if keys.contains(&"risky") {
            let bad = self.risky.iter().any(|r| all.contains(r.as_str()));
            at(if bad { "risky" } else { "safe" })
        } else if keys.contains(&"yes") {
            // The name under judgement, not the instruction that quotes the right label.
            let judged = q
                .instructions
                .split("Is \"")
                .nth(1)
                .and_then(|rest| rest.split('"').next())
                .or_else(|| q.state.split("Element label: ").nth(1))
                .unwrap_or("");
            at(if names(judged) { "yes" } else { "no" })
        } else {
            let found = q
                .options
                .iter()
                .position(|(k, d)| names(&format!("{k} {d}")));
            found.unwrap_or(0) // like the real model: with nothing right, still sure of something
        };
        let n = keys.len();
        let logits: Vec<f32> = (0..n).map(|i| if i == best { 12.0 } else { 0.0 }).collect();
        let (probabilities, _) = sicu_engine::verify::softmax_and_argmax(&logits);
        Ok(Answer {
            probabilities,
            logits,
            input_tokens: 10,
            latency_ms: 0.0,
        })
    }

    fn switch_checkpoint(&mut self, _: Option<PathBuf>) {}

    fn status(&self) -> Value {
        json!({})
    }

    fn image_profile(&self) -> sicu_engine::ImageProfile {
        sicu_engine::ImageProfile::FastCpu
    }

    fn gate(&mut self, procedure: &str) -> Gate {
        Gate::legacy(procedure)
    }
}

pub fn test_image(color: [u8; 3]) -> String {
    let mut png = std::io::Cursor::new(Vec::new());
    image::RgbImage::from_pixel(160, 100, image::Rgb(color))
        .write_to(&mut png, image::ImageFormat::Png)
        .unwrap();
    base64::engine::general_purpose::STANDARD.encode(png.into_inner())
}

/// A screen described as JSON by a function of the actions done so far and of the looks taken.
pub struct Screen<F: FnMut(&[Action], usize) -> Value> {
    pub show: F,
    pub acts: Vec<Action>,
    pub looks: usize,
}

impl<F: FnMut(&[Action], usize) -> Value> Screen<F> {
    pub fn new(show: F) -> Self {
        Self {
            show,
            acts: Vec::new(),
            looks: 0,
        }
    }

    pub fn targets(&self) -> Vec<&str> {
        self.acts.iter().filter_map(Action::target).collect()
    }
}

impl<F: FnMut(&[Action], usize) -> Value> Driver for Screen<F> {
    fn observe(&mut self, _: Duration) -> Result<Observation> {
        self.looks += 1;
        Ok(serde_json::from_value((self.show)(&self.acts, self.looks))?)
    }

    fn observe_visual(&mut self, timeout: Duration) -> Result<Observation> {
        let mut screen = self.observe(timeout)?;
        if screen.image_path.is_none() && screen.image_base64.is_none() && !screen.simulated {
            screen.image_base64 = Some(test_image([170, 180, 190]));
        }
        Ok(screen)
    }

    fn act(&mut self, action: &Action, _: Duration) -> Result<()> {
        self.acts.push(action.clone());
        Ok(())
    }
}

pub fn task(value: Value) -> Task {
    serde_json::from_value(value).unwrap()
}

pub fn run(backend: &mut dyn Backend, driver: &mut dyn Driver, value: Value) -> Outcome {
    let cancel = AtomicBool::new(false);
    let mut ignore = |_: &Observation, _: &str, _: &str, _: &Decision, _: Option<&str>| {};
    run_task(backend, driver, &task(value), &cancel, &mut ignore).unwrap()
}
