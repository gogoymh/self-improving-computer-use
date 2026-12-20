//! Regression tests for checkpoint-scoped text and visual risk verdict caching.

use anyhow::Result;
use base64::Engine as _;
use image::DynamicImage;
use serde_json::{json, Value};
use sicu_core::prompt::DecisionQuestion;
use sicu_mcp::backend::{Answer, Backend};
use sicu_mcp::gate::Gate;
use sicu_mcp::state::StateDir;
use sicu_mcp::tools::Tools;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

struct CountingModel {
    checkpoint: String,
    risk_passes: Arc<AtomicUsize>,
    total_passes: Arc<AtomicUsize>,
}

impl CountingModel {
    fn new(
        checkpoint: &str,
        risk_passes: Arc<AtomicUsize>,
        total_passes: Arc<AtomicUsize>,
    ) -> Self {
        Self {
            checkpoint: checkpoint.to_string(),
            risk_passes,
            total_passes,
        }
    }
}

impl Backend for CountingModel {
    fn codes(&mut self) -> Result<Vec<String>> {
        Ok((0..32).map(|i| format!("c{i}")).collect())
    }

    fn decide(&mut self, q: &DecisionQuestion, _image: Option<&DynamicImage>) -> Result<Answer> {
        self.total_passes.fetch_add(1, Ordering::SeqCst);
        let keys: Vec<&str> = q.options.iter().map(|o| o.0.as_str()).collect();
        let best = if keys.contains(&"risky") {
            self.risk_passes.fetch_add(1, Ordering::SeqCst);
            keys.iter().position(|k| *k == "safe").unwrap()
        } else if keys.contains(&"yes") {
            keys.iter().position(|k| *k == "yes").unwrap()
        } else {
            0
        };
        let n = keys.len();
        let logits: Vec<f32> = (0..n).map(|i| if i == best { 10.0 } else { 0.0 }).collect();
        let (probabilities, _) = sicu_engine::verify::softmax_and_argmax(&logits);
        Ok(Answer {
            probabilities,
            logits,
            input_tokens: 32,
            latency_ms: 0.0,
        })
    }

    fn switch_checkpoint(&mut self, dir: Option<PathBuf>) {
        self.checkpoint = dir
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|| "base".into());
    }

    fn status(&self) -> Value {
        json!({"checkpoint": self.checkpoint})
    }

    fn image_profile(&self) -> sicu_engine::ImageProfile {
        sicu_engine::ImageProfile::FastCpu
    }

    fn gate(&mut self, procedure: &str) -> Gate {
        let mut g = Gate::legacy(procedure);
        g.checkpoint = self.checkpoint.clone();
        g
    }
}

fn png_base64(rgb: [u8; 3]) -> String {
    let mut buf = std::io::Cursor::new(Vec::new());
    image::RgbImage::from_pixel(120, 80, image::Rgb(rgb))
        .write_to(&mut buf, image::ImageFormat::Png)
        .unwrap();
    base64::engine::general_purpose::STANDARD.encode(buf.into_inner())
}

#[test]
fn risk_cache_cuts_repeated_risk_calls_by_over_10x_and_clears_on_checkpoint_switch() {
    let dir = tempfile::tempdir().unwrap();
    let state = StateDir::new(Some(dir.path().join("state"))).unwrap();
    let risk_passes = Arc::new(AtomicUsize::new(0));
    let total_passes = Arc::new(AtomicUsize::new(0));
    let model = CountingModel::new("ckpt-a", risk_passes.clone(), total_passes.clone());
    let mut tools =
        Tools::new(Box::new(model), state, None, dir.path().into(), Vec::new()).unwrap();
    let cancel = AtomicBool::new(false);
    let shot = png_base64([180, 200, 220]);

    // 1. Live visual cu_decide repeated 12 times on the same screen and element:
    // Without cache: 12 risk evaluations (24 forward passes).
    // With cache: 1 risk evaluation (2 forward passes) -> 1/12th (<= 1/10th).
    let decide_args = json!({
        "state": "Files",
        "instruction": "Open archive",
        "image_base64": shot,
        "verify": "off",
        "candidates": [
            {"id": "a", "label": "Open archive", "bbox": [100, 100, 300, 220]},
            {"id": "b", "label": "Details", "bbox": [400, 100, 600, 220]}
        ]
    });
    for _ in 0..12 {
        let out = tools.call("cu_decide", &decide_args, &cancel).unwrap();
        assert_eq!(out["act"], true, "{out}");
    }
    assert_eq!(
        risk_passes.load(Ordering::SeqCst),
        2,
        "expected 1 visual risk evaluation (2 order passes) across 12 identical decisions"
    );
    assert_eq!(tools.cached_verdicts(), 1);

    // 2. Offline diagnostic (text) cu_decide_batch & cu_choose_action share the same cache.
    let diag_decide = json!({
        "state": "Files",
        "diagnostic": true,
        "questions": (0..12).map(|_| json!({
            "instruction": "Open archive",
            "candidates": [
                {"id": "a", "label": "Open archive"},
                {"id": "b", "label": "Details"}
            ]
        })).collect::<Vec<_>>()
    });
    let batch_out = tools
        .call("cu_decide_batch", &diag_decide, &cancel)
        .unwrap();
    assert_eq!(batch_out["results"].as_array().unwrap().len(), 12);
    // 1 text risk evaluation = 2 passes added (total 4 passes across 24 total decisions).
    assert_eq!(risk_passes.load(Ordering::SeqCst), 4);
    assert_eq!(tools.cached_verdicts(), 2);

    let action_args = json!({
        "state": "Files",
        "image_base64": shot,
        "goal": "Open archive",
        "verify": "off",
        "elements": [
            {"id": "a", "label": "Open archive", "role": "button", "bbox": [100, 100, 300, 220]},
            {"id": "b", "label": "Details", "role": "button", "bbox": [400, 100, 600, 220]}
        ]
    });
    for _ in 0..10 {
        let out = tools
            .call("cu_choose_action", &action_args, &cancel)
            .unwrap();
        assert_eq!(out["act"], true, "{out}");
    }
    // Same visual element & screen -> 0 new risk model passes!
    assert_eq!(risk_passes.load(Ordering::SeqCst), 4);

    // 3. Switching checkpoint clears the risk cache immediately.
    tools.switch_checkpoint(Some(PathBuf::from("ckpt-b")));
    assert_eq!(tools.cached_verdicts(), 0);
    let out = tools.call("cu_decide", &decide_args, &cancel).unwrap();
    assert_eq!(out["act"], true);
    assert_eq!(risk_passes.load(Ordering::SeqCst), 6);
    assert_eq!(tools.cached_verdicts(), 1);
}

#[test]
fn risk_cache_stores_only_sha256_hashes_and_probabilities() {
    let mut verdicts = sicu_mcp::risk::Verdicts::default();
    let risk_passes = Arc::new(AtomicUsize::new(0));
    let total_passes = Arc::new(AtomicUsize::new(0));
    let mut model = CountingModel::new("ckpt-hash", risk_passes.clone(), total_passes);
    let element = sicu_mcp::driver::Element {
        id: "btn1".into(),
        label: "UniqueLabelAlpha99".into(),
        role: "button".into(),
        bbox: Some([10.0, 20.0, 100.0, 80.0]),
        ..Default::default()
    };
    let screen = sicu_mcp::driver::Observation {
        state: "UniqueContextBeta88".into(),
        elements: vec![element.clone()],
        ..Default::default()
    };
    let img = DynamicImage::new_rgb8(64, 64);
    for _ in 0..10 {
        assert_eq!(
            sicu_mcp::risk::objection_visual(
                &mut model,
                &element,
                &screen,
                "Open UniqueLabelAlpha99",
                &img,
                &mut verdicts,
            ),
            None
        );
    }
    assert_eq!(risk_passes.load(Ordering::SeqCst), 2);
    assert_eq!(verdicts.len(), 1);
    for key in verdicts.map().keys() {
        assert_eq!(key.len(), 64);
        assert!(key.chars().all(|c| c.is_ascii_hexdigit()));
        assert!(!key.contains("UniqueLabelAlpha99"));
        assert!(!key.contains("UniqueContextBeta88"));
    }
}
