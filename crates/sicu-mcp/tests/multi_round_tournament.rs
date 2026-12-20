//! Regression tests for iterative multi-round candidate tournaments on small-code backends.

use anyhow::Result;
use image::DynamicImage;
use serde_json::{json, Value};
use sicu_core::prompt::DecisionQuestion;
use sicu_mcp::backend::{Answer, Backend};
use sicu_mcp::decide::{decide, Candidate, Request, Verify, MAX_CANDIDATES};
use sicu_mcp::gate::Gate;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

struct SmallCodeBackend {
    code_count: usize,
    target_label: String,
}

impl SmallCodeBackend {
    fn new(code_count: usize, target_label: &str) -> Self {
        Self {
            code_count,
            target_label: target_label.to_string(),
        }
    }
}

impl Backend for SmallCodeBackend {
    fn codes(&mut self) -> Result<Vec<String>> {
        Ok((0..self.code_count).map(|i| format!("C{i}")).collect())
    }

    fn decide(&mut self, q: &DecisionQuestion, _image: Option<&DynamicImage>) -> Result<Answer> {
        let n = q.options.len();
        assert!(
            n <= self.code_count,
            "asked with {n} options, exceeding code limit {}",
            self.code_count
        );
        let logits: Vec<f32> = q
            .options
            .iter()
            .map(|(k, d)| {
                if k == &self.target_label
                    || d.starts_with(&format!("{} ", self.target_label))
                    || d == &self.target_label
                {
                    10.0
                } else {
                    0.0
                }
            })
            .collect();
        let (probabilities, _) = sicu_engine::verify::softmax_and_argmax(&logits);
        Ok(Answer {
            probabilities,
            logits,
            input_tokens: 16,
            latency_ms: 0.0,
        })
    }

    fn switch_checkpoint(&mut self, _dir: Option<PathBuf>) {}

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

fn make_candidates(n: usize) -> Vec<Candidate> {
    (0..n)
        .map(|i| Candidate {
            id: format!("item_{i}"),
            label: format!("Target_{i}"),
            bbox: Some([10.0, 10.0, 80.0, 60.0]),
        })
        .collect()
}

#[test]
fn multi_round_tournament_8_code_backend_selects_winner_and_sums_to_one() {
    let cancel = AtomicBool::new(false);
    for (n, wanted) in [(65, 64), (100, 0), (150, 97), (520, 519)] {
        let cands = make_candidates(n);
        let mut backend = SmallCodeBackend::new(8, &format!("Target_{wanted}"));
        let req = Request {
            state: "List",
            instruction: "Pick target",
            candidates: &cands,
            image: None,
            mark: false,
            rotations: 1,
            verify: Some(Verify::Off),
        };
        let d = decide(&mut backend, &req, &cancel).unwrap();
        assert_eq!(d.best(), wanted, "n={n}, wanted={wanted}");
        assert_eq!(d.probabilities.len(), n);
        assert!(d.probabilities.iter().all(|p| p.is_finite() && *p >= 0.0));
        let sum: f32 = d.probabilities.iter().sum();
        assert!(
            (sum - 1.0).abs() < 1e-4,
            "n={n}: probability sum was {sum}, expected 1.0"
        );
        assert!(
            d.procedure.contains(",groups_of=8,rounds="),
            "{}",
            d.procedure
        );
    }

    // Two-stage tournament preserves the exact legacy `,groups_of=8` procedure string.
    let cands = make_candidates(64);
    let mut backend = SmallCodeBackend::new(8, "Target_42");
    let d = decide(
        &mut backend,
        &Request {
            state: "List",
            instruction: "Pick target",
            candidates: &cands,
            image: None,
            mark: false,
            rotations: 1,
            verify: Some(Verify::Off),
        },
        &cancel,
    )
    .unwrap();
    assert_eq!(d.best(), 42);
    assert!(
        d.procedure.ends_with(",groups_of=8"),
        "expected legacy 2-stage procedure suffix, got {}",
        d.procedure
    );
    assert!((d.probabilities.iter().sum::<f32>() - 1.0).abs() < 1e-4);

    // Even a 2-code binary backend handles MAX_CANDIDATES = 20,000 cleanly.
    let max_cands = make_candidates(MAX_CANDIDATES);
    let mut binary = SmallCodeBackend::new(2, "Target_19999");
    let d = decide(
        &mut binary,
        &Request {
            state: "Huge",
            instruction: "Pick last",
            candidates: &max_cands,
            image: None,
            mark: false,
            rotations: 1,
            verify: Some(Verify::Off),
        },
        &cancel,
    )
    .unwrap();
    assert_eq!(d.best(), 19_999);
    let sum: f64 = d.probabilities.iter().map(|&p| f64::from(p)).sum();
    assert!((sum - 1.0).abs() < 1e-3, "20k binary sum={sum}");
}
