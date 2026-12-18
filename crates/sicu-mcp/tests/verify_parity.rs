//! The server decides with the same zoom verification the benchmark harness scores: on the same
//! sample and checkpoint both must give identical probabilities, bit for bit.

use serde_json::{json, Value};
use sicu_bench::{evaluate_single_sample, EvalConfig, GroundingMode};
use sicu_core::coords::NormalizedBBox;
use sicu_core::types::{BenchmarkId, CandidateBox, EvalSample};
use sicu_engine::{DecisionEngine, DeviceChoice, EngineOptions, ImageProfile};
use sicu_mcp::backend::{Backend, EngineBackend};
use sicu_mcp::decide::{decide, Candidate, Request, Verify};
use sicu_mcp::gate::Book;
use sicu_mcp::state::StateDir;
use sicu_mcp::tools::Tools;
use std::path::Path;
use std::sync::atomic::AtomicBool;

const STATE: &str = "Desktop GUI (windows, icon).";
const INSTRUCTION: &str = "Click the save button";

/// Boxes in thousandths, as a client sends them; `None` is a "none of these" answer.
fn boxes() -> Vec<(String, String, Option<[f32; 4]>)> {
    let mut out: Vec<_> = (0..5)
        .map(|c| {
            let x = 50.0 + 180.0 * c as f32;
            let label = if c == 2 {
                String::new()
            } else {
                format!("Button {c}")
            };
            let y = 100.0 + 100.0 * c as f32;
            (format!("c{c}"), label, Some([x, y, x + 120.0, y + 100.0]))
        })
        .collect();
    out.push(("none".into(), "None of the above".into(), None));
    out
}

fn sample() -> EvalSample {
    EvalSample {
        sample_id: "parity".into(),
        benchmark: BenchmarkId::ScreenSpotV2,
        instruction: INSTRUCTION.into(),
        state_context: STATE.into(),
        image_path: Some("shot.png".into()),
        target_bbox: None,
        candidates: boxes()
            .into_iter()
            .map(|(id, label, b)| CandidateBox {
                id,
                label,
                bbox: match b {
                    Some([x1, y1, x2, y2]) => {
                        NormalizedBBox::new(x1 / 1000.0, y1 / 1000.0, x2 / 1000.0, y2 / 1000.0)
                    }
                    None => NormalizedBBox::new(0.0, 0.0, 0.0, 0.0),
                },
            })
            .collect(),
        ground_truth_index: 3,
        metadata: Value::Null,
        dataset_split: None,
    }
}

fn candidates() -> Vec<Candidate> {
    boxes()
        .into_iter()
        .map(|(id, label, bbox)| Candidate { id, label, bbox })
        .collect()
}

fn write_shot(path: &Path) {
    image::RgbImage::from_fn(240, 160, |x, y| {
        image::Rgb([
            (x * 7 % 256) as u8,
            (y * 5 % 256) as u8,
            ((x + y) * 3 % 256) as u8,
        ])
    })
    .save(path)
    .unwrap();
}

fn options() -> EngineOptions {
    EngineOptions {
        device: DeviceChoice::Cpu,
        image_profile: ImageProfile::FastCpu,
        load_vision: true,
    }
}

fn harness(dir: &Path, model: &Path, mode: GroundingMode, w: f32) -> Vec<f32> {
    let engine = DecisionEngine::load(model, options()).unwrap();
    let cfg = EvalConfig {
        grounding_mode: mode,
        zoom_weight: w,
        zoom_shortlist_k: 8,
        zoom_early_exit: 1.01,
        zoom_verify_cap: 0.75,
        ..EvalConfig::default()
    };
    evaluate_single_sample(&engine, &sample(), dir, &cfg)
        .unwrap()
        .output
        .probabilities
}

#[test]
fn verify_parity_mcp_decide_equals_the_harness_bit_for_bit() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("model");
    sicu_testkit::write_checkpoint(&model, 5).unwrap();
    write_shot(&dir.path().join("shot.png"));
    let image = image::open(dir.path().join("shot.png")).unwrap();
    let short = harness(dir.path(), &model, GroundingMode::ZoomShortlist, 0.70);
    let full = harness(dir.path(), &model, GroundingMode::ZoomVerify, 0.75);
    assert_ne!(short, full);

    let mut backend = EngineBackend::new(Some(model.clone()), options(), Book::default());
    let cands = candidates();
    let cancel = AtomicBool::new(false);
    for (verify, want) in [
        (None, &short),
        (Some(Verify::Shortlist), &short),
        (Some(Verify::Full), &full),
    ] {
        let request = Request {
            state: STATE,
            instruction: INSTRUCTION,
            candidates: &cands,
            image: Some(&image),
            mark: true,
            rotations: 1,
            verify,
        };
        let d = decide(&mut backend, &request, &cancel).unwrap();
        let bits = |p: &[f32]| p.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&d.probabilities), bits(want), "{verify:?}");
        assert!(d.forward_passes > 1, "{verify:?} verified nothing");
    }
    let off = Request {
        state: STATE,
        instruction: INSTRUCTION,
        candidates: &cands,
        image: Some(&image),
        mark: true,
        rotations: 1,
        verify: Some(Verify::Off),
    };
    let d = decide(&mut backend, &off, &cancel).unwrap();
    assert_eq!(d.forward_passes, 1);
    assert_ne!(d.probabilities, short);

    // The same through the cu_decide tool: probabilities as JSON numbers, ranked.
    let state = StateDir::new(Some(dir.path().join("state"))).unwrap();
    let backend: Box<dyn Backend> = Box::new(EngineBackend::new(
        Some(model.clone()),
        options(),
        Book::default(),
    ));
    let mut tools = Tools::new(backend, state, Some(model), dir.path().into(), Vec::new()).unwrap();
    let args = json!({"state": STATE, "instruction": INSTRUCTION, "top_k": 6,
                      "verify": "shortlist",
                      "image_path": dir.path().join("shot.png"), "candidates": candidates()});
    let out = tools.call("cu_decide", &args, &cancel).unwrap();
    assert_eq!(out["verify"], "shortlist");
    for entry in out["ranking"].as_array().unwrap() {
        let i = entry["index"].as_u64().unwrap() as usize;
        assert_eq!(entry["probability"].as_f64().unwrap(), f64::from(short[i]));
    }
}

#[test]
fn verify_parity_large_groups_verify_only_the_final_round() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("model");
    sicu_testkit::write_checkpoint(&model, 5).unwrap();
    write_shot(&dir.path().join("shot.png"));
    let image = image::open(dir.path().join("shot.png")).unwrap();
    let mut backend = EngineBackend::new(Some(model), options(), Book::default());
    // 300 boxes: more than the 255 answer codes, so three groups of 100 and a final of 3.
    let cands: Vec<Candidate> = (0..300)
        .map(|i| {
            let (x, y) = ((i % 20) as f32 * 50.0, (i / 20) as f32 * 60.0);
            Candidate {
                id: format!("e{i}"),
                label: format!("Item {i}"),
                bbox: Some([x, y, x + 40.0, y + 50.0]),
            }
        })
        .collect();
    let request = Request {
        state: "",
        instruction: "Open item 7",
        candidates: &cands,
        image: Some(&image),
        mark: true,
        rotations: 1,
        verify: None,
    };
    let d = decide(&mut backend, &request, &AtomicBool::new(false)).unwrap();
    assert_eq!(d.verify, Some(Verify::Shortlist));
    // 3 group passes, 1 Stage-1 pass of the final, and between 1 and 3 verifications.
    assert!((5..=7).contains(&d.forward_passes), "{}", d.forward_passes);
    assert!(d.procedure.ends_with(",groups_of=100"), "{}", d.procedure);
    let total: f32 = d.probabilities.iter().sum();
    assert!((total - 1.0).abs() < 1e-3, "{total}");
}
