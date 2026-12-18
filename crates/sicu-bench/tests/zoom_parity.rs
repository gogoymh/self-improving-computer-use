//! The zoom modes must keep producing the exact probabilities they produced before the
//! verification code moved into `sicu_engine::verify`: the expected bits below were recorded from
//! the harness before the move, on the tiny test checkpoint.

use sicu_bench::{evaluate_single_sample, EvalConfig, GroundingMode};
use sicu_core::coords::NormalizedBBox;
use sicu_core::types::{BenchmarkId, CandidateBox, EvalSample};
use sicu_engine::{DecisionEngine, DeviceChoice, EngineOptions, ImageProfile};

fn sample() -> EvalSample {
    let mut candidates: Vec<CandidateBox> = (0..5)
        .map(|c| {
            let x = 0.05 + 0.18 * c as f32;
            CandidateBox {
                id: format!("c{c}"),
                label: if c == 2 {
                    String::new()
                } else {
                    format!("Button {c}")
                },
                bbox: NormalizedBBox::new(x, 0.1 + 0.1 * c as f32, x + 0.12, 0.2 + 0.1 * c as f32),
            }
        })
        .collect();
    candidates.push(CandidateBox {
        id: "none".into(),
        label: "None of the above".into(),
        bbox: NormalizedBBox::new(0.0, 0.0, 0.0, 0.0),
    });
    EvalSample {
        sample_id: "golden".into(),
        benchmark: BenchmarkId::ScreenSpotV2,
        instruction: "Click the save button".into(),
        state_context: "Desktop GUI (windows, icon).".into(),
        image_path: Some("shot.png".into()),
        target_bbox: None,
        candidates,
        ground_truth_index: 3,
        metadata: serde_json::Value::Null,
        dataset_split: None,
    }
}

/// A screenshot with structure, so that every crop differs.
pub fn write_shot(path: &std::path::Path) {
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

fn run(engine: &DecisionEngine, dir: &std::path::Path, cfg: EvalConfig) -> (usize, Vec<u32>) {
    let out = evaluate_single_sample(engine, &sample(), dir, &cfg).unwrap();
    let bits = out
        .output
        .probabilities
        .iter()
        .map(|p| p.to_bits())
        .collect();
    (out.forward_passes, bits)
}

#[test]
fn zoom_modes_reproduce_the_recorded_probabilities() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("model");
    sicu_testkit::write_checkpoint(&model, 5).unwrap();
    write_shot(&dir.path().join("shot.png"));
    let opts = EngineOptions {
        device: DeviceChoice::Cpu,
        image_profile: ImageProfile::FastCpu,
        load_vision: true,
    };
    let engine = DecisionEngine::load(&model, opts).unwrap();
    let shortlist = EvalConfig {
        grounding_mode: GroundingMode::ZoomShortlist,
        zoom_weight: 0.70,
        zoom_shortlist_k: 8,
        zoom_early_exit: 1.01,
        zoom_verify_cap: 0.75,
        ..EvalConfig::default()
    };
    let got = [
        run(&engine, dir.path(), shortlist.clone()),
        run(
            &engine,
            dir.path(),
            EvalConfig {
                zoom_shortlist_k: 2,
                zoom_verify_cap: f32::INFINITY,
                ..shortlist.clone()
            },
        ),
        run(
            &engine,
            dir.path(),
            EvalConfig {
                grounding_mode: GroundingMode::ZoomVerify,
                zoom_weight: 0.75,
                ..shortlist.clone()
            },
        ),
        run(
            &engine,
            dir.path(),
            EvalConfig {
                grounding_mode: GroundingMode::ZoomFusion,
                ..EvalConfig::default()
            },
        ),
        run(&engine, dir.path(), EvalConfig::default()),
    ];
    let want = expected();
    assert_eq!(got.len(), want.len());
    for ((passes, bits), (want_passes, want_bits)) in got.iter().zip(want) {
        assert_eq!(*passes, want_passes, "forward passes");
        assert_eq!(bits.len(), want_bits.len());
        for (bit, want_bit) in bits.iter().zip(want_bits) {
            let got_p = f32::from_bits(*bit);
            let want_p = f32::from_bits(want_bit);
            // The recorded bits come from one machine. Another CPU, including the
            // GitHub Apple Silicon runner, lands a few ULPs away. A changed zoom
            // mode moves a probability by much more than this.
            assert!(
                (got_p - want_p).abs() <= 1e-4,
                "probability {got_p} is not the recorded {want_p}"
            );
        }
    }
}

fn expected() -> Vec<(usize, Vec<u32>)> {
    vec![
        (
            6,
            vec![
                1036443201, 1039642863, 1039899796, 1042819956, 1042393226, 1051495185,
            ],
        ),
        (
            3,
            vec![
                1023669640, 1025861978, 1025988567, 1046623265, 1046049275, 1055397405,
            ],
        ),
        (
            6,
            vec![
                1036825814, 1039494520, 1039722290, 1042205446, 1041856327, 1052056695,
            ],
        ),
        (
            2,
            vec![
                1030418973, 1038486831, 1039489179, 1049910354, 1049564215, 1041280897,
            ],
        ),
        (
            1,
            vec![
                1028424109, 1037687509, 1038227898, 1050658518, 1049408975, 1041624070,
            ],
        ),
    ]
}

#[test]
fn bbox_guard_harness_skips_bad_boxes_and_refuses_tiny_screens() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("model");
    sicu_testkit::write_checkpoint(&model, 5).unwrap();
    write_shot(&dir.path().join("shot.png"));
    let opts = EngineOptions {
        device: DeviceChoice::Cpu,
        image_profile: ImageProfile::FastCpu,
        load_vision: true,
    };
    let engine = DecisionEngine::load(&model, opts).unwrap();
    let cfg = EvalConfig {
        grounding_mode: GroundingMode::ZoomVerify,
        zoom_early_exit: 1.01,
        ..EvalConfig::default()
    };
    // Boxes straight from a dataset file are not normalized by `NormalizedBBox::new`.
    let mut s = sample();
    s.candidates[0].bbox = NormalizedBBox {
        x1: f32::NAN,
        y1: 0.1,
        x2: 0.3,
        y2: 0.3,
    };
    s.candidates[1].bbox = NormalizedBBox {
        x1: 0.6,
        y1: 0.6,
        x2: 0.2,
        y2: 0.2,
    };
    s.candidates[2].bbox = NormalizedBBox {
        x1: -2.0,
        y1: 0.2,
        x2: f32::INFINITY,
        y2: 9.0,
    };
    let out = evaluate_single_sample(&engine, &s, dir.path(), &cfg).unwrap();
    // Only the two good boxes and the stage-1 pass were run; nothing panicked.
    assert_eq!(out.forward_passes, 3);
    assert!(out.output.probabilities.iter().all(|p| p.is_finite()));

    image::RgbImage::new(1, 1)
        .save(dir.path().join("shot.png"))
        .unwrap();
    let err = evaluate_single_sample(&engine, &sample(), dir.path(), &cfg).unwrap_err();
    assert!(format!("{err:#}").contains("1x1 pixels"), "{err:#}");
}
