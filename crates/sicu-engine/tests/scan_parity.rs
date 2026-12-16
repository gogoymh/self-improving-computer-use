//! The fused scan and the screen caches must not change what the model decides.

use image::{DynamicImage, Rgb, RgbImage};
use sicu_core::prompt::DecisionQuestion;
use sicu_engine::scan::{fused_scan, reference_scan, ScanInput, ScanState, ScanWeights};
use sicu_engine::{DecisionEngine, DecisionOutput, DeviceChoice, EngineOptions, ImageProfile};
use sicu_testkit::Noise;

/// Largest allowed difference of one scan output value (values are of order 1).
const SCAN_TOLERANCE: f32 = 5e-6;
/// Largest allowed difference of one option probability between any two forward paths on the CPU.
const PROBABILITY_TOLERANCE: f32 = 1e-4;

struct Case {
    weights: ScanWeights,
    qkv: Vec<f32>,
    a: Vec<f32>,
    b: Vec<f32>,
}

impl Case {
    fn new(heads: usize, dk: usize, dv: usize, seq_len: usize) -> Self {
        let mut n = Noise::new((heads * 100 + dk * 10 + dv + seq_len) as u64);
        let dim = heads * (2 * dk + dv);
        let weights = ScanWeights::new(
            heads,
            dk,
            dv,
            4,
            n.vec(dim * 4, 0.8),
            n.vec(heads, 1.5),
            n.vec(heads, 1.0),
        )
        .unwrap();
        Self {
            weights,
            qkv: n.vec(seq_len * dim, 3.0),
            a: n.vec(seq_len * heads, 4.0),
            b: n.vec(seq_len * heads, 4.0),
        }
    }

    fn input(&self, from: usize, to: usize) -> ScanInput<'_> {
        let (dim, heads) = (self.weights.qkv_dim(), self.weights.num_heads);
        ScanInput {
            seq_len: to - from,
            qkv: &self.qkv[from * dim..to * dim],
            a: &self.a[from * heads..to * heads],
            b: &self.b[from * heads..to * heads],
        }
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

#[test]
fn fused_scan_matches_the_reference_loop() {
    for (heads, dk, dv, len) in [
        (1, 4, 4, 1),
        (2, 8, 8, 3),
        (4, 16, 24, 97),
        (16, 32, 32, 300),
    ] {
        let case = Case::new(heads, dk, dv, len);
        let expected = reference_scan(&case.weights, case.input(0, len));
        let mut state = ScanState::zeros(&case.weights);
        let got = fused_scan(&case.weights, case.input(0, len), &mut state);
        assert!(expected.iter().any(|v| v.abs() > 1e-3), "trivial case");
        let diff = max_abs_diff(&expected, &got);
        assert!(
            diff <= SCAN_TOLERANCE,
            "diff {diff:e} for {heads}x{dk}x{dv}, {len} tokens"
        );
    }
}

#[test]
fn a_scan_split_at_any_token_is_bit_identical() {
    let len = 24;
    let case = Case::new(3, 8, 8, len);
    let mut whole_state = ScanState::zeros(&case.weights);
    let whole = fused_scan(&case.weights, case.input(0, len), &mut whole_state);
    for cut in 0..=len {
        let mut state = ScanState::zeros(&case.weights);
        let mut parts = fused_scan(&case.weights, case.input(0, cut), &mut state);
        parts.extend(fused_scan(&case.weights, case.input(cut, len), &mut state));
        assert!(parts == whole, "output differs when split at {cut}");
        assert!(state == whole_state, "state differs when split at {cut}");
    }
}

fn screen(shade: u8) -> DynamicImage {
    DynamicImage::ImageRgb8(RgbImage::from_fn(320, 200, |x, y| {
        Rgb([(x % 251) as u8, (y % 241) as u8, shade])
    }))
}

fn question(task: &str, options: usize) -> DecisionQuestion {
    DecisionQuestion {
        state: "Window: Settings.".into(),
        instructions: task.into(),
        options: (0..options)
            .map(|i| (format!("e{i}"), format!("Element {i} at [{i}, 2, 3, 4]")))
            .collect(),
    }
}

fn engine(dir: &std::path::Path) -> DecisionEngine {
    let opts = EngineOptions {
        device: DeviceChoice::Cpu,
        image_profile: ImageProfile::FastCpu,
        load_vision: true,
    };
    DecisionEngine::load(dir, opts).unwrap()
}

fn assert_same(what: &str, a: &DecisionOutput, b: &DecisionOutput) {
    let diff = max_abs_diff(&a.probabilities, &b.probabilities);
    assert!(diff <= PROBABILITY_TOLERANCE, "{what}: diff {diff:e}");
    assert_eq!(a.input_tokens, b.input_tokens, "{what}");
}

#[test]
fn cached_decisions_equal_uncached_and_reference_decisions() {
    let dir = tempfile::tempdir().unwrap();
    sicu_testkit::write_checkpoint(dir.path(), 7).unwrap();
    let engine = engine(dir.path());
    let (first, second) = (screen(10), screen(200));

    // Alternate screens, tasks and option counts so that a stale entry would be used if one could.
    let mut distinct = std::collections::BTreeSet::new();
    for round in 0..2 {
        for (task, options) in [
            ("Open the menu", 8),
            ("Close it", 3),
            ("Open the menu", 200),
        ] {
            for image in [Some(&first), Some(&second), None] {
                let q = question(task, options);
                let cached = engine.decide(&q, image, false).unwrap();
                let plain = engine.decide_uncached(&q, image).unwrap();
                let reference = engine.decide_reference(&q, image).unwrap();
                assert_same("cached vs uncached", &cached, &plain);
                assert_same("cached vs reference", &cached, &reference);
                if round == 0 {
                    distinct.insert(format!("{:?}", cached.probabilities));
                }
                let repeat = engine.decide(&q, image, false).unwrap();
                assert_eq!(cached.probabilities, repeat.probabilities, "repeat differs");
            }
        }
    }
    assert_eq!(
        distinct.len(),
        9,
        "screens and tasks must affect the result"
    );

    let stats = engine.cache_stats();
    assert_eq!(stats.vision_misses, 2, "{stats:?}");
    assert_eq!(stats.prefix_misses, 3, "{stats:?}");
    assert!(stats.prefix_hits >= 33, "{stats:?}");
}

#[test]
fn cache_stays_correct_beyond_its_capacity() {
    let dir = tempfile::tempdir().unwrap();
    sicu_testkit::write_checkpoint(dir.path(), 8).unwrap();
    let engine = engine(dir.path());
    let q = question("Open the menu", 5);
    for _ in 0..2 {
        for shade in 0..12 {
            let image = screen(shade * 20);
            let cached = engine.decide(&q, Some(&image), false).unwrap();
            let plain = engine.decide_uncached(&q, Some(&image)).unwrap();
            assert_same("evicted screen", &cached, &plain);
        }
    }
}

#[test]
fn fingerprint_covers_every_byte_that_matters() {
    let dir = tempfile::tempdir().unwrap();
    sicu_testkit::write_checkpoint(dir.path(), 9).unwrap();
    let before = engine(dir.path()).checkpoint_sha256().unwrap();
    for name in ["model.safetensors", "readout.safetensors"] {
        let path = dir.path().join(name);
        let original = std::fs::read(&path).unwrap();
        let mut edited = original.clone();
        *edited.last_mut().unwrap() ^= 1;
        std::fs::write(&path, &edited).unwrap();
        assert_ne!(
            before,
            engine(dir.path()).checkpoint_sha256().unwrap(),
            "{name}"
        );
        std::fs::write(&path, &original).unwrap();
    }
    assert_eq!(before, engine(dir.path()).checkpoint_sha256().unwrap());
}

#[test]
fn unknown_device_and_profile_names_are_errors() {
    assert!(DeviceChoice::from_str_name("gpu0").is_err());
    assert!(ImageProfile::from_str_name("ultra").is_err());
    assert_eq!(
        DeviceChoice::from_str_name("CPU").unwrap(),
        DeviceChoice::Cpu
    );
}

/// The GPU kernel against the reference loop; needs the `metal` feature and a Metal device.
#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn gpu_scan_matches_the_reference_loop() {
    use candle_core::{Device, Tensor};
    use sicu_engine::scan_metal::{MetalScan, MetalScanKernels};

    let Ok(device) = Device::new_metal(0) else {
        eprintln!("skipped: no Metal device");
        return;
    };
    let Device::Metal(metal) = &device else {
        unreachable!()
    };
    for (heads, dk, dv, len) in [(1, 4, 4, 1), (4, 16, 24, 97), (16, 128, 128, 300)] {
        let case = Case::new(heads, dk, dv, len);
        let kernels = MetalScanKernels::compile(metal, &case.weights).unwrap();
        let scan = MetalScan::new(kernels, &case.weights, &device).unwrap();
        let run = |cuts: &[usize]| {
            let mut state = scan.empty_state().unwrap();
            let mut out: Vec<f32> = Vec::new();
            for range in cuts.windows(2) {
                let input = case.input(range[0], range[1]);
                let tensor = |v: &[f32]| Tensor::new(v, &device).unwrap();
                let part = scan
                    .forward(
                        &tensor(input.qkv),
                        &tensor(input.a),
                        &tensor(input.b),
                        &mut state,
                    )
                    .unwrap();
                out.extend(part.to_vec1::<f32>().unwrap());
            }
            out
        };
        let whole = run(&[0, len]);
        let diff = max_abs_diff(&reference_scan(&case.weights, case.input(0, len)), &whole);
        assert!(diff <= SCAN_TOLERANCE, "diff {diff:e}, {heads}x{dk}x{dv}");
        if len > 2 {
            assert!(
                whole == run(&[0, 1, len / 2, len]),
                "split changes the GPU output"
            );
        }
    }
}
