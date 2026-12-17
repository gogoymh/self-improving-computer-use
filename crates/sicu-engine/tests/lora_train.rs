//! The differentiable training path must decide exactly as the inference path does, and its LoRA
//! gradients must be the derivatives of its loss.

use candle_core::Device;
use image::{DynamicImage, Rgb, RgbImage};
use sicu_core::prompt::DecisionQuestion;
use sicu_engine::{
    AdamWConfig, DecisionEngine, DeviceChoice, EngineOptions, ImageProfile, LoraConfig, LoraModel,
};

/// Largest allowed difference of one option probability between the two paths.
const PROBABILITY_TOLERANCE: f32 = 1e-3;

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

fn engine(dir: &std::path::Path, device: DeviceChoice) -> DecisionEngine {
    let opts = EngineOptions {
        device,
        image_profile: ImageProfile::FastCpu,
        load_vision: true,
    };
    DecisionEngine::load(dir, opts).unwrap()
}

fn lora<'e>(engine: &'e DecisionEngine, cfg: LoraConfig) -> LoraModel<'e> {
    LoraModel::new(
        &engine.model,
        cfg,
        engine.decision_cfg.attention_mode,
        engine.decision_cfg.temperature,
    )
    .unwrap()
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = logits.iter().map(|l| (l - max).exp()).collect();
    let s: f32 = e.iter().sum();
    e.iter().map(|v| v / s).collect()
}

fn check_parity(device: DeviceChoice, tolerance: f32, with_images: bool) {
    let dir = tempfile::tempdir().unwrap();
    sicu_testkit::write_checkpoint(dir.path(), 5).unwrap();
    let engine = engine(dir.path(), device);
    let model = lora(&engine, LoraConfig::default());
    let img = screen(40);
    let mut worst = 0f32;
    let cases = [
        (question("Open the network panel.", 4), Some(&img)),
        (question("Close the window.", 2), None),
        (
            question("Turn on dark mode in the display settings.", 7),
            Some(&img),
        ),
    ];
    for (q, image) in cases {
        let image = image.filter(|_| with_images);
        let expected = engine.decide_uncached(&q, image).unwrap();
        let input = engine.prepare_train_input(&q, image).unwrap();
        let probs = softmax(&model.logits(&input, q.options.len()).unwrap());
        assert_eq!(probs.len(), expected.probabilities.len());
        for (a, b) in probs.iter().zip(&expected.probabilities) {
            worst = worst.max((a - b).abs());
        }
    }
    eprintln!("train path vs inference on {device:?}: max probability diff {worst:e}");
    assert!(worst <= tolerance, "max probability diff {worst:e}");
}

#[test]
fn train_path_matches_inference_probabilities_on_cpu() {
    check_parity(DeviceChoice::Cpu, PROBABILITY_TOLERANCE, true);
}

#[cfg(feature = "metal")]
#[test]
fn train_path_matches_inference_probabilities_on_metal() {
    // The tiny test vision tower has head dim 8, which Metal's fused attention does not take; the
    // vision features are computed without gradients by the same code on both paths anyway.
    check_parity(DeviceChoice::Metal, PROBABILITY_TOLERANCE, false);
}

/// `loss(label)` from the no-gradient path, in F64.
fn loss_of(model: &LoraModel<'_>, input: &sicu_engine::TrainInput, label: usize, k: usize) -> f64 {
    let logits = model.logits(input, k).unwrap();
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let lse = logits
        .iter()
        .map(|&l| (l as f64 - max).exp())
        .sum::<f64>()
        .ln()
        + max;
    lse - logits[label] as f64
}

#[test]
fn lora_gradients_match_finite_differences_with_and_without_checkpointing() {
    let dir = tempfile::tempdir().unwrap();
    sicu_testkit::write_checkpoint(dir.path(), 8).unwrap();
    let engine = engine(dir.path(), DeviceChoice::Cpu);
    let q = question("Open the network panel.", 5);
    let img = screen(90);
    let input = engine.prepare_train_input(&q, Some(&img)).unwrap();
    let label = 3;
    let mut per_mode = Vec::new();
    for checkpointing in [true, false] {
        let model = lora(
            &engine,
            LoraConfig {
                rank: 2,
                alpha: 4.0,
                checkpointing,
                ..LoraConfig::default()
            },
        );
        // Non-zero B, so the gradient of A is not zero by construction.
        model.randomize_b(0.3, 17).unwrap();
        let mut grads = model.new_grads().unwrap();
        let out = model
            .accumulate(&input, &[label], q.options.len(), 1.0, &mut grads)
            .unwrap();
        let base = loss_of(&model, &input, label, q.options.len());
        assert!(
            (out.loss as f64 - base).abs() < 1e-4,
            "{} vs {base}",
            out.loss
        );
        let mut checked = 0;
        let mut analytic_all = Vec::new();
        // Every adapter of the first full-attention layer and the first GDN layer, and the MLPs.
        for adapter in 0..model.adapter_count() {
            for b in [false, true] {
                let var = model.param(adapter, b);
                let g = model
                    .grad(&grads, adapter, b)
                    .unwrap_or_else(|| panic!("adapter {adapter} has no gradient"))
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                analytic_all.extend_from_slice(&g);
                let values = var.flatten_all().unwrap().to_vec1::<f32>().unwrap();
                let shape = var.shape().clone();
                for idx in [0, values.len() / 2, values.len() - 1] {
                    // The tiny random model is strongly curved (key normalization), so the step is small.
                    let eps = 5e-4f32;
                    let set = |delta: f32| {
                        let mut v = values.clone();
                        v[idx] += delta;
                        var.set(
                            &candle_core::Tensor::from_vec(v, shape.clone(), &Device::Cpu).unwrap(),
                        )
                        .unwrap();
                        loss_of(&model, &input, label, q.options.len())
                    };
                    // Richardson extrapolation of two central differences cancels the h^2 term.
                    let coarse = (set(eps) - set(-eps)) / (2.0 * eps as f64);
                    let fine = (set(eps / 2.0) - set(-eps / 2.0)) / eps as f64;
                    let fd = (4.0 * fine - coarse) / 3.0;
                    set(0.0);
                    let a = g[idx] as f64;
                    assert!(
                        (a - fd).abs() <= 2e-3 + 2e-2 * fd.abs(),
                        "adapter {adapter} {} [{idx}] checkpointing={checkpointing}: analytic {a} vs numeric {fd}",
                        if b { "B" } else { "A" }
                    );
                    checked += 1;
                }
            }
        }
        assert!(checked >= 60, "{checked}");
        per_mode.push(analytic_all);
    }
    // Checkpointing changes memory, not the gradients.
    for (a, b) in per_mode[0].iter().zip(&per_mode[1]) {
        assert!((a - b).abs() <= 1e-5 * (1.0 + a.abs()), "{a} vs {b}");
    }
}

#[test]
fn lora_training_lowers_the_loss_and_back_layers_train_only_their_adapters() {
    let dir = tempfile::tempdir().unwrap();
    sicu_testkit::write_checkpoint(dir.path(), 12).unwrap();
    let engine = engine(dir.path(), DeviceChoice::Cpu);
    let img = screen(10);
    let examples: Vec<_> = [
        ("Open the network panel.", 1usize),
        ("Close the window.", 2),
    ]
    .iter()
    .map(|(task, label)| {
        let q = question(task, 4);
        (engine.prepare_train_input(&q, Some(&img)).unwrap(), *label)
    })
    .collect();
    for layers in [None, Some((2, 4))] {
        let mut model = lora(
            &engine,
            LoraConfig {
                rank: 4,
                alpha: 8.0,
                layers,
                ..LoraConfig::default()
            },
        );
        let opt = AdamWConfig {
            lr: 2e-2,
            ..AdamWConfig::default()
        };
        let loss = |m: &LoraModel<'_>| -> f64 {
            examples
                .iter()
                .map(|(x, l)| loss_of(m, x, *l, 4))
                .sum::<f64>()
        };
        let before = loss(&model);
        for _ in 0..8 {
            let mut grads = model.new_grads().unwrap();
            for (x, l) in &examples {
                model.accumulate(x, &[*l], 4, 0.5, &mut grads).unwrap();
            }
            model.step(&mut grads, &opt).unwrap();
        }
        let after = loss(&model);
        assert!(
            after < before * 0.8,
            "layers {layers:?}: loss {before} -> {after}"
        );
        let factors = model.factors().unwrap();
        if let Some((first, _)) = layers {
            assert!(factors.iter().all(|f| f
                .tensor
                .starts_with(&format!("language_model.layers.{first}"))
                || f.tensor.starts_with("language_model.layers.3")));
        }
        assert!(factors.iter().any(|f| f.u.iter().any(|v| *v != 0.0)));
    }
}

/// Optimizer steps must not keep anything alive between steps: the Adam moments once recorded the
/// op graph of the gradient sums, which kept every previous step's tensors on the GPU.
#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn lora_steps_keep_gpu_memory_flat_on_metal() {
    let dir = tempfile::tempdir().unwrap();
    sicu_testkit::write_checkpoint(dir.path(), 13).unwrap();
    let engine = engine(dir.path(), DeviceChoice::Metal);
    let Device::Metal(metal) = engine.model.device.clone() else {
        panic!("metal engine without a metal device");
    };
    let mut model = lora(&engine, LoraConfig::default());
    let input = engine
        .prepare_train_input(&question("Open the network panel.", 4), None)
        .unwrap();
    let opt = AdamWConfig::default();
    let mut allocated = || {
        let mut grads = model.new_grads().unwrap();
        model.accumulate(&input, &[1], 4, 1.0, &mut grads).unwrap();
        model.step(&mut grads, &opt).unwrap();
        drop(grads);
        engine.model.device.synchronize().unwrap();
        metal.device().current_allocated_size()
    };
    // The pool settles within a few steps and then moves by a few 32 KiB pages; the leak this
    // guards against added about 1.4 MiB per step on this checkpoint.
    let warm = (0..8).map(|_| allocated()).last().unwrap();
    let later = (0..12).map(|_| allocated()).last().unwrap();
    assert!(
        later < warm + (1 << 20),
        "GPU allocation grew from {warm} to {later} bytes over 12 steps"
    );
}
