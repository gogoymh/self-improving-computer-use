//! Memory of the Metal training loop. These tests measure the whole process (footprint) and
//! the whole GPU (allocated size), so they live in their own test binary and take a lock: no
//! other test may allocate while one of them measures.
#![cfg(all(feature = "metal", target_os = "macos"))]

use candle_core::Device;
use sicu_core::prompt::DecisionQuestion;
use sicu_engine::{
    AdamWConfig, DecisionEngine, DeviceChoice, EngineOptions, ImageProfile, LoraConfig, LoraModel,
    Objective,
};
use std::sync::Mutex;

static MEASURING: Mutex<()> = Mutex::new(());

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
        device: DeviceChoice::Metal,
        image_profile: ImageProfile::FastCpu,
        load_vision: true,
    };
    DecisionEngine::load(dir, opts).unwrap()
}

fn lora(engine: &DecisionEngine) -> LoraModel<'_> {
    LoraModel::new(
        &engine.model,
        LoraConfig::default(),
        engine.decision_cfg.attention_mode,
        engine.decision_cfg.temperature,
    )
    .unwrap()
}

/// Optimizer steps must not keep anything alive between steps: the Adam moments once recorded the
/// op graph of the gradient sums, which kept every previous step's tensors on the GPU.
#[test]
fn lora_steps_keep_gpu_memory_flat_on_metal() {
    let _lock = MEASURING.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tempfile::tempdir().unwrap();
    sicu_testkit::write_checkpoint(dir.path(), 13).unwrap();
    let engine = engine(dir.path());
    let Device::Metal(metal) = engine.model.device.clone() else {
        panic!("metal engine without a metal device");
    };
    let mut model = lora(&engine);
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

/// candle's Metal command buffers are autoreleased: a training loop on one thread must drain a
/// pool per example, or the footprint grows with every pass (about 3 MiB per example on
/// d3.1-nano) while neither the heap nor the buffer pool does.
#[test]
fn autorelease_pool_keeps_the_metal_training_footprint_flat() {
    let _lock = MEASURING.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tempfile::tempdir().unwrap();
    sicu_testkit::write_checkpoint(dir.path(), 14).unwrap();
    let engine = engine(dir.path());
    let mut model = lora(&engine);
    let input = engine
        .prepare_train_input(&question("Open the network panel.", 4), None)
        .unwrap();
    let opt = AdamWConfig::default();
    let mut step = || {
        sicu_engine::with_autorelease_pool(|| {
            let mut grads = model.new_grads().unwrap();
            model.accumulate(&input, &[1], 4, 1.0, &mut grads).unwrap();
            model.step(&mut grads, &opt).unwrap();
        })
    };
    for _ in 0..20 {
        step();
    }
    let before = sicu_core::current_footprint_bytes();
    for _ in 0..100 {
        step();
    }
    let grown = sicu_core::current_footprint_bytes() as i64 - before as i64;
    // Without the pool this checkpoint grows about 0.5 MiB per step (51 MiB here).
    assert!(
        grown < 16 << 20,
        "footprint grew {grown} bytes over 100 steps"
    );
}

/// A step of the real training mix (decision, yes/no, swapped penalty active and inactive) keeps
/// both the GPU allocation and the footprint flat.
#[test]
fn decision_verify_and_swapped_steps_keep_memory_flat_on_metal() {
    let _lock = MEASURING.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tempfile::tempdir().unwrap();
    sicu_testkit::write_checkpoint(dir.path(), 15).unwrap();
    let engine = engine(dir.path());
    let Device::Metal(metal) = engine.model.device.clone() else {
        panic!("metal engine without a metal device");
    };
    let mut model = lora(&engine);
    let input = |task: &str, options| {
        engine
            .prepare_train_input(&question(task, options), None)
            .unwrap()
    };
    let decision = input("Open the network panel.", 4);
    let verify = input("Is this the network panel?", 2);
    let swapped = input("Close the window.", 4);
    let opt = AdamWConfig::default();
    let mut step = || {
        let mut grads = model.new_grads().unwrap();
        for (x, labels, options) in [(&decision, [1usize], 4), (&verify, [0], 2)] {
            sicu_engine::with_autorelease_pool(|| {
                model.accumulate(x, &labels, options, 0.5, &mut grads)
            })
            .unwrap();
        }
        for base_log_prob in [-50.0, 0.0] {
            let objective = Objective::NoRise {
                labels: &[1],
                base_log_prob,
            };
            let out = sicu_engine::with_autorelease_pool(|| {
                model.accumulate_objective(&swapped, objective, 4, 1.0, &mut grads)
            })
            .unwrap();
            assert_eq!(out.loss > 0.0, base_log_prob < -1.0);
        }
        sicu_engine::with_autorelease_pool(|| model.step(&mut grads, &opt)).unwrap();
        drop(grads);
        engine.model.device.synchronize().unwrap();
        metal.device().current_allocated_size()
    };
    // The footprint swings by up to 20 MiB between steps as the pool is trimmed, so compare the
    // low points of two windows; a leak of the size the tests above guard against lifts the
    // second one by far more.
    let mut low = |steps: usize| {
        (0..steps)
            .map(|_| (step(), sicu_core::current_footprint_bytes()))
            .reduce(|a, b| (a.0.min(b.0), a.1.min(b.1)))
            .unwrap()
    };
    low(10);
    let (gpu_before, before) = low(30);
    low(40);
    let (gpu_after, after) = low(30);
    assert!(
        gpu_after < gpu_before + (1 << 20),
        "GPU allocation grew from {gpu_before} to {gpu_after} bytes"
    );
    assert!(
        after < before + (16 << 20),
        "footprint grew from {before} to {after} bytes"
    );
}
