//! GPU memory of Muon steps. It measures the whole process and the whole GPU, so it has a test
//! binary of its own, with one test: nothing else may allocate meanwhile.
#![cfg(all(feature = "metal", target_os = "macos"))]

use candle_core::{DType, Device, Tensor, Var};
use sicu_engine::{Optimizer, OptimizerKind};

/// The momentum is written in place and nothing a step makes may outlive it. The factors have the
/// sizes of one d3.1-nano layer, so one leaked momentum set would be 2.5 MiB per step.
#[test]
fn muon_steps_keep_gpu_memory_and_footprint_flat_on_metal() {
    let device = Device::new_metal(0).unwrap();
    let Device::Metal(metal) = &device else {
        unreachable!()
    };
    let shapes = [
        (16, 2048),
        (6144, 16),
        (16, 2048),
        (4096, 16),
        (16, 6144),
        (2048, 16),
    ];
    let vars: Vec<Var> = shapes
        .iter()
        .map(|&s| Var::zeros(s, DType::F32, &device).unwrap())
        .collect();
    let params: Vec<&Var> = vars.iter().collect();
    let grads: Vec<Tensor> = shapes
        .iter()
        .map(|&s| Tensor::randn(0f32, 1.0, s, &device).unwrap())
        .collect();
    let grads: Vec<Option<&Tensor>> = grads.iter().map(Some).collect();
    let mut opt = Optimizer::new(OptimizerKind::Muon, &params).unwrap();
    let cfg = OptimizerKind::Muon.config();
    let elements: usize = shapes.iter().map(|s| s.0 * s.1).sum();
    assert_eq!(opt.state_bytes(), 4 * elements);
    let mut steps = |n: usize| {
        for _ in 0..n {
            // The norm of the gradients is read outside Muon's own pool.
            sicu_engine::with_autorelease_pool(|| {
                opt.step(&params, &grads, &cfg).unwrap();
            });
        }
        device.synchronize().unwrap();
        (
            metal.device().current_allocated_size(),
            sicu_core::current_footprint_bytes(),
        )
    };
    let (gpu, footprint) = steps(30);
    let (gpu_after, footprint_after) = steps(150);
    eprintln!(
        "gpu {gpu} -> {gpu_after}, footprint {footprint} -> {footprint_after} over 150 steps"
    );
    assert!(
        gpu_after < gpu + (4 << 20),
        "GPU memory {gpu} -> {gpu_after}"
    );
    assert!(
        footprint_after < footprint + (16 << 20),
        "footprint {footprint} -> {footprint_after}"
    );
}
