//! Device selection: a GPU when it can run, BF16 only where its kernels work, the CPU otherwise.

use candle_core::DType;
use sicu_engine::{select_device, BackendStatus, DeviceChoice, DeviceKind, DeviceProbe};

fn probe(metal: BackendStatus, cuda: BackendStatus) -> DeviceProbe {
    DeviceProbe { metal, cuda }
}

const BF16: BackendStatus = BackendStatus::Ready { bf16: true };
const F32_ONLY: BackendStatus = BackendStatus::Ready { bf16: false };

#[test]
fn device_fallback_runs_apple_silicon_without_bf16_on_metal_in_f32() {
    let plan = select_device(
        DeviceChoice::Auto,
        &probe(F32_ONLY, BackendStatus::NotCompiled),
    );
    assert_eq!((plan.kind, plan.dtype), (DeviceKind::Metal, DType::F32));
    assert_eq!(
        plan.reason,
        "metal without bf16 support, running metal in f32"
    );
    let plan = select_device(
        DeviceChoice::Metal,
        &probe(BF16, BackendStatus::NotCompiled),
    );
    assert_eq!((plan.kind, plan.dtype), (DeviceKind::Metal, DType::BF16));
}

#[test]
fn device_fallback_sends_intel_macs_and_gpu_less_vms_to_the_cpu() {
    for why in ["intel mac", "no metal device"] {
        let unavailable = BackendStatus::Unavailable(why.into());
        for choice in [DeviceChoice::Auto, DeviceChoice::Metal] {
            let plan = select_device(
                choice,
                &probe(unavailable.clone(), BackendStatus::NotCompiled),
            );
            assert_eq!((plan.kind, plan.dtype), (DeviceKind::Cpu, DType::F32));
            if cfg!(target_os = "macos") || choice == DeviceChoice::Metal {
                assert_eq!(
                    plan.reason,
                    format!("metal unavailable ({why}), falling back to cpu")
                );
            }
        }
    }
}

#[test]
fn device_fallback_sends_machines_without_cuda_to_the_cpu() {
    let no_gpu = BackendStatus::Unavailable("no nvidia gpu".into());
    for cuda in [BackendStatus::NotCompiled, no_gpu] {
        let plan = select_device(
            DeviceChoice::Cuda,
            &probe(BackendStatus::NotCompiled, cuda.clone()),
        );
        assert_eq!((plan.kind, plan.dtype), (DeviceKind::Cpu, DType::F32));
        assert!(
            plan.reason.starts_with("cuda unavailable ("),
            "{}",
            plan.reason
        );
        assert!(
            plan.reason.ends_with("falling back to cpu"),
            "{}",
            plan.reason
        );
    }
    let plan = select_device(DeviceChoice::Auto, &probe(BackendStatus::NotCompiled, BF16));
    assert_eq!((plan.kind, plan.dtype), (DeviceKind::Cuda, DType::BF16));
}

#[test]
fn device_fallback_keeps_an_explicit_cpu_request() {
    let plan = select_device(DeviceChoice::Cpu, &probe(BF16, BF16));
    assert_eq!((plan.kind, plan.dtype), (DeviceKind::Cpu, DType::F32));
}

/// On this machine: a build without GPU features, or a runner without a usable GPU, always ends on
/// the CPU instead of failing.
#[test]
fn device_fallback_on_this_machine_never_fails() {
    for choice in [
        DeviceChoice::Auto,
        DeviceChoice::Metal,
        DeviceChoice::Cuda,
        DeviceChoice::Cpu,
    ] {
        let sel = choice.select().expect("device selection must not fail");
        eprintln!("{choice:?}: {} {:?} ({})", sel.name, sel.dtype, sel.reason);
        let gpu_built = cfg!(any(feature = "metal", feature = "cuda"));
        if !gpu_built || choice == DeviceChoice::Cpu {
            assert_eq!((sel.name, sel.dtype), ("cpu", DType::F32));
        }
        // The engine and the planner use the same selection.
        let (_, dtype, name) = choice.resolve().unwrap();
        assert_eq!((name, dtype), (sel.name, sel.dtype));
    }
}
