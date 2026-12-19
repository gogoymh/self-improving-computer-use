use sicu_engine::runtime::{select_device, BackendStatus, DeviceChoice, DeviceKind, DeviceProbe};

#[test]
fn auto_records_probe_failure_and_prefers_available_gpu() {
    let mut probe = DeviceProbe {
        metal: BackendStatus::Unavailable("driver offline".into()),
        cuda: BackendStatus::Unavailable("driver offline".into()),
    };
    let cpu = select_device(DeviceChoice::Auto, &probe);
    assert_eq!(cpu.kind, DeviceKind::Cpu);
    assert!(cpu.reason.contains("driver offline"));
    probe.cuda = BackendStatus::Ready { bf16: false };
    assert_eq!(
        select_device(DeviceChoice::Auto, &probe).kind,
        DeviceKind::Cuda
    );
}

#[cfg(any(
    feature = "metal",
    feature = "cuda",
    not(all(target_os = "macos", target_arch = "aarch64"))
))]
#[test]
fn auto_trains_on_selected_device() {
    use serde_json::{json, Value};
    use std::{fs, process::Command};
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path();
    image::RgbImage::from_fn(128, 128, |x, y| image::Rgb([x as u8, y as u8, 80]))
        .save(path.join("ui.png"))
        .unwrap();
    fs::write(path.join("data.json"),json!({"schema":"sicu-screen-bbox/2","images":[{"image":"ui.png","coverage":"partial","boxes":[{"bbox":[250,250,750,750]}],"review":{"background":[],"ignore":[]}}]}).to_string()).unwrap();
    let selected = sicu_engine::bbox_train::training_device(DeviceChoice::Auto, true).unwrap();
    let run = Command::new(env!("CARGO_BIN_EXE_sicu"))
        .current_dir(path)
        .args([
            "--threads",
            "1",
            "screen_bbox",
            "dense-train",
            "--dataset",
            "data.json",
            "--exposures",
            "2",
            "--resolutions",
            "160,224",
            "--output",
            "run",
        ])
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let state: Value = serde_json::from_slice(&run.stdout).unwrap();
    assert_eq!(state["config"]["device"], selected.name);
    assert_eq!(state["config"]["device_reason"], selected.reason);
    assert_eq!(state["updates"], 1);
    assert_eq!(state["valid_samples"], 2);
    eprintln!("bbox trained on {}: 2 samples, 1 update", selected.name);
}
