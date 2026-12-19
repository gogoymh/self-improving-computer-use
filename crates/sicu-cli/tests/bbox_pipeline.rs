use sicu_engine::{dense_bbox::DenseBBox, DeviceChoice};
use sicu_mcp::locate::BboxDetector;
use std::{path::Path, process::Command};

#[test]
fn dense_cli_prediction_matches_mcp_detector() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("dense.safetensors");
    DenseBBox::new(&DeviceChoice::Cpu.select().unwrap().device, 17)
        .unwrap()
        .save(&file)
        .unwrap();
    let shot = image::RgbImage::from_fn(160, 100, |x, y| image::Rgb([x as u8, y as u8, 50]));
    let image = image::DynamicImage::ImageRgb8(shot);
    let path = dir.path().join("screen.png");
    image.save(&path).unwrap();
    let run = |p: &Path| {
        Command::new(env!("CARGO_BIN_EXE_sicu"))
            .args([
                "screen_bbox",
                "predict",
                "--budget",
                "8",
                "--device",
                "cpu",
                "--checkpoint",
            ])
            .arg(&file)
            .arg("--image")
            .arg(p)
            .output()
            .unwrap()
    };
    let output = run(&path);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let cli: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    let expected = BboxDetector::load(&file, DeviceChoice::Cpu)
        .unwrap()
        .detect(&image, 8)
        .unwrap();
    assert_eq!(cli["candidates"], serde_json::to_value(expected).unwrap());
    assert!(!run(&dir.path().join("missing.png")).status.success());

    let selector = dir.path().join("selector");
    sicu_testkit::write_checkpoint(&selector, 5).unwrap();
    let located = Command::new(env!("CARGO_BIN_EXE_sicu"))
        .args([
            "--threads",
            "1",
            "screen_bbox",
            "locate",
            "--device",
            "cpu",
            "--budget",
            "8",
            "--checkpoint",
        ])
        .arg(&file)
        .arg("--model-dir")
        .arg(&selector)
        .arg("--image")
        .arg(&path)
        .args(["--instruction", "Select a region"])
        .output()
        .unwrap();
    assert!(
        located.status.success(),
        "{}",
        String::from_utf8_lossy(&located.stderr)
    );
    let cli: serde_json::Value = serde_json::from_slice(&located.stdout).unwrap();
    let backend = sicu_mcp::backend::EngineBackend::new(
        Some(selector.clone()),
        sicu_engine::EngineOptions {
            device: DeviceChoice::Cpu,
            image_profile: sicu_engine::ImageProfile::FastCpu,
            load_vision: true,
        },
        sicu_mcp::gate::Book::load(None).unwrap(),
    );
    let mut mcp = sicu_mcp::tools::Tools::new(
        Box::new(backend),
        sicu_mcp::state::StateDir::new(Some(dir.path().join("state"))).unwrap(),
        Some(selector),
        dir.path().to_owned(),
        vec![],
    )
    .unwrap();
    mcp.set_bbox_detector(BboxDetector::load(&file, DeviceChoice::Cpu).unwrap());
    let cancel = std::sync::atomic::AtomicBool::new(false);
    let args = serde_json::json!({"image_path":path,"instruction":"Select a region",
        "proposal_strategy":"bbox","proposal_budget":8});
    let result = mcp.call("cu_locate", &args, &cancel).unwrap();
    for field in ["point", "bbox", "proposals", "forward_passes", "procedure"] {
        assert_eq!(result[field], cli["result"][field], "{field}");
    }
    assert_eq!(result["act"], false);
    assert_eq!(cli["act"], false);
    assert_eq!(result["proposal_source"], "dense_bbox_v1");
    assert!(mcp
        .call(
            "cu_locate",
            &serde_json::json!({"instruction":"Select a region"}),
            &cancel
        )
        .is_err());
}
