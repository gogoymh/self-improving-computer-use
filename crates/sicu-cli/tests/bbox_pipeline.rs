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
}
