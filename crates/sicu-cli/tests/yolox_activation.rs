use serde_json::json;
use sicu_engine::{
    tensor_file::TensorFile,
    yolox::{Activation, YoloxS, SIGNATURE, SIGNATURE_RELU2},
    DeviceChoice,
};
use std::fs;

#[test]
fn yolox_activation_defaults_to_squared_relu_versions_checkpoints_and_rejects_wrong_resume() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    let cpu = DeviceChoice::Cpu.select().unwrap().device;

    // Seed an initial YOLOX-S checkpoint using the legacy yolox_s_v1. prefix (like yolox-s-42.safetensors).
    let init_path = dir.join("yolox-init.safetensors");
    YoloxS::seeded(&cpu, 42, Activation::Silu)
        .unwrap()
        .save(&init_path)
        .unwrap();
    assert!(TensorFile::open(&init_path).unwrap().contains(SIGNATURE));

    let mut images = Vec::new();
    for n in 0..4u8 {
        let filename = format!("y{n}.png");
        image::RgbImage::from_fn(64, 64, |x, y| {
            image::Rgb([x as u8 * 3, n * 40, y as u8 * 3])
        })
        .save(dir.join(&filename))
        .unwrap();
        images.push(json!({
            "image": filename,
            "coverage": "partial",
            "boxes": [{"bbox": [125, 125, 625, 625]}],
            "review": {"background": [], "ignore": []}
        }));
    }
    let data_path = dir.join("yolox-data.json");
    fs::write(
        &data_path,
        json!({"schema": "sicu-screen-bbox/2", "images": images}).to_string(),
    )
    .unwrap();

    let run_yolox = |out_name: &str, exposures: &str, act: Option<&str>, resume: Option<&str>| {
        let mut cmd = std::process::Command::new(env!("CARGO_BIN_EXE_sicu"));
        cmd.current_dir(dir).args([
            "--threads",
            "4",
            "screen_bbox",
            "experiment-train",
            "--device",
            "cpu",
            "--dataset",
            "yolox-data.json",
            "--yolox-checkpoint",
            "yolox-init.safetensors",
            "--no-augmentation",
            "--batch-size",
            "1",
            "--concurrent-batch",
            "--exposures",
            exposures,
            "--output",
            out_name,
        ]);
        if let Some(a) = act {
            cmd.args(["--yolox-activation", a]);
        }
        if let Some(r) = resume {
            cmd.args(["--resume", r]);
        }
        cmd.output().unwrap()
    };

    // 1. Default activation is squared-relu and saves yolox_s_relu2_v1. tensors.
    let res_default = run_yolox("relu2-step1", "1", None, None);
    assert!(
        res_default.status.success(),
        "{}",
        String::from_utf8_lossy(&res_default.stderr)
    );
    let relu2_state: serde_json::Value =
        serde_json::from_slice(&fs::read(dir.join("relu2-step1/state.json")).unwrap()).unwrap();
    assert_eq!(relu2_state["model_kind"], "yolox-s-relu2-v1");
    assert_eq!(relu2_state["activation"], "squared-relu");
    assert_eq!(relu2_state["config"]["architecture"], "yolox_s_relu2_v1");
    assert_eq!(relu2_state["config"]["activation"], "squared-relu");
    let relu2_weights = dir.join("relu2-step1/model.safetensors");
    let relu2_header = TensorFile::open(&relu2_weights).unwrap();
    assert!(relu2_header.contains(SIGNATURE_RELU2));
    assert!(!relu2_header.contains(SIGNATURE));
    assert_eq!(
        YoloxS::load(&relu2_weights, &cpu).unwrap().activation(),
        Activation::SquaredRelu
    );

    // 2. Explicit --yolox-activation silu saves yolox_s_v1. tensors.
    let res_silu = run_yolox("silu-step1", "1", Some("silu"), None);
    assert!(
        res_silu.status.success(),
        "{}",
        String::from_utf8_lossy(&res_silu.stderr)
    );
    let silu_state: serde_json::Value =
        serde_json::from_slice(&fs::read(dir.join("silu-step1/state.json")).unwrap()).unwrap();
    assert_eq!(silu_state["model_kind"], "yolox-s-v1");
    assert_eq!(silu_state["activation"], "silu");
    assert_eq!(silu_state["config"]["architecture"], "yolox_s_v1");
    assert_eq!(silu_state["config"]["activation"], "silu");
    let silu_weights = dir.join("silu-step1/model.safetensors");
    let silu_header = TensorFile::open(&silu_weights).unwrap();
    assert!(silu_header.contains(SIGNATURE));
    assert!(!silu_header.contains(SIGNATURE_RELU2));
    assert_eq!(
        YoloxS::load(&silu_weights, &cpu).unwrap().activation(),
        Activation::Silu
    );

    // 3. Resuming with a mismatched activation must be rejected in both directions.
    let bad_to_silu = run_yolox("bad-silu", "2", Some("silu"), Some("relu2-step1"));
    assert!(!bad_to_silu.status.success());
    assert!(
        String::from_utf8_lossy(&bad_to_silu.stderr).contains("resume activation mismatch"),
        "unexpected stderr: {}",
        String::from_utf8_lossy(&bad_to_silu.stderr)
    );

    let bad_to_relu2 = run_yolox("bad-relu2", "2", None, Some("silu-step1"));
    assert!(!bad_to_relu2.status.success());
    assert!(
        String::from_utf8_lossy(&bad_to_relu2.stderr).contains("resume activation mismatch"),
        "unexpected stderr: {}",
        String::from_utf8_lossy(&bad_to_relu2.stderr)
    );

    // 4. Resuming with matching activation succeeds.
    let ok_relu2 = run_yolox(
        "relu2-step2",
        "2",
        Some("squared-relu"),
        Some("relu2-step1"),
    );
    assert!(
        ok_relu2.status.success(),
        "{}",
        String::from_utf8_lossy(&ok_relu2.stderr)
    );
    let ok_silu = run_yolox("silu-step2", "2", Some("silu"), Some("silu-step1"));
    assert!(
        ok_silu.status.success(),
        "{}",
        String::from_utf8_lossy(&ok_silu.stderr)
    );
}
