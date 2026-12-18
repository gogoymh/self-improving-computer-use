use image::{Rgb, RgbImage};
use serde_json::{json, Value};
use std::{fs, path::Path, process::Command};

fn run(dir: &Path, args: &[&str]) -> Value {
    let output = Command::new(env!("CARGO_BIN_EXE_sicu"))
        .current_dir(dir)
        .args(["--threads", "2", "screen_bbox"])
        .args(args)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

#[test]
fn trains_partial_boxes_and_reloads_in_predict_and_locate() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    let stem = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../artifacts/screen-bbox-v1/stem.safetensors");
    let mut shot = RgbImage::from_pixel(320, 200, Rgb([250, 250, 250]));
    for (x1, y1, x2, y2) in [(40, 30, 120, 56), (213, 120, 279, 150)] {
        for y in y1..y2 {
            for x in x1..x2 {
                shot.put_pixel(x, y, Rgb([24, 38, 130]));
            }
        }
    }
    shot.save(dir.join("screen.png")).unwrap();
    fs::write(
        dir.join("labels.json"),
        json!({
            "schema":"sicu-screen-bbox/1",
            "images":[{
                "image":"screen.png","coverage":"partial",
                "boxes":[{"bbox":[125,150,375,280],"role":"button"}]
            }]
        })
        .to_string(),
    )
    .unwrap();
    sicu_testkit::write_checkpoint(&dir.join("decision"), 5).unwrap();

    let initial = run(
        dir,
        &[
            "init",
            "--stem",
            stem.to_str().unwrap(),
            "--output",
            "initial.safetensors",
        ],
    );
    let trained = run(
        dir,
        &[
            "train",
            "--checkpoint",
            "initial.safetensors",
            "--dataset",
            "labels.json",
            "--output",
            "trained.safetensors",
            "--epochs",
            "2",
            "--device",
            "cpu",
        ],
    );
    assert_eq!(trained["base_checkpoint"], initial["checkpoint"]);
    assert_ne!(trained["checkpoint"], initial["checkpoint"]);
    assert_eq!(trained["train"]["updates"], 2);
    assert_eq!(trained["train"]["background_anchors"], 0);
    assert!(trained["train"]["positive_anchors"].as_u64().unwrap() >= 2);
    let before = run(
        dir,
        &[
            "predict",
            "--checkpoint",
            "initial.safetensors",
            "--image",
            "screen.png",
        ],
    );
    let after = run(
        dir,
        &[
            "predict",
            "--checkpoint",
            "trained.safetensors",
            "--image",
            "screen.png",
        ],
    );
    assert_ne!(before["candidates"], after["candidates"]);
    assert_eq!(after["detector_checkpoint"], trained["checkpoint"]);
    let before_retry = fs::read(dir.join("trained.safetensors")).unwrap();
    let retry = Command::new(env!("CARGO_BIN_EXE_sicu"))
        .current_dir(dir)
        .args([
            "screen_bbox",
            "init",
            "--stem",
            stem.to_str().unwrap(),
            "--output",
            "trained.safetensors",
        ])
        .output()
        .unwrap();
    assert!(!retry.status.success(), "retry overwrote a checkpoint");
    assert_eq!(
        fs::read(dir.join("trained.safetensors")).unwrap(),
        before_retry
    );
    let candidates = after["candidates"].as_array().unwrap();
    assert!(
        candidates.iter().any(|candidate| {
            let rect = candidate["bbox"].as_array().unwrap();
            let x = (rect[0].as_f64().unwrap() + rect[2].as_f64().unwrap()) / 2.;
            let y = (rect[1].as_f64().unwrap() + rect[3].as_f64().unwrap()) / 2.;
            (125. ..=375.).contains(&x) && (150. ..=280.).contains(&y)
        }),
        "{after}"
    );
    let located = run(
        dir,
        &[
            "locate",
            "--checkpoint",
            "trained.safetensors",
            "--model-dir",
            "decision",
            "--image",
            "screen.png",
            "--instruction",
            "Click the save button",
            "--device",
            "cpu",
        ],
    );
    assert_eq!(located["detector_checkpoint"], trained["checkpoint"]);
    assert_eq!(located["device"], "cpu");
    assert_eq!(located["act"], false);
    let found = &located["result"];
    assert_eq!(found["bbox"].as_array().unwrap().len(), 4);
    assert_eq!(found["point"].as_array().unwrap().len(), 2);
    let selected = found["selected"].as_u64().unwrap() as usize;
    assert_eq!(located["candidates"][selected]["source"], "screen_bbox_v1");
    assert!(located["candidates"][selected]["detector_confidence"].is_number());
}
