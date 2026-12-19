use serde_json::json;
use sicu_engine::screen_bbox::{Dataset, ScreenBbox};
use std::{fs, path::Path};

#[test]
fn reviewed_background_only_trains_contained_unambiguous_candidates() {
    let dir = tempfile::tempdir().unwrap();
    let mut shot = image::RgbImage::from_pixel(128, 128, image::Rgb([20, 30, 40]));
    for y in 0..64 {
        for x in 0..64 {
            shot.put_pixel(x, y, image::Rgb([200, 230, 240]));
        }
    }
    shot.save(dir.path().join("shot.png")).unwrap();
    let manifest = dir.path().join("dataset.json");
    fs::write(&manifest, json!({
        "schema":"sicu-screen-bbox/2",
        "images":[{"image":"shot.png","coverage":"partial","boxes":[{"bbox":[0,0,500,500]}],
        "review":{"background":[{"bbox":[500,500,1000,1000],"reason":"empty panel","source":"fixture pixels"}],
        "ignore":[[0,500,200,1000]]}}]
    }).to_string()).unwrap();
    let dataset = Dataset::open(&manifest).unwrap();
    let model = ScreenBbox::load(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../artifacts/screen-bbox-v1/model.safetensors"),
        &sicu_engine::DeviceChoice::Cpu.select().unwrap().device,
    )
    .unwrap();
    use sicu_core::coords::NormalizedBBox as B;
    let (_, report) = model
        .fine_tune_configured(
            &dataset,
            1,
            0.001,
            8,
            &sicu_engine::bbox_augmentation::Augmentation {
                enabled: false,
                ..Default::default()
            },
            |_| {
                vec![
                    B::new(0., 0., 0.5, 0.5),
                    B::new(0.6, 0.6, 0.9, 0.9),
                    B::new(0.4, 0.6, 0.8, 0.9),
                    B::new(0., 0.6, 0.1, 0.9),
                ]
            },
        )
        .unwrap();
    assert_eq!(report.positive_anchors, 1);
    assert_eq!(report.background_anchors, 1);
}

#[test]
fn dense_resumes_at_same_screen_and_optimizer_step_as_continuous_run() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    let mut images = Vec::new();
    for n in 0..3u8 {
        let filename = format!("{n}.png");
        image::RgbImage::from_fn(96, 96, |x, y| image::Rgb([x as u8, n * 50, y as u8]))
            .save(dir.join(&filename))
            .unwrap();
        images.push(
            json!({"image":filename,"coverage":"partial","boxes":[{"bbox":[100,200,700,800]}],
            "review":{"background":[],"ignore":[]}}),
        );
    }
    images[2]["boxes"] = json!([]);
    images[2]["coverage"] = json!("exhaustive");
    fs::write(
        dir.join("data.json"),
        json!({"schema":"sicu-screen-bbox/2","images":images}).to_string(),
    )
    .unwrap();
    for batch in [4usize, 8, 16] {
        let work = dir.join(batch.to_string());
        fs::create_dir(&work).unwrap();
        let run = |name: &str, steps: &str, resume: Option<&str>| {
            let mut cmd = std::process::Command::new(env!("CARGO_BIN_EXE_sicu"));
            cmd.current_dir(&work).args([
                "--threads",
                "1",
                "screen_bbox",
                "dense-train",
                "--device",
                "cpu",
                "--dataset",
                "../data.json",
                "--exposures",
                steps,
                "--output",
                name,
            ]);
            if batch != 8 {
                cmd.args(["--batch-size", &batch.to_string()]);
            }
            if let Some(path) = resume {
                cmd.args(["--resume", path]);
            }
            cmd.output().unwrap()
        };
        for (name, steps, resume) in [
            ("full", "19", None),
            ("half", "7", None),
            ("continued", "19", Some("half")),
        ] {
            let result = run(name, steps, resume);
            assert!(
                result.status.success(),
                "{}",
                String::from_utf8_lossy(&result.stderr)
            );
        }
        let state = |name: &str| {
            serde_json::from_slice::<serde_json::Value>(
                &fs::read(work.join(name).join("state.json")).unwrap(),
            )
            .unwrap()
        };
        assert_eq!(state("full"), state("continued"));
        let indices = |name: &str| {
            fs::read_to_string(work.join(name).join("training.jsonl"))
                .unwrap()
                .lines()
                .map(|line| {
                    serde_json::from_str::<serde_json::Value>(line).unwrap()["index"].clone()
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(indices("full")[7..], indices("continued"));
        assert_eq!(state("full")["updates"], 19usize.div_ceil(batch));
        assert_eq!(state("full")["config"]["effective_batch"], batch);
        assert!(state("full")["valid_samples"].as_u64().unwrap() < 19);
        fs::write(work.join("half/optimizer.safetensors"), b"damaged").unwrap();
        assert!(!run("broken", "19", Some("half")).status.success());
    }
}
