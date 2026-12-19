use serde_json::json;
use std::fs;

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
                "--schedule-exposures",
                "19",
                "--warmup",
                "8",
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
