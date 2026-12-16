//! A misconfigured evaluation must fail instead of producing a score.

use sicu_bench::{evaluate_all_benchmarks, parse_benchmark_list, preflight, EvalConfig};
use sicu_core::coords::NormalizedBBox;
use sicu_core::stats::{mcnemar_exact_p, wilson_95_pct, ResultStats, SampleOutcome};
use sicu_core::types::{BenchmarkId, CandidateBox, EvalSample, ModelEvalSummary};
use sicu_engine::{DecisionEngine, DeviceChoice, EngineOptions, ImageProfile};
use std::path::Path;

const ID: BenchmarkId = BenchmarkId::ScreenSpotV2;

fn sample(i: usize, image: Option<&str>) -> EvalSample {
    EvalSample {
        sample_id: format!("s{i}"),
        benchmark: ID,
        instruction: format!("Click item {i}"),
        state_context: "Window: Settings.".into(),
        image_path: image.map(str::to_string),
        target_bbox: None,
        candidates: (0..4)
            .map(|c| CandidateBox {
                id: format!("c{c}"),
                label: format!("Button {c}"),
                bbox: NormalizedBBox::new(0.1 * c as f32, 0.1, 0.1 * c as f32 + 0.05, 0.2),
            })
            .collect(),
        ground_truth_index: i % 4,
        metadata: serde_json::Value::Null,
        dataset_split: None,
    }
}

fn write_data(root: &Path, samples: &[EvalSample]) {
    let dir = root.join(ID.slug());
    std::fs::create_dir_all(&dir).unwrap();
    let manifest = sicu_bench::loader::default_manifest(ID, 42);
    std::fs::write(
        dir.join("manifest.json"),
        serde_json::to_string(&manifest).unwrap(),
    )
    .unwrap();
    let lines: Vec<String> = samples
        .iter()
        .map(|s| serde_json::to_string(s).unwrap())
        .collect();
    std::fs::write(dir.join("samples.jsonl"), lines.join("\n")).unwrap();
    image::RgbImage::new(96, 64)
        .save(dir.join("ok.png"))
        .unwrap();
}

fn check(root: &Path, cfg: &EvalConfig) -> Result<(), String> {
    preflight(root, &[ID], cfg).map_err(|e| format!("{e:#}"))
}

#[test]
fn typos_empty_lists_and_duplicates_are_errors() {
    for bad in [
        "typo-bench",
        "screenspot-v2,osworld",
        "",
        " , ",
        "gui-360,gui-360",
    ] {
        assert!(parse_benchmark_list(bad).is_err(), "{bad:?}");
    }
    assert_eq!(
        parse_benchmark_list("gui-360, OmniAct").unwrap(),
        [BenchmarkId::Gui360, BenchmarkId::OmniAct]
    );
}

#[test]
fn missing_or_empty_data_is_an_error() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = EvalConfig::default();
    assert!(check(dir.path(), &cfg)
        .unwrap_err()
        .contains("no benchmark data"));
    write_data(dir.path(), &[]);
    assert!(check(dir.path(), &cfg).unwrap_err().contains("no samples"));
    write_data(dir.path(), &[sample(0, Some("ok.png"))]);
    check(dir.path(), &cfg).unwrap();
    let none = EvalConfig {
        max_samples_per_benchmark: Some(0),
        ..cfg
    };
    assert!(check(dir.path(), &none).is_err());
}

#[test]
fn an_answer_outside_the_candidates_is_an_error() {
    let dir = tempfile::tempdir().unwrap();
    let mut bad = sample(0, Some("ok.png"));
    bad.ground_truth_index = 4;
    write_data(dir.path(), &[bad]);
    let error = check(dir.path(), &EvalConfig::default()).unwrap_err();
    assert!(error.contains("answer index 4"), "{error}");
}

#[test]
fn missing_screenshots_are_refused_then_counted_but_never_scored() {
    let data = tempfile::tempdir().unwrap();
    let samples = [
        sample(0, Some("ok.png")),
        sample(1, Some("gone.png")),
        sample(2, Some("ok.png")),
        sample(3, None),
    ];
    write_data(data.path(), &samples);
    let strict = EvalConfig::default();
    let error = check(data.path(), &strict).unwrap_err();
    let text_only = EvalConfig {
        use_vision: false,
        ..strict.clone()
    };
    check(data.path(), &text_only).unwrap();
    assert!(
        error.contains("2 of 4 samples have no screenshot"),
        "{error}"
    );

    let model = tempfile::tempdir().unwrap();
    sicu_testkit::write_checkpoint(model.path(), 5).unwrap();
    let opts = EngineOptions {
        device: DeviceChoice::Cpu,
        image_profile: ImageProfile::FastCpu,
        load_vision: true,
    };
    let engine = DecisionEngine::load(model.path(), opts).unwrap();
    let run = |cfg: &EvalConfig| evaluate_all_benchmarks(&engine, data.path(), &[ID], cfg, "tiny");
    assert!(run(&strict).is_err());

    let lenient = EvalConfig {
        allow_missing_images: true,
        ..strict
    };
    let result = run(&lenient).unwrap().0.benchmarks.remove(0);
    assert_eq!(result.sample_count, 2);
    let stats = result.stats.unwrap();
    assert_eq!(stats.missing_image_count, 2);
    assert!(stats
        .outcomes
        .iter()
        .all(|o| ["s0", "s2"].contains(&o.sample_id.as_str())));
    let (low, high) = (
        stats.wilson_low_pct.unwrap(),
        stats.wilson_high_pct.unwrap(),
    );
    let accuracy = result.accuracy_pct.unwrap();
    assert!(low <= accuracy && accuracy <= high);
}

#[test]
fn intervals_and_p_values_match_reference_values() {
    let (low, high) = wilson_95_pct(320, 512).unwrap();
    assert!((low - 58.2281).abs() < 1e-4 && (high - 66.5857).abs() < 1e-4);
    assert_eq!(wilson_95_pct(0, 0), None);
    assert!(wilson_95_pct(0, 8).unwrap().1 > 30.0);

    assert_eq!(mcnemar_exact_p(0, 0), 1.0);
    assert!((mcnemar_exact_p(0, 5) - 0.0625).abs() < 1e-12);
    assert!((mcnemar_exact_p(1, 9) - 22.0 / 1024.0).abs() < 1e-12);
    assert_eq!(mcnemar_exact_p(3, 3), 1.0);
    assert!(mcnemar_exact_p(2000, 3000) < 1e-10);
}

#[test]
fn only_a_significant_gain_is_called_an_improvement() {
    let summary = |wins: usize| -> ModelEvalSummary {
        let outcomes = (0..100)
            .map(|i| SampleOutcome {
                sample_id: i.to_string(),
                correct: i < 50 + wins,
            })
            .collect();
        let stats = ResultStats {
            outcomes,
            ..Default::default()
        };
        serde_json::from_value(serde_json::json!({
            "model_name": format!("m{wins}"), "model_path": "", "checkpoint_sha256": "",
            "device": "cpu", "preprocessing_mode": "", "seed": 42, "timestamp_utc": "",
            "exploration_avg_pct": null, "holdout_avg_pct": null,
            "overall_evaluated_avg_pct": null, "peak_rss_mb": 0.0, "avg_latency_ms": 0.0,
            "benchmarks": [{
                "benchmark": "ScreenSpotV2", "display_name": "", "role": "exploration",
                "status": "evaluated", "dataset_repo": "", "split": "", "seed": 42,
                "sample_count": 100, "correct_count": 50 + wins, "accuracy_pct": null,
                "mean_gt_prob": null, "avg_latency_ms": 0.0, "peak_rss_mb": 0.0, "note": "",
                "failure_samples": [], "stats": stats,
            }],
        }))
        .unwrap()
    };
    let small = summary(0).compare_with(&summary(3)).unwrap();
    assert!(!small.significant_improvement && small.p_value > 0.05);
    assert!(small.verdict.starts_with("no statistically"));
    let large = summary(0).compare_with(&summary(10)).unwrap();
    assert!(large.significant_improvement && large.only_candidate_correct == 10);
    let worse = summary(10).compare_with(&summary(0)).unwrap();
    assert!(!worse.significant_improvement && worse.verdict.contains("regression"));

    // Strict comparison refuses differing preprocessing_mode
    let mut base_s = summary(0);
    base_s.preprocessing_mode = "som=true,vision=true,profile=FastCpu".into();
    let mut zoom_s = summary(10);
    zoom_s.preprocessing_mode =
        "som=true,vision=true,profile=FastCpu,grounding=zoom_verify,zoom_w=0.75".into();
    assert!(base_s.compare_with_strict(&zoom_s).is_err());
    zoom_s.preprocessing_mode = base_s.preprocessing_mode.clone();
    assert!(base_s.compare_with_strict(&zoom_s).is_ok());
}
