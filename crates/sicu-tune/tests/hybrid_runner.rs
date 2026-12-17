//! The whole hybrid loop on a tiny checkpoint and synthetic benchmark data: plan, fine-tune,
//! WSP, gate, final write, single-shot test.

use sicu_core::coords::NormalizedBBox;
use sicu_core::types::{BenchmarkId, CandidateBox, DatasetSplit, EvalSample};
use sicu_engine::DeviceChoice;
use sicu_tune::{FinetuneConfig, Strategy, TuneConfig, TuneMode, TuneRunner};
use std::path::Path;

const TASKS: [&str; 4] = [
    "Open the menu",
    "Close the dialog",
    "Save the file",
    "Go back",
];

fn write_benchmark(root: &Path, id: BenchmarkId) {
    let dir = root.join(id.slug());
    std::fs::create_dir_all(&dir).unwrap();
    let manifest = sicu_bench::loader::default_manifest(id, 42);
    std::fs::write(
        dir.join("manifest.json"),
        serde_json::to_string(&manifest).unwrap(),
    )
    .unwrap();
    let mut lines = Vec::new();
    for (split, screens) in [
        (DatasetSplit::Train, 0..6),
        (DatasetSplit::Val, 50..53),
        (DatasetSplit::Test, 80..83),
    ] {
        for screen in screens {
            for (task, instruction) in TASKS.iter().enumerate() {
                let sample = EvalSample {
                    sample_id: format!("{}-{screen}-{task}", id.slug()),
                    benchmark: id,
                    instruction: (*instruction).into(),
                    state_context: format!("Window: Editor {screen}."),
                    image_path: None,
                    target_bbox: None,
                    candidates: (0..4)
                        .map(|c| CandidateBox {
                            id: format!("c{c}"),
                            label: format!("Button {c}"),
                            bbox: NormalizedBBox::new(
                                0.2 * c as f32,
                                0.1,
                                0.2 * c as f32 + 0.1,
                                0.2,
                            ),
                        })
                        .collect(),
                    ground_truth_index: task,
                    metadata: serde_json::Value::Null,
                    dataset_split: Some(split),
                };
                lines.push(serde_json::to_string(&sample).unwrap());
            }
        }
    }
    std::fs::write(dir.join("samples.jsonl"), lines.join("\n")).unwrap();
}

fn config(strategy: Strategy, budget_gib: f64, edit_id: &str) -> TuneConfig {
    TuneConfig {
        strategy,
        max_iterations: 2,
        device: DeviceChoice::Cpu,
        use_som_overlay: false,
        use_vision: false,
        finetune: FinetuneConfig {
            epochs: 20,
            batch_size: 8,
            learning_rate: Some(3e-2),
            lora_rank: 4,
            lora_alpha: 8.0,
            seed: 3,
            ..FinetuneConfig::default()
        },
        memory_budget_bytes: Some((budget_gib * 1024.0 * 1024.0 * 1024.0) as u64),
        edit_id: edit_id.into(),
        benchmarks: vec![BenchmarkId::ScreenSpotV2, BenchmarkId::UiVision],
        ..TuneConfig::default()
    }
}

#[test]
fn hybrid_runner_fine_tunes_then_runs_wsp_and_gates_everything() {
    let tmp = tempfile::tempdir().unwrap();
    let (base, data) = (tmp.path().join("base"), tmp.path().join("data"));
    sicu_testkit::write_checkpoint(&base, 21).unwrap();
    for id in [BenchmarkId::ScreenSpotV2, BenchmarkId::UiVision] {
        write_benchmark(&data, id);
    }

    let out = tmp.path().join("tuned");
    // The tail path: start the ladder at `tail_full` (layer LoRA has its own test).
    let cfg = TuneConfig {
        finetune_mode: Some(TuneMode::TailFull),
        ..config(Strategy::Auto, 8.0, "hybrid")
    };
    let run = TuneRunner::run(&base, &data, &out, &cfg).unwrap();
    assert_eq!(
        run.plan.chosen,
        TuneMode::TailFull,
        "{}",
        run.plan.summary()
    );
    assert!(run.plan.run_wsp);
    assert_eq!(run.attempts.len(), 1);
    assert!(run.attempts[0].ok);
    let ft = run.finetune.as_ref().expect("fine-tune ran");
    assert!(ft.losses.last().unwrap() < &ft.losses[0], "{:?}", ft.losses);
    let methods: Vec<&str> = run.iterations.iter().map(|it| it.method.as_str()).collect();
    assert_eq!(
        methods,
        ["finetune:tail_full", "wsp", "wsp"],
        "{:#?}",
        run.iterations
    );
    for it in &run.iterations {
        println!("{} {}: {}", it.method, it.decision, it.reason);
        assert!(it.decision == "adopted" || it.decision == "rolled_back");
    }
    assert!(run.final_check.passed);
    assert_eq!(sicu_tune::identify_checkpoint(&out).unwrap(), "hybrid");
    assert!(run.final_summary.is_some() && run.baseline_summary.is_some());
    assert!(
        run.baseline_train_summary.is_some(),
        "the tail trains on train traces"
    );
    // Nothing of the run is left next to the output.
    let leftovers: Vec<_> = std::fs::read_dir(tmp.path())
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().starts_with('.'))
        .collect();
    assert!(leftovers.is_empty(), "{leftovers:?}");
    // Val never gets worse than the baseline: a candidate that does not help is rolled back.
    let (b, f) = (
        run.baseline_val_summary.overall_evaluated_avg_pct.unwrap(),
        run.final_val_summary.overall_evaluated_avg_pct.unwrap(),
    );
    assert!(f >= b, "val {b} -> {f}");
}

#[test]
fn hybrid_runner_falls_back_to_wsp_when_memory_is_short() {
    let tmp = tempfile::tempdir().unwrap();
    let (base, data) = (tmp.path().join("base"), tmp.path().join("data"));
    sicu_testkit::write_checkpoint(&base, 22).unwrap();
    for id in [BenchmarkId::ScreenSpotV2, BenchmarkId::UiVision] {
        write_benchmark(&data, id);
    }

    let out = tmp.path().join("tuned");
    let run =
        TuneRunner::run(&base, &data, &out, &config(Strategy::Auto, 0.0001, "short")).unwrap();
    assert_eq!(run.plan.chosen, TuneMode::Wsp, "{}", run.plan.summary());
    assert!(run.finetune.is_none() && run.attempts.is_empty());
    assert!(run.iterations.iter().all(|it| it.method == "wsp"));
    assert!(run.final_check.passed);
}
