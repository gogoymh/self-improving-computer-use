//! Layer LoRA trained with Muon through the whole runner on a tiny checkpoint: the loss falls, an
//! epoch is merged into plain weights, passes the val gate, and the report names the optimizer.

use image::{DynamicImage, Rgb, RgbImage};
use sicu_core::coords::NormalizedBBox;
use sicu_core::prompt::DecisionQuestion;
use sicu_core::types::{BenchmarkId, CandidateBox, DatasetSplit, EvalSample};
use sicu_engine::{
    DecisionEngine, DeviceChoice, EngineOptions, ImageProfile, OptimizerConfig, OptimizerKind,
};
use sicu_tune::{FinetuneConfig, Strategy, TuneConfig, TuneMode, TuneRunner};
use std::path::Path;

const TASKS: [&str; 2] = ["Open the menu", "Save the file"];

fn screen(shade: u8) -> DynamicImage {
    DynamicImage::ImageRgb8(RgbImage::from_fn(320, 200, |x, y| {
        Rgb([(x % 251) as u8, (y % 241) as u8, shade])
    }))
}

/// Two instructions, one shared screen. Train and val ask the same questions on different rows, so
/// a model that has learned the instruction clears the val gate. The shot number stays out of the
/// text: with it in the state, the tiny model fits the row id and val does not move.
fn write_benchmark(root: &Path, id: BenchmarkId) {
    let dir = root.join(id.slug());
    std::fs::create_dir_all(dir.join("images")).unwrap();
    let manifest = sicu_bench::loader::default_manifest(id, 42);
    std::fs::write(
        dir.join("manifest.json"),
        serde_json::to_string(&manifest).unwrap(),
    )
    .unwrap();
    let rel = "images/screen.png";
    screen(40).save(dir.join(rel)).unwrap();
    let mut lines = Vec::new();
    for (split, screens) in [(DatasetSplit::Train, 0..8), (DatasetSplit::Val, 40..44)] {
        for shot in screens {
            for (task, instruction) in TASKS.iter().enumerate() {
                let x = |c: usize| 0.2 * c as f32;
                let sample = EvalSample {
                    sample_id: format!("{}-{shot}-{task}", id.slug()),
                    benchmark: id,
                    instruction: (*instruction).into(),
                    state_context: "Window: Editor.".into(),
                    image_path: Some(rel.into()),
                    target_bbox: None,
                    candidates: (0..TASKS.len())
                        .map(|c| CandidateBox {
                            id: format!("c{c}"),
                            label: format!("Button {c}"),
                            bbox: NormalizedBBox::new(x(c), 0.1, x(c) + 0.15, 0.3),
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

#[test]
fn muon_layer_lora_lowers_the_loss_merges_and_passes_the_val_gate() {
    let tmp = tempfile::tempdir().unwrap();
    let (base, data, out) = (
        tmp.path().join("base"),
        tmp.path().join("data"),
        tmp.path().join("tuned"),
    );
    sicu_testkit::write_checkpoint(&base, 23).unwrap();
    write_benchmark(&data, BenchmarkId::ScreenSpotV2);
    let mut finetune = FinetuneConfig {
        epochs: 8,
        batch_size: 4,
        // Muon's step does not shrink with the gradient. At 1e-1 the orthogonalized steps moved
        // the BF16 weights by several times their size and val stayed at chance.
        learning_rate: Some(5e-3),
        lora_rank: 4,
        lora_alpha: 8.0,
        seed: 9,
        ..FinetuneConfig::default()
    };
    // The gate scores the decision. On this toy set a full verify weight spends the steps on the
    // yes/no crop loss. Zero is not usable: a zero-weighted loss leaves no gradient.
    finetune.layer.verify_weight = 0.05;
    finetune.layer.optimizer = OptimizerKind::Muon.config();
    let cfg = TuneConfig {
        strategy: Strategy::Finetune,
        finetune_mode: Some(TuneMode::Lora),
        device: DeviceChoice::Cpu,
        finetune,
        memory_budget_bytes: Some(8 << 30),
        edit_id: "muon-lora".into(),
        evaluate_test: false,
        benchmarks: vec![BenchmarkId::ScreenSpotV2],
        ..TuneConfig::default()
    };
    let run = TuneRunner::run(&base, &data, &out, &cfg).unwrap();

    let lora = run.layer_lora.as_ref().expect("layer LoRA ran");
    let losses: Vec<f64> = lora.epochs.iter().map(|e| e.mean_loss).collect();
    let decisions: Vec<f64> = lora
        .epochs
        .iter()
        .map(|e| e.decision_accuracy_pct)
        .collect();
    eprintln!("muon epoch losses {losses:?} decisions {decisions:?}");
    assert_eq!(losses.len(), 8);
    // Later steps can leave the fit; the run counts as training once some epoch is below the first.
    assert!(losses[1..].iter().any(|l| *l < losses[0]), "{losses:?}");

    // Merged, gated and adopted.
    for it in &run.iterations {
        eprintln!("{}: {}", it.decision, it.reason);
        assert!(it.schema_integrity_passed && it.nan_inf_free, "{it:?}");
    }
    assert!(run.finetune_adopted, "{:#?}", run.iterations);
    assert!(run.final_check.passed);
    let (before, after) = (
        run.baseline_val_summary.overall_evaluated_avg_pct.unwrap(),
        run.final_val_summary.overall_evaluated_avg_pct.unwrap(),
    );
    assert!(after > before, "val {before} -> {after}");
    let eng = DecisionEngine::load(
        &out,
        EngineOptions {
            device: DeviceChoice::Cpu,
            image_profile: ImageProfile::FastCpu,
            load_vision: true,
        },
    )
    .unwrap();
    let q = DecisionQuestion {
        state: "Window: Editor.".into(),
        instructions: TASKS[1].into(),
        options: (0..TASKS.len())
            .map(|i| (format!("c{i}"), format!("Button {i}")))
            .collect(),
    };
    let p = eng.decide_uncached(&q, Some(&screen(9))).unwrap();
    assert!((p.probabilities.iter().sum::<f32>() - 1.0).abs() < 1e-4);

    // What the report says about the optimizer.
    let report = serde_json::to_value(lora).unwrap();
    assert_eq!(report["optimizer"]["name"], "muon");
    assert_eq!(report["optimizer"]["lr"], 5e-3);
    assert_eq!(report["optimizer"]["momentum"], 0.95);
    assert_eq!(report["optimizer"]["ns_steps"], 5);
    assert_eq!(run.finetune.unwrap().optimizer, OptimizerKind::Muon);
}

/// Reports and settings written before the option existed mean AdamW.
#[test]
fn muon_is_not_the_default_optimizer() {
    let cfg = FinetuneConfig::default();
    assert_eq!(cfg.layer.optimizer, OptimizerConfig::default());
    assert_eq!(cfg.layer.optimizer.kind(), OptimizerKind::AdamW);
    let mut old = serde_json::to_value(&cfg).unwrap();
    old["layer"].as_object_mut().unwrap().remove("optimizer");
    let read: FinetuneConfig = serde_json::from_value(old).unwrap();
    assert_eq!(read.layer, cfg.layer);
}
