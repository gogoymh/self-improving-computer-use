//! Layer LoRA on a tiny checkpoint: adapters merged by the copy-on-write writer are exactly
//! `W + scale * B A`, the merged checkpoint loads and decides like the adapters, and the runner
//! trains on `train` only, gates every epoch on val and writes a loadable checkpoint.

use image::{DynamicImage, Rgb, RgbImage};
use safetensors::SafeTensors;
use sicu_core::coords::NormalizedBBox;
use sicu_core::prompt::DecisionQuestion;
use sicu_core::types::{BenchmarkId, CandidateBox, DatasetSplit, EvalSample};
use sicu_engine::{
    DecisionEngine, DeviceChoice, EngineOptions, ImageProfile, LoraConfig, LoraModel, OptimizerKind,
};
use sicu_tune::{
    apply_edit_cow, apply_recipe_cow, CheckpointEdit, FinetuneConfig, Strategy, TargetFile,
    TuneConfig, TuneMode, TuneRunner, WeightEditOp, WeightEditRecipe,
};
use std::path::Path;

fn engine(dir: &Path) -> DecisionEngine {
    DecisionEngine::load(
        dir,
        EngineOptions {
            device: DeviceChoice::Cpu,
            image_profile: ImageProfile::FastCpu,
            load_vision: true,
        },
    )
    .unwrap()
}

fn screen(shade: u8) -> DynamicImage {
    DynamicImage::ImageRgb8(RgbImage::from_fn(320, 200, |x, y| {
        Rgb([(x % 251) as u8, (y % 241) as u8, shade])
    }))
}

fn bf16_tensor(path: &Path, name: &str) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap();
    let st = SafeTensors::deserialize(&bytes).unwrap();
    let view = st.tensor(name).unwrap();
    assert_eq!(view.dtype(), safetensors::Dtype::BF16);
    view.data()
        .chunks_exact(2)
        .map(|b| half::bf16::from_le_bytes([b[0], b[1]]).to_f32())
        .collect()
}

#[test]
fn lora_merge_writes_w_plus_scaled_ba_and_decides_like_the_adapters() {
    let tmp = tempfile::tempdir().unwrap();
    let base = tmp.path().join("base");
    sicu_testkit::write_checkpoint(&base, 31).unwrap();
    let eng = engine(&base);
    let cfg = LoraConfig {
        rank: 3,
        alpha: 6.0,
        ..LoraConfig::default()
    };
    let model = LoraModel::new(
        &eng.model,
        cfg,
        eng.decision_cfg.attention_mode,
        eng.decision_cfg.temperature,
    )
    .unwrap();
    model.randomize_b(0.4, 5).unwrap();
    let factors = model.factors().unwrap();
    // Every projection of every layer: 4 layers, 2 GDN (3 + 3) and 2 full attention (4 + 3).
    assert_eq!(factors.len(), 2 * 6 + 2 * 7);
    let ops: Vec<WeightEditOp> = factors
        .iter()
        .map(|f| WeightEditOp::LowRankDelta {
            target_file: TargetFile::Model,
            tensor: f.tensor.clone(),
            rank: f.rank,
            scale: f.scale,
            u: f.u.clone(),
            v: f.v.clone(),
        })
        .collect();
    let merged = tmp.path().join("merged");
    let check = apply_edit_cow(
        &base,
        &merged,
        &CheckpointEdit {
            base_model: sicu_tune::identify_checkpoint(&base).unwrap(),
            edit_id: "lora-merge".into(),
            updates: Default::default(),
            ops,
        },
    )
    .unwrap();
    assert!(check.passed, "{check:?}");

    // The written tensors are the BF16 rounding of W + scale * B A, computed here in F64.
    for f in &factors {
        let w = bf16_tensor(&base.join("model.safetensors"), &f.tensor);
        let got = bf16_tensor(&merged.join("model.safetensors"), &f.tensor);
        assert_eq!(w.len(), f.rows * f.cols);
        let mut changed = 0;
        for i in 0..f.rows {
            for j in 0..f.cols {
                let dot: f64 = (0..f.rank)
                    .map(|k| f64::from(f.u[i * f.rank + k]) * f64::from(f.v[j * f.rank + k]))
                    .sum();
                let want = f64::from(w[i * f.cols + j]) + f64::from(f.scale) * dot;
                let want = half::bf16::from_f64(want).to_f64();
                let g = f64::from(got[i * f.cols + j]);
                // One BF16 step of tolerance for the F32 accumulation order.
                assert!(
                    (g - want).abs() <= want.abs() * 2f64.powi(-7) + 1e-12,
                    "{}[{i},{j}]: {g} vs {want}",
                    f.tensor
                );
                changed += usize::from(g != f64::from(w[i * f.cols + j]));
            }
        }
        assert!(changed > 0, "{} did not change", f.tensor);
    }

    // The merged checkpoint decides like the adapters (up to BF16 rounding of the weights) and
    // clearly unlike the base.
    let merged_eng = engine(&merged);
    let img = screen(70);
    let q = DecisionQuestion {
        state: "Window: Settings.".into(),
        instructions: "Open the network panel.".into(),
        options: (0..5)
            .map(|i| (format!("e{i}"), format!("Element {i} at [{i}, 2, 3, 4]")))
            .collect(),
    };
    let input = eng.prepare_train_input(&q, Some(&img)).unwrap();
    let logits = model.logits(&input, 5).unwrap();
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = logits.iter().map(|l| (l - max).exp()).collect();
    let adapters: Vec<f32> = e.iter().map(|v| v / e.iter().sum::<f32>()).collect();
    let merged_p = merged_eng
        .decide_uncached(&q, Some(&img))
        .unwrap()
        .probabilities;
    let base_p = eng.decide_uncached(&q, Some(&img)).unwrap().probabilities;
    let diff = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max)
    };
    let (to_adapters, to_base) = (diff(&merged_p, &adapters), diff(&merged_p, &base_p));
    eprintln!("merged vs adapters {to_adapters:e}, merged vs base {to_base:e}");
    assert!(to_adapters < 2e-2, "{merged_p:?} vs {adapters:?}");
    assert!(
        to_base > 5.0 * to_adapters,
        "the adapters had no visible effect"
    );
}

const TASKS: [&str; 4] = [
    "Open the menu",
    "Close the dialog",
    "Save the file",
    "Go back",
];

/// Samples with screenshots; returns the `(benchmark, sample_id)` of the train samples.
fn write_benchmark(root: &Path, id: BenchmarkId) -> Vec<(String, String)> {
    let dir = root.join(id.slug());
    std::fs::create_dir_all(dir.join("images")).unwrap();
    let manifest = sicu_bench::loader::default_manifest(id, 42);
    std::fs::write(
        dir.join("manifest.json"),
        serde_json::to_string(&manifest).unwrap(),
    )
    .unwrap();
    let mut lines = Vec::new();
    let mut train = Vec::new();
    for (split, screens) in [
        (DatasetSplit::Train, 0..3),
        (DatasetSplit::Val, 50..52),
        (DatasetSplit::Test, 80..81),
    ] {
        for shot in screens {
            let rel = format!("images/{shot}.png");
            screen((shot as u8).wrapping_mul(9))
                .save(dir.join(&rel))
                .unwrap();
            for (task, instruction) in TASKS.iter().enumerate() {
                let sample = EvalSample {
                    sample_id: format!("{}-{shot}-{task}", id.slug()),
                    benchmark: id,
                    instruction: (*instruction).into(),
                    state_context: format!("Window: Editor {shot}."),
                    image_path: Some(rel.clone()),
                    target_bbox: None,
                    candidates: (0..4)
                        .map(|c| CandidateBox {
                            id: format!("c{c}"),
                            label: format!("Button {c}"),
                            bbox: NormalizedBBox::new(
                                0.2 * c as f32,
                                0.1,
                                0.2 * c as f32 + 0.15,
                                0.3,
                            ),
                        })
                        .collect(),
                    ground_truth_index: task,
                    metadata: serde_json::Value::Null,
                    dataset_split: Some(split),
                };
                if split == DatasetSplit::Train {
                    train.push((format!("{id:?}"), sample.sample_id.clone()));
                }
                lines.push(serde_json::to_string(&sample).unwrap());
            }
        }
    }
    std::fs::write(dir.join("samples.jsonl"), lines.join("\n")).unwrap();
    train
}

fn write_manifest(path: &Path, fit: &[(String, String)]) {
    let rows: Vec<_> = fit
        .iter()
        .map(|(b, s)| serde_json::json!({"benchmark": b, "sample_id": s, "role": "fit"}))
        .collect();
    std::fs::write(
        path,
        serde_json::json!({"schema_version": "wsp-split-manifest/2", "tuning": rows, "confirm": []})
            .to_string(),
    )
    .unwrap();
}

fn lora_config(manifest: &Path) -> TuneConfig {
    let mut finetune = FinetuneConfig {
        epochs: 2,
        batch_size: 4,
        learning_rate: Some(2e-2),
        lora_rank: 4,
        lora_alpha: 8.0,
        seed: 9,
        ..FinetuneConfig::default()
    };
    finetune.layer.split_manifest = Some(manifest.to_path_buf());
    TuneConfig {
        strategy: Strategy::Finetune,
        finetune_mode: Some(TuneMode::Lora),
        device: DeviceChoice::Cpu,
        use_som_overlay: true,
        use_vision: true,
        finetune,
        memory_budget_bytes: Some(8 << 30),
        edit_id: "layer-lora".into(),
        evaluate_test: false,
        benchmarks: vec![BenchmarkId::ScreenSpotV2, BenchmarkId::UiVision],
        ..TuneConfig::default()
    }
}

#[test]
fn layer_lora_runner_trains_on_train_gates_each_epoch_and_writes_a_loadable_checkpoint() {
    let tmp = tempfile::tempdir().unwrap();
    let (base, data) = (tmp.path().join("base"), tmp.path().join("data"));
    sicu_testkit::write_checkpoint(&base, 23).unwrap();
    let mut fit = write_benchmark(&data, BenchmarkId::ScreenSpotV2);
    // The gate-only benchmark has train rows here, and still must not be trained on.
    fit.extend(write_benchmark(&data, BenchmarkId::UiVision));
    let manifest = tmp.path().join("split-manifest.json");
    write_manifest(&manifest, &fit);

    let out = tmp.path().join("tuned");
    let epochs_dir = tmp.path().join("epochs");
    let mut cfg = lora_config(&manifest);
    cfg.finetune.layer.save_epochs_dir = Some(epochs_dir.clone());
    let run = TuneRunner::run(&base, &data, &out, &cfg).unwrap();
    assert_eq!(run.plan.chosen, TuneMode::Lora, "{}", run.plan.summary());
    assert!(!run.plan.run_wsp);
    assert!(
        run.baseline_train_summary.is_none(),
        "layer LoRA needs no train traces"
    );
    let lora = run.layer_lora.as_ref().expect("layer LoRA ran");
    assert_eq!(lora.layers, (0, 4));
    assert_eq!(
        lora.train_samples_per_benchmark,
        [(BenchmarkId::ScreenSpotV2, 12)],
        "only train samples of trainable benchmarks"
    );
    assert_eq!(lora.epochs.len(), 2);
    for e in &lora.epochs {
        assert_eq!(e.decision_examples, 12);
        // One correct crop and one wrong crop per sample.
        assert_eq!(e.verify_examples, 24);
        assert!(e.mean_loss.is_finite());
    }
    assert!(lora.peak_bytes > 0 && lora.max_seq_len > 0);
    // Every epoch went through the gate on val.
    let methods: Vec<&str> = run.iterations.iter().map(|it| it.method.as_str()).collect();
    assert_eq!(
        methods,
        ["finetune:lora", "finetune:lora"],
        "{:#?}",
        run.iterations
    );
    for it in &run.iterations {
        assert!(
            it.decision == "adopted" || it.decision == "rolled_back",
            "{it:?}"
        );
        assert!(it.schema_integrity_passed && it.nan_inf_free, "{it:?}");
    }
    assert_eq!(run.layer_lora_epoch.is_some(), run.finetune_adopted);
    assert!(run.final_check.passed);
    let (b, f) = (
        run.baseline_val_summary.overall_evaluated_avg_pct.unwrap(),
        run.final_val_summary.overall_evaluated_avg_pct.unwrap(),
    );
    assert!(f >= b, "val {b} -> {f}");
    // The result loads and decides.
    let eng = engine(&out);
    let q = DecisionQuestion {
        state: "Window: Editor 1.".into(),
        instructions: "Save the file".into(),
        options: (0..4)
            .map(|i| (format!("c{i}"), format!("Button {i}")))
            .collect(),
    };
    let p = eng
        .decide_uncached(&q, Some(&screen(9)))
        .unwrap()
        .probabilities;
    assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-4);

    // Every epoch is kept as a recipe, also one the gate rejected, and the adopted epoch's
    // recipe rebuilds the final weights byte for byte.
    let model_bytes = |dir: &Path| std::fs::read(dir.join("model.safetensors")).unwrap();
    for epoch in 1..=2 {
        let recipe: WeightEditRecipe = serde_json::from_str(
            &std::fs::read_to_string(epochs_dir.join(format!("epoch-{epoch}.json"))).unwrap(),
        )
        .unwrap();
        assert_eq!(recipe.ops.len(), lora.adapters);
        let rebuilt = tmp.path().join(format!("epoch-{epoch}"));
        assert!(apply_recipe_cow(&base, &rebuilt, &recipe).unwrap().passed);
        assert_ne!(model_bytes(&rebuilt), model_bytes(&base));
        if run.layer_lora_epoch == Some(epoch) {
            assert!(
                model_bytes(&rebuilt) == model_bytes(&out),
                "epoch {epoch} differs"
            );
        }
    }
}

#[test]
fn layer_lora_refuses_a_train_sample_outside_the_fit_role() {
    let tmp = tempfile::tempdir().unwrap();
    let (base, data) = (tmp.path().join("base"), tmp.path().join("data"));
    sicu_testkit::write_checkpoint(&base, 24).unwrap();
    let mut fit = write_benchmark(&data, BenchmarkId::ScreenSpotV2);
    fit.pop();
    let manifest = tmp.path().join("split-manifest.json");
    write_manifest(&manifest, &fit);
    let mut cfg = lora_config(&manifest);
    cfg.benchmarks = vec![BenchmarkId::ScreenSpotV2];
    cfg.finetune.epochs = 1;
    let err = TuneRunner::run(&base, &data, &tmp.path().join("out"), &cfg).unwrap_err();
    assert!(format!("{err:#}").contains("not a fit sample"), "{err:#}");
}

/// The swapped penalty through the runner: base probabilities are computed once and kept, every
/// checkpoint within an epoch is judged on val with the swapped-instruction check, and saved
/// checkpoints can be judged again at smaller merge scales without training.
#[test]
fn swapped_penalty_run_saves_checkpoints_and_rejudges_them_at_merge_scales() {
    let tmp = tempfile::tempdir().unwrap();
    let (base, data) = (tmp.path().join("base"), tmp.path().join("data"));
    sicu_testkit::write_checkpoint(&base, 23).unwrap();
    let fit = write_benchmark(&data, BenchmarkId::ScreenSpotV2);
    let manifest = tmp.path().join("split-manifest.json");
    write_manifest(&manifest, &fit);
    let (epochs_dir, cache) = (tmp.path().join("epochs"), tmp.path().join("swapped.json"));
    let mut cfg = lora_config(&manifest);
    cfg.benchmarks = vec![BenchmarkId::ScreenSpotV2];
    cfg.finetune.epochs = 1;
    cfg.finetune.layer.save_epochs_dir = Some(epochs_dir.clone());
    cfg.finetune.layer.swapped_weight = 2.0;
    cfg.finetune.layer.swapped_cache = Some(cache.clone());
    cfg.finetune.layer.checkpoints_per_epoch = 2;
    cfg.shortcut_final_pairs = 100;
    cfg.val_cache_dir = Some(tmp.path().join("val"));
    let run = TuneRunner::run(&base, &data, &tmp.path().join("a"), &cfg).unwrap();
    let lora = run.layer_lora.as_ref().unwrap();
    // 12 samples: a decision, a right crop and a wrong crop each; the first two also swapped.
    // Foreign instructions on the same screenshot ask for other elements, so none is left out.
    assert_eq!((lora.examples_per_epoch, lora.swapped_per_epoch), (36, 24));
    assert_eq!(lora.swapped_excluded, 0);
    let points: Vec<_> = lora.epochs.iter().map(|e| (e.steps, e.epoch_end)).collect();
    assert_eq!(points, [(5, false), (9, true)]);
    assert_eq!(lora.epochs[1].swapped_examples, 24);
    let kept = std::fs::read_to_string(&cache).unwrap();
    assert_eq!(kept.matches("|Verify").count(), 12, "{kept}");
    for it in &run.iterations {
        let check = it.shortcut.as_ref().expect("every candidate is probed");
        assert_eq!(check.projected_pairs, 100);
        assert!(check.passed || it.decision == "rolled_back");
    }

    // The same run again reads both caches and lands on the same adapters.
    let first = std::fs::read(epochs_dir.join("epoch-1.json")).unwrap();
    let again = TuneRunner::run(&base, &data, &tmp.path().join("b"), &cfg).unwrap();
    assert_eq!(std::fs::read_to_string(&cache).unwrap(), kept);
    assert!(std::fs::read(epochs_dir.join("epoch-1.json")).unwrap() == first);
    assert_eq!(
        again.baseline_val_summary.timestamp_utc, run.baseline_val_summary.timestamp_utc,
        "the baseline was measured again"
    );

    // Judged from the files: scale 1 is the trained checkpoint, scale 0 changes nothing.
    cfg.lora_recipes = vec![
        epochs_dir.join("epoch-1-step-5.json"),
        epochs_dir.join("epoch-1.json"),
    ];
    cfg.merge_scales = vec![1.0, 0.0];
    let judged = TuneRunner::run(&base, &data, &tmp.path().join("c"), &cfg).unwrap();
    assert!(judged.layer_lora.is_none() && judged.attempts.is_empty());
    let ids: Vec<&str> = judged
        .iterations
        .iter()
        .map(|i| i.recipe_id.as_str())
        .collect();
    assert_eq!(
        ids,
        [
            "layer-lora-ft-lora-epoch-1-step-5",
            "layer-lora-ft-lora-epoch-1-step-5-x0",
            "layer-lora-ft-lora-epoch-1",
            "layer-lora-ft-lora-epoch-1-x0"
        ]
    );
    for (a, b) in [(0, 0), (2, 1)] {
        assert_eq!(
            judged.iterations[a].exploration_after_pct,
            run.iterations[b].exploration_after_pct
        );
    }
    for i in [1, 3] {
        assert!(
            judged.iterations[i].reason.contains("no-op"),
            "{:?}",
            judged.iterations[i]
        );
    }
}

/// A stopped training process continues from its saved state and ends with the same adapters.
#[test]
fn a_stopped_run_resumes_to_the_same_adapters() {
    let tmp = tempfile::tempdir().unwrap();
    let (base, data) = (tmp.path().join("base"), tmp.path().join("data"));
    sicu_testkit::write_checkpoint(&base, 23).unwrap();
    let fit = write_benchmark(&data, BenchmarkId::ScreenSpotV2);
    let manifest = tmp.path().join("split-manifest.json");
    write_manifest(&manifest, &fit);
    let config = |name: &str, resume: Option<&Path>| {
        let mut cfg = lora_config(&manifest);
        cfg.benchmarks = vec![BenchmarkId::ScreenSpotV2];
        cfg.finetune.batch_size = 3;
        cfg.finetune.layer.swapped_weight = 1.0;
        cfg.finetune.layer.save_epochs_dir = Some(tmp.path().join(name));
        cfg.finetune.layer.resume_dir = resume.map(Path::to_path_buf);
        cfg.val_cache_dir = Some(tmp.path().join("val"));
        cfg
    };
    let train = |name: &str, resume: Option<&Path>| {
        let cfg = config(name, resume);
        let run = TuneRunner::run(&base, &data, &tmp.path().join("out"), &cfg).unwrap();
        let bytes = std::fs::read(tmp.path().join(name).join("epoch-2.json")).unwrap();
        (bytes, run.layer_lora.unwrap().epochs)
    };
    let (straight, records) = train("straight", None);
    let state = tmp.path().join("state");
    assert!(train("resumed", Some(&state)).0 == straight);
    let state_files = || std::fs::read_dir(&state).unwrap().count();
    assert_eq!(state_files(), 2, "only the newest tensors are kept");

    // Stop in the middle of the second epoch, then start the same run again.
    let mid = tmp.path().join("mid");
    let mut cfg = config("resumed", Some(&mid));
    cfg.finetune.layer.pause_at = Some(17);
    let err = TuneRunner::run(&base, &data, &tmp.path().join("out"), &cfg).unwrap_err();
    assert!(format!("{err:#}").contains("paused at step 17"), "{err:#}");
    let (resumed, resumed_records) = train("resumed", Some(&mid));
    assert!(resumed == straight, "the resumed run ended elsewhere");
    assert_eq!(resumed_records.len(), records.len());
    for (a, b) in resumed_records.iter().zip(&records) {
        assert_eq!(
            (a.steps, a.decision_examples),
            (b.steps, b.decision_examples)
        );
        assert!((a.mean_loss - b.mean_loss).abs() < 1e-12);
    }
}

#[test]
fn muon_exports_step_metrics_when_paused_at_a_checkpoint() {
    let tmp = tempfile::tempdir().unwrap();
    let base = tmp.path().join("base");
    let data = tmp.path().join("data");
    let out = tmp.path().join("out");
    let epochs = tmp.path().join("epochs");
    let manifest = tmp.path().join("split-manifest.json");
    sicu_testkit::write_checkpoint(&base, 23).unwrap();
    let fit = write_benchmark(&data, BenchmarkId::ScreenSpotV2);
    write_manifest(&manifest, &fit);

    let mut cfg = lora_config(&manifest);
    cfg.benchmarks = vec![BenchmarkId::ScreenSpotV2];
    cfg.finetune.epochs = 1;
    cfg.finetune.layer.optimizer = OptimizerKind::Muon.config();
    cfg.finetune.layer.max_steps = Some(2);
    cfg.finetune.layer.checkpoints_per_epoch = 2;
    cfg.finetune.layer.pause_at = Some(1);
    cfg.finetune.layer.save_epochs_dir = Some(epochs.clone());
    cfg.finetune.layer.resume_dir = Some(tmp.path().join("state"));

    let err = TuneRunner::run(&base, &data, &out, &cfg).unwrap_err();
    assert!(format!("{err:#}").contains("paused at step 1"), "{err:#}");
    assert!(epochs.join("epoch-1-step-1.json").is_file());

    cfg.finetune.layer.pause_at = None;
    let run = TuneRunner::run(&base, &data, &out, &cfg).unwrap();
    let records = &run.layer_lora.unwrap().epochs;
    assert_eq!(records.len(), 2);
    assert_eq!((records[0].steps, records[1].steps), (1, 2));
    assert!(epochs.join("epoch-1.json").is_file());

    let step_log = std::fs::read_to_string(epochs.join("steps.jsonl")).unwrap();
    let rows: Vec<serde_json::Value> = step_log
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(rows.len(), 2);
    for (index, row) in rows.iter().enumerate() {
        assert_eq!(row["step"], index + 1);
        assert_eq!(row["optimizer"], "muon");
        assert!(row["step_loss"].as_f64().unwrap().is_finite());
        assert!(row["step_seconds"].as_f64().unwrap() > 0.0);
        assert!(row["peak_bytes"].as_u64().unwrap() >= row["footprint_bytes"].as_u64().unwrap());
    }
}
