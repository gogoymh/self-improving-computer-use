//! Fine-tuning a tiny checkpoint end to end: features from the real engine, training in candle,
//! the merged weights through the copy-on-write writer and guard, and the holdout gate.

use sicu_core::prompt::DecisionQuestion;
use sicu_engine::{DecisionEngine, DeviceChoice, EngineOptions, ImageProfile};
use sicu_tune::{
    apply_edit_cow, finetune_tail, holdout_gate, replica_logits, verify_no_nan_inf, BudgetGuard,
    CheckpointEdit, FinetuneConfig, GateScores, GateVerdict, TrainExample, TuneMode,
};
use std::path::Path;
use std::sync::Arc;

const OPTIONS: usize = 4;
const TASKS: [&str; OPTIONS] = [
    "Open the menu",
    "Close the dialog",
    "Save the file",
    "Go back",
];

fn engine(dir: &Path) -> DecisionEngine {
    let opts = EngineOptions {
        device: DeviceChoice::Cpu,
        image_profile: ImageProfile::FastCpu,
        load_vision: false,
    };
    DecisionEngine::load(dir, opts).unwrap()
}

/// Task `t` on screen `s`; the right answer is option `t`, whatever the screen.
fn question(task: usize, screen: usize) -> DecisionQuestion {
    DecisionQuestion {
        state: format!(
            "Window: Editor {screen}. Toolbar with {} buttons.",
            3 + screen % 5
        ),
        instructions: TASKS[task].into(),
        options: (0..OPTIONS)
            .map(|i| {
                (
                    format!("e{i}"),
                    format!("Button {i} at [{}, 2, 3, 4]", 10 * i + screen),
                )
            })
            .collect(),
    }
}

struct Split {
    examples: Vec<TrainExample>,
    questions: Vec<(DecisionQuestion, usize)>,
}

fn split(engine: &DecisionEngine, screens: std::ops::Range<usize>) -> Split {
    let mut examples = Vec::new();
    let mut questions = Vec::new();
    for screen in screens {
        for task in 0..OPTIONS {
            let q = question(task, screen);
            let out = engine.decide(&q, None, true).unwrap();
            examples.push(TrainExample {
                tail_input: out.tail_input.expect("tail input captured"),
                num_options: OPTIONS,
                label: task,
            });
            questions.push((q, task));
        }
    }
    Split {
        examples,
        questions,
    }
}

/// Validation scores of a checkpoint through the real engine: overall on every question,
/// "holdout" on the last task only.
fn val_scores(dir: &Path, val: &Split) -> GateScores {
    let engine = engine(dir);
    let (mut correct, mut prob, mut hold, mut hold_n) = (0usize, 0f64, 0usize, 0usize);
    for (q, label) in &val.questions {
        let out = engine.decide(q, None, false).unwrap();
        correct += usize::from(out.best_index == *label);
        prob += f64::from(out.probabilities[*label]);
        if *label == OPTIONS - 1 {
            hold_n += 1;
            hold += usize::from(out.best_index == *label);
        }
    }
    let n = val.questions.len() as f64;
    GateScores {
        overall_pct: 100.0 * correct as f64 / n,
        holdout_pct: Some(100.0 * hold as f64 / hold_n as f64),
        mean_gt_prob: prob / n,
    }
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

#[test]
fn finetune_smoke_loss_falls_and_the_merged_checkpoint_passes_guard_and_gate() {
    let tmp = tempfile::tempdir().unwrap();
    let base = tmp.path().join("base");
    sicu_testkit::write_checkpoint(&base, 11).unwrap();
    let base_engine = engine(&base);
    let train = split(&base_engine, 0..12);
    let val = split(&base_engine, 100..106);

    // The replica of the tail reproduces the engine's decision from the cached input.
    let (q, _) = &val.questions[0];
    let out = base_engine.decide(q, None, true).unwrap();
    let replica = replica_logits(&base, out.tail_input.as_ref().unwrap(), OPTIONS).unwrap();
    let diff = max_diff(&replica, &out.logits);
    assert!(diff < 1e-3, "replica differs from the engine by {diff}");
    drop(base_engine);

    let baseline = val_scores(&base, &val);
    let cfg = FinetuneConfig {
        epochs: 30,
        batch_size: 8,
        learning_rate: Some(3e-2),
        lora_rank: 4,
        lora_alpha: 8.0,
        seed: 7,
    };
    let mut adopted = Vec::new();
    for mode in [
        TuneMode::FullFinetune,
        TuneMode::LoraFinetune,
        TuneMode::HeadFinetune,
    ] {
        let ft = finetune_tail(
            &base,
            &train.examples,
            mode,
            &cfg,
            &BudgetGuard::unlimited(),
        )
        .unwrap();
        let (first, last) = (ft.losses[0], *ft.losses.last().unwrap());
        assert!(last < 0.75 * first, "{mode:?}: loss {first} -> {last}");
        assert!(
            ft.train_accuracy_after_pct > ft.train_accuracy_before_pct,
            "{mode:?}"
        );
        assert!(
            ft.trainable_params > 0 && !ft.updates.is_empty(),
            "{mode:?}"
        );

        let out = tmp.path().join(format!("ft-{}", mode.as_str()));
        let edit = CheckpointEdit {
            base_model: "vllm-sr/d3.1-nano".into(),
            edit_id: format!("smoke-{}", mode.as_str()),
            updates: Arc::new(ft.updates.clone()),
            ops: vec![],
        };
        let check = apply_edit_cow(&base, &out, &edit).unwrap();
        assert!(check.passed, "{mode:?}: {check:?}");
        for file in ["model.safetensors", "readout.safetensors"] {
            assert!(verify_no_nan_inf(&out.join(file)).unwrap().is_empty());
        }
        assert_eq!(sicu_tune::identify_checkpoint(&out).unwrap(), edit.edit_id);

        // The engine reads the merged plain safetensors and decides as the trained replica does.
        let tuned = engine(&out);
        let o = tuned.decide(q, None, true).unwrap();
        let replica = replica_logits(&out, o.tail_input.as_ref().unwrap(), OPTIONS).unwrap();
        assert!(max_diff(&replica, &o.logits) < 1e-3, "{mode:?}");
        drop(tuned);

        let cand = val_scores(&out, &val);
        let verdict = holdout_gate(&baseline, &baseline, &cand, false, 0.0);
        println!(
            "{mode:?}: loss {first:.3} -> {last:.3}, val {:.1}% -> {:.1}%, {verdict:?}",
            baseline.overall_pct, cand.overall_pct
        );
        if verdict.adopted() {
            adopted.push(mode);
        }
    }
    assert!(!adopted.is_empty(), "no fine-tune mode passed the gate");

    // The gate rolls back a harmful edit, and the guard refuses non-finite weights.
    let spec = sicu_tune::TailSpec::from_checkpoint(&base).unwrap();
    let weights = sicu_tune::finetune::TailWeights::load(&base, &spec).unwrap();
    let flipped: Vec<f32> = weights.readout.iter().map(|w| -w).collect();
    let harmful = CheckpointEdit {
        base_model: "vllm-sr/d3.1-nano".into(),
        edit_id: "smoke-harmful".into(),
        updates: Arc::new(
            [(
                "readout.safetensors".to_string(),
                [("weight".to_string(), flipped)].into(),
            )]
            .into(),
        ),
        ops: vec![],
    };
    let out = tmp.path().join("harmful");
    assert!(apply_edit_cow(&base, &out, &harmful).unwrap().passed);
    let bad = val_scores(&out, &val);
    assert_ne!(
        holdout_gate(&baseline, &baseline, &bad, false, 0.0),
        GateVerdict::Adopt,
        "{bad:?} vs {baseline:?}"
    );
    let mut nan = weights.readout.clone();
    nan[3] = f32::NAN;
    let poisoned = CheckpointEdit {
        edit_id: "smoke-nan".into(),
        updates: Arc::new(
            [(
                "readout.safetensors".to_string(),
                [("weight".to_string(), nan)].into(),
            )]
            .into(),
        ),
        ..harmful
    };
    let out = tmp.path().join("nan");
    assert!(apply_edit_cow(&base, &out, &poisoned).is_err());
    assert!(!out.exists(), "a refused edit leaves nothing behind");
}

#[test]
fn finetune_smoke_stops_on_budget_overrun() {
    let tmp = tempfile::tempdir().unwrap();
    sicu_testkit::write_checkpoint(tmp.path(), 12).unwrap();
    let e = engine(tmp.path());
    let train = split(&e, 0..2);
    drop(e);
    let guard = BudgetGuard::with_probe(1, || 2);
    let err = finetune_tail(
        tmp.path(),
        &train.examples,
        TuneMode::FullFinetune,
        &FinetuneConfig::default(),
        &guard,
    )
    .unwrap_err();
    assert!(sicu_tune::planner::is_recoverable(&err), "{err:#}");
}
