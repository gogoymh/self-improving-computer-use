//! `add_pointer` creates `pointer.safetensors` next to untouched base weights, and the engine uses it.

use base64::Engine as _;
use safetensors::{Dtype, SafeTensors};
use sicu_core::prompt::DecisionQuestion;
use sicu_engine::{DecisionEngine, DeviceChoice, EngineOptions, ImageProfile};
use sicu_testkit::{bf16_bytes, write_checkpoint, Noise, HIDDEN};
use sicu_tune::{apply_recipe_cow, WeightEditOp, WeightEditRecipe};
use std::fs;

const DIM: usize = 4;

fn b64(values: &[f32]) -> String {
    base64::engine::general_purpose::STANDARD.encode(bf16_bytes(values))
}

fn pointer(dim: usize, hidden: usize, gate: f32, seed: u64) -> WeightEditOp {
    let mut noise = Noise::new(seed);
    WeightEditOp::AddPointer {
        dim,
        hidden,
        gate,
        query_bf16_b64: b64(&noise.vec(dim * hidden, 2.0)),
        key_bf16_b64: b64(&noise.vec(dim * hidden, 2.0)),
    }
}

fn recipe(ops: Vec<WeightEditOp>) -> WeightEditRecipe {
    WeightEditRecipe::new("test-pointer", "vllm-sr/d3.1-nano", "test", "test", ops)
}

fn engine(dir: &std::path::Path) -> DecisionEngine {
    let opts = EngineOptions {
        device: DeviceChoice::Cpu,
        image_profile: ImageProfile::FastCpu,
        load_vision: true,
    };
    DecisionEngine::load(dir, opts).unwrap()
}

#[test]
fn pointer_is_written_and_changes_the_logits() {
    let root = tempfile::tempdir().unwrap();
    let (base, out) = (root.path().join("base"), root.path().join("out"));
    write_checkpoint(&base, 1).unwrap();

    let check = apply_recipe_cow(&base, &out, &recipe(vec![pointer(DIM, HIDDEN, 2.0, 7)])).unwrap();
    assert!(check.passed, "{check:?}");
    assert!(!check.is_weight_noop());
    let stats: Vec<&str> = check
        .tensor_deltas
        .iter()
        .map(|d| d.tensor.as_str())
        .collect();
    assert_eq!(stats, ["gate", "key.weight", "query.weight"]);

    let bytes = fs::read(out.join("pointer.safetensors")).unwrap();
    let st = SafeTensors::deserialize(&bytes).unwrap();
    for name in ["query.weight", "key.weight"] {
        let t = st.tensor(name).unwrap();
        assert_eq!((t.dtype(), t.shape()), (Dtype::F32, &[DIM, HIDDEN][..]));
    }
    // The base weights are not rewritten.
    for name in ["model.safetensors", "readout.safetensors"] {
        assert_eq!(
            fs::read(base.join(name)).unwrap(),
            fs::read(out.join(name)).unwrap()
        );
    }

    let q = DecisionQuestion {
        state: "Desktop GUI.".into(),
        instructions: "Click Save.".into(),
        options: vec![
            ("a".into(), "Save button".into()),
            ("b".into(), "Cancel button".into()),
            ("c".into(), "Help link".into()),
        ],
    };
    let before = engine(&base).decide(&q, None, false).unwrap().logits;
    let after = engine(&out).decide(&q, None, false).unwrap().logits;
    assert_eq!(before.len(), after.len());
    assert!(
        before.iter().zip(&after).any(|(a, b)| (a - b).abs() > 1e-4),
        "pointer had no effect: {before:?} vs {after:?}"
    );
}

#[test]
fn bad_pointers_are_refused_before_anything_is_written() {
    let root = tempfile::tempdir().unwrap();
    let (base, out) = (root.path().join("base"), root.path().join("out"));
    write_checkpoint(&base, 1).unwrap();
    let err = |op: WeightEditOp| {
        format!(
            "{:#}",
            apply_recipe_cow(&base, &out, &recipe(vec![op])).unwrap_err()
        )
    };

    assert!(err(pointer(DIM, HIDDEN + 1, 2.0, 1)).contains("hidden size"));
    assert!(err(pointer(DIM, HIDDEN, f32::NAN, 1)).contains("gate"));
    let WeightEditOp::AddPointer { query_bf16_b64, .. } = pointer(DIM, HIDDEN, 2.0, 1) else {
        unreachable!()
    };
    let short = WeightEditOp::AddPointer {
        dim: DIM + 1,
        hidden: HIDDEN,
        gate: 2.0,
        query_bf16_b64: query_bf16_b64.clone(),
        key_bf16_b64: query_bf16_b64,
    };
    assert!(err(short).contains("expected 5 x"));
    let mut inf = vec![0.5f32; DIM * HIDDEN];
    inf[3] = f32::INFINITY;
    let non_finite = WeightEditOp::AddPointer {
        dim: DIM,
        hidden: HIDDEN,
        gate: 2.0,
        query_bf16_b64: b64(&inf),
        key_bf16_b64: b64(&vec![0.5; DIM * HIDDEN]),
    };
    assert!(err(non_finite).contains("NaN or Inf"));

    // A base that already has a pointer keeps it: the op only creates one.
    fs::write(base.join("pointer.safetensors"), b"x").unwrap();
    assert!(err(pointer(DIM, HIDDEN, 2.0, 1)).contains("already has pointer.safetensors"));
    assert!(!out.exists());
}
