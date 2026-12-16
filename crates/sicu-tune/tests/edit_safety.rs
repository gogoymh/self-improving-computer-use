//! A weight edit must never damage the base, delete foreign files, or let a broken tensor through.

use half::f16;
use safetensors::{Dtype, SafeTensors};
use sicu_testkit::{bf16_bytes, f32_bytes, write_checkpoint, write_safetensors, Tensors};
use sicu_tune::{
    apply_recipe_cow, remove_owned_dir, TargetFile, WeightEditOp, WeightEditRecipe, MARKER_FILE,
};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use tempfile::TempDir;

const BASE: &str = "vllm-sr/d3.1-nano";
const NORM: &str = "language_model.norm.weight";

struct Lab {
    root: TempDir,
}

impl Lab {
    fn new() -> Self {
        let lab = Self {
            root: tempfile::tempdir().unwrap(),
        };
        write_checkpoint(&lab.base(), 1).unwrap();
        lab
    }

    fn base(&self) -> PathBuf {
        self.root.path().join("base")
    }

    fn out(&self) -> PathBuf {
        self.root.path().join("out")
    }

    /// Nothing but the named entries may be left next to the base.
    fn assert_only(&self, expected: &[&str]) {
        let mut names: Vec<String> = fs::read_dir(self.root.path())
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        assert_eq!(names, expected);
    }
}

fn scale(target_file: TargetFile, tensor: &str, factor: f32) -> WeightEditOp {
    WeightEditOp::Scale {
        target_file,
        tensor: tensor.into(),
        factor,
    }
}

fn recipe(ops: Vec<WeightEditOp>) -> WeightEditRecipe {
    WeightEditRecipe::new("test-v1", BASE, "test", "test", ops)
}

fn good() -> WeightEditRecipe {
    recipe(vec![
        scale(TargetFile::Model, NORM, 1.5),
        WeightEditOp::TemperatureSet { temperature: 0.85 },
    ])
}

/// Content of every file, following links.
fn snapshot(dir: &Path) -> BTreeMap<String, Vec<u8>> {
    fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap())
        .filter(|e| e.path().is_file())
        .map(|e| {
            let name = e.file_name().into_string().unwrap();
            (name, fs::read(e.path()).unwrap())
        })
        .collect()
}

fn error(base: &Path, out: &Path, recipe: &WeightEditRecipe) -> String {
    let e = apply_recipe_cow(base, out, recipe).expect_err("must be refused");
    format!("{e:#}")
}

/// Replace `model.safetensors` of the base with a single tensor.
fn set_model_tensor(base: &Path, dtype: Dtype, raw: Vec<u8>) {
    let n = raw.len() / 2;
    let tensors: Tensors = [(NORM.to_string(), (dtype, vec![n], raw))].into();
    write_safetensors(&base.join("model.safetensors"), &tensors).unwrap();
}

#[test]
fn an_edit_changes_only_its_target_and_leaves_the_base_alone() {
    let lab = Lab::new();
    let before = snapshot(&lab.base());
    let check = apply_recipe_cow(&lab.base(), &lab.out(), &good()).unwrap();
    assert!(check.passed && check.total_tensors > 50);
    assert_eq!(snapshot(&lab.base()), before);
    lab.assert_only(&["base", "out"]);

    let after = snapshot(&lab.out());
    let (old, new) = (&before["model.safetensors"], &after["model.safetensors"]);
    let (old, new) = (
        SafeTensors::deserialize(old).unwrap(),
        SafeTensors::deserialize(new).unwrap(),
    );
    for name in old.names() {
        let same = old.tensor(name).unwrap().data() == new.tensor(name).unwrap().data();
        assert_eq!(same, name != NORM, "{name}");
    }
    assert_eq!(after["readout.safetensors"], before["readout.safetensors"]);
    let config: serde_json::Value = serde_json::from_slice(&after["decision_config.json"]).unwrap();
    assert!((config["temperature"].as_f64().unwrap() - 0.85).abs() < 1e-6);
    // Its hashes would describe the base.
    assert!(!after.contains_key("MODEL_MANIFEST.json"));
}

#[test]
fn equal_or_nested_base_and_output_are_refused_before_any_write() {
    let lab = Lab::new();
    let base = lab.base();
    let before = snapshot(&base);
    let spellings = [
        base.clone(),
        base.join("."),
        base.join("../base"),
        base.join("nested"),
        base.join("a/b"),
        lab.root.path().to_path_buf(),
    ];
    for out in &spellings {
        error(&base, out, &good());
    }
    assert_eq!(snapshot(&base), before);
    lab.assert_only(&["base"]);
}

#[cfg(unix)]
#[test]
fn links_to_the_base_are_refused_before_any_write() {
    use std::os::unix::fs::symlink;
    let lab = Lab::new();
    let base = lab.base();
    let before = snapshot(&base);

    // The output is a link to the base, or lies below a link to it.
    symlink(&base, lab.root.path().join("link")).unwrap();
    error(&base, &lab.root.path().join("link"), &good());
    error(&base, &lab.root.path().join("link/new"), &good());
    // The base is given through the link.
    error(&lab.root.path().join("link"), &base, &good());

    // The output shares a hard link with the base.
    fs::create_dir(lab.out()).unwrap();
    fs::hard_link(
        base.join("readout.safetensors"),
        lab.out().join("weights.bin"),
    )
    .unwrap();
    let message = error(&base, &lab.out(), &good());
    assert!(message.contains("same file"), "{message}");

    // A Hugging Face style base whose files are links into the output directory.
    let store = lab.root.path().join("store");
    fs::rename(&base, &store).unwrap();
    fs::create_dir(&base).unwrap();
    for entry in fs::read_dir(&store).unwrap() {
        let path = entry.unwrap().path();
        symlink(&path, base.join(path.file_name().unwrap())).unwrap();
    }
    let message = error(&base, &store, &good());
    assert!(message.contains("inside the output"), "{message}");
    assert_eq!(snapshot(&store), before);
}

#[test]
fn foreign_directories_are_never_replaced_or_deleted() {
    let lab = Lab::new();
    fs::create_dir(lab.out()).unwrap();
    fs::write(lab.out().join("thesis.txt"), "years of work").unwrap();
    let message = error(&lab.base(), &lab.out(), &good());
    assert!(message.contains("not created by this tool"), "{message}");
    assert!(remove_owned_dir(&lab.out()).is_err());
    assert!(remove_owned_dir(&lab.base()).is_err());
    let text = fs::read_to_string(lab.out().join("thesis.txt")).unwrap();
    assert_eq!(text, "years of work");
    lab.assert_only(&["base", "out"]);
}

#[test]
fn a_failed_edit_keeps_the_previous_checkpoint() {
    let lab = Lab::new();
    fs::create_dir(lab.out()).unwrap(); // an empty directory may be used
    apply_recipe_cow(&lab.base(), &lab.out(), &good()).unwrap();
    assert!(lab.out().join(MARKER_FILE).is_file());
    fs::create_dir(lab.out().join("assets")).unwrap();
    fs::write(lab.out().join("assets/banner.gif"), "gif").unwrap();
    let before = snapshot(&lab.out());

    let overflow = recipe(vec![scale(TargetFile::Model, NORM, f32::INFINITY)]);
    error(&lab.base(), &lab.out(), &overflow);
    assert_eq!(snapshot(&lab.out()), before);
    lab.assert_only(&["base", "out"]);

    // A good edit replaces it, and the hand-made banner survives.
    let next = recipe(vec![scale(TargetFile::Model, NORM, 2.0)]);
    apply_recipe_cow(&lab.base(), &lab.out(), &next).unwrap();
    assert_ne!(snapshot(&lab.out()), before);
    assert!(lab.out().join("assets/banner.gif").is_file());
    lab.assert_only(&["base", "out"]);
    remove_owned_dir(&lab.out()).unwrap();
    lab.assert_only(&["base"]);
}

#[test]
fn overflow_in_the_stored_type_is_an_error() {
    // Both products are finite in F32 and only become Inf when rounded to the stored type.
    let f16_raw = f16::from_f32(60_000.0).to_bits().to_le_bytes().repeat(4);
    let cases = [
        (Dtype::F16, f16_raw, 1.2),
        (Dtype::BF16, bf16_bytes(&[1.0; 4]), f32::MAX),
    ];
    for (dtype, raw, factor) in cases {
        let lab = Lab::new();
        set_model_tensor(&lab.base(), dtype, raw);
        let r = recipe(vec![scale(TargetFile::Model, NORM, factor)]);
        let message = error(&lab.base(), &lab.out(), &r);
        assert!(message.contains("inf=4"), "{dtype:?}: {message}");
        lab.assert_only(&["base"]);
    }
}

#[test]
fn nan_is_found_in_large_and_in_linked_files() {
    // More than 100 MB, where the scan used to be skipped, with the bad value at the very end.
    let lab = Lab::new();
    let mut raw = vec![0u8; 101 * 1024 * 1024];
    let end = raw.len();
    raw[end - 2..].copy_from_slice(&0x7FC0u16.to_le_bytes());
    set_model_tensor(&lab.base(), Dtype::BF16, raw);
    let only_temperature = recipe(vec![WeightEditOp::TemperatureSet { temperature: 0.9 }]);
    let check = apply_recipe_cow(&lab.base(), &lab.out(), &only_temperature).unwrap();
    assert!(!check.passed);
    assert_eq!(check.nan_inf_tensors.len(), 1, "{check:?}");
    assert!(check.nan_inf_tensors[0].contains("nan=1, inf=0"));
    lab.assert_only(&["base"]);

    // The recipe edits the model while the linked readout is broken.
    let lab = Lab::new();
    let mut values = vec![0.5f32; 255 * sicu_testkit::HIDDEN];
    values[7] = f32::NEG_INFINITY;
    let shape = vec![255, sicu_testkit::HIDDEN];
    let readout: Tensors = [(
        "weight".to_string(),
        (Dtype::F32, shape, f32_bytes(&values)),
    )]
    .into();
    write_safetensors(&lab.base().join("readout.safetensors"), &readout).unwrap();
    let check = apply_recipe_cow(&lab.base(), &lab.out(), &good()).unwrap();
    assert!(!check.passed && check.nan_inf_tensors[0].starts_with("readout.safetensors"));
    lab.assert_only(&["base"]);
}

#[test]
fn recipes_that_do_not_fit_the_base_are_errors() {
    let lab = Lab::new();
    let edit = |change: &dyn Fn(&mut WeightEditRecipe)| {
        let mut r = good();
        change(&mut r);
        error(&lab.base(), &lab.out(), &r)
    };
    let op = |op: WeightEditOp| edit(&|r| r.ops = vec![op.clone()]);

    assert!(edit(&|r| r.schema_version = "wsp-edit-ir/2".into()).contains("schema_version"));
    assert!(edit(&|r| r.base_model = "other/model".into()).contains("other/model"));
    assert!(op(scale(TargetFile::Model, "language_model.nrom.weight", 1.1)).contains("unknown"));
    assert!(op(scale(TargetFile::Pointer, "gate", 1.1)).contains("pointer.safetensors"));
    for temperature in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        assert!(op(WeightEditOp::TemperatureSet { temperature }).contains("temperature"));
    }
    op(WeightEditOp::RowScale {
        target_file: TargetFile::Readout,
        tensor: "weight".into(),
        row_indices: vec![0, 255],
        factor: 1.1,
    });
    op(WeightEditOp::RowNormalize {
        target_file: TargetFile::Readout,
        tensor: "weight".into(),
        row_start: 0,
        row_end: 256,
        norm_alpha: 1.0,
        center_alpha: 0.0,
    });
    lab.assert_only(&["base"]);

    // An edited checkpoint is not its base any more: the same recipe does not apply twice.
    apply_recipe_cow(&lab.base(), &lab.out(), &good()).unwrap();
    let twice = error(&lab.out(), &lab.root.path().join("twice"), &good());
    assert!(twice.contains("test-v1"), "{twice}");
}
