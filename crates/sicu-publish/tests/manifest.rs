//! The published manifest must describe the published files.

use serde_json::{json, Value};
use sicu_engine::sha256_file;
use sicu_publish::manifest::{verify_manifest, write_manifest, MANIFEST_FILE};
use sicu_publish::{publish_checkpoint, PublishOptions, PublishVerification};
use sicu_tune::{apply_recipe_cow, TargetFile, WeightEditOp, WeightEditRecipe};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use tempfile::TempDir;

const BASE: &str = "vllm-sr/d3.1-nano";
const REPO: &str = "preconquer/computer-use-2b-v1";
const RUNTIME: [&str; 3] = ["d3_runtime.py", "modeling_d3.py", "pipeline_d3.py"];

fn read(path: &Path) -> Value {
    serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap()
}

/// A base package with a correct upstream manifest, and an edited checkpoint made from it.
fn lab() -> (TempDir, PathBuf, PathBuf) {
    let root = tempfile::tempdir().unwrap();
    let (base, out) = (root.path().join("base"), root.path().join("out"));
    sicu_testkit::write_checkpoint(&base, 2).unwrap();
    for name in RUNTIME {
        fs::write(base.join(name), format!("# {name}\n")).unwrap();
    }
    for name in ["tokenizer_config.json", "chat_template.jinja"] {
        fs::write(base.join(name), "{}").unwrap();
    }
    fs::write(base.join("README.md"), "upstream card").unwrap();
    fs::write(base.join("LICENSE"), "Apache License 2.0").unwrap();
    fs::write(
        base.join("NOTICE"),
        "Qwen/Qwen3.5-2B d3-turbo d3-ultra Base Labs",
    )
    .unwrap();

    let hashes = |names: &[&str]| -> Value {
        let map: BTreeMap<_, _> = names
            .iter()
            .map(|n| (*n, sha256_file(&base.join(n)).unwrap()))
            .collect();
        json!(map)
    };
    let names: Vec<String> = fs::read_dir(&base)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .filter(|n| n != MANIFEST_FILE)
        .collect();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    let sizes: BTreeMap<_, _> = names
        .iter()
        .map(|n| (*n, fs::metadata(base.join(n)).unwrap().len()))
        .collect();
    let manifest = json!({
        "schema": "d3-package-manifest/1", "model_name": "d3.1-nano", "repo_id": BASE,
        "format_id": "d3-code-readout-v1", "prompt": "d3", "attention_mode": "prefix_bidir",
        "identity": {
            "model_sha256": "upstream",
            "files_sha256": hashes(&["model.safetensors", "readout.safetensors", "tokenizer.json"]),
            "decision": read(&base.join("decision_config.json")),
        },
        "base_model": {"repo_id": "Qwen/Qwen3.5-2B", "revision": "0"},
        "runtime": {"files_sha256": hashes(&RUNTIME)},
        "built_utc": "2026-11-12T16:10:00+00:00",
        "files_sha256": hashes(&names), "files_bytes": sizes,
    });
    fs::write(base.join(MANIFEST_FILE), manifest.to_string()).unwrap();

    let ops = vec![
        WeightEditOp::Scale {
            target_file: TargetFile::Model,
            tensor: "language_model.norm.weight".into(),
            factor: 1.2,
        },
        WeightEditOp::TemperatureSet { temperature: 0.85 },
    ];
    let recipe = WeightEditRecipe::new("test-v1", BASE, "test", "test", ops);
    assert!(apply_recipe_cow(&base, &out, &recipe).unwrap().passed);
    (root, base, out)
}

fn dry_run(base: &Path, out: &Path) -> PublishVerification {
    publish_checkpoint(&PublishOptions {
        checkpoint_dir: out.into(),
        base_model_dir: base.into(),
        repo_id: REPO.into(),
        license: "apache-2.0".into(),
        report_path: None,
        comparison_report_path: None,
        dry_run: true,
        commit_message: None,
    })
    .unwrap()
}

#[test]
fn a_dry_run_replaces_a_stale_manifest_with_a_correct_one() {
    let (_root, base, out) = lab();
    let base_manifest = fs::read_to_string(base.join(MANIFEST_FILE)).unwrap();
    fs::write(out.join(MANIFEST_FILE), &base_manifest).unwrap();
    let stale = verify_manifest(&out, REPO).unwrap().join("\n");
    for expected in ["repo_id", "model.safetensors", "decision_config.json"] {
        assert!(stale.contains(expected), "{stale}");
    }

    let result = dry_run(&base, &out);
    assert!(result.passed, "{result:?}");
    let m = read(&out.join(MANIFEST_FILE));
    assert_eq!(m["repo_id"], REPO);
    assert_eq!(m["model_name"], "computer-use-2b-v1");
    assert_eq!(m["base_model"]["repo_id"], BASE);
    assert_eq!(
        m["identity"]["decision"],
        read(&out.join("decision_config.json"))
    );
    assert_ne!(m["identity"]["model_sha256"], "upstream");
    // Every published file is listed with its real hash and size, the marker is not.
    let listed = m["files_sha256"].as_object().unwrap();
    for (name, hash) in listed {
        assert_eq!(*hash, sha256_file(&out.join(name)).unwrap(), "{name}");
        let size = fs::metadata(out.join(name)).unwrap().len();
        assert_eq!(m["files_bytes"][name], size, "{name}");
    }
    assert!(listed.contains_key("MODIFICATIONS.md") && listed.contains_key("README.md"));
    assert!(!listed.keys().any(|n| n.starts_with('.')));
    // The base is untouched.
    let after = fs::read_to_string(base.join(MANIFEST_FILE)).unwrap();
    assert_eq!(after, base_manifest);
    assert!(verify_manifest(&base, BASE).unwrap().len() == 1); // only the dummy model_sha256
}

#[test]
fn every_kind_of_mismatch_is_reported() {
    let (_root, base, out) = lab();
    write_manifest(&out, &base, REPO).unwrap();
    assert_eq!(verify_manifest(&out, REPO).unwrap(), Vec::<String>::new());

    let problems = |change: &dyn Fn()| {
        let before: Vec<_> = fs::read_dir(&out)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.is_file())
            .map(|p| (fs::read(&p).unwrap(), p))
            .collect();
        change();
        let found = verify_manifest(&out, REPO).unwrap().join("\n");
        let _ = fs::remove_file(out.join("extra.bin"));
        for (data, path) in before {
            fs::write(path, data).unwrap();
        }
        found
    };
    let flip = |name: &str| {
        let path = out.join(name);
        let mut data = fs::read(&path).unwrap();
        *data.last_mut().unwrap() ^= 1;
        fs::write(path, data).unwrap();
    };
    assert!(problems(&|| flip("model.safetensors")).contains("model.safetensors: SHA-256"));
    assert!(problems(&|| fs::write(out.join("extra.bin"), "x").unwrap()).contains("not listed"));
    assert!(problems(&|| fs::remove_file(out.join("LICENSE")).unwrap()).contains("missing"));
    assert!(problems(&|| fs::remove_file(out.join(MANIFEST_FILE)).unwrap()).contains("missing"));
    let config = || {
        let mut c = read(&out.join("decision_config.json"));
        c["temperature"] = json!(1.0);
        fs::write(out.join("decision_config.json"), c.to_string()).unwrap();
    };
    assert!(problems(&config).contains("identity.decision"));
    assert_eq!(
        verify_manifest(&out, "someone/else").unwrap().len(),
        2,
        "repo_id and model_name"
    );
}

#[test]
fn a_dry_run_fails_when_the_package_cannot_be_right() {
    let (_root, base, out) = lab();
    fs::write(out.join("modeling_d3.py"), "import evil\n").unwrap();
    let result = dry_run(&base, &out);
    assert!(!result.passed);
    let errors = result.compliance_errors.join("\n");
    assert!(errors.contains("modeling_d3.py was changed"), "{errors}");

    let (_root, base, out) = lab();
    fs::remove_file(base.join(MANIFEST_FILE)).unwrap();
    assert!(!dry_run(&base, &out).passed);

    // Publishing the base directory itself would overwrite its card.
    let (_root, base, _out) = lab();
    assert!(!dry_run(&base, &base).passed);
    let card = fs::read_to_string(base.join("README.md")).unwrap();
    assert_eq!(card, "upstream card");
}

#[test]
fn a_broken_report_is_an_error_not_an_empty_card() {
    let (root, base, out) = lab();
    let report = root.path().join("report.json");
    fs::write(&report, "{").unwrap();
    let mut opts = PublishOptions {
        checkpoint_dir: out,
        base_model_dir: base,
        repo_id: REPO.into(),
        license: "apache-2.0".into(),
        report_path: Some(report),
        comparison_report_path: None,
        dry_run: true,
        commit_message: None,
    };
    assert!(publish_checkpoint(&opts).is_err());
    opts.report_path = Some("/nonexistent/report.json".into());
    assert!(publish_checkpoint(&opts).is_err());
}
