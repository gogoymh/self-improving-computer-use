//! `MODEL_MANIFEST.json` of an edited checkpoint.
//!
//! The upstream runtime checks the files it loads against this manifest. An edited checkpoint that
//! still carries the manifest of its base is rejected by that check and reports the wrong identity,
//! so the manifest is rebuilt from the files that are really there and then verified by reading
//! them again.

use anyhow::{Context, Result};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use sicu_engine::sha256_file;
use std::fs;
use std::path::Path;

pub const MANIFEST_FILE: &str = "MODEL_MANIFEST.json";
const SCHEMA: &str = "d3-package-manifest/1";

/// Upstream files an edit or the packaging step may change. All others must stay as they were.
/// `d3_runtime.py` and `d3_compose.py` change when a package ships the runtime that reads `pointer.safetensors`.
const EDITABLE: &[&str] = &[
    "model.safetensors",
    "readout.safetensors",
    "decision_config.json",
    "README.md",
    "NOTICE",
    "d3_runtime.py",
    "d3_compose.py",
];

fn read_json(path: &Path) -> Result<Value> {
    let text =
        fs::read_to_string(path).with_context(|| format!("failed to read {}", path.display()))?;
    serde_json::from_str(&text).with_context(|| format!("failed to parse {}", path.display()))
}

/// Names that upstream neither lists nor reports as unlisted, and leftovers of interrupted writes.
fn is_ignored(name: &str) -> bool {
    name.starts_with('.') || name == "__pycache__" || name.ends_with(".tmp")
}

/// All published files below `root` as sorted `/`-separated relative paths.
fn package_files(root: &Path) -> Result<Vec<String>> {
    fn walk(dir: &Path, prefix: &str, out: &mut Vec<String>) -> Result<()> {
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let name = entry.file_name();
            let name = name.to_str().context("file name is not valid UTF-8")?;
            if is_ignored(name) || (prefix.is_empty() && name == MANIFEST_FILE) {
                continue;
            }
            let path = entry.path();
            if path.is_dir() {
                walk(&path, &format!("{prefix}{name}/"), out)?;
            } else {
                anyhow::ensure!(path.is_file(), "{prefix}{name} is a broken link");
                out.push(format!("{prefix}{name}"));
            }
        }
        Ok(())
    }
    let mut out = Vec::new();
    walk(root, "", &mut out)?;
    out.sort();
    Ok(out)
}

/// `json.dumps(value, sort_keys=True, separators=(",", ":"))` as the upstream tools hash it.
fn python_json(value: &Value) -> String {
    let mut out = String::new();
    for c in value.to_string().chars() {
        if c.is_ascii() {
            out.push(c);
        } else {
            let mut units = [0u16; 2];
            for unit in c.encode_utf16(&mut units) {
                out.push_str(&format!("\\u{unit:04x}"));
            }
        }
    }
    out
}

fn model_sha256(files: &Value, decision: &Value) -> String {
    let identity = json!({"files": files, "decision": decision});
    hex::encode(Sha256::digest(python_json(&identity)))
}

fn hash_of<'a>(hashes: &'a Map<String, Value>, name: &str) -> Option<&'a str> {
    hashes.get(name).and_then(Value::as_str)
}

/// The entries of `keys` with the hashes the package really has.
fn select(keys: &Value, hashes: &Map<String, Value>) -> Result<Value> {
    let keys = keys.as_object().context("base manifest has no file list")?;
    let entries = keys
        .keys()
        .map(|name| {
            let hash = hash_of(hashes, name)
                .with_context(|| format!("{name} is missing from the checkpoint"))?;
            Ok((name.clone(), json!(hash)))
        })
        .collect::<Result<Map<_, _>>>()?;
    Ok(Value::Object(entries))
}

fn hash_package(root: &Path) -> Result<(Map<String, Value>, Map<String, Value>)> {
    let (mut hashes, mut sizes) = (Map::new(), Map::new());
    for name in package_files(root)? {
        let path = root.join(&name);
        sizes.insert(name.clone(), json!(fs::metadata(&path)?.len()));
        hashes.insert(name, json!(sha256_file(&path)?));
    }
    Ok((hashes, sizes))
}

/// Build the manifest of `checkpoint_dir` from its files, with the base manifest as the template
/// for everything an edit cannot change.
pub fn build_manifest(checkpoint_dir: &Path, base_dir: &Path, repo_id: &str) -> Result<Value> {
    let mut manifest = read_json(&base_dir.join(MANIFEST_FILE))
        .context("the base model needs its MODEL_MANIFEST.json")?;
    anyhow::ensure!(
        manifest["schema"] == SCHEMA,
        "base manifest has schema {}, expected {SCHEMA}",
        manifest["schema"]
    );
    let (hashes, sizes) = hash_package(checkpoint_dir)?;

    // Anything that is not editable must still be the upstream file.
    let upstream = manifest["files_sha256"]
        .as_object()
        .context("base manifest has no files_sha256")?;
    for (name, expected) in upstream {
        if EDITABLE.contains(&name.as_str()) || name.starts_with("assets/") {
            continue;
        }
        let actual =
            hash_of(&hashes, name).with_context(|| format!("upstream file {name} is missing"))?;
        anyhow::ensure!(
            Some(actual) == expected.as_str(),
            "upstream file {name} was changed"
        );
    }

    let decision = read_json(&checkpoint_dir.join("decision_config.json"))?;
    let identity_files = select(&manifest["identity"]["files_sha256"], &hashes)?;
    let runtime_files = select(&manifest["runtime"]["files_sha256"], &hashes)?;
    let revision = base_dir
        .components()
        .filter_map(|c| c.as_os_str().to_str())
        .rfind(|c| c.len() == 40 && c.bytes().all(|b| b.is_ascii_hexdigit()));
    let base_model = json!({"repo_id": manifest["repo_id"], "revision": revision});

    for key in ["format_id", "prompt", "attention_mode"] {
        if !decision[key].is_null() {
            manifest[key] = decision[key].clone();
        }
    }
    manifest["base_model"] = base_model;
    manifest["repo_id"] = json!(repo_id);
    manifest["model_name"] = json!(repo_id.rsplit('/').next().unwrap_or(repo_id));
    manifest["identity"] = json!({
        "model_sha256": model_sha256(&identity_files, &decision),
        "files_sha256": identity_files,
        "decision": decision,
    });
    manifest["runtime"]["files_sha256"] = runtime_files;
    manifest["built_utc"] =
        json!(chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, false));
    manifest["files_sha256"] = Value::Object(hashes);
    manifest["files_bytes"] = Value::Object(sizes);
    Ok(manifest)
}

/// Build and write the manifest of `checkpoint_dir`.
pub fn write_manifest(checkpoint_dir: &Path, base_dir: &Path, repo_id: &str) -> Result<()> {
    let manifest = build_manifest(checkpoint_dir, base_dir, repo_id)?;
    let text = serde_json::to_string_pretty(&manifest)? + "\n";
    crate::write_file(&checkpoint_dir.join(MANIFEST_FILE), &text)
}

/// Compare the manifest on disk with the files on disk. Returns every difference found.
pub fn verify_manifest(checkpoint_dir: &Path, repo_id: &str) -> Result<Vec<String>> {
    let path = checkpoint_dir.join(MANIFEST_FILE);
    if !path.is_file() {
        return Ok(vec![format!("{MANIFEST_FILE} is missing")]);
    }
    let manifest = read_json(&path)?;
    let mut problems = Vec::new();
    let mut expect = |what: &str, actual: &Value, expected: Value| {
        if *actual != expected {
            problems.push(format!("{what} is {actual}, expected {expected}"));
        }
    };
    let name = repo_id.rsplit('/').next().unwrap_or(repo_id);
    expect("schema", &manifest["schema"], json!(SCHEMA));
    expect("repo_id", &manifest["repo_id"], json!(repo_id));
    expect("model_name", &manifest["model_name"], json!(name));
    let decision = read_json(&checkpoint_dir.join("decision_config.json"))?;
    let identity = &manifest["identity"];
    if identity["decision"] != decision {
        problems.push("identity.decision differs from decision_config.json".into());
    }
    if identity["model_sha256"] != model_sha256(&identity["files_sha256"], &decision) {
        problems.push("identity.model_sha256 does not match its files".into());
    }

    let (hashes, sizes) = hash_package(checkpoint_dir)?;
    for section in [
        &identity["files_sha256"],
        &manifest["runtime"]["files_sha256"],
    ] {
        for (name, hash) in section.as_object().into_iter().flatten() {
            if hashes.get(name) != Some(hash) {
                problems.push(format!("{name}: identity or runtime hash differs"));
            }
        }
    }
    let empty = Map::new();
    let listed = manifest["files_sha256"].as_object().unwrap_or(&empty);
    let listed_sizes = manifest["files_bytes"].as_object().unwrap_or(&empty);
    for (name, hash) in listed {
        match hashes.get(name) {
            None => problems.push(format!("{name}: listed but missing")),
            Some(actual) if actual != hash => problems.push(format!("{name}: SHA-256 differs")),
            Some(_) if listed_sizes.get(name) != sizes.get(name) => {
                problems.push(format!("{name}: size differs"))
            }
            Some(_) => {}
        }
    }
    let unlisted = hashes.keys().filter(|name| !listed.contains_key(*name));
    problems.extend(unlisted.map(|name| format!("{name}: not listed")));
    Ok(problems)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_sha256_matches_the_python_tools() {
        // hashlib.sha256(json.dumps({"files": files, "decision": decision}, sort_keys=True,
        //                           separators=(",", ":")).encode()).hexdigest()
        let files = json!({"b": "22", "a": "11"});
        let decision =
            json!({"format_version": 1, "temperature": 0.85, "codes": ["A", "é😀"], "x": null});
        assert_eq!(
            model_sha256(&files, &decision),
            "6ac7507982bcc3bb8bcbc8e48142a0365eda4196bdf2f70ad725297884dd650f"
        );
    }
}

/// The local screen detector package has a fixed file list. Verify it and load
/// both the stem and detector on CPU before considering the bytes for distribution.
pub fn verify_screen_bbox_package(root: &Path) -> Result<Value> {
    const FILES: &[&str] = &[
        "BENCHMARK.json",
        "LICENSE",
        "NOTICE",
        "PROVENANCE.json",
        "README.md",
        "model.safetensors",
        "stem.safetensors",
    ];
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        let name = entry.file_name();
        let name = name.to_str().context("file name is not valid UTF-8")?;
        anyhow::ensure!(
            entry.file_type()?.is_file() && (name == MANIFEST_FILE || FILES.contains(&name)),
            "unexpected screen box package entry {name}"
        );
    }
    let manifest = read_json(&root.join(MANIFEST_FILE))?;
    anyhow::ensure!(
        manifest["schema"] == "sicu-screen-bbox-package/1"
            && manifest["repo_id"] == "preconquer/screen-bbox-v1"
            && manifest["license"] == "apache-2.0",
        "unexpected screen box package identity"
    );
    let (hashes, sizes) = hash_package(root)?;
    anyhow::ensure!(
        hashes.len() == FILES.len()
            && manifest["files_sha256"] == json!(hashes)
            && manifest["files_bytes"] == json!(sizes),
        "screen box manifest differs from the package files"
    );
    let provenance = read_json(&root.join("PROVENANCE.json"))?;
    anyhow::ensure!(
        provenance["initialization"]["stem_sha256"] == hashes["stem.safetensors"],
        "shipped stem does not match the recorded source conversion"
    );
    let benchmark = read_json(&root.join("BENCHMARK.json"))?;
    anyhow::ensure!(
        benchmark["train"]["checkpoint"] == hashes["model.safetensors"]
            && benchmark["train"]["base_checkpoint"] != hashes["model.safetensors"],
        "shipped model does not match the measured trained checkpoint"
    );
    let device = sicu_engine::DeviceChoice::Cpu.select()?.device;
    sicu_engine::screen_bbox::ScreenBbox::load(&root.join("model.safetensors"), &device)?;
    sicu_engine::screen_bbox::ScreenBbox::initialize(&root.join("stem.safetensors"), &device)?;
    Ok(manifest)
}
