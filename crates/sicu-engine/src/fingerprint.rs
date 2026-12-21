//! Full-content SHA-256 of files and checkpoints.

use anyhow::{Context, Result};
use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::Path;

/// Files that decide what a checkpoint predicts.
const FINGERPRINT_FILES: &[&str] = &[
    "config.json",
    "decision_config.json",
    "model.safetensors",
    "pointer.safetensors",
    "readout.safetensors",
    "tokenizer.json",
];

/// SHA-256 of a whole file, read in fixed-size blocks.
pub fn sha256_file(path: &Path) -> Result<String> {
    let mut file = std::fs::File::open(path)
        .with_context(|| format!("failed to open {} for hashing", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 4 * 1024 * 1024];
    loop {
        let n = file
            .read(&mut buf)
            .with_context(|| format!("failed to read {} for hashing", path.display()))?;
        if n == 0 {
            return Ok(hex::encode(hasher.finalize()));
        }
        hasher.update(&buf[..n]);
    }
}

/// Identity of a checkpoint: SHA-256 over the `sha256sum` lines of every file that affects a
/// decision. Two checkpoints that differ in a single weight, or only in the readout or the
/// temperature, get different fingerprints.
pub fn checkpoint_fingerprint(dir: &Path) -> Result<String> {
    let mut hashes = Vec::new();
    for name in FINGERPRINT_FILES {
        let path = dir.join(name);
        if path.is_file() {
            hashes.push((*name, sha256_file(&path)?));
        }
    }
    anyhow::ensure!(
        !hashes.is_empty(),
        "no checkpoint files found in {}",
        dir.display()
    );
    fingerprint_from_hashes(|name| {
        hashes
            .iter()
            .find(|(n, _)| *n == name)
            .map(|(_, h)| h.clone())
    })
}

/// The same fingerprint from recorded file hashes (a `MODEL_MANIFEST.json`), without the
/// weights. `hash_of` returns the SHA-256 of a file name, or `None` when the checkpoint has no
/// such file.
pub fn fingerprint_from_hashes(hash_of: impl Fn(&str) -> Option<String>) -> Result<String> {
    let mut lines = String::new();
    for name in FINGERPRINT_FILES {
        if let Some(hash) = hash_of(name) {
            lines.push_str(&format!("{hash}  {name}\n"));
        }
    }
    anyhow::ensure!(!lines.is_empty(), "no checkpoint file hashes given");
    Ok(hex::encode(Sha256::digest(lines.as_bytes())))
}
