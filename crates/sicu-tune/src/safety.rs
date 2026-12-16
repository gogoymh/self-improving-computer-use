//! Rules that keep a weight edit or a fine-tune from destroying a checkpoint.
//!
//! * The output may not be, contain, or lie inside the base checkpoint, however it is spelled.
//! * New checkpoints are built in a staging directory and swapped in with a rename.
//! * Only directories that carry [`MARKER_FILE`], which this tool writes, are ever deleted.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

pub const MARKER_FILE: &str = ".sicu-checkpoint.json";
const MARKER_SCHEMA: &str = "sicu-checkpoint/1";
/// Written by releases before the rename; still read, never written.
pub const LEGACY_MARKER_FILE: &str = ".wsp-checkpoint.json";
const LEGACY_MARKER_SCHEMA: &str = "wsp-checkpoint/1";

/// Written into every directory this tool creates.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Marker {
    pub schema_version: String,
    /// `checkpoint` for a finished edit, `staging` for a directory of temporary checkpoints.
    pub kind: String,
    pub base_model: String,
    pub recipe_id: String,
    pub created_at_utc: String,
}

impl Marker {
    fn new(kind: &str, base_model: &str, recipe_id: &str) -> Self {
        Self {
            schema_version: MARKER_SCHEMA.into(),
            kind: kind.into(),
            base_model: base_model.into(),
            recipe_id: recipe_id.into(),
            created_at_utc: chrono::Utc::now().to_rfc3339(),
        }
    }

    fn write(&self, dir: &Path) -> Result<()> {
        fs::write(dir.join(MARKER_FILE), serde_json::to_string_pretty(self)?)?;
        Ok(())
    }
}

/// Read the marker of a directory this tool created. A marker that is a link does not count.
pub fn read_marker(dir: &Path) -> Option<Marker> {
    [
        (MARKER_FILE, MARKER_SCHEMA),
        (LEGACY_MARKER_FILE, LEGACY_MARKER_SCHEMA),
    ]
    .into_iter()
    .find_map(|(file, schema)| {
        let path = dir.join(file);
        if !path.symlink_metadata().ok()?.is_file() {
            return None;
        }
        let marker: Marker = serde_json::from_str(&fs::read_to_string(path).ok()?).ok()?;
        (marker.schema_version == schema).then_some(marker)
    })
}

/// Delete a directory, but only one this tool created.
pub fn remove_owned_dir(dir: &Path) -> Result<()> {
    let meta = dir
        .symlink_metadata()
        .with_context(|| format!("{} does not exist", dir.display()))?;
    anyhow::ensure!(
        meta.is_dir() && read_marker(dir).is_some(),
        "refusing to delete {}: it was not created by this tool (no {MARKER_FILE})",
        dir.display()
    );
    fs::remove_dir_all(dir).with_context(|| format!("failed to delete {}", dir.display()))
}

/// Model id that recipes for this checkpoint must name as `base_model`.
pub fn identify_checkpoint(dir: &Path) -> Result<String> {
    // An edited checkpoint is a model of its own: applying a recipe for its base would edit twice.
    if let Some(marker) = read_marker(dir) {
        return Ok(marker.recipe_id);
    }
    let read_json = |name: &str| -> Option<serde_json::Value> {
        serde_json::from_str(&fs::read_to_string(dir.join(name)).ok()?).ok()
    };
    if let Some(id) = read_json("MODEL_MANIFEST.json")
        .as_ref()
        .and_then(|m| m["repo_id"].as_str())
    {
        return Ok(id.to_string());
    }
    if read_json("config.json").is_some_and(|c| c.to_string().contains("vlx_decide")) {
        return Ok("omlab/VLX-Decide-1.0-2B".into());
    }
    // Hugging Face cache layout: `models--<org>--<name>/snapshots/<revision>`.
    for part in dir.components() {
        let part = part.as_os_str().to_string_lossy();
        if let Some((org, name)) = part
            .strip_prefix("models--")
            .and_then(|r| r.split_once("--"))
        {
            return Ok(format!("{org}/{name}"));
        }
    }
    anyhow::bail!(
        "cannot tell which model {} is: it has no {MARKER_FILE} and no repo_id in \
         MODEL_MANIFEST.json",
        dir.display()
    )
}

/// Resolve links and `..` in the part of `path` that exists; the rest is appended as given.
fn resolve(path: &Path) -> Result<PathBuf> {
    let absolute = std::path::absolute(path)?;
    let mut existing = absolute.as_path();
    let mut rest: Vec<OsString> = Vec::new();
    loop {
        if let Ok(real) = existing.canonicalize() {
            return Ok(rest.iter().rev().fold(real, |p, part| p.join(part)));
        }
        let (Some(parent), Some(name)) = (existing.parent(), existing.file_name()) else {
            anyhow::bail!("cannot resolve {}", path.display());
        };
        rest.push(name.to_owned());
        existing = parent;
    }
}

/// Identity of a file that is the same for all its hard links.
#[cfg(unix)]
fn file_id(path: &Path) -> Option<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    let meta = path.metadata().ok()?;
    Some((meta.dev(), meta.ino()))
}

#[cfg(not(unix))]
fn file_id(path: &Path) -> Option<PathBuf> {
    path.canonicalize().ok()
}

/// Refuse any output location from which a write or a swap could reach the base checkpoint.
/// Reads only.
pub fn check_paths(base_dir: &Path, out_dir: &Path) -> Result<()> {
    let base = base_dir
        .canonicalize()
        .with_context(|| format!("base model directory {} not found", base_dir.display()))?;
    anyhow::ensure!(base.is_dir(), "{} is not a directory", base.display());
    anyhow::ensure!(
        !out_dir
            .symlink_metadata()
            .is_ok_and(|m| m.file_type().is_symlink()),
        "output {} is a symbolic link",
        out_dir.display()
    );
    let out = resolve(out_dir)?;
    let same_dir = file_id(&base).is_some() && file_id(&base) == file_id(&out);
    anyhow::ensure!(
        out != base && !same_dir,
        "output directory is the base model directory: {}",
        base.display()
    );
    anyhow::ensure!(
        !out.starts_with(&base) && !base.starts_with(&out),
        "output {} and base {} contain each other",
        out.display(),
        base.display()
    );

    let mut base_files = HashSet::new();
    for entry in fs::read_dir(&base)? {
        let path = entry?.path();
        let Ok(real) = path.canonicalize() else {
            continue;
        };
        anyhow::ensure!(
            !real.starts_with(&out),
            "base file {} is stored inside the output directory",
            path.display()
        );
        if real.is_file() {
            base_files.extend(file_id(&real));
        }
    }

    if !out.exists() {
        return Ok(());
    }
    anyhow::ensure!(out.is_dir(), "output {} is not a directory", out.display());
    if read_marker(&out).is_some() {
        return Ok(()); // Our own checkpoint. It links to the base, and a swap only drops the links.
    }
    let mut empty = true;
    for entry in fs::read_dir(&out)? {
        empty = false;
        let path = entry?.path();
        anyhow::ensure!(
            !(path.is_file() && file_id(&path).is_some_and(|id| base_files.contains(&id))),
            "{} is the same file as one of the base model",
            path.display()
        );
    }
    anyhow::ensure!(
        empty,
        "refusing to replace {}: it is not empty and was not created by this tool (no \
         {MARKER_FILE})",
        out.display()
    );
    Ok(())
}

/// A hidden sibling of `out_dir` that no other run uses.
fn sibling(out_dir: &Path, purpose: &str) -> Result<PathBuf> {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let out = std::path::absolute(out_dir)?;
    let (Some(parent), Some(name)) = (out.parent(), out.file_name()) else {
        anyhow::bail!("{} cannot be an output directory", out_dir.display());
    };
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    Ok(parent.join(format!(
        ".{}.sicu-{purpose}-{}-{nanos:x}-{}",
        name.to_string_lossy(),
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    )))
}

fn create_marked(dir: &Path, marker: &Marker) -> Result<()> {
    if let Some(parent) = dir.parent() {
        fs::create_dir_all(parent)?;
    }
    // Fails if the name is taken, so the directory is certainly ours.
    fs::create_dir(dir).with_context(|| format!("failed to create {}", dir.display()))?;
    marker.write(dir)
}

fn remove_quietly(dir: &Path) {
    if dir.exists() {
        if let Err(e) = remove_owned_dir(dir) {
            tracing::warn!("left {} behind: {e:#}", dir.display());
        }
    }
}

/// A new checkpoint under construction. It is deleted on drop unless committed.
pub struct Staging {
    dir: PathBuf,
}

impl Staging {
    /// `edit_id` becomes the identity of the new checkpoint (see [`identify_checkpoint`]).
    pub fn create(out_dir: &Path, base_model: &str, edit_id: &str) -> Result<Self> {
        let dir = sibling(out_dir, "staging")?;
        create_marked(&dir, &Marker::new("checkpoint", base_model, edit_id))?;
        Ok(Self { dir })
    }

    pub fn path(&self) -> &Path {
        &self.dir
    }

    /// Put the finished checkpoint at `out_dir`. If that fails, the previous one is put back.
    pub fn commit(self, out_dir: &Path) -> Result<()> {
        if !out_dir.exists() {
            return fs::rename(&self.dir, out_dir)
                .with_context(|| format!("failed to create {}", out_dir.display()));
        }
        keep_assets(out_dir, &self.dir)?;
        let was_empty = fs::read_dir(out_dir)?.next().is_none();
        anyhow::ensure!(
            was_empty || read_marker(out_dir).is_some(),
            "{} changed while the edit was running",
            out_dir.display()
        );
        let old = sibling(out_dir, "old")?;
        fs::rename(out_dir, &old)
            .with_context(|| format!("failed to set {} aside", out_dir.display()))?;
        if let Err(e) = fs::rename(&self.dir, out_dir) {
            fs::rename(&old, out_dir)
                .with_context(|| format!("the previous checkpoint is now at {}", old.display()))?;
            return Err(e).context("failed to swap in the new checkpoint; the old one is in place");
        }
        if was_empty {
            let _ = fs::remove_dir(&old);
        } else {
            remove_quietly(&old);
        }
        Ok(())
    }
}

impl Drop for Staging {
    fn drop(&mut self) {
        remove_quietly(&self.dir);
    }
}

/// `assets/` (the model card banner) is added by hand and not part of the base: carry it over.
fn keep_assets(old: &Path, new: &Path) -> Result<()> {
    let (from, to) = (old.join("assets"), new.join("assets"));
    if !from.is_dir() || to.exists() {
        return Ok(());
    }
    fs::create_dir(&to)?;
    for entry in fs::read_dir(&from)? {
        let entry = entry?;
        if entry.file_type()?.is_file() {
            fs::copy(entry.path(), to.join(entry.file_name()))?;
        }
    }
    Ok(())
}

/// Holds the candidate checkpoints of one tuning run; deleted on drop.
pub struct StagingRoot {
    dir: PathBuf,
}

impl StagingRoot {
    pub fn create(out_dir: &Path) -> Result<Self> {
        let dir = sibling(out_dir, "run")?;
        create_marked(&dir, &Marker::new("staging", "", ""))?;
        Ok(Self { dir })
    }

    pub fn path(&self) -> &Path {
        &self.dir
    }

    /// Delete one finished candidate to free its disk space.
    pub fn remove(&self, candidate: &Path) -> Result<()> {
        anyhow::ensure!(
            candidate.starts_with(&self.dir),
            "not a candidate of this run"
        );
        remove_owned_dir(candidate)
    }
}

impl Drop for StagingRoot {
    fn drop(&mut self) {
        remove_quietly(&self.dir);
    }
}
