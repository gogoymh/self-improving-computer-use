//! The one directory the server writes to.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use sicu_tune::safety::read_marker;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

const ACTIVE_FILE: &str = "active.json";

/// Which edited checkpoint is served. An empty history means the base model.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Active {
    /// Names below `checkpoints/`, newest last; `None` stands for the base model.
    pub history: Vec<Option<String>>,
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub(crate) consumed: std::collections::BTreeMap<String, chrono::DateTime<chrono::Utc>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) local_run: Option<serde_json::Value>,
}

impl Active {
    pub fn current(&self) -> Option<&str> {
        self.history.last()?.as_deref()
    }
}

pub struct StateDir {
    root: PathBuf,
}

fn home() -> Option<PathBuf> {
    let var = if cfg!(windows) {
        "LOCALAPPDATA"
    } else {
        "HOME"
    };
    std::env::var_os(var).map(PathBuf::from)
}

/// Create a file only its owner can read. An existing file or link is an error.
fn create_private(path: &Path) -> Result<File> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    options
        .open(path)
        .with_context(|| format!("failed to create {}", path.display()))
}

fn private_dir(path: &Path) -> Result<()> {
    if let Ok(meta) = path.symlink_metadata() {
        anyhow::ensure!(
            meta.is_dir(),
            "{} is a link or a file, not a directory",
            path.display()
        );
        return Ok(());
    }
    let mut builder = fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    builder
        .create(path)
        .with_context(|| format!("failed to create {}", path.display()))
}

pub fn valid_name(name: &str) -> bool {
    (1..=64).contains(&name.len())
        && !name.starts_with('.')
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
}

impl StateDir {
    /// `root` or the default directory. Nothing is created until something is written.
    pub fn new(root: Option<PathBuf>) -> Result<Self> {
        let root = match root {
            Some(dir) => dir,
            None => home()
                .context("no home directory: pass --state-dir")?
                .join(if cfg!(windows) { "sicu" } else { ".sicu" }),
        };
        // The operator may name a linked directory; below it, links are refused.
        let root = root.canonicalize().unwrap_or(root);
        Ok(Self { root })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// The path of `name` directly inside the state directory, which is created if needed.
    /// A link in its place is refused: it could lead a write or delete anywhere.
    pub fn file(&self, name: &str) -> Result<PathBuf> {
        private_dir(&self.root)?;
        let path = self.root.join(name);
        if let Ok(meta) = path.symlink_metadata() {
            anyhow::ensure!(meta.is_file(), "{} is not a plain file", path.display());
        }
        Ok(path)
    }

    /// Hold the lock that serializes writers of several servers. Released on drop.
    pub fn lock(&self) -> Result<File> {
        self.named_lock(".lock")
    }

    pub(crate) fn tuning_lock(&self) -> Result<File> {
        self.named_lock(".tuning.lock")
    }

    fn named_lock(&self, name: &str) -> Result<File> {
        let path = self.file(name)?;
        let file = match create_private(&path) {
            Ok(file) => file,
            Err(_) => OpenOptions::new().write(true).open(&path)?,
        };
        file.lock()
            .with_context(|| format!("failed to lock {}", path.display()))?;
        Ok(file)
    }

    /// Replace `name` in one step with a file only the owner can read. Call with the lock held.
    pub fn replace(&self, name: &str, data: &[u8]) -> Result<()> {
        let path = self.file(name)?;
        let temp = self.root.join(format!(".{name}.new"));
        let _ = fs::remove_file(&temp); // left over from a crash
        let mut file = create_private(&temp)?;
        file.write_all(data)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&temp, &path).with_context(|| format!("failed to write {}", path.display()))
    }

    /// Append to `name`, which only the owner can read. Call with the lock held.
    pub fn append(&self, name: &str, data: &[u8]) -> Result<()> {
        let path = self.file(name)?;
        if !path.exists() {
            create_private(&path)?;
        }
        let mut file = OpenOptions::new().append(true).open(&path)?;
        Ok(file.write_all(data)?)
    }

    /// The directory of checkpoint `name`, whether it exists or not.
    pub fn checkpoint(&self, name: &str) -> Result<PathBuf> {
        anyhow::ensure!(valid_name(name), "'{name}' is not a valid checkpoint name");
        private_dir(&self.root)?;
        let dir = self.root.join("checkpoints");
        private_dir(&dir)?;
        Ok(dir.join(name))
    }

    /// Finished checkpoints with the identity of their base model.
    pub fn checkpoints(&self) -> Vec<(String, String)> {
        let Ok(entries) = fs::read_dir(self.root.join("checkpoints")) else {
            return Vec::new();
        };
        let mut out: Vec<_> = entries
            .flatten()
            .filter_map(|e| {
                let name = e.file_name().into_string().ok()?;
                let marker = read_marker(&e.path())?;
                (valid_name(&name) && marker.kind == "checkpoint")
                    .then_some((name, marker.base_model))
            })
            .collect();
        out.sort();
        out
    }

    /// Follow the checkpoint's parents back to the configured base, guarding against cycles.
    pub(crate) fn belongs_to(&self, name: &str, base: &str) -> bool {
        let checkpoints: std::collections::BTreeMap<_, _> =
            self.checkpoints().into_iter().collect();
        let mut parent = name;
        for _ in 0..checkpoints.len() {
            let Some(next) = checkpoints.get(parent) else {
                return false;
            };
            if next == base {
                return true;
            }
            parent = next;
        }
        false
    }

    pub fn active(&self) -> Result<Active> {
        let path = self.root.join(ACTIVE_FILE);
        match fs::read_to_string(&path) {
            Ok(text) => serde_json::from_str(&text)
                .with_context(|| format!("failed to parse {}", path.display())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Active::default()),
            Err(e) => Err(e).with_context(|| format!("failed to read {}", path.display())),
        }
    }

    pub fn set_active(&self, active: &Active) -> Result<()> {
        let _lock = self.lock()?;
        let mut latest = self.active()?;
        latest.history.clone_from(&active.history);
        self.save_active(&latest)
    }

    /// Save the history and local training result together. Call with the state lock held.
    pub(crate) fn save_active(&self, active: &Active) -> Result<()> {
        self.replace(ACTIVE_FILE, &serde_json::to_vec_pretty(active)?)
    }
}
