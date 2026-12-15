use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use wsp_core::types::{BenchmarkId, BenchmarkStatus, EvalSample};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkManifest {
    pub benchmark: BenchmarkId,
    pub dataset_repo: String,
    pub split: String,
    pub seed: u64,
    pub status: BenchmarkStatus,
    pub note: String,
    pub total_available: Option<usize>,
    pub sample_count: usize,
}

#[derive(Debug, Clone)]
pub struct BenchmarkDataset {
    pub manifest: BenchmarkManifest,
    pub base_dir: PathBuf,
    pub samples: Vec<EvalSample>,
}

/// Default metadata for each of the 10 PRD benchmarks when a local cache is not yet downloaded.
pub fn default_manifest(id: BenchmarkId, seed: u64) -> BenchmarkManifest {
    let (repo, split, status, note) = match id {
        BenchmarkId::ScreenSpotV2 => (
            "OS-Copilot/ScreenSpot-v2",
            "test",
            BenchmarkStatus::Evaluated,
            "Desktop/Web/Mobile UI grounding",
        ),
        BenchmarkId::ScreenSpotPro => (
            "TIGER-Lab/ScreenSpot-Pro",
            "test",
            BenchmarkStatus::Evaluated,
            "High-resolution professional desktop apps",
        ),
        BenchmarkId::OSWorldG => (
            "MMBench-GUI/OSWorld-G",
            "test",
            BenchmarkStatus::Evaluated,
            "Desktop OS grounding + refusal",
        ),
        BenchmarkId::MultimodalMind2Web => (
            "osunlp/Multimodal-Mind2Web",
            "test_task",
            BenchmarkStatus::Evaluated,
            "Multi-step web DOM & UI element selection",
        ),
        BenchmarkId::Gui360 => (
            "vyokky/GUI-360",
            "test",
            BenchmarkStatus::Evaluated,
            "Windows desktop & Office grounding/action",
        ),
        BenchmarkId::UiVision => (
            "ServiceNow/ui-vision",
            "test",
            BenchmarkStatus::Evaluated,
            "Holdout: desktop layout & element grounding",
        ),
        BenchmarkId::VenusBenchGd => (
            "inclusionAI/VenusBench-GD",
            "test",
            BenchmarkStatus::Evaluated,
            "Holdout: multilingual hierarchical GUI grounding",
        ),
        BenchmarkId::OmniAct => (
            "kapingal/OmniAct",
            "test",
            BenchmarkStatus::Evaluated,
            "Holdout: cross-platform desktop & web action prediction",
        ),
        BenchmarkId::OSWorldVerified => (
            "xlangai/OSWorld",
            "verified",
            BenchmarkStatus::EnvRequired,
            "Requires live Ubuntu/macOS VM/Docker execution environment",
        ),
        BenchmarkId::VisualWebArena => (
            "VisualWebArena",
            "test",
            BenchmarkStatus::EnvRequired,
            "Requires live Docker web apps (shopping/reddit/classifieds)",
        ),
    };
    BenchmarkManifest {
        benchmark: id,
        dataset_repo: repo.to_string(),
        split: split.to_string(),
        seed,
        status,
        note: note.to_string(),
        total_available: None,
        sample_count: 0,
    }
}

/// Load a benchmark dataset from `<data_root>/<slug>/{manifest.json, samples.jsonl}`.
pub fn load_benchmark_dataset(
    data_root: &Path,
    id: BenchmarkId,
    seed: u64,
    max_samples: Option<usize>,
) -> Result<BenchmarkDataset> {
    let dir = data_root.join(id.slug());
    let manifest_path = dir.join("manifest.json");
    let samples_path = dir.join("samples.jsonl");

    if !manifest_path.is_file() {
        return Ok(BenchmarkDataset {
            manifest: default_manifest(id, seed),
            base_dir: dir,
            samples: Vec::new(),
        });
    }

    let manifest_str = std::fs::read_to_string(&manifest_path)
        .with_context(|| format!("failed to read {}", manifest_path.display()))?;
    let mut manifest: BenchmarkManifest = serde_json::from_str(&manifest_str)
        .with_context(|| format!("failed to parse {}", manifest_path.display()))?;

    let mut samples = Vec::new();
    if samples_path.is_file() {
        let content = std::fs::read_to_string(&samples_path)
            .with_context(|| format!("failed to read {}", samples_path.display()))?;
        for (line_no, line) in content.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let sample: EvalSample = serde_json::from_str(trimmed).with_context(|| {
                format!(
                    "failed to parse line {} of {}",
                    line_no + 1,
                    samples_path.display()
                )
            })?;
            samples.push(sample);
            if let Some(limit) = max_samples {
                if samples.len() >= limit {
                    break;
                }
            }
        }
    }

    manifest.sample_count = samples.len();
    Ok(BenchmarkDataset {
        manifest,
        base_dir: dir,
        samples,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_all_10_benchmarks_defined() {
        assert_eq!(BenchmarkId::ALL.len(), 10);
        assert_eq!(BenchmarkId::EXPLORATION.len(), 5);
        assert_eq!(BenchmarkId::HOLDOUT.len(), 5);
        for id in BenchmarkId::ALL {
            let m = default_manifest(id, 42);
            assert_eq!(m.benchmark, id);
            assert!(!m.dataset_repo.is_empty());
        }
    }
}
