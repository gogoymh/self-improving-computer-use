use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sicu_core::types::{BenchmarkId, BenchmarkStatus, DatasetSplit, EvalSample};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SplitCounts {
    pub train: usize,
    pub val: usize,
    pub test: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SplitIdMap {
    pub train: Vec<String>,
    pub val: Vec<String>,
    pub test: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkSplitEntry {
    pub slug: String,
    pub benchmark: BenchmarkId,
    pub dataset_repo: String,
    pub upstream_split: String,
    pub total_available: Option<usize>,
    pub counts: SplitCounts,
    pub splits: SplitIdMap,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SplitManifest {
    pub schema_version: String,
    pub seed: u64,
    pub hash_algorithm: String,
    pub target_counts_per_benchmark: SplitCounts,
    pub total_counts: SplitCounts,
    pub benchmarks: Vec<BenchmarkSplitEntry>,
}

/// Cross-language deterministic SHA-256 sort key matching `scripts/download_benchmarks.py`.
pub fn split_sort_key(seed: u64, slug: &str, sample_id: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(format!("{seed}:{slug}:{sample_id}").as_bytes());
    hex::encode(hasher.finalize())
}

/// Partition samples deterministically and without overlap into `(train, val, test)`.
/// Deduplicates by `sample_id` and assigns `dataset_split` on every returned sample.
pub fn partition_samples_deterministic(
    samples: Vec<EvalSample>,
    slug: &str,
    seed: u64,
) -> (Vec<EvalSample>, Vec<EvalSample>, Vec<EvalSample>) {
    let mut seen = HashSet::new();
    let mut unique: Vec<EvalSample> = Vec::with_capacity(samples.len());
    for s in samples {
        if seen.insert(s.sample_id.clone()) {
            unique.push(s);
        }
    }

    unique.sort_by(|a, b| {
        let ka = split_sort_key(seed, slug, &a.sample_id);
        let kb = split_sort_key(seed, slug, &b.sample_id);
        ka.cmp(&kb).then_with(|| a.sample_id.cmp(&b.sample_id))
    });

    let n = unique.len();
    let n_test = if n >= 3 { (n / 3).max(1) } else { n.min(1) };
    let rem = n.saturating_sub(n_test);
    let n_val = if rem >= 2 { (rem / 2).max(1) } else { rem };

    let mut test = Vec::with_capacity(n_test);
    let mut val = Vec::with_capacity(n_val);
    let mut train = Vec::with_capacity(n.saturating_sub(n_test + n_val));

    for (idx, mut s) in unique.into_iter().enumerate() {
        if idx < n_test {
            s.dataset_split = Some(DatasetSplit::Test);
            test.push(s);
        } else if idx < n_test + n_val {
            s.dataset_split = Some(DatasetSplit::Val);
            val.push(s);
        } else {
            s.dataset_split = Some(DatasetSplit::Train);
            train.push(s);
        }
    }

    (train, val, test)
}

/// Load and strictly validate a `split-manifest.json` file, asserting zero sample_id overlap.
pub fn verify_split_manifest(path: &Path) -> Result<SplitManifest> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read split manifest {}", path.display()))?;
    let manifest: SplitManifest = serde_json::from_str(&text)
        .with_context(|| format!("failed to parse split manifest {}", path.display()))?;
    anyhow::ensure!(
        manifest.benchmarks.len() == BenchmarkId::ALL.len(),
        "expected {} benchmarks in split manifest, got {}",
        BenchmarkId::ALL.len(),
        manifest.benchmarks.len()
    );
    for entry in &manifest.benchmarks {
        let tr: HashSet<&str> = entry.splits.train.iter().map(|s| s.as_str()).collect();
        let va: HashSet<&str> = entry.splits.val.iter().map(|s| s.as_str()).collect();
        let te: HashSet<&str> = entry.splits.test.iter().map(|s| s.as_str()).collect();
        anyhow::ensure!(
            tr.len() == entry.splits.train.len()
                && va.len() == entry.splits.val.len()
                && te.len() == entry.splits.test.len(),
            "{}: duplicate sample_ids within a split",
            entry.slug
        );
        anyhow::ensure!(
            tr.is_disjoint(&va) && tr.is_disjoint(&te) && va.is_disjoint(&te),
            "{}: overlapping sample_ids across train/val/test splits",
            entry.slug
        );
        anyhow::ensure!(
            entry.counts.train == tr.len()
                && entry.counts.val == va.len()
                && entry.counts.test == te.len(),
            "{}: split counts mismatch",
            entry.slug
        );
    }
    Ok(manifest)
}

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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub split_counts: Option<SplitCounts>,
}

#[derive(Debug, Clone)]
pub struct BenchmarkDataset {
    pub manifest: BenchmarkManifest,
    pub base_dir: PathBuf,
    pub samples: Vec<EvalSample>,
}

/// Default metadata for each of the 8 PRD benchmarks when a local cache is not yet downloaded.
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
        split_counts: None,
    }
}

/// Load a benchmark dataset from `<data_root>/<slug>/{manifest.json, samples.jsonl}`.
pub fn load_benchmark_dataset(
    data_root: &Path,
    id: BenchmarkId,
    seed: u64,
    max_samples: Option<usize>,
) -> Result<BenchmarkDataset> {
    load_benchmark_split(data_root, id, seed, None, max_samples)
}

/// Load a specific leak-free split (`train`, `val`, `test`) or all samples (`None`)
/// for a benchmark, enforcing zero `sample_id` overlap across splits.
pub fn load_benchmark_split(
    data_root: &Path,
    id: BenchmarkId,
    seed: u64,
    split: Option<DatasetSplit>,
    max_samples: Option<usize>,
) -> Result<BenchmarkDataset> {
    let dir = data_root.join(id.slug());
    let manifest_path = dir.join("manifest.json");
    let samples_path = dir.join("samples.jsonl");

    anyhow::ensure!(
        manifest_path.is_file() && samples_path.is_file(),
        "{}: no benchmark data in {} (run scripts/download_benchmarks.py first)",
        id.slug(),
        dir.display()
    );

    let manifest_str = std::fs::read_to_string(&manifest_path)
        .with_context(|| format!("failed to read {}", manifest_path.display()))?;
    let mut manifest: BenchmarkManifest = serde_json::from_str(&manifest_str)
        .with_context(|| format!("failed to parse {}", manifest_path.display()))?;

    let mut all_samples = Vec::new();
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
        all_samples.push(sample);
    }

    let mut samples = if let Some(target_split) = split {
        let any_tagged = all_samples.iter().any(|s| s.dataset_split.is_some());
        if any_tagged {
            // Verify strict disjointness across tagged splits
            let mut id_to_split: HashMap<&str, DatasetSplit> = HashMap::new();
            for s in &all_samples {
                let sp = s.dataset_split.with_context(|| {
                    format!(
                        "{}: sample {} missing dataset_split in tagged dataset",
                        id.slug(),
                        s.sample_id
                    )
                })?;
                if let Some(prev) = id_to_split.insert(s.sample_id.as_str(), sp) {
                    anyhow::ensure!(
                        prev == sp,
                        "{}: leak detected — sample {} appears in both {} and {}",
                        id.slug(),
                        s.sample_id,
                        prev,
                        sp
                    );
                }
            }
            all_samples
                .into_iter()
                .filter(|s| s.dataset_split == Some(target_split))
                .collect()
        } else {
            let (train, val, test) = partition_samples_deterministic(all_samples, id.slug(), seed);
            match target_split {
                DatasetSplit::Train => train,
                DatasetSplit::Val => val,
                DatasetSplit::Test => test,
                DatasetSplit::Confirm => {
                    anyhow::bail!(
                        "{}: confirm split requires explicit dataset_split=\"confirm\" tags in samples.jsonl",
                        id.slug()
                    )
                }
            }
        }
    } else {
        all_samples
    };

    if let Some(limit) = max_samples {
        samples.truncate(limit);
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
    use sicu_core::coords::NormalizedBBox;
    use sicu_core::types::CandidateBox;

    fn make_dummy_samples(n: usize) -> Vec<EvalSample> {
        (0..n)
            .map(|i| EvalSample {
                sample_id: format!("sample_{i:04}"),
                benchmark: BenchmarkId::ScreenSpotV2,
                instruction: format!("Click item {i}"),
                state_context: String::new(),
                image_path: None,
                target_bbox: Some(NormalizedBBox::new(0.1, 0.1, 0.2, 0.2)),
                candidates: vec![CandidateBox {
                    id: "c0".into(),
                    label: "btn".into(),
                    bbox: NormalizedBBox::new(0.1, 0.1, 0.2, 0.2),
                }],
                ground_truth_index: 0,
                metadata: serde_json::Value::Null,
                dataset_split: None,
            })
            .collect()
    }

    #[test]
    fn test_all_8_benchmarks_defined() {
        assert_eq!(BenchmarkId::ALL.len(), 8);
        assert_eq!(BenchmarkId::EXPLORATION.len(), 5);
        assert_eq!(BenchmarkId::HOLDOUT.len(), 3);
        for id in BenchmarkId::ALL {
            let m = default_manifest(id, 42);
            assert_eq!(m.benchmark, id);
            assert!(!m.dataset_repo.is_empty());
        }
    }

    #[test]
    fn test_splits_are_disjoint_and_deterministic() {
        let samples = make_dummy_samples(192);
        let (tr1, va1, te1) = partition_samples_deterministic(samples.clone(), "screenspot-v2", 42);
        let (tr2, va2, te2) = partition_samples_deterministic(samples.clone(), "screenspot-v2", 42);
        let (_tr3, _va3, te3) = partition_samples_deterministic(samples, "screenspot-v2", 99);

        assert_eq!(tr1.len(), 64);
        assert_eq!(va1.len(), 64);
        assert_eq!(te1.len(), 64);

        // Deterministic for same seed
        let ids =
            |v: &[EvalSample]| -> Vec<String> { v.iter().map(|s| s.sample_id.clone()).collect() };
        assert_eq!(ids(&tr1), ids(&tr2));
        assert_eq!(ids(&va1), ids(&va2));
        assert_eq!(ids(&te1), ids(&te2));

        // Different seed produces different ordering
        assert_ne!(ids(&te1), ids(&te3));

        // Strictly disjoint across train, val, test
        let s_tr: HashSet<String> = ids(&tr1).into_iter().collect();
        let s_va: HashSet<String> = ids(&va1).into_iter().collect();
        let s_te: HashSet<String> = ids(&te1).into_iter().collect();
        assert!(s_tr.is_disjoint(&s_va));
        assert!(s_tr.is_disjoint(&s_te));
        assert!(s_va.is_disjoint(&s_te));
        assert_eq!(s_tr.len() + s_va.len() + s_te.len(), 192);
    }

    #[test]
    fn test_repo_split_manifest_valid_if_present() {
        let manifest_path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../reports/split-manifest.json");
        if manifest_path.is_file() {
            let m = verify_split_manifest(&manifest_path).expect("split manifest must be valid");
            assert_eq!(m.seed, 42);
            for b in &m.benchmarks {
                assert!(
                    b.counts.test >= 64,
                    "{} has only {} test samples (< 64)",
                    b.slug,
                    b.counts.test
                );
                assert!(b.counts.train >= 1);
                assert!(b.counts.val >= 1);
            }
        }
    }
}
