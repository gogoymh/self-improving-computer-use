//! Checks that turn a misconfigured evaluation into an error instead of a wrong score.

use crate::harness::EvalConfig;
use crate::loader::{load_benchmark_split, BenchmarkDataset};
use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use wsp_core::types::{BenchmarkId, EvalSample};

/// Parse a comma-separated benchmark list. Every name must be known; a typo used to be dropped
/// silently, which left an average over fewer benchmarks than asked for.
pub fn parse_benchmark_list(spec: &str) -> Result<Vec<BenchmarkId>> {
    let mut out = Vec::new();
    for name in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let id = BenchmarkId::from_slug(name).with_context(|| {
            let known: Vec<_> = BenchmarkId::ALL.iter().map(|b| b.slug()).collect();
            format!(
                "unknown benchmark '{name}' (expected: {})",
                known.join(", ")
            )
        })?;
        anyhow::ensure!(!out.contains(&id), "benchmark '{name}' is listed twice");
        out.push(id);
    }
    anyhow::ensure!(!out.is_empty(), "the benchmark list is empty");
    Ok(out)
}

/// How a sample relates to its screenshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SampleImage {
    /// The dataset has no screenshot for this sample.
    NotProvided,
    Present(PathBuf),
    /// The sample names a screenshot that is not on disk.
    Missing(PathBuf),
}

pub fn sample_image(sample: &EvalSample, base_dir: &Path) -> SampleImage {
    match &sample.image_path {
        None => SampleImage::NotProvided,
        Some(rel) => {
            // `join` keeps an absolute path as it is.
            let path = base_dir.join(rel);
            if path.is_file() {
                SampleImage::Present(path)
            } else {
                SampleImage::Missing(path)
            }
        }
    }
}

/// Check one loaded dataset. With vision on, missing screenshots are an error unless the caller
/// allows them explicitly; allowed ones are excluded from the score and counted.
pub fn check_dataset(dataset: &BenchmarkDataset, cfg: &EvalConfig) -> Result<()> {
    let name = dataset.manifest.benchmark.slug();
    anyhow::ensure!(
        !dataset.samples.is_empty(),
        "{name}: no samples to evaluate in {}",
        dataset.base_dir.display()
    );
    for s in &dataset.samples {
        anyhow::ensure!(
            s.ground_truth_index < s.candidates.len(),
            "{name}: sample {} has answer index {} but {} candidates",
            s.sample_id,
            s.ground_truth_index,
            s.candidates.len()
        );
    }
    if !cfg.use_vision {
        return Ok(());
    }
    let missing: Vec<PathBuf> = dataset
        .samples
        .iter()
        .filter_map(|s| match sample_image(s, &dataset.base_dir) {
            SampleImage::Missing(p) => Some(p),
            _ => None,
        })
        .collect();
    if let Some(first) = missing.first() {
        let (n, total) = (missing.len(), dataset.samples.len());
        anyhow::ensure!(
            cfg.allow_missing_images,
            "{name}: {n} of {total} screenshots are missing (first: {}). Download them again, or \
             pass --allow-missing-images to leave these samples out of the score",
            first.display()
        );
        anyhow::ensure!(n < total, "{name}: all {total} screenshots are missing");
    }
    Ok(())
}

/// Check the whole evaluation before a model is loaded.
pub fn preflight(data_root: &Path, benchmarks: &[BenchmarkId], cfg: &EvalConfig) -> Result<()> {
    anyhow::ensure!(!benchmarks.is_empty(), "no benchmark selected");
    anyhow::ensure!(
        cfg.max_samples_per_benchmark != Some(0),
        "--max-samples must be at least 1"
    );
    for &id in benchmarks {
        let dataset = load_benchmark_split(
            data_root,
            id,
            cfg.seed,
            cfg.eval_split,
            cfg.max_samples_per_benchmark,
        )?;
        check_dataset(&dataset, cfg)?;
    }
    Ok(())
}
