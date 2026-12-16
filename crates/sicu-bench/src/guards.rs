//! Checks that turn a misconfigured evaluation into an error instead of a wrong score.

use crate::harness::EvalConfig;
use crate::loader::{load_benchmark_split, BenchmarkDataset};
use anyhow::{Context, Result};
use sicu_core::types::{BenchmarkId, EvalSample};
use std::path::Path;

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

/// Why a sample has no usable screenshot, or `None` when it has one.
pub fn missing_image(sample: &EvalSample, base_dir: &Path) -> Option<String> {
    let Some(relative) = &sample.image_path else {
        return Some("the dataset has no screenshot for it".into());
    };
    // `join` keeps an absolute path as it is.
    let path = base_dir.join(relative);
    (!path.is_file()).then(|| format!("{} is not there", path.display()))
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
    let mut missing = dataset
        .samples
        .iter()
        .filter_map(|s| Some((&s.sample_id, missing_image(s, &dataset.base_dir)?)));
    if let Some((id, why)) = missing.next() {
        anyhow::ensure!(
            cfg.allow_missing_images,
            "{name}: {} of {} samples have no screenshot (first: {id}, {why}). Evaluate from text \
             alone with --no-vision, or leave these samples out of the score with \
             --allow-missing-images",
            missing.count() + 1,
            dataset.samples.len()
        );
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
