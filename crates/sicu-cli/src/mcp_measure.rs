//! Measurements of the MCP decision path itself (not the harness): `mcp_measure` scores
//! `cu_decide` single pass against zoom verification per sample, `locate` runs `cu_locate` on one
//! screenshot or scores it on a sample file with the point-in-box metric.

use anyhow::{Context, Result};
use serde::Deserialize;
use serde_json::json;
use sicu_bench::{acceptable_options, load_benchmark_split, parse_benchmark_list};
use sicu_core::coords::{NormalizedBBox, Point2D};
use sicu_core::types::{DatasetSplit, EvalSample};
use sicu_engine::{DeviceChoice, EngineOptions, ImageProfile};
use sicu_mcp::backend::{Backend, EngineBackend, KeywordBackend};
use sicu_mcp::decide::{decide, Candidate, Request, Verify};
use sicu_mcp::gate::Book;
use sicu_mcp::locate::{locate, LocateRequest};
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::sync::atomic::AtomicBool;

pub fn engine_backend(
    model_dir: &Path,
    device: &str,
    image_profile: &str,
) -> Result<EngineBackend> {
    let options = EngineOptions {
        device: DeviceChoice::from_str_name(device)?,
        image_profile: ImageProfile::from_str_name(image_profile)?,
        load_vision: true,
    };
    Ok(EngineBackend::new(
        Some(model_dir.to_path_buf()),
        options,
        Book::load(None)?,
    ))
}

/// A sample's candidates as a client sends them, in thousandths. A box of zero width or height
/// (Mind2Web marks off-screen elements so) is rejected by the server, so it is widened to one
/// thousandth; the count is returned.
pub fn client_candidates(sample: &EvalSample) -> (Vec<Candidate>, usize) {
    let mut widened = 0;
    let candidates = sample
        .candidates
        .iter()
        .map(|c| {
            let b = c.bbox;
            let bbox = if b.width() < 1e-4 && b.height() < 1e-4 {
                None
            } else {
                let mut v = [b.x1, b.y1, b.x2, b.y2].map(|x| x * 1000.0);
                for (lo, hi) in [(0, 2), (1, 3)] {
                    if v[hi] - v[lo] <= 0.0 {
                        widened += 1;
                        if v[hi] >= 1.0 {
                            v[lo] = v[hi] - 1.0;
                        } else {
                            v[hi] = v[lo] + 1.0;
                        }
                    }
                }
                Some(v)
            };
            Candidate {
                id: c.id.clone(),
                label: c.label.clone(),
                bbox,
            }
        })
        .collect();
    (candidates, widened)
}

fn peak_rss_mb() -> f64 {
    sicu_core::peak_rss_bytes() as f64 / (1024.0 * 1024.0)
}

#[allow(clippy::too_many_arguments)]
pub fn mcp_measure(
    model_dir: &Path,
    data_root: &Path,
    benchmarks: &str,
    split: &str,
    device: &str,
    image_profile: &str,
    max_samples: Option<usize>,
    seed: u64,
    out: &Path,
) -> Result<()> {
    let split_id = DatasetSplit::from_str_name(split)
        .with_context(|| format!("split is '{split}', expected val or confirm"))?;
    anyhow::ensure!(
        matches!(split_id, DatasetSplit::Val | DatasetSplit::Confirm),
        "mcp_measure runs on val (calibration) or confirm (report) only"
    );
    let list = parse_benchmark_list(benchmarks)?;
    let mut backend = engine_backend(model_dir, device, image_profile)?;
    let fingerprint = backend.fingerprint()?;
    let cancel = AtomicBool::new(false);
    let mut file =
        File::create(out).with_context(|| format!("failed to create {}", out.display()))?;
    let mut procedures = std::collections::BTreeMap::new();
    for id in list {
        let ds = load_benchmark_split(data_root, id, seed, Some(split_id), max_samples)?;
        let mut correct = [0usize; 2];
        for sample in &ds.samples {
            let image = sicu_bench::load_screenshot(sample, &ds.base_dir)?
                .with_context(|| format!("sample {} has no screenshot", sample.sample_id))?;
            let (candidates, widened) = client_candidates(sample);
            let ok = acceptable_options(sample);
            for (arm, verify) in [("single", Verify::Off), ("verified", Verify::Shortlist)] {
                let request = Request {
                    state: &sample.state_context,
                    instruction: &sample.instruction,
                    candidates: &candidates,
                    image: Some(&image),
                    mark: true,
                    rotations: 1,
                    verify: Some(verify),
                };
                let d = decide(&mut backend, &request, &cancel)?;
                let is_correct = ok.contains(&d.best());
                correct[usize::from(arm == "verified")] += usize::from(is_correct);
                procedures.insert(arm, d.procedure.clone());
                let line = json!({
                    "benchmark": sample.benchmark, "sample_id": sample.sample_id, "split": split,
                    "arm": arm, "correct": is_correct, "top1": d.top1(), "margin": d.margin(),
                    "forward_passes": d.forward_passes, "latency_ms": d.latency_ms,
                    "widened_boxes": widened,
                });
                writeln!(file, "{line}")?;
            }
        }
        tracing::info!(
            "mcp_measure {} {split}: single {}/{n}, verified {}/{n}",
            id.slug(),
            correct[0],
            correct[1],
            n = ds.samples.len()
        );
    }
    let summary = json!({"summary": true, "model_dir": model_dir, "checkpoint_sha256": fingerprint,
        "procedures": procedures, "device": device, "image_profile": image_profile,
        "peak_rss_mb": peak_rss_mb()});
    writeln!(file, "{summary}")?;
    file.sync_all()?;
    Ok(())
}

/// One line of a locate sample file.
#[derive(Deserialize)]
struct LocateSample {
    sample_id: String,
    instruction: String,
    #[serde(default)]
    state_context: String,
    image_path: String,
    target_bbox: NormalizedBBox,
    #[serde(default)]
    source: String,
}

#[allow(clippy::too_many_arguments)]
pub fn locate_cmd(
    model_dir: Option<&Path>,
    demo: bool,
    device: &str,
    image_profile: &str,
    verify: &str,
    image: Option<&Path>,
    instruction: Option<&str>,
    samples: Option<&Path>,
    out: Option<&Path>,
) -> Result<()> {
    let verify: Verify = serde_json::from_value(json!(verify))
        .with_context(|| format!("verify is '{verify}', expected off, shortlist or full"))?;
    let mut backend: Box<dyn Backend> = match (demo, model_dir) {
        (true, _) => Box::<KeywordBackend>::default(),
        (false, Some(dir)) => Box::new(engine_backend(dir, device, image_profile)?),
        (false, None) => anyhow::bail!("give --model-dir or --demo"),
    };
    let cancel = AtomicBool::new(false);
    if let Some(path) = samples {
        let out = out.context("--samples needs --out for the per-sample results")?;
        let base = path.parent().unwrap_or(Path::new("."));
        let mut file =
            File::create(out).with_context(|| format!("failed to create {}", out.display()))?;
        let (mut n, mut hit) = (0usize, 0usize);
        for line in BufReader::new(File::open(path)?).lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let s: LocateSample = serde_json::from_str(&line)?;
            let img = sicu_core::screen::open_screenshot(&base.join(&s.image_path))?;
            let req = LocateRequest {
                state: &s.state_context,
                instruction: &s.instruction,
                image: &img,
                verify,
            };
            let found = locate(backend.as_mut(), &req, &cancel)?;
            let p = Point2D::new(found.point[0] / 1000.0, found.point[1] / 1000.0);
            let inside = s.target_bbox.contains_point(p);
            n += 1;
            hit += usize::from(inside);
            let record = json!({"sample_id": s.sample_id, "source": s.source,
                "point_in_box": inside, "point": found.point, "bbox": found.bbox,
                "confidence": found.confidence, "margin": found.margin,
                "act": found.doubt().is_none(), "levels": found.levels.len(),
                "proposals": found.proposals, "forward_passes": found.forward_passes,
                "latency_ms": found.latency_ms});
            writeln!(file, "{record}")?;
            tracing::info!("locate {n}: {} ({hit}/{n} in box)", s.sample_id);
        }
        let summary = json!({"summary": true, "n": n, "point_in_box": hit,
            "verify": verify.as_str(), "peak_rss_mb": peak_rss_mb()});
        writeln!(file, "{summary}")?;
        println!("{summary}");
        return Ok(());
    }
    let image = image.context("give --image and --instruction, or --samples")?;
    let instruction = instruction.context("give --instruction")?;
    let img = sicu_core::screen::open_screenshot(image)?;
    let req = LocateRequest {
        state: "",
        instruction,
        image: &img,
        verify,
    };
    let found = locate(backend.as_mut(), &req, &cancel)?;
    let doubt = found.doubt();
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({"point": found.point, "bbox": found.bbox,
            "act": doubt.is_none(), "reason": doubt, "confidence": found.confidence,
            "margin": found.margin, "levels": found.levels, "proposals": found.proposals,
            "forward_passes": found.forward_passes, "latency_ms": found.latency_ms.round()}))?
    );
    Ok(())
}
