//! `perf_bench`: production path against the original implementation, in one process.

use anyhow::{Context, Result};
use image::{DynamicImage, Rgb, RgbImage};
use serde::Serialize;
use sicu_core::prompt::DecisionQuestion;
use sicu_core::NormalizedBBox;
use sicu_engine::scan::{set_gpu_timing, total_scan_nanos};
use sicu_engine::{DecisionEngine, DecisionOutput, DeviceChoice, EngineOptions, ImageProfile};
use std::path::{Path, PathBuf};
use std::time::Instant;

const RUNS: usize = 5;
const MIN_SCAN_SPEEDUP: f64 = 10.0;
const MIN_FIRST_SPEEDUP: f64 = 3.0;
const MIN_REPEAT_SPEEDUP: f64 = 5.0;
/// Limit for the Metal build; a CPU run keeps F32 weights and is only reported.
const MAX_METAL_RSS_MB: f64 = 5900.0;

const TASKS: [&str; RUNS + 1] = [
    "Click the element to: open the network settings",
    "Click the element to: close this window",
    "Click the element to: search for a file",
    "Click the element to: save the document",
    "Click the element to: go back to the previous page",
    "Click the element to: open the help menu",
];

#[derive(clap::Args)]
pub struct PerfBenchArgs {
    #[arg(long)]
    model_dir: PathBuf,
    #[arg(long, default_value = "auto")]
    device: String,
    #[arg(long, default_value = "fast-cpu")]
    image_profile: String,
    /// Exit with an error when a measured value misses its threshold
    #[arg(long)]
    check: bool,
    #[arg(long)]
    output: Option<PathBuf>,
}

#[derive(Debug, Serialize)]
struct PerfReport {
    schema_version: &'static str,
    generated_at_utc: String,
    device: String,
    image_profile: String,
    cpu_threads: usize,
    input_tokens: usize,
    runs: usize,
    load_ms: f64,
    reference_scan_ms: f64,
    scan_ms: f64,
    scan_speedup: f64,
    reference_decision_ms: f64,
    first_decision_ms: f64,
    first_decision_speedup: f64,
    repeat_decision_ms: f64,
    repeat_decision_speedup: f64,
    /// Highest resident memory after loading and every production decision, before the reference
    /// implementation ran for the first time.
    peak_rss_mb: f64,
    /// Largest difference of one option probability between production and reference.
    max_probability_diff: f32,
    same_choice_as_reference: bool,
}

fn fill(img: &mut RgbImage, b: NormalizedBBox, color: [u8; 3]) {
    let p = b.to_pixels(img.width(), img.height());
    for y in p.y1..p.y2.min(img.height()) {
        for x in p.x1..p.x2.min(img.width()) {
            img.put_pixel(x, y, Rgb(color));
        }
    }
}

fn buttons() -> Vec<(&'static str, NormalizedBBox)> {
    [
        ("Network", 0.05, 0.20),
        ("Close window", 0.90, 0.02),
        ("Search", 0.40, 0.02),
        ("Save", 0.70, 0.85),
        ("Back", 0.02, 0.02),
        ("Help", 0.30, 0.85),
        ("Display", 0.05, 0.35),
        ("Sound", 0.05, 0.50),
    ]
    .into_iter()
    .map(|(label, x, y)| (label, NormalizedBBox::new(x, y, x + 0.08, y + 0.06)))
    .collect()
}

/// A desktop-like screenshot: background gradient, one window, a sidebar and eight buttons.
fn synthetic_screenshot(tint: u8) -> DynamicImage {
    let mut img = RgbImage::from_fn(1920, 1200, |x, y| {
        Rgb([tint, (x * 120 / 1920) as u8, (y * 160 / 1200) as u8])
    });
    let window = NormalizedBBox::new(0.01, 0.01, 0.99, 0.95);
    fill(&mut img, window, [238, 238, 242]);
    fill(
        &mut img,
        NormalizedBBox::new(0.01, 0.10, 0.22, 0.95),
        [214, 218, 226],
    );
    for (i, (_, b)) in buttons().into_iter().enumerate() {
        fill(&mut img, b, [40, 60 + 20 * i as u8, 200 - 15 * i as u8]);
    }
    DynamicImage::ImageRgb8(img)
}

fn question(task: &str) -> DecisionQuestion {
    DecisionQuestion {
        state: "Desktop GUI. Window: Settings.".into(),
        instructions: task.into(),
        options: buttons()
            .into_iter()
            .enumerate()
            .map(|(i, (label, b))| {
                let desc = format!("{label} at bbox {}", b.to_1000_str());
                (format!("elem_{i}"), desc)
            })
            .collect(),
    }
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

/// Wall time and scan time in milliseconds, and the decision.
fn timed(f: impl FnOnce() -> Result<DecisionOutput>) -> Result<(f64, f64, DecisionOutput)> {
    let (start, scan) = (Instant::now(), total_scan_nanos());
    let out = f()?;
    let wall = start.elapsed().as_secs_f64() * 1e3;
    Ok((wall, (total_scan_nanos() - scan) as f64 / 1e6, out))
}

fn measure(model_dir: &Path, opts: EngineOptions) -> Result<PerfReport> {
    let start = Instant::now();
    let engine = DecisionEngine::load(model_dir, opts)?;
    let load_ms = start.elapsed().as_secs_f64() * 1e3;

    // Another screen first, so that neither side pays for compiling GPU pipelines.
    engine.decide(&question(TASKS[0]), Some(&synthetic_screenshot(200)), false)?;

    let screen = synthetic_screenshot(20);
    let q = question(TASKS[0]);
    let mut first = Vec::new();
    let mut production = Vec::new();
    for _ in 0..RUNS {
        engine.clear_caches();
        let (wall, _, out) = timed(|| engine.decide(&q, Some(&screen), false))?;
        first.push(wall);
        production = vec![out];
    }
    let mut repeat = Vec::new();
    for task in &TASKS[1..] {
        let (wall, _, out) = timed(|| engine.decide(&question(task), Some(&screen), false))?;
        repeat.push(wall);
        production.push(out);
    }
    let peak_rss_mb = engine.memory.peak_mb();

    // The scan needs its own runs: timing it on the GPU means waiting before and after each layer.
    // Both sides are timed on the same single pass over the whole prompt.
    set_gpu_timing(true);
    let mut scan = Vec::new();
    for _ in 0..RUNS {
        scan.push(timed(|| engine.decide_uncached(&q, Some(&screen)))?.1);
    }
    set_gpu_timing(false);

    let (mut reference, mut reference_scan) = (Vec::new(), Vec::new());
    let mut max_probability_diff = 0f32;
    let mut same_choice = true;
    for (task, ours) in TASKS.iter().zip(&production) {
        let (wall, scan_ms, out) =
            timed(|| engine.decide_reference(&question(task), Some(&screen)))?;
        reference.push(wall);
        reference_scan.push(scan_ms);
        same_choice &= out.best_index == ours.best_index;
        for (a, b) in out.probabilities.iter().zip(&ours.probabilities) {
            max_probability_diff = max_probability_diff.max((a - b).abs());
        }
    }

    let (reference_ms, reference_scan_ms) = (median(reference), median(reference_scan));
    let (first_ms, scan_ms, repeat_ms) = (median(first), median(scan), median(repeat));
    Ok(PerfReport {
        schema_version: "sicu-perf/1",
        generated_at_utc: chrono::Utc::now().to_rfc3339(),
        device: engine.device_name.clone(),
        image_profile: format!("{:?}", engine.image_profile),
        cpu_threads: sicu_engine::threads::current(),
        input_tokens: production[0].input_tokens,
        runs: RUNS,
        load_ms,
        reference_scan_ms,
        scan_ms,
        scan_speedup: reference_scan_ms / scan_ms,
        reference_decision_ms: reference_ms,
        first_decision_ms: first_ms,
        first_decision_speedup: reference_ms / first_ms,
        repeat_decision_ms: repeat_ms,
        repeat_decision_speedup: reference_ms / repeat_ms,
        peak_rss_mb,
        max_probability_diff,
        same_choice_as_reference: same_choice,
    })
}

fn misses(r: &PerfReport) -> Vec<String> {
    let mut out = Vec::new();
    let mut at_least = |name: &str, value: f64, min: f64| {
        if value.is_nan() || value < min {
            out.push(format!("{name} {value:.2} is below {min}"));
        }
    };
    at_least("scan_speedup", r.scan_speedup, MIN_SCAN_SPEEDUP);
    at_least(
        "first_decision_speedup",
        r.first_decision_speedup,
        MIN_FIRST_SPEEDUP,
    );
    at_least(
        "repeat_decision_speedup",
        r.repeat_decision_speedup,
        MIN_REPEAT_SPEEDUP,
    );
    if r.peak_rss_mb <= 0.0 || (r.device == "metal" && r.peak_rss_mb > MAX_METAL_RSS_MB) {
        out.push(format!(
            "peak_rss_mb {:.0} is outside 0..{MAX_METAL_RSS_MB}",
            r.peak_rss_mb
        ));
    }
    if !r.same_choice_as_reference {
        out.push("a decision differs from the reference implementation".into());
    }
    out
}

pub fn run(args: PerfBenchArgs) -> Result<()> {
    let opts = EngineOptions {
        device: DeviceChoice::from_str_name(&args.device)?,
        image_profile: ImageProfile::from_str_name(&args.image_profile)?,
        load_vision: true,
    };
    let report = measure(&args.model_dir, opts)?;
    let json = serde_json::to_string_pretty(&report)?;
    println!("{json}");
    if let Some(path) = &args.output {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, &json)
            .with_context(|| format!("failed to write {}", path.display()))?;
    }
    let misses = misses(&report);
    for m in &misses {
        tracing::warn!("perf_bench: {m}");
    }
    anyhow::ensure!(
        !args.check || misses.is_empty(),
        "perf_bench thresholds missed: {}",
        misses.join("; ")
    );
    Ok(())
}
