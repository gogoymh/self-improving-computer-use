//! `neural_accel_bench`: the M5 Neural Accelerator path against the standard Metal path.
//!
//! Matmul products are timed in one process, switching the path per call. Training steps,
//! decisions and the Gated DeltaNet scan run in child processes of this binary, one with
//! `SICU_NEURAL_ACCEL=off` and one without, so that each side has its own peak memory and
//! pipeline caches. Only measured values are written.

use anyhow::{Context, Result};
use image::{DynamicImage, Rgb, RgbImage};
use serde::Serialize;
use serde_json::{json, Value};
use sicu_core::prompt::DecisionQuestion;
use sicu_core::types::CandidateBox;
use sicu_core::NormalizedBBox;
use sicu_engine::accel::bench::median_p90;
use sicu_engine::{
    verify_decide, AdamWConfig, DecisionEngine, DeviceChoice, EngineOptions, ImageProfile,
    LoraConfig, LoraModel, VerifyMode, VerifyRequest, VerifySettings,
};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(clap::Args)]
pub struct AccelBenchArgs {
    #[arg(long)]
    model_dir: PathBuf,
    #[arg(long, default_value = "reports/m5-neural-accel-bench.json")]
    output: PathBuf,
    /// Timed LoRA training steps per side and round (after two warm-up steps).
    #[arg(long, default_value_t = 4)]
    train_steps: usize,
    /// Timed decisions per mode, side and round.
    #[arg(long, default_value_t = 4)]
    decisions: usize,
    /// Rounds of off/on child processes for training and decisions; their samples are pooled,
    /// so load that comes and goes falls on both sides.
    #[arg(long, default_value_t = 4)]
    rounds: usize,
    /// Repetitions of each matmul product and scan pass.
    #[arg(long, default_value_t = 30)]
    iterations: usize,
    /// Tokens of the matmul products and of the scan.
    #[arg(long, default_value_t = 1024)]
    tokens: usize,
    /// Internal: run one part in this process and print its JSON.
    #[arg(long, hide = true)]
    child: Option<String>,
}

fn engine(model_dir: &Path) -> Result<DecisionEngine> {
    DecisionEngine::load(
        model_dir,
        EngineOptions {
            device: DeviceChoice::Metal,
            image_profile: ImageProfile::FastCpu,
            load_vision: true,
        },
    )
}

fn fill(img: &mut RgbImage, b: NormalizedBBox, color: [u8; 3]) {
    let p = b.to_pixels(img.width(), img.height());
    for y in p.y1..p.y2.min(img.height()) {
        for x in p.x1..p.x2.min(img.width()) {
            img.put_pixel(x, y, Rgb(color));
        }
    }
}

const LABELS: [&str; 8] = [
    "Network", "Close", "Search", "Save", "Back", "Help", "Display", "Sound",
];

fn boxes() -> Vec<NormalizedBBox> {
    (0..LABELS.len())
        .map(|i| {
            let (x, y) = (0.05 + 0.11 * i as f32, 0.15 + 0.09 * (i % 4) as f32);
            NormalizedBBox::new(x, y, x + 0.08, y + 0.06)
        })
        .collect()
}

/// A desktop-like 1920x1200 screenshot with eight buttons; `tint` makes another screen.
fn screenshot(tint: u8) -> DynamicImage {
    let mut img = RgbImage::from_fn(1920, 1200, |x, y| {
        Rgb([tint, (x * 120 / 1920) as u8, (y * 160 / 1200) as u8])
    });
    fill(
        &mut img,
        NormalizedBBox::new(0.01, 0.01, 0.99, 0.95),
        [238, 238, 242],
    );
    for (i, b) in boxes().into_iter().enumerate() {
        fill(&mut img, b, [40, 60 + 20 * i as u8, 200 - 15 * i as u8]);
    }
    DynamicImage::ImageRgb8(img)
}

fn question(task: &str) -> DecisionQuestion {
    DecisionQuestion {
        state: "Desktop GUI. Window: Settings.".into(),
        instructions: task.into(),
        options: LABELS
            .iter()
            .zip(boxes())
            .enumerate()
            .map(|(i, (l, b))| {
                (
                    format!("elem_{i}"),
                    format!("{l} at bbox {}", b.to_1000_str()),
                )
            })
            .collect(),
    }
}

fn summary(samples: &[f64]) -> Value {
    let (median, p90) = median_p90(samples);
    json!({"iterations": samples.len(), "median_ms": median, "p90_ms": p90, "samples_ms": samples})
}

/// Multi-layer LoRA (every layer and projection, rank 16, checkpointing): one example per step.
fn train_part(model_dir: &Path, steps: usize) -> Result<Value> {
    let engine = engine(model_dir)?;
    let mut model = LoraModel::new(
        &engine.model,
        LoraConfig::default(),
        engine.decision_cfg.attention_mode,
        engine.decision_cfg.temperature,
    )?;
    let opt = AdamWConfig::default();
    let mut times = Vec::new();
    let mut tokens = 0;
    for i in 0..steps + 2 {
        let task = format!("Click the element to: open item {}", i % 8);
        let img = screenshot((i * 37 % 200) as u8);
        let t = sicu_engine::with_autorelease_pool(|| -> Result<f64> {
            let input = engine.prepare_train_input(&question(&task), Some(&img))?;
            tokens = input.ids.len();
            let start = Instant::now();
            let mut grads = model.new_grads()?;
            model.accumulate(&input, &[i % 8], 8, 1.0, &mut grads)?;
            model.step(&mut grads, &opt)?;
            engine.model.device.synchronize()?;
            Ok(start.elapsed().as_secs_f64() * 1e3)
        })?;
        if i >= 2 {
            times.push(t);
        }
    }
    let mut out = summary(&times);
    out["tokens"] = json!(tokens);
    out["lora"] = json!({"rank": 16, "layers": "all", "modules": "all", "batch": 1});
    out["peak_footprint_mb"] = json!(sicu_core::peak_footprint_bytes() as f64 / 1048576.0);
    Ok(out)
}

/// One decision on a new screen (no cache), in one pass and with shortlist verification.
fn decision_part(model_dir: &Path, runs: usize) -> Result<Value> {
    let engine = engine(model_dir)?;
    let candidates: Vec<CandidateBox> = LABELS
        .iter()
        .zip(boxes())
        .enumerate()
        .map(|(i, (l, b))| CandidateBox {
            id: format!("elem_{i}"),
            label: l.to_string(),
            bbox: b,
        })
        .collect();
    let codes = engine.decision_cfg.codes.clone();
    let mut single = Vec::new();
    let mut shortlist = Vec::new();
    let mut probabilities = Vec::new();
    for i in 0..runs + 2 {
        let img = screenshot((i * 53 % 200) as u8);
        let task = format!("Click the element to: open item {}", i % 8);
        engine.clear_caches();
        let start = Instant::now();
        let out = engine.decide(&question(&task), Some(&img), false)?;
        let t_single = start.elapsed().as_secs_f64() * 1e3;
        engine.clear_caches();
        let req = VerifyRequest {
            global_state: "Desktop GUI. Window: Settings.",
            verify_state: "Desktop GUI. Window: Settings.",
            instruction: &task,
            candidates: &candidates,
            codes: &codes,
            screenshot: Some(&img),
            capture_hidden: false,
        };
        let settings = VerifySettings {
            mode: VerifyMode::Shortlist,
            zoom_weight: 0.75,
            shortlist_k: 3,
            // Always verify, so both sides do the same work.
            early_exit: 2.0,
            verify_cap: f32::INFINITY,
        };
        let start = Instant::now();
        let mut scorer = &engine;
        let verified = verify_decide(&mut scorer, &req, &settings)?;
        let t_shortlist = start.elapsed().as_secs_f64() * 1e3;
        if i >= 2 {
            single.push(t_single);
            shortlist.push(t_shortlist);
            probabilities.push(json!({"single": out.probabilities, "shortlist": verified.output.probabilities, "shortlist_passes": verified.forward_passes}));
        }
    }
    Ok(json!({
        "single": summary(&single),
        "shortlist": summary(&shortlist),
        "probabilities": probabilities,
        "peak_footprint_mb": sicu_core::peak_footprint_bytes() as f64 / 1048576.0,
    }))
}

/// The Gated DeltaNet training scan of one d3.1-nano layer (16 heads of 128) on `tokens` tokens.
fn gdn_part(tokens: usize, iters: usize) -> Result<Value> {
    let device = DeviceChoice::Metal.resolve()?.0;
    let (fwd, bwd) = sicu_engine::model::train::gdn_scan_bench(&device, tokens, iters)?;
    Ok(
        json!({"tokens": tokens, "heads": 16, "dk": 128, "dv": 128, "forward": summary(&fwd), "backward": summary(&bwd)}),
    )
}

fn child(part: &str, args: &AccelBenchArgs) -> Result<Value> {
    let mut v = match part {
        "train" => train_part(&args.model_dir, args.train_steps)?,
        "decision" => decision_part(&args.model_dir, args.decisions)?,
        "gdn" => gdn_part(args.tokens, args.iterations)?,
        other => anyhow::bail!("unknown part {other}"),
    };
    let s = sicu_engine::accel::status();
    v["path"] = json!(s.path());
    v["accel_status"] = json!(s.reason);
    Ok(v)
}

/// Run `part` in a child process with the accelerator on or off and read its JSON.
fn spawn(part: &str, on: bool, args: &AccelBenchArgs) -> Result<Value> {
    let exe = std::env::current_exe()?;
    let mut cmd = std::process::Command::new(exe);
    cmd.arg("neural_accel_bench")
        .arg("--model-dir")
        .arg(&args.model_dir)
        .arg("--train-steps")
        .arg(args.train_steps.to_string())
        .arg("--decisions")
        .arg(args.decisions.to_string())
        .arg("--iterations")
        .arg(args.iterations.to_string())
        .arg("--tokens")
        .arg(args.tokens.to_string())
        .arg("--child")
        .arg(part)
        .stderr(std::process::Stdio::inherit());
    if on {
        cmd.env_remove("SICU_NEURAL_ACCEL");
    } else {
        cmd.env("SICU_NEURAL_ACCEL", "off");
    }
    tracing::info!(
        "neural_accel_bench: {part} with the accelerator {}",
        if on { "on" } else { "off" }
    );
    let out = cmd
        .output()
        .context("failed to start the benchmark child")?;
    anyhow::ensure!(out.status.success(), "benchmark child {part} failed");
    let text = String::from_utf8(out.stdout)?;
    let line = text
        .lines()
        .last()
        .context("benchmark child printed nothing")?;
    Ok(serde_json::from_str(line)?)
}

fn cmd(program: &str, args: &[&str]) -> String {
    std::process::Command::new(program)
        .args(args)
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .unwrap_or_default()
}

#[derive(Serialize)]
struct Hardware {
    chip: String,
    model: String,
    memory_gb: f64,
    macos: String,
    macos_build: String,
    cpu_load_1m_at_start: String,
}

fn hardware() -> Hardware {
    Hardware {
        chip: cmd("sysctl", &["-n", "machdep.cpu.brand_string"]),
        model: cmd("sysctl", &["-n", "hw.model"]),
        memory_gb: cmd("sysctl", &["-n", "hw.memsize"])
            .parse::<f64>()
            .unwrap_or(0.0)
            / 1e9,
        macos: cmd("sw_vers", &["-productVersion"]),
        macos_build: cmd("sw_vers", &["-buildVersion"]),
        cpu_load_1m_at_start: cmd("sysctl", &["-n", "vm.loadavg"]),
    }
}

/// Child results of several rounds as one: samples of every `keys` section ("" is the top level)
/// pooled and summarised again, the largest peak footprint, probabilities appended.
fn pool(runs: &[Value], keys: &[&str]) -> Value {
    let mut out = runs.first().cloned().unwrap_or(Value::Null);
    for key in keys {
        let samples: Vec<f64> = runs
            .iter()
            .flat_map(|r| {
                let sec = if key.is_empty() { r } else { &r[*key] };
                sec["samples_ms"].as_array().cloned().unwrap_or_default()
            })
            .filter_map(|v| v.as_f64())
            .collect();
        let mut sec = summary(&samples);
        sec["rounds"] = json!(runs.len());
        if key.is_empty() {
            for (k, v) in sec.as_object().cloned().unwrap_or_default() {
                out[k] = v;
            }
        } else {
            out[*key] = sec;
        }
    }
    out["peak_footprint_mb"] = json!(runs
        .iter()
        .filter_map(|r| r["peak_footprint_mb"].as_f64())
        .fold(0f64, f64::max));
    if runs.iter().any(|r| r.get("probabilities").is_some()) {
        out["probabilities"] = Value::Array(
            runs.iter()
                .flat_map(|r| r["probabilities"].as_array().cloned().unwrap_or_default())
                .collect(),
        );
    }
    out
}

/// `owner/name@revision` for a Hugging Face cache directory, else the directory's name: the report
/// is published, so it carries no local path.
fn model_label(dir: &Path) -> String {
    let parts: Vec<String> = dir
        .components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect();
    let last = parts.last().cloned().unwrap_or_default();
    match parts.iter().find_map(|p| p.strip_prefix("models--")) {
        Some(repo) => format!("{}@{last}", repo.replacen("--", "/", 1)),
        None => last,
    }
}

fn ratio(on: &Value, off: &Value) -> f64 {
    off["median_ms"].as_f64().unwrap_or(f64::NAN) / on["median_ms"].as_f64().unwrap_or(f64::NAN)
}

/// On how many of the pooled decisions both paths picked the same option, as `[same, all]`.
fn same_choice(on: &Value, off: &Value, key: &str) -> [usize; 2] {
    let best = |v: &Value| {
        let p = v[key].as_array()?;
        (0..p.len()).max_by(|&i, &j| {
            let at = |k: usize| p[k].as_f64().unwrap_or(0.0);
            at(i).total_cmp(&at(j))
        })
    };
    let rows = |v: &Value| v["probabilities"].as_array().cloned().unwrap_or_default();
    let (a, b) = (rows(on), rows(off));
    let same = a.iter().zip(&b).filter(|(x, y)| best(x) == best(y)).count();
    [same, a.len().min(b.len())]
}

fn max_probability_diff(on: &Value, off: &Value, key: &str) -> f64 {
    let (Some(a), Some(b)) = (
        on["probabilities"].as_array(),
        off["probabilities"].as_array(),
    ) else {
        return f64::NAN;
    };
    let mut worst = 0f64;
    for (x, y) in a.iter().zip(b) {
        let (Some(x), Some(y)) = (x[key].as_array(), y[key].as_array()) else {
            continue;
        };
        for (p, q) in x.iter().zip(y) {
            worst = worst.max((p.as_f64().unwrap_or(0.0) - q.as_f64().unwrap_or(0.0)).abs());
        }
    }
    worst
}

pub fn run(args: AccelBenchArgs) -> Result<()> {
    if let Some(part) = &args.child {
        let v = child(part, &args)?;
        println!("{}", serde_json::to_string(&v)?);
        return Ok(());
    }
    let status = sicu_engine::accel::status();
    let hw = hardware();
    tracing::info!(
        "neural_accel_bench: {} on {} macOS {}",
        status.reason,
        hw.chip,
        hw.macos
    );
    let device = DeviceChoice::Metal.resolve()?.0;
    let matmul = sicu_engine::accel::bench::matmul_suite(&device, args.tokens, args.iterations)?;
    drop(device);
    // Off first, then on, for every part: neither side profits from a warmer machine.
    let gdn_off = spawn("gdn", false, &args)?;
    let gdn_on = spawn("gdn", true, &args)?;
    let (mut train_runs, mut dec_runs) = ([vec![], vec![]], [vec![], vec![]]);
    for round in 0..args.rounds.max(1) {
        tracing::info!(
            "neural_accel_bench: round {} of {}",
            round + 1,
            args.rounds.max(1)
        );
        for on in [false, true] {
            train_runs[on as usize].push(spawn("train", on, &args)?);
            dec_runs[on as usize].push(spawn("decision", on, &args)?);
        }
    }
    let [train_off, train_on] = train_runs.map(|runs| pool(&runs, &[""]));
    let [dec_off, dec_on] = dec_runs.map(|runs| pool(&runs, &["single", "shortlist"]));

    let table: Vec<Value> = sicu_engine::accel::Op::ALL
        .iter()
        .map(|&op| {
            let cases: Vec<&sicu_engine::accel::bench::MatmulCase> =
                matmul.iter().filter(|c| c.op == op.name()).collect();
            let on: f64 = cases.iter().map(|c| c.accel_on.median_ms).sum();
            let off: f64 = cases.iter().map(|c| c.accel_off.median_ms).sum();
            json!({
                "op": op.name(),
                "measured_speedup": off / on,
                "uses_accelerator": sicu_engine::accel::prefers_accel(op),
            })
        })
        .collect();
    let strip = |mut v: Value| {
        if let Some(o) = v.as_object_mut() {
            o.remove("probabilities");
        }
        v
    };
    let report = json!({
        "schema_version": "sicu-neural-accel-bench/1",
        "generated_at_utc": chrono::Utc::now().to_rfc3339(),
        "hardware": hw,
        "cpu_load_at_end": cmd("sysctl", &["-n", "vm.loadavg"]),
        "neural_accelerators_detected": status.on,
        "detection": status.reason,
        "model": model_label(&args.model_dir),
        "note": "accel_on = MetalPerformancePrimitives matmul2d on the Neural Accelerators where the per-op table picks it; accel_off = SICU_NEURAL_ACCEL=off, candle's Metal kernels. Medians and p90 of measured runs only.",
        "matmul": {"tokens": args.tokens, "cases": matmul, "per_op_table": table},
        "gdn_scan": {
            "accel_on": gdn_on,
            "accel_off": gdn_off,
            "forward_speedup": ratio(&gdn_on["forward"], &gdn_off["forward"]),
            "backward_speedup": ratio(&gdn_on["backward"], &gdn_off["backward"]),
            "note": "accel_on is the chunked matrix form, accel_off the sequential kernel; forward is timed with the autograd graph kept, as when a layer is recomputed for its backward pass. Forward-only passes keep the sequential kernel on both paths.",
        },
        "train_step": {
            "rounds": args.rounds.max(1),
            "accel_on_median_ms": train_on["median_ms"],
            "accel_on_p90_ms": train_on["p90_ms"],
            "accel_off_median_ms": train_off["median_ms"],
            "accel_off_p90_ms": train_off["p90_ms"],
            "speedup": ratio(&train_on, &train_off),
            "accel_on_peak_footprint_mb": train_on["peak_footprint_mb"],
            "accel_off_peak_footprint_mb": train_off["peak_footprint_mb"],
            "accel_on": train_on,
            "accel_off": train_off,
        },
        "decision_latency": {
            "single": {
                "accel_on_median_ms": dec_on["single"]["median_ms"],
                "accel_on_p90_ms": dec_on["single"]["p90_ms"],
                "accel_off_median_ms": dec_off["single"]["median_ms"],
                "accel_off_p90_ms": dec_off["single"]["p90_ms"],
                "speedup": ratio(&dec_on["single"], &dec_off["single"]),
                "max_probability_diff": max_probability_diff(&dec_on, &dec_off, "single"),
                "same_choice": same_choice(&dec_on, &dec_off, "single"),
            },
            "shortlist": {
                "accel_on_median_ms": dec_on["shortlist"]["median_ms"],
                "accel_on_p90_ms": dec_on["shortlist"]["p90_ms"],
                "accel_off_median_ms": dec_off["shortlist"]["median_ms"],
                "accel_off_p90_ms": dec_off["shortlist"]["p90_ms"],
                "speedup": ratio(&dec_on["shortlist"], &dec_off["shortlist"]),
                "max_probability_diff": max_probability_diff(&dec_on, &dec_off, "shortlist"),
                "same_choice": same_choice(&dec_on, &dec_off, "shortlist"),
            },
            "probability_note": "Both paths run BF16 weights and differ in summation order, so their probabilities differ by up to the BF16 rounding the model amplifies; the standard path itself is 2e-3 to 3e-2 away from an F32 CPU reference (tests/neural_accel.rs). Shortlist differences are larger when the two paths verify different candidates.",
            "accel_on": strip(dec_on),
            "accel_off": strip(dec_off),
        },
    });
    let text = serde_json::to_string_pretty(&report)?;
    if let Some(parent) = args.output.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&args.output, format!("{text}\n"))
        .with_context(|| format!("failed to write {}", args.output.display()))?;
    tracing::info!("neural_accel_bench: wrote {}", args.output.display());
    Ok(())
}
