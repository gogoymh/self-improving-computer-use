//! Offline screenshot grounding. Accepts pixels and instruction only.
use anyhow::{Context, Result};
use clap::{Parser, ValueEnum};
use serde::Deserialize;
use serde_json::json;
use sicu_core::screen::open_screenshot;
use sicu_engine::{with_autorelease_pool, DeviceChoice, EngineOptions, ImageProfile};
use sicu_mcp::{
    backend::{Backend, EngineBackend},
    decide::Verify,
    gate::Book,
    locate::{locate_with, locate_with_detector, BboxDetector, LocateRequest, Strategy},
};
use std::{
    fs::File,
    io::{BufRead, BufReader},
    path::PathBuf,
    sync::atomic::AtomicBool,
    time::Instant,
};

#[derive(Clone, Copy, ValueEnum)]
enum Source {
    Bbox,
    Tile,
    Screen,
}

#[derive(Parser)]
struct Args {
    #[arg(long)]
    inputs: PathBuf,
    #[arg(long)]
    model: PathBuf,
    #[arg(long, value_enum)]
    source: Source,
    #[arg(long, required_if_eq("source", "bbox"))]
    detector: Option<PathBuf>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    id: String,
    image: PathBuf,
    instruction: String,
}

fn main() -> Result<()> {
    let args = Args::parse();
    sicu_engine::threads::set_thread_cap(4)?;
    let mut backend = EngineBackend::new(
        Some(args.model),
        EngineOptions {
            device: DeviceChoice::Metal,
            image_profile: ImageProfile::FastCpu,
            load_vision: true,
        },
        Book::load(None)?,
    );
    let fingerprint = backend.fingerprint()?;
    let device = backend.engine()?.device_name.clone();
    let detector = args
        .detector
        .map(|path| BboxDetector::load(&path, DeviceChoice::Cpu))
        .transpose()?;
    let cancel = AtomicBool::new(false);
    let budget = 48;
    for line in BufReader::new(File::open(args.inputs)?).lines() {
        let input: Input = serde_json::from_str(&line?)?;
        let start = Instant::now();
        let result = with_autorelease_pool(|| {
            let image = open_screenshot(&input.image)?;
            let request = LocateRequest {
                state: "",
                instruction: &input.instruction,
                image: &image,
                verify: Verify::Shortlist,
            };
            match args.source {
                Source::Bbox => locate_with_detector(
                    &mut backend,
                    &request,
                    &cancel,
                    budget,
                    detector.as_ref().context("bbox checkpoint")?,
                ),
                Source::Tile => {
                    locate_with(&mut backend, &request, &cancel, Strategy::Tile, budget)
                }
                Source::Screen => {
                    locate_with(&mut backend, &request, &cancel, Strategy::Screen, budget)
                }
            }
        });
        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.;
        let mut row = json!({
            "id": input.id,
            "checkpoint": fingerprint,
            "detector": detector.as_ref().map(BboxDetector::fingerprint),
            "device": device,
            "elapsed_ms": elapsed_ms,
        });
        match result {
            Ok(found) => {
                row["prediction"] = serde_json::to_value(&found)?;
                row["candidates"] = serde_json::to_value(&found.trace)?;
                row["gate_reason"] = json!(found.doubt());
                // Match cu_locate's diagnostic-only policy for non-default strategies.
                row["act"] = json!(matches!(args.source, Source::Tile) && found.doubt().is_none());
            }
            Err(error) => {
                row["error"] = json!(format!("{error:#}"));
                row["act"] = json!(false);
            }
        }
        println!("{row}");
    }
    Ok(())
}
