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
    locate::{
        bbox_anchors, locate_fixed, locate_with_detector, locate_with_ocr, recognize, BboxDetector,
        LocateRequest, Strategy,
    },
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
    Order,
    Coordinates,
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
    let controlled = matches!(args.source, Source::Order | Source::Coordinates);
    let reference = if controlled {
        Some(sicu_engine::screen_bbox::ScreenBbox::load(
            args.detector
                .as_ref()
                .context("anchor checkpoint required")?,
            &DeviceChoice::Cpu.select()?.device,
        )?)
    } else {
        None
    };
    let detector = args
        .detector
        .map(|path| BboxDetector::load(&path, DeviceChoice::Cpu))
        .transpose()?;
    let cancel = AtomicBool::new(false);
    let budget = 48;
    for line in BufReader::new(File::open(args.inputs)?).lines() {
        let input: Input = serde_json::from_str(&line?)?;
        let calls_before = backend.decision_calls();
        let mut ocr_calls = 0;
        let start = Instant::now();
        let mut size = [0, 0];
        let result = with_autorelease_pool(|| {
            let image = open_screenshot(&input.image)?;
            size = [image.width(), image.height()];
            let request = LocateRequest {
                state: "",
                instruction: &input.instruction,
                image: &image,
                verify: Verify::Shortlist,
            };
            match args.source {
                Source::Order | Source::Coordinates => {
                    let trace = reference
                        .as_ref()
                        .context("reference checkpoint")?
                        .trace(&image, &bbox_anchors(&image))?;
                    let mut retained = trace
                        .into_iter()
                        .filter(|row| row.valid && row.suppressed_by.is_none())
                        .take(budget)
                        .collect::<Vec<_>>();
                    if matches!(args.source, Source::Order) {
                        retained.sort_by_key(|r| r.anchor_id);
                    }
                    let candidates = retained
                        .into_iter()
                        .map(|row| {
                            let bbox = if matches!(args.source, Source::Coordinates) {
                                let b = row.original;
                                [b.x1, b.y1, b.x2, b.y2].map(|v| (1000. * v).round())
                            } else {
                                row.rounded
                            };
                            sicu_engine::screen_bbox::Detection {
                                bbox,
                                confidence: row.confidence,
                            }
                        })
                        .collect();
                    locate_fixed(
                        &mut backend,
                        &request,
                        &cancel,
                        "anchor_control",
                        candidates,
                    )
                }
                Source::Bbox => locate_with_detector(
                    &mut backend,
                    &request,
                    &cancel,
                    budget,
                    detector.as_ref().context("bbox checkpoint")?,
                ),
                Source::Tile | Source::Screen => {
                    let strategy = if matches!(args.source, Source::Tile) {
                        Strategy::Tile
                    } else {
                        Strategy::Screen
                    };
                    locate_with_ocr(
                        &mut backend,
                        &request,
                        &cancel,
                        strategy,
                        budget,
                        "eng11",
                        |frame| {
                            ocr_calls += 1;
                            recognize(frame)
                        },
                    )
                }
            }
        });
        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.;
        let mut row = json!({
            "id": input.id,
            "rss_bytes":sicu_core::peak_rss_bytes(),
            "checkpoint": fingerprint,
            "detector": detector.as_ref().map(BboxDetector::fingerprint),
            "device": device,
            "elapsed_ms": elapsed_ms,
            "model_calls": backend.decision_calls() - calls_before,
            "ocr_calls": ocr_calls,
        });
        match result {
            Ok(found) => {
                let point = sicu_core::gui::desktop_point(
                    [0., 0., size[0] as f64, size[1] as f64],
                    found.point,
                )
                .context("invalid production click")?;
                row["click_px"] = json!(point.map(|v| v.round() as u32));
                row["before_verification"] = json!(found.before_verification);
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
