//! Sealed detector predictions. The input schema accepts only an ID and an image.
use anyhow::{ensure, Context, Result};
use clap::Parser;
use serde::Deserialize;
use serde_json::json;
use sicu_core::screen::open_screenshot;
use sicu_engine::{sha256_file, DeviceChoice};
use sicu_mcp::locate::BboxDetector;
use std::{
    collections::HashSet,
    fs::File,
    io::{BufRead, BufReader, Write},
    path::PathBuf,
    time::Instant,
};

#[derive(Parser)]
struct Args {
    #[arg(long)]
    checkpoint: PathBuf,
    #[arg(long)]
    inputs: PathBuf,
    #[arg(long)]
    output: PathBuf,
    #[arg(long, default_value = "auto")]
    device: String,
    #[arg(long)]
    tiled: Option<bool>,
    /// Include detector memory measurements in the sealed rows.
    #[arg(long)]
    measure_memory: bool,
    /// Export all unrounded YOLOX candidates before NMS for offline scoring.
    #[arg(long, requires = "tiled")]
    decoded: bool,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    id: String,
    image: PathBuf,
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(!args.output.exists(), "output already exists");
    let choice = DeviceChoice::from_str_name(&args.device)?;
    let detector = BboxDetector::load(&args.checkpoint, choice)?;
    if args.measure_memory {
        ensure!(
            args.device != "metal" || detector.device_name() == "metal",
            "Metal measurement requires Metal"
        );
    }
    let mut ids = HashSet::new();
    let mut stage =
        tempfile::NamedTempFile::new_in(args.output.parent().context("output directory")?)?;
    for line in BufReader::new(File::open(&args.inputs)?).lines() {
        let input: Input = serde_json::from_str(&line?)?;
        ensure!(ids.insert(input.id.clone()), "duplicate ID");
        let image = open_screenshot(&input.image)?;
        let start = Instant::now();
        let boxes = if args.decoded {
            detector.decoded_yolox_candidates(&image, args.tiled.context("YOLOX tiling mode")?)
        } else {
            detector.detect_with_tiles(&image, 48, args.tiled)
        };
        let elapsed = start.elapsed().as_secs_f64() * 1000.;
        let (boxes, error) = match boxes {
            Ok(boxes) => (boxes, None),
            Err(error) if args.measure_memory => (Vec::new(), Some(error.to_string())),
            Err(error) => return Err(error),
        };
        let mut row = json!({"id":input.id,"image_sha256":sha256_file(&input.image)?,"checkpoint":detector.fingerprint(),"boxes":boxes,"detector_ms":elapsed,"rss_bytes":sicu_core::peak_rss_bytes()});
        if args.measure_memory {
            row["error"] = json!(error);
            row["device"] = json!(detector.device_name());
            row["device_allocated_bytes"] = json!(detector.device_allocated_bytes());
        }
        writeln!(stage, "{row}")?;
    }
    ensure!(!ids.is_empty(), "empty input");
    stage.as_file().sync_all()?;
    stage.persist_noclobber(args.output)?;
    Ok(())
}
