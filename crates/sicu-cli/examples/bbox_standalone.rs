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
    let detector =
        BboxDetector::load(&args.checkpoint, DeviceChoice::from_str_name(&args.device)?)?;
    let mut ids = HashSet::new();
    let mut stage =
        tempfile::NamedTempFile::new_in(args.output.parent().context("output directory")?)?;
    for line in BufReader::new(File::open(&args.inputs)?).lines() {
        let input: Input = serde_json::from_str(&line?)?;
        ensure!(ids.insert(input.id.clone()), "duplicate ID");
        let image = open_screenshot(&input.image)?;
        let start = Instant::now();
        let boxes = detector.detect(&image, 48)?;
        let elapsed = start.elapsed().as_secs_f64() * 1000.;
        writeln!(
            stage,
            "{}",
            json!({"id":input.id,"image_sha256":sha256_file(&input.image)?,"checkpoint":detector.fingerprint(),"boxes":boxes,"detector_ms":elapsed,"rss_bytes":sicu_core::peak_rss_bytes()})
        )?;
    }
    ensure!(!ids.is_empty(), "empty input");
    stage.as_file().sync_all()?;
    stage.persist_noclobber(args.output)?;
    Ok(())
}
