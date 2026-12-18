use anyhow::{ensure, Context, Result};
use clap::{Args, Subcommand};
use serde::Deserialize;
use serde_json::{json, Value};
use sicu_core::screen::open_screenshot;
use sicu_engine::{
    screen_bbox::{Dataset, ScreenBbox},
    sha256_file, with_autorelease_pool, DeviceChoice, EngineOptions, ImageProfile,
};
use sicu_mcp::{
    backend::{Backend, EngineBackend},
    decide::Verify,
    gate::Book,
    locate::{bbox_anchors, locate_with_detector, BboxDetector, LocateRequest},
};
use std::{
    fs::File,
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
    sync::atomic::AtomicBool,
};

#[derive(Args)]
pub struct ScreenBboxCommand {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Verify the file list, hashes and CPU weights of a local distribution package.
    VerifyPackage {
        #[arg(long)]
        package: PathBuf,
    },

    /// Initialize a checkpoint with the converted PP-OCRv6 stem and fresh box heads.
    Init {
        #[arg(long)]
        stem: PathBuf,
        #[arg(long)]
        output: PathBuf,
    },
    /// Fine-tune on images with approved box annotations.
    Train {
        #[arg(long)]
        checkpoint: PathBuf,
        #[arg(long)]
        dataset: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value_t = 4)]
        epochs: usize,
        #[arg(long, default_value_t = 0.0003)]
        learning_rate: f64,
        #[arg(long, default_value = "auto")]
        device: String,
    },
    /// Return candidate boxes and confidence scores for a screenshot.
    Predict {
        #[arg(long)]
        checkpoint: PathBuf,
        #[arg(long)]
        image: PathBuf,
        #[arg(long, default_value_t = 48, value_parser = clap::value_parser!(u32).range(1..=48))]
        budget: u32,
        #[arg(long, default_value = "cpu")]
        device: String,
    },
    /// Generate boxes and have the 2B model select a click point.
    Locate {
        #[arg(long)]
        checkpoint: PathBuf,
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long, requires = "instruction", required_unless_present = "inputs")]
        image: Option<PathBuf>,
        #[arg(long, requires = "image")]
        instruction: Option<String>,
        /// Blind JSONL with sample_id, image_path and instruction.
        #[arg(long, conflicts_with_all = ["image", "instruction"])]
        inputs: Option<PathBuf>,
        #[arg(long, default_value_t = 48, value_parser = clap::value_parser!(u32).range(2..=48))]
        budget: u32,
        #[arg(long, default_value = "auto")]
        device: String,
        #[arg(long, default_value = "cpu")]
        bbox_device: String,
    },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    sample_id: Option<String>,
    image_path: PathBuf,
    instruction: String,
}

fn locate(
    backend: &mut EngineBackend,
    detector: &BboxDetector,
    budget: usize,
    input: &Input,
) -> Result<Value> {
    with_autorelease_pool(|| {
        let image = open_screenshot(&input.image_path)?;
        let request = LocateRequest {
            state: "",
            instruction: &input.instruction,
            image: &image,
            verify: Verify::Shortlist,
        };
        let found =
            locate_with_detector(backend, &request, &AtomicBool::new(false), budget, detector)?;
        Ok(json!({
            "sample_id": input.sample_id,
            "checkpoint": backend.fingerprint()?,
            "detector_checkpoint": detector.fingerprint(),
            "device": backend.engine()?.device_name,
            "strategy": "bbox",
            "budget": budget,
            "result": found,
            "hold": found.doubt(),
            "candidates": found.trace,
            "act": false,
        }))
    })
}

fn ensure_new(path: &Path) -> Result<()> {
    ensure!(!path.exists(), "output already exists: {}", path.display());
    Ok(())
}

pub fn run(args: ScreenBboxCommand) -> Result<()> {
    match args.command {
        Command::VerifyPackage { package } => {
            let manifest = sicu_publish::manifest::verify_screen_bbox_package(&package)?;
            println!("{}", json!({"verified": true, "manifest": manifest}));
        }

        Command::Init { stem, output } => {
            ensure_new(&output)?;
            let model = ScreenBbox::initialize(&stem, &DeviceChoice::Cpu.select()?.device)?;
            model.save(&output)?;
            println!("{}", json!({"checkpoint": sha256_file(&output)?}));
        }
        Command::Train {
            checkpoint,
            dataset,
            output,
            epochs,
            learning_rate,
            device,
        } => {
            ensure_new(&output)?;
            let data = Dataset::open(&dataset)?;
            let selected = DeviceChoice::from_str_name(&device)?.select()?;
            let base = ScreenBbox::load(&checkpoint, &selected.device)?;
            let (trained, report) = base.fine_tune(&data, epochs, learning_rate, bbox_anchors)?;
            trained.save(&output)?;
            println!(
                "{}",
                json!({
                    "train": report,
                    "base_checkpoint": sha256_file(&checkpoint)?,
                    "checkpoint": sha256_file(&output)?,
                    "dataset_sha256": sha256_file(&dataset)?,
                    "device": selected.name,
                    "learning_rate": learning_rate,
                })
            );
        }
        Command::Predict {
            checkpoint,
            image,
            budget,
            device,
        } => {
            let image = open_screenshot(&image)?;
            let detector = BboxDetector::load(&checkpoint, DeviceChoice::from_str_name(&device)?)?;
            println!(
                "{}",
                json!({
                    "detector_checkpoint": detector.fingerprint(),
                    "candidates": detector.detect(&image, budget as usize)?,
                })
            );
        }
        Command::Locate {
            checkpoint,
            model_dir,
            image,
            instruction,
            inputs,
            budget,
            device,
            bbox_device,
        } => {
            let detector =
                BboxDetector::load(&checkpoint, DeviceChoice::from_str_name(&bbox_device)?)?;
            let mut backend = EngineBackend::new(
                Some(model_dir),
                EngineOptions {
                    device: DeviceChoice::from_str_name(&device)?,
                    image_profile: ImageProfile::FastCpu,
                    load_vision: true,
                },
                Book::load(None)?,
            );
            // Keep startup and checkpoint verification outside the per-image latency.
            backend.fingerprint()?;
            backend.engine()?;
            if let Some(path) = inputs {
                let lines = BufReader::new(File::open(path)?).lines();
                for (index, line) in lines.enumerate() {
                    let input: Input = serde_json::from_str(&line?)
                        .with_context(|| format!("invalid blind input on line {}", index + 1))?;
                    println!(
                        "{}",
                        locate(&mut backend, &detector, budget as usize, &input)?
                    );
                }
            } else {
                let input = Input {
                    sample_id: None,
                    image_path: image.context("--image is required")?,
                    instruction: instruction.context("--instruction is required")?,
                };
                println!(
                    "{}",
                    locate(&mut backend, &detector, budget as usize, &input)?
                );
            }
        }
    }
    Ok(())
}
