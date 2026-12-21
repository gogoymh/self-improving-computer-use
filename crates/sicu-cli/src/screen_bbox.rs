use anyhow::{ensure, Context, Result};
use clap::{Args, Subcommand, ValueEnum};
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
    locate::{bbox_anchor_groups, bbox_anchors, locate_with_detector, BboxDetector, LocateRequest},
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

#[derive(Args)]
struct TrainingOptions {
    /// Number of screen exposures per gradient update (one screen in memory).
    #[arg(long, visible_alias = "batch-size", default_value_t = 8)]
    accumulation: usize,
    #[arg(long)]
    no_augmentation: bool,
    #[arg(long)]
    augmentation_seed: Option<u64>,
    #[arg(long)]
    no_scale: bool,
    #[arg(long)]
    no_crop: bool,
    #[arg(long)]
    no_translate: bool,
    #[arg(long)]
    no_brightness: bool,
    #[arg(long)]
    no_contrast: bool,
    /// Training long-edge sizes, each a multiple of 16.
    #[arg(long, value_delimiter = ',')]
    resolutions: Vec<u32>,
}
impl TrainingOptions {
    fn augmentation(&self, seed: u64) -> Result<sicu_engine::bbox_augmentation::Augmentation> {
        ensure!(
            self.accumulation > 0
                && self
                    .resolutions
                    .iter()
                    .all(|n| (16..=2048).contains(n) && n % 16 == 0),
            "invalid batch or resolution"
        );
        Ok(sicu_engine::bbox_augmentation::Augmentation {
            enabled: !self.no_augmentation,
            seed: self.augmentation_seed.unwrap_or(seed),
            scale: !self.no_scale,
            crop: !self.no_crop,
            translate: !self.no_translate,
            brightness: !self.no_brightness,
            contrast: !self.no_contrast,
            resolutions: self.resolutions.clone(),
        })
    }
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum YoloxActivationArg {
    SquaredRelu,
    Silu,
}

impl From<YoloxActivationArg> for sicu_engine::yolox::Activation {
    fn from(value: YoloxActivationArg) -> Self {
        match value {
            YoloxActivationArg::SquaredRelu => Self::SquaredRelu,
            YoloxActivationArg::Silu => Self::Silu,
        }
    }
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
        #[command(flatten)]
        training: TrainingOptions,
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
    /// Save an initialized dense checkpoint for a specified seed.
    DenseInit {
        #[arg(long, conflicts_with = "compact")]
        wide: bool,
        #[arg(long)]
        compact: bool,
        #[arg(long)]
        seed: u64,
        #[arg(long)]
        output: PathBuf,
    },
    /// Initialize a five-channel YOLOX UI detector by retaining the shared weights.
    YoloxUiInit {
        #[arg(long)]
        source: Option<PathBuf>,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long)]
        output: PathBuf,
    },
    /// Train the multiscale detector, saving weights and optimizer state together.
    #[command(alias = "experiment-train")]
    DenseTrain {
        #[command(flatten)]
        training: TrainingOptions,
        #[arg(long)]
        schedule_exposures: Option<usize>,
        #[arg(long, conflicts_with = "anchor_checkpoint")]
        wide: bool,
        #[arg(long, conflicts_with_all=["wide","anchor_checkpoint"])]
        compact: bool,
        #[arg(long, default_value_t = 0)]
        warmup: usize,
        #[arg(long)]
        time_limit_seconds: Option<u64>,
        #[arg(long)]
        memory_mib: Option<u64>,
        #[arg(long)]
        order_seed: Option<u64>,
        #[arg(long)]
        preview: bool,
        #[arg(long)]
        anchor_checkpoint: Option<PathBuf>,
        /// Seeded one-class YOLOX-S initialization exported from the official model.
        #[arg(long, conflicts_with_all=["wide","compact","anchor_checkpoint"])]
        yolox_checkpoint: Option<PathBuf>,
        /// Activation function for YOLOX-S layers (`squared-relu` or `silu`, default `squared-relu`).
        #[arg(long, requires = "yolox_checkpoint", value_enum)]
        yolox_activation: Option<YoloxActivationArg>,
        /// Enable 2x2 mosaic on alternating inputs starting at this exposure cursor.
        #[arg(long, requires = "yolox_checkpoint")]
        mosaic_from: Option<usize>,
        /// Run one YOLOX forward/backward on the whole effective batch.
        #[arg(long, requires = "yolox_checkpoint")]
        concurrent_batch: bool,
        #[arg(long, requires = "yolox_checkpoint")]
        micro_batch: Option<usize>,
        #[arg(long, value_parser=["bf16","f32"], default_value="f32")]
        dtype: String,
        #[arg(long)]
        dataset: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long)]
        exposures: usize,
        #[arg(long, default_value_t = 17)]
        seed: u64,
        #[arg(long, default_value_t = 0.0003)]
        learning_rate: f64,
        #[arg(long, default_value = "auto")]
        device: String,
        #[arg(long)]
        resume: Option<PathBuf>,
    },
    /// Trace every anchor through rounding and suppression on an offline screen.
    Trace {
        #[arg(long, default_value = "auto")]
        device: String,
        #[arg(long)]
        checkpoint: PathBuf,
        #[arg(long)]
        image: PathBuf,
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
        #[arg(long)]
        tiled: Option<bool>,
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

fn training_device(name: &str, dense: bool) -> Result<sicu_engine::runtime::DeviceSelection> {
    let choice = DeviceChoice::from_str_name(name)?;
    if cfg!(all(
        target_os = "macos",
        target_arch = "aarch64",
        not(feature = "metal")
    )) && matches!(choice, DeviceChoice::Auto | DeviceChoice::Metal)
    {
        anyhow::bail!("rebuild sicu-cli with --features metal to probe the Apple GPU");
    }
    if choice == DeviceChoice::Cuda && !cfg!(feature = "cuda") {
        anyhow::bail!("rebuild sicu-cli with --features cuda to probe the NVIDIA GPU");
    }
    sicu_engine::bbox_train::training_device(choice, dense)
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
            training,
            checkpoint,
            dataset,
            output,
            epochs,
            learning_rate,
            device,
        } => {
            ensure_new(&output)?;
            let data = Dataset::open(&dataset)?;
            let selected = training_device(&device, false)?;
            let base = ScreenBbox::load(&checkpoint, &selected.device)?;
            let augmentation = training.augmentation(17)?;
            let (trained, report) = base.fine_tune_configured(
                &data,
                epochs,
                learning_rate,
                training.accumulation,
                &augmentation,
                bbox_anchors,
            )?;
            trained.save_with_metadata(&output,Some(std::collections::HashMap::from([("training".into(),json!({"augmentation":augmentation,"report":report,"device":selected.name,"device_reason":selected.reason}).to_string())])))?;
            println!(
                "{}",
                json!({
                    "train": report,"augmentation":augmentation,"device_reason":selected.reason,
                    "base_checkpoint": sha256_file(&checkpoint)?,
                    "checkpoint": sha256_file(&output)?,
                    "dataset_sha256": sha256_file(&dataset)?,
                    "device": selected.name,
                    "learning_rate": learning_rate,
                })
            );
        }
        Command::DenseInit {
            seed,
            output,
            wide,
            compact,
        } => {
            ensure_new(&output)?;
            let device = DeviceChoice::Cpu.select()?.device;
            let model = if compact {
                sicu_engine::dense_bbox::DenseBBox::compact(&device, seed)?
            } else {
                sicu_engine::dense_bbox::DenseBBox::with_capacity(&device, seed, wide)?
            };
            model.save(&output)?;
            println!(
                "{}",
                json!({"seed":seed,"checkpoint":sha256_file(&output)?})
            );
        }
        Command::YoloxUiInit {
            source,
            seed,
            output,
        } => {
            use sicu_engine::yolox::{Activation, YoloxS};
            ensure_new(&output)?;
            let device = &DeviceChoice::Cpu.select()?.device;
            let model = match source {
                Some(path) => YoloxS::load(&path, device)?,
                None => YoloxS::seeded(device, seed, Activation::SquaredRelu)?,
            };
            model.into_ui_v2()?.save(&output)?;
        }
        Command::DenseTrain {
            training,
            wide,
            compact,
            schedule_exposures,
            warmup,
            time_limit_seconds,
            memory_mib,
            order_seed,
            preview,
            anchor_checkpoint,
            yolox_checkpoint,
            yolox_activation,
            mosaic_from,
            concurrent_batch,
            micro_batch,
            dtype,
            dataset,
            output,
            exposures,
            seed,
            learning_rate,
            device,
            resume,
        } => {
            use sicu_engine::bbox_train::{DetectorTrainer, Parameters};
            ensure_new(&output)?;
            ensure!(
                learning_rate.is_finite() && learning_rate > 0.,
                "invalid learning rate"
            );
            let selected = training_device(&device, anchor_checkpoint.is_none())?;
            let data = Dataset::open(&dataset)?;
            let accumulation = training.accumulation;
            let augmentation = training.augmentation(seed)?;
            let mut config = json!({"version":1,"dataset":sha256_file(&dataset)?,"seed":seed,
                "learning_rate":learning_rate,"device":selected.name,"dtype":"F32","effective_batch":1});
            ensure!(exposures > 0, "target must be positive");
            ensure!(
                schedule_exposures.is_none_or(|total| total >= exposures && warmup < total),
                "invalid learning-rate schedule"
            );
            let order_seed = order_seed.unwrap_or(seed);
            config["augmentation"] = serde_json::to_value(&augmentation)?;
            let width = micro_batch.unwrap_or(if concurrent_batch { accumulation } else { 1 });
            ensure!(
                (1..=accumulation).contains(&width),
                "micro-batch must be between 1 and accumulation"
            );
            let mut bf16 = false;
            if dtype == "bf16" {
                ensure!(yolox_checkpoint.is_some(), "BF16 requires YOLOX-S");
                match sicu_engine::yolox::YoloxS::probe_bf16(&selected.device) {
                    Ok(()) => {
                        bf16 = true;
                        config["dtype"] = "BF16".into();
                        config["dtype_reason"] =
                            "BF16 convolution forward and backward probe passed".into();
                    }
                    Err(error) => {
                        let reason = format!("BF16 convolution probe failed: {error:#}");
                        eprintln!("{reason}. Using F32.");
                        config["dtype_reason"] = reason.into();
                    }
                }
            }
            config["concurrent_images"] = width.into();
            config["device_reason"] = selected.reason.into();
            config["threads"] = sicu_engine::threads::current().into();
            config["order_seed"] = order_seed.into();
            config["effective_batch"] = accumulation.into();
            config["schedule_exposures"] = schedule_exposures.into();
            config["warmup"] = warmup.into();
            config["memory_mib"] = memory_mib.into();
            config["image_fingerprint"] = data.image_fingerprint()?.into();
            if let Some(path) = &anchor_checkpoint {
                config["initial_anchor_sha256"] = sha256_file(path)?.into();
            }
            if compact {
                config["architecture"] = "dense_v2_compact".into();
            }
            if wide {
                config["architecture"] = "dense_v2".into();
            }
            use sicu_engine::yolox::{SIGNATURE_UI_V2, UI_V2_ARCHITECTURE};
            let ui_v2 = match &yolox_checkpoint {
                Some(path) => {
                    sicu_engine::tensor_file::TensorFile::open(path)?.contains(SIGNATURE_UI_V2)
                }
                None => false,
            };
            let yolox_act = yolox_activation
                .map(sicu_engine::yolox::Activation::from)
                .unwrap_or_default();
            ensure!(
                !ui_v2 || yolox_act == sicu_engine::yolox::Activation::SquaredRelu,
                "YOLOX UI v2 requires squared-relu"
            );
            let yolox_arch = if ui_v2 {
                UI_V2_ARCHITECTURE
            } else {
                yolox_act.architecture()
            };
            if let Some(path) = &yolox_checkpoint {
                config["architecture"] = yolox_arch.into();
                config["activation"] = yolox_act.as_str().into();
                config["initial_yolox_sha256"] = sha256_file(path)?.into();
            }
            if let Some(start) = mosaic_from {
                ensure!(
                    augmentation.enabled && data.len() >= 4,
                    "mosaic requires augmentation and four training screens"
                );
                config["mosaic_from"] = start.into();
            }
            let model_kind = if ui_v2 {
                "yolox-s-ui-v2"
            } else if yolox_checkpoint.is_some() {
                yolox_act.model_kind()
            } else if anchor_checkpoint.is_some() {
                "screen-bbox-v1"
            } else if compact {
                "dense-bbox-v2-compact"
            } else if wide {
                "dense-bbox-v2"
            } else {
                "dense-bbox-v1"
            };
            if preview {
                println!(
                    "{}",
                    json!({"config":config,"screens":data.len(),"planned_exposures":exposures})
                );
                return Ok(());
            }
            let (mut model, mut optimizer, start, logged_through, mut valid_samples, mut updates) =
                if let Some(dir) = resume {
                    ensure!(
                        std::fs::read_to_string(dir.join("state.sha256"))?.trim()
                            == sha256_file(&dir.join("state.json"))?,
                        "invalid resume metadata digest"
                    );
                    let mut state: Value =
                        serde_json::from_reader(File::open(dir.join("state.json"))?)?;
                    // WCD-90 checkpoints stored only the update count. At batch one,
                    // every eligible exposure corresponds to exactly one update.
                    if state["config"].get("augmentation").is_none()
                        && !augmentation.enabled
                        && accumulation == 1
                    {
                        for field in ["augmentation", "device_reason", "concurrent_images"] {
                            state["config"][field] = config[field].clone();
                        }
                        state["valid_samples"] = state["updates"].clone();
                    }
                    // Allow a newly requested phase only at the exact saved optimizer boundary.
                    if let Some(cursor) = mosaic_from {
                        if state["config"].get("mosaic_from").is_none()
                            && state["exposures"].as_u64() == Some(cursor as u64)
                            && cursor % accumulation == 0
                        {
                            state["config"]["mosaic_from"] = cursor.into();
                        }
                    }
                    if concurrent_batch
                        && micro_batch.is_none()
                        && state["config"]["concurrent_images"] == 1
                        && state["exposures"]
                            .as_u64()
                            .is_some_and(|n| n % accumulation as u64 == 0)
                    {
                        state["config"]["concurrent_images"] = accumulation.into();
                    }
                    if yolox_checkpoint.is_some() {
                        if state["config"].get("activation").is_none()
                            && state["config"]["architecture"] == "yolox_s_v1"
                            && state["model_kind"] == "yolox-s-v1"
                        {
                            state["config"]["activation"] = "silu".into();
                        }
                        let saved_act = state
                            .get("activation")
                            .or_else(|| state["config"].get("activation"))
                            .and_then(Value::as_str);
                        if let Some(saved) = saved_act {
                            ensure!(
                                saved == yolox_act.as_str(),
                                "resume activation mismatch: checkpoint uses {saved}, requested {}",
                                yolox_act.as_str()
                            );
                        }
                        ensure!(
                            state["model_kind"] == model_kind
                                && state["config"]["architecture"] == yolox_arch,
                            "resume activation mismatch: checkpoint model_kind={}, architecture={}, requested {}",
                            state["model_kind"],
                            state["config"]["architecture"],
                            yolox_act.as_str()
                        );
                    }
                    ensure!(state["config"] == config, "resume configuration mismatch");
                    for (key, file) in [
                        ("weights", "model.safetensors"),
                        ("optimizer", "optimizer.safetensors"),
                    ] {
                        ensure!(
                            state[key] == sha256_file(&dir.join(file))?,
                            "invalid checkpoint digest"
                        );
                    }
                    let model = DetectorTrainer::load(
                        &dir.join("model.safetensors"),
                        &selected.device,
                        anchor_checkpoint.is_some(),
                    )?;
                    if yolox_checkpoint.is_some() {
                        let DetectorTrainer::YoloxS(loaded) = &model else {
                            anyhow::bail!("resume checkpoint is not a YOLOX-S model");
                        };
                        ensure!(
                            loaded.activation() == yolox_act && loaded.is_ui_v2() == ui_v2,
                            "resume activation mismatch: checkpoint weights use {}, requested {}",
                            loaded.activation().as_str(),
                            yolox_act.as_str()
                        );
                    }
                    let optimizer = model.load_optimizer(&dir.join("optimizer.safetensors"))?;
                    let start = state["exposures"].as_u64().context("missing cursor")? as usize;
                    let updates = state["updates"].as_u64().context("missing updates")? as usize;
                    ensure!(
                        updates <= start && optimizer.steps() == updates as u64,
                        "invalid checkpoint cursor or optimizer steps"
                    );
                    if state.get("next_sample").is_some() {
                        let epoch = start / data.len();
                        let position = start % data.len();
                        let order =
                            sicu_engine::bbox_train::epoch_order(order_seed, epoch, data.len());
                        ensure!(
                            state["model_kind"] == model_kind
                                && state["epoch"] == epoch
                                && state["position"] == position
                                && state["next_sample"] == order[position],
                            "checkpoint order cursor is inconsistent"
                        );
                    }
                    if start % accumulation != 0 {
                        let base = start - start % accumulation;
                        let weight = dir.join("tail-base.safetensors");
                        let moments = dir.join("tail-optimizer.safetensors");
                        ensure!(
                            state["tail_weights"] == sha256_file(&weight)?
                                && state["tail_optimizer"] == sha256_file(&moments)?,
                            "invalid partial batch checkpoint"
                        );
                        let model = DetectorTrainer::load(
                            &weight,
                            &selected.device,
                            anchor_checkpoint.is_some(),
                        )?;
                        if yolox_checkpoint.is_some() {
                            let DetectorTrainer::YoloxS(loaded) = &model else {
                                anyhow::bail!("partial batch checkpoint is not a YOLOX-S model");
                            };
                            ensure!(
                                loaded.activation() == yolox_act && loaded.is_ui_v2() == ui_v2,
                                "resume activation mismatch in partial batch checkpoint"
                            );
                        }
                        let optimizer = model.load_optimizer(&moments)?;
                        let updates = optimizer.steps() as usize;
                        (
                            model,
                            optimizer,
                            base,
                            start,
                            state["tail_valid"]
                                .as_u64()
                                .context("missing partial batch count")?
                                as usize,
                            updates,
                        )
                    } else {
                        (
                            model,
                            optimizer,
                            start,
                            start,
                            state["valid_samples"]
                                .as_u64()
                                .context("missing valid samples")?
                                as usize,
                            updates,
                        )
                    }
                } else {
                    let model = if let Some(path) = &yolox_checkpoint {
                        DetectorTrainer::YoloxS(
                            sicu_engine::yolox::YoloxS::load(path, &selected.device)?
                                .with_activation(yolox_act),
                        )
                    } else if compact {
                        DetectorTrainer::Dense(sicu_engine::dense_bbox::DenseBBox::compact(
                            &selected.device,
                            seed,
                        )?)
                    } else if wide {
                        DetectorTrainer::Dense(sicu_engine::dense_bbox::DenseBBox::with_capacity(
                            &selected.device,
                            seed,
                            true,
                        )?)
                    } else {
                        DetectorTrainer::initialize(
                            &selected.device,
                            seed,
                            anchor_checkpoint.as_deref(),
                        )?
                    };
                    let optimizer = model.optimizer()?;
                    (model, optimizer, 0, 0, 0, 0)
                };
            ensure!(
                logged_through < exposures,
                "target must exceed saved cursor"
            );
            let parent = output
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or(Path::new("."));
            let stage = tempfile::tempdir_in(parent)?;
            if let DetectorTrainer::YoloxS(yolox) = &mut model {
                yolox.set_training_bf16(bf16);
            }
            let mut log =
                std::io::BufWriter::new(File::create(stage.path().join("training.jsonl"))?);
            use std::io::Write;
            let mut order = Vec::new();
            let mut accumulated = sicu_engine::bbox_train::AccumulatedGradients::default();
            let clock = std::time::Instant::now();
            let mut cursor = start;
            let mut tail = None;
            let mut first = start;
            while first < exposures {
                let end = first
                    .saturating_add(width.min(accumulation - first % accumulation))
                    .min(exposures);
                // Save the state before a terminal partial batch. An extension can
                // replay its prefix and take the same update as uninterrupted training.
                if first % accumulation == 0 && exposures - first < accumulation {
                    let weights = stage.path().join("tail-base.safetensors");
                    let moments = stage.path().join("tail-optimizer.safetensors");
                    model.save(&weights)?;
                    model.save_optimizer(&optimizer, &moments)?;
                    tail = Some((
                        sha256_file(&weights)?,
                        sha256_file(&moments)?,
                        valid_samples,
                    ));
                }
                let mut indices = Vec::with_capacity(end - first);
                for step in first..end {
                    if order.is_empty() || step % data.len() == 0 {
                        order = sicu_engine::bbox_train::epoch_order(
                            order_seed,
                            step / data.len(),
                            data.len(),
                        );
                    }
                    indices.push(order[step % data.len()]);
                }
                let now = std::time::Instant::now();
                let lr = if let Some(total) = schedule_exposures {
                    let total = total.div_ceil(accumulation);
                    let warmup = warmup.div_ceil(accumulation);
                    if updates < warmup {
                        learning_rate * (updates + 1) as f64 / warmup as f64
                    } else {
                        let phase = (updates - warmup) as f64 / (total - warmup).max(1) as f64;
                        learning_rate * 0.5 * (1. + (std::f64::consts::PI * phase).cos())
                    }
                } else {
                    learning_rate
                };
                let boundary = end % accumulation == 0 || end == exposures;
                let (batch, norm) = with_autorelease_pool(|| -> Result<_> {
                    let samples = if ui_v2 || concurrent_batch || micro_batch.is_some() {
                        let DetectorTrainer::YoloxS(detector) = &model else {
                            anyhow::bail!("concurrent batch requires YOLOX-S")
                        };
                        data.yolox_batch_loss(
                            detector,
                            &indices,
                            first,
                            &augmentation,
                            mosaic_from,
                        )?
                    } else {
                        let index = indices[0];
                        let sample = if mosaic_from
                            .is_some_and(|start| first >= start && (first - start) % 2 == 0)
                        {
                            let DetectorTrainer::YoloxS(detector) = &model else {
                                anyhow::bail!("mosaic requires YOLOX-S")
                            };
                            let mosaic = data.mosaic(index, first, &augmentation)?;
                            (mosaic.loss(detector)?, Some(mosaic.sources))
                        } else {
                            (
                                model.training_loss(
                                    &data,
                                    index,
                                    augmentation.sample(first, index),
                                    bbox_anchors,
                                )?,
                                None,
                            )
                        };
                        vec![sample]
                    };
                    let mut totals = Vec::new();
                    let mut details = Vec::with_capacity(samples.len());
                    for (loss, sources) in samples {
                        let detail = if let Some(loss) = loss {
                            let value = loss.total.to_scalar::<f32>()?;
                            totals.push(loss.total);
                            Some((
                                value,
                                loss.classification,
                                loss.regression,
                                loss.positives,
                                loss.background,
                                loss.label_outcomes,
                            ))
                        } else {
                            None
                        };
                        details.push((detail, sources));
                    }
                    let norm = if width == accumulation && boundary {
                        model.update_batch(&totals, &mut optimizer, lr)?
                    } else {
                        accumulated.add_batch(&model, &totals)?;
                        if boundary {
                            accumulated.apply(&model, &mut optimizer, lr)?
                        } else {
                            None
                        }
                    };
                    Ok((details, norm))
                })?;
                let elapsed_ms = now.elapsed().as_secs_f64() * 1000.;
                let rss = sicu_core::current_rss_bytes();
                for (offset, (index, (details, mosaic_sources))) in
                    indices.into_iter().zip(batch).enumerate()
                {
                    let step = first + offset;
                    let norm = norm.filter(|_| step + 1 == end);
                    valid_samples += usize::from(details.is_some());
                    if step < logged_through {
                        continue;
                    }
                    updates += usize::from(norm.is_some());
                    let value = details.as_ref().map(|d| d.0);
                    let measurement = value.zip(norm);
                    cursor = step + 1;
                    writeln!(
                        log,
                        "{}",
                        json!({"exposure":step+1,"index":index,"mosaic_sources":mosaic_sources,"loss_gradient_norm":measurement,"loss":value,"gradient_norm":norm,"learning_rate":lr,"classification":details.as_ref().map(|d|d.1),"regression":details.as_ref().map(|d|d.2),
                    "positives":details.as_ref().map_or(0,|d|d.3),"background":details.as_ref().map_or(0,|d|d.4),
                    "optimizer_steps":updates,"label_outcomes":details.as_ref().map(|d|&d.5),"skip_reason":if details.is_none(){Some("no eligible supervision")}else{None},"rss_bytes":rss,"peak_rss_bytes":sicu_core::peak_rss_bytes(),"device_allocated_bytes":model.device_bytes(),"batch_inputs":end-first,"elapsed_ms":elapsed_ms/(end-first) as f64})
                    )?;
                }
                ensure!(
                    memory_mib.is_none_or(|m| rss <= m.saturating_mul(1048576)),
                    "training exceeded memory budget after exposure {cursor}"
                );
                if boundary
                    && time_limit_seconds.is_some_and(|limit| clock.elapsed().as_secs() >= limit)
                {
                    break;
                }
                first = end;
            }
            log.flush()?;
            let weights = stage.path().join("model.safetensors");
            let moments = stage.path().join("optimizer.safetensors");
            model.save(&weights)?;
            DetectorTrainer::load(&weights, &selected.device, anchor_checkpoint.is_some())?;
            model.save_optimizer(&optimizer, &moments)?;
            model.load_optimizer(&moments)?;
            let epoch = cursor / data.len();
            let position = cursor % data.len();
            let next_order = sicu_engine::bbox_train::epoch_order(order_seed, epoch, data.len());
            let mut state = json!({"valid_samples":valid_samples,"config":config,"exposures":cursor,"updates":updates,
                "model_kind":model_kind,"epoch":epoch,"position":position,"next_sample":next_order[position],
                "weights":sha256_file(&weights)?,"optimizer":sha256_file(&moments)?});
            if yolox_checkpoint.is_some() {
                state["activation"] = yolox_act.as_str().into();
            }
            if let Some((w, o, v)) = tail {
                state["tail_weights"] = w.into();
                state["tail_optimizer"] = o.into();
                state["tail_valid"] = v.into();
            }
            std::fs::write(
                stage.path().join("state.json"),
                serde_json::to_vec_pretty(&state)?,
            )?;
            std::fs::write(
                stage.path().join("state.sha256"),
                sha256_file(&stage.path().join("state.json"))?,
            )?;
            std::fs::rename(stage.path(), &output)?;
            println!("{}", state);
        }
        Command::Trace {
            checkpoint,
            image,
            device,
        } => {
            let device = DeviceChoice::from_str_name(&device)?.select()?.device;
            let detector = ScreenBbox::load(&checkpoint, &device)?;
            let frame = open_screenshot(&image)?;
            let (anchors, contours) = bbox_anchor_groups(&frame);
            let trace = detector.trace_grouped(&frame, &anchors, contours)?;
            let production = detector.detect_grouped(&frame, &anchors, contours, 48)?;
            println!(
                "{}",
                json!({"trace":trace,"production":production,"checkpoint":sha256_file(&checkpoint)?})
            );
        }
        Command::Predict {
            checkpoint,
            image,
            budget,
            device,
            tiled,
        } => {
            let image = open_screenshot(&image)?;
            let detector = BboxDetector::load(&checkpoint, DeviceChoice::from_str_name(&device)?)?;
            println!(
                "{}",
                json!({
                    "detector_checkpoint": detector.fingerprint(),
                    "candidates": detector.detect_with_tiles(&image, budget as usize, tiled)?,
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
