//! Layer LoRA: low-rank adapters on the attention, Gated DeltaNet and MLP projections of many text
//! layers, trained end to end through the backbone in pure Rust and merged into the weights.
//!
//! Training data is the `train` split only (the `fit` role of the split manifest). The gate-only
//! benchmarks (UI-Vision, VenusBench-GD, OmniAct) never contribute. Each sample gives, per epoch:
//!
//! - one decision example: the Set-of-Marks question of One pass or the Stage-1 question of the
//!   zoom procedures, alternating by epoch, with the loss on every option the harness counts as
//!   correct;
//! - yes/no zoom-verify examples, in the exact format of [`sicu_engine::verify::verify_question`]:
//!   the crop of a correct candidate (`yes`) and of a wrong visual candidate (`no`).
//!
//! - with `swapped_weight > 0`, the same prompts with the instruction of another sample of the same
//!   benchmark. There the original answer may not become more likely than the base model makes it
//!   ([`sicu_engine::Objective::NoRise`]), so the adapters cannot gain by learning which box looks
//!   like a target without reading the instruction. The base probabilities are computed once
//!   before the first step and cached on disk. Samples whose swapped instruction still points at
//!   the same answer are left out.
//!
//! The adapters of every epoch (and of `checkpoints_per_epoch` points within it) become `LowRankDelta` ops; the runner merges each through the
//! copy-on-write writer and NaN/Inf guard and selects on `val` through the gate.

use crate::ir::{TargetFile, WeightEditOp};
use crate::planner::{AttemptFailure, BudgetGuard, TuneMode};
use anyhow::{Context, Result};
use image::DynamicImage;
use serde::{Deserialize, Serialize};
use sicu_bench::{
    acceptable_options, build_zoom_verify_question, global_state, is_visual, load_benchmark_split,
    load_screenshot, prepare_sample_input,
};
use sicu_core::prompt::DecisionQuestion;
use sicu_core::som::render_single_candidate_crop;
use sicu_core::types::{BenchmarkId, DatasetSplit, EvalSample};
use sicu_engine::verify::{global_image, global_marks, global_options};
use sicu_engine::{
    DecisionEngine, EngineOptions, LoraConfig, LoraModel, Objective, OptimizerConfig,
};
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Settings of the layer-LoRA modes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayerLoraSettings {
    /// Decoder layers `[first, end)` with adapters; `None` uses the mode's range (all layers for
    /// `lora`, the last quarter for `lora_back`).
    pub layers: Option<(usize, usize)>,
    /// Projections with adapters ([`sicu_engine::LORA_MODULES`]).
    pub modules: Vec<String>,
    /// Weight of the zoom-verify loss next to the decision loss.
    pub verify_weight: f32,
    /// Wrong-candidate crops per sample and epoch.
    pub verify_negatives: usize,
    /// Train samples per benchmark (all when `None`; for smoke runs and tests).
    pub max_samples_per_benchmark: Option<usize>,
    /// Keep only samples whose role is `fit` in this split manifest, and refuse a train sample
    /// that is not.
    pub split_manifest: Option<PathBuf>,
    /// Tokens per chunk of the scan's backward pass.
    pub scan_chunk: usize,
    /// Share of the steps with a linearly rising learning rate.
    pub warmup_frac: f64,
    /// Write every checkpoint's adapters as a `wsp-edit-ir/1` recipe (`epoch-{n}.json`, or
    /// `epoch-{n}-step-{s}.json` within an epoch; applied with `sicu tune_apply`) here, so one the
    /// gate rejects can still be measured.
    #[serde(default)]
    pub save_epochs_dir: Option<PathBuf>,
    /// Weight of the swapped-instruction penalty next to the decision loss (0 disables it).
    #[serde(default)]
    pub swapped_weight: f32,
    /// File that keeps the base model's log-probabilities on the swapped prompts between runs.
    #[serde(default)]
    pub swapped_cache: Option<PathBuf>,
    /// Evenly spaced checkpoints per epoch, the last one at its end. Each is a val candidate.
    #[serde(default = "one")]
    pub checkpoints_per_epoch: usize,
    /// Stop after this many optimizer steps (short trial runs; the learning-rate schedule spans
    /// exactly these steps).
    #[serde(default)]
    pub max_steps: Option<usize>,
    /// Keep the state of the run here and continue from it when the same run is started again.
    /// Needs `save_epochs_dir`.
    #[serde(default)]
    pub resume_dir: Option<PathBuf>,
    /// Save the state and stop at this optimizer step, to continue later.
    #[serde(default)]
    pub pause_at: Option<usize>,
    /// AdamW or Muon with its settings. Its `lr` is replaced at every step by the schedule of the
    /// run's learning rate.
    #[serde(default)]
    pub optimizer: OptimizerConfig,
}

fn one() -> usize {
    1
}

impl Default for LayerLoraSettings {
    fn default() -> Self {
        Self {
            layers: None,
            modules: sicu_engine::LORA_MODULES
                .iter()
                .map(|m| m.to_string())
                .collect(),
            verify_weight: 1.0,
            verify_negatives: 1,
            max_samples_per_benchmark: None,
            split_manifest: None,
            scan_chunk: sicu_engine::gdn::DEFAULT_CHUNK,
            warmup_frac: 0.05,
            save_epochs_dir: None,
            swapped_weight: 0.0,
            swapped_cache: None,
            checkpoints_per_epoch: 1,
            max_steps: None,
            resume_dir: None,
            pause_at: None,
            optimizer: OptimizerConfig::default(),
        }
    }
}

/// One checkpoint of a layer-LoRA run: the end of an epoch, or a point within it. The counts and
/// means cover the examples of the epoch up to the checkpoint.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoraEpoch {
    pub epoch: usize,
    pub mean_loss: f64,
    pub decision_examples: usize,
    pub decision_accuracy_pct: f64,
    pub verify_examples: usize,
    pub verify_accuracy_pct: f64,
    /// Swapped-instruction prompts, and how many of them had an active penalty.
    #[serde(default)]
    pub swapped_examples: usize,
    #[serde(default)]
    pub swapped_active: usize,
    /// Mean penalty over the swapped prompts (log-probability above the base).
    #[serde(default)]
    pub swapped_mean_penalty: f64,
    pub steps: usize,
    /// True at the end of an epoch.
    #[serde(default = "yes")]
    pub epoch_end: bool,
    pub seconds: f64,
    /// The adapters after this epoch as low-rank deltas of the weights.
    #[serde(skip)]
    pub ops: Vec<WeightEditOp>,
}

fn yes() -> bool {
    true
}

impl LoraEpoch {
    /// `e{epoch}` at the end of an epoch, `e{epoch}-s{step}` within it.
    pub fn label(&self) -> String {
        if self.epoch_end {
            format!("e{}", self.epoch)
        } else {
            format!("e{}-s{}", self.epoch, self.steps)
        }
    }
}

/// What a layer-LoRA run did.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerLoraOutput {
    pub mode: TuneMode,
    pub layers: (usize, usize),
    pub rank: usize,
    pub alpha: f32,
    pub modules: Vec<String>,
    pub trainable_params: usize,
    pub adapters: usize,
    pub learning_rate: f64,
    /// The optimizer with every hyperparameter (`lr` is the base rate of the schedule).
    #[serde(default)]
    pub optimizer: OptimizerConfig,
    pub batch_size: usize,
    pub train_samples: usize,
    pub train_samples_per_benchmark: Vec<(BenchmarkId, usize)>,
    pub examples_per_epoch: usize,
    /// Swapped prompts of the first epoch, and samples without one because every instruction
    /// tried still pointed at their own answer.
    #[serde(default)]
    pub swapped_per_epoch: usize,
    #[serde(default)]
    pub swapped_excluded: usize,
    pub max_seq_len: usize,
    pub mean_seq_len: f64,
    pub device: String,
    pub dtype: String,
    pub seconds: f64,
    /// Peak of the process while training (physical footprint on macOS, RSS elsewhere).
    pub peak_bytes: u64,
    /// Planner estimate of the peak for this run's longest prompt, dtype, rank and layers.
    #[serde(default)]
    pub estimated_peak_bytes: u64,
    pub epochs: Vec<LoraEpoch>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Kind {
    Local,
    /// One-pass Set-of-Marks question.
    Single,
    /// Stage-1 question of the zoom procedures.
    Global,
    /// Yes/no question about one candidate crop.
    Verify {
        candidate: usize,
        yes: bool,
    },
    /// The prompt of `prompt` with the instruction of sample `donor`.
    Swapped {
        donor: usize,
        prompt: SwappedPrompt,
    },
}

/// Which prompt a swapped example changes.
#[derive(Debug, Clone, Copy, PartialEq)]
enum SwappedPrompt {
    Single,
    Global,
    /// The yes/no question about the crop of a correct candidate.
    Verify {
        candidate: usize,
    },
}

struct Sample {
    sample: EvalSample,
    base_dir: PathBuf,
}

/// Deterministic xorshift for shuffling and negative picks.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x2545_F491_4F6C_DD1D) | 1)
    }
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
    fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            v.swap(i, self.below(i + 1));
        }
    }
}

/// `(benchmark, sample_id)` of every `fit` sample in a split manifest.
fn fit_ids(manifest: &Path) -> Result<HashSet<(String, String)>> {
    let v: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(manifest)
            .with_context(|| format!("failed to read {}", manifest.display()))?,
    )?;
    let rows = v["tuning"]
        .as_array()
        .with_context(|| format!("{} has no tuning list", manifest.display()))?;
    Ok(rows
        .iter()
        .filter(|r| r["role"] == "fit")
        .filter_map(|r| {
            Some((
                r["benchmark"].as_str()?.to_string(),
                r["sample_id"].as_str()?.to_string(),
            ))
        })
        .collect())
}

fn load_train_samples(
    data_root: &Path,
    benchmarks: &[BenchmarkId],
    seed: u64,
    settings: &LayerLoraSettings,
) -> Result<(Vec<Sample>, Vec<(BenchmarkId, usize)>)> {
    let fit = settings
        .split_manifest
        .as_deref()
        .map(fit_ids)
        .transpose()?;
    let mut out = Vec::new();
    let mut counts = Vec::new();
    for &id in benchmarks {
        if BenchmarkId::HOLDOUT.contains(&id) {
            tracing::info!(
                "lora: {} is a gate-only benchmark; it is never trained on",
                id.display_name()
            );
            continue;
        }
        let ds = match load_benchmark_split(
            data_root,
            id,
            seed,
            Some(DatasetSplit::Train),
            settings.max_samples_per_benchmark,
        ) {
            Ok(ds) => ds,
            Err(e) => {
                tracing::warn!("lora: no train data for {}: {e:#}", id.display_name());
                continue;
            }
        };
        let mut n = 0;
        for s in ds.samples {
            if let Some(fit) = &fit {
                let key = (format!("{:?}", s.benchmark), s.sample_id.clone());
                anyhow::ensure!(
                    fit.contains(&key),
                    "train sample {} of {} is not a fit sample of the split manifest",
                    s.sample_id,
                    id.display_name()
                );
            }
            if s.candidates.is_empty() || s.ground_truth_index >= s.candidates.len() {
                continue;
            }
            n += 1;
            out.push(Sample {
                sample: s,
                base_dir: ds.base_dir.clone(),
            });
        }
        tracing::info!("lora: {} train samples of {}", n, id.display_name());
        counts.push((id, n));
    }
    anyhow::ensure!(!out.is_empty(), "no train samples to fine-tune on");
    Ok((out, counts))
}

/// True when the sample's screenshot file exists (a verify example needs it).
fn has_screenshot(s: &Sample) -> bool {
    s.sample
        .image_path
        .as_ref()
        .is_some_and(|rel| s.base_dir.join(rel).is_file())
}

fn normalized(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

/// A label that says what the element is, not only its number ("UI element 3").
fn telling_label(label: &str) -> Option<String> {
    let label = normalized(label);
    let rest = label.strip_prefix("ui element").unwrap_or(&label);
    (!rest.trim().is_empty() && !rest.trim().chars().all(|c| c.is_ascii_digit())).then_some(label)
}

/// Whether the instruction of `donor` could still ask for the answer of `sample`: the same
/// instruction, the same named element, or the same place on the same screenshot. A sample whose
/// own answer is "none of these" keeps it under any foreign instruction.
fn points_to_same_answer(sample: &EvalSample, donor: &EvalSample) -> bool {
    if normalized(&sample.instruction) == normalized(&donor.instruction) {
        return true;
    }
    let answers = acceptable_options(sample);
    let answers: Vec<_> = answers.iter().map(|&i| &sample.candidates[i]).collect();
    if answers.iter().any(|c| !is_visual(c)) {
        return true;
    }
    let Some(target) = donor.candidates.get(donor.ground_truth_index) else {
        return false;
    };
    let named = telling_label(&target.label);
    if named.is_some() && answers.iter().any(|c| telling_label(&c.label) == named) {
        return true;
    }
    let target_box = donor.target_bbox.unwrap_or(target.bbox);
    sample.image_path.is_some()
        && sample.image_path == donor.image_path
        && answers.iter().any(|c| {
            c.bbox.contains_point(target_box.center())
                || target_box.contains_point(c.bbox.center())
                || c.bbox.iou(target_box) > 0.0
        })
}

/// Foreign instructions tried for one sample before it is left out.
const DONOR_TRIES: usize = 32;

/// A random sample of the same benchmark whose instruction does not point at the answer of
/// `samples[i]`.
fn pick_donor(samples: &[Sample], i: usize, peers: &[usize], rng: &mut Rng) -> Option<usize> {
    (0..DONOR_TRIES)
        .map(|_| peers[rng.below(peers.len())])
        .find(|&d| d != i && !points_to_same_answer(&samples[i].sample, &samples[d].sample))
}

/// The question, its image, the options that count as correct, and the option count.
fn build_example(
    samples: &[Sample],
    i: usize,
    kind: Kind,
    codes: &[String],
    use_som: bool,
) -> Result<Option<(DecisionQuestion, Option<DynamicImage>, Vec<usize>, usize)>> {
    let s = &samples[i];
    if let Kind::Swapped { donor, prompt } = kind {
        let mut sample = s.sample.clone();
        sample.instruction = samples[donor].sample.instruction.clone();
        let swapped = [Sample {
            sample,
            base_dir: s.base_dir.clone(),
        }];
        let kind = match prompt {
            SwappedPrompt::Single => Kind::Single,
            SwappedPrompt::Global => Kind::Global,
            SwappedPrompt::Verify { candidate } => Kind::Verify {
                candidate,
                yes: true,
            },
        };
        return build_example(&swapped, 0, kind, codes, use_som);
    }
    let sample = &s.sample;
    let mut labels = acceptable_options(sample);
    if labels.is_empty() {
        labels.push(sample.ground_truth_index);
    }
    let k = sample.candidates.len();
    Ok(Some(match kind {
        Kind::Local => unreachable!("local questions are built directly"),
        Kind::Single => {
            let (q, img) = prepare_sample_input(sample, &s.base_dir, codes, use_som, true)?;
            (q, img, labels, k)
        }
        Kind::Global => {
            // Exactly the Stage-1 question of `verify_decide`.
            let q = DecisionQuestion {
                state: global_state(sample),
                instructions: sample.instruction.clone(),
                options: global_options(&sample.candidates),
            };
            let raw = load_screenshot(sample, &s.base_dir)?;
            let marks = global_marks(&sample.candidates, codes);
            let img = raw.as_ref().map(|r| global_image(r, &marks));
            (q, img, labels, k)
        }
        Kind::Verify { candidate, yes } => {
            let Some(raw) = load_screenshot(sample, &s.base_dir)? else {
                return Ok(None);
            };
            let crop = render_single_candidate_crop(&raw, sample.candidates[candidate].bbox);
            let q = build_zoom_verify_question(sample, candidate);
            // Option 0 is "yes", option 1 is "no".
            (q, Some(crop), vec![usize::from(!yes)], 2)
        }
        Kind::Swapped { .. } => unreachable!("handled above"),
    }))
}

/// The examples of one epoch, shuffled.
fn epoch_plan(
    samples: &[Sample],
    epoch: usize,
    negatives: usize,
    rng: &mut Rng,
) -> Vec<(usize, Kind)> {
    let mut plan = Vec::with_capacity(samples.len() * (2 + negatives));
    for (i, s) in samples.iter().enumerate() {
        let sample = &s.sample;
        plan.push((
            i,
            if (i + epoch) % 2 == 0 {
                Kind::Single
            } else {
                Kind::Global
            },
        ));
        if sample.image_path.is_none() {
            continue;
        }
        let good: Vec<usize> = acceptable_options(sample)
            .into_iter()
            .filter(|&c| is_visual(&sample.candidates[c]))
            .collect();
        let bad: Vec<usize> = (0..sample.candidates.len())
            .filter(|c| !good.contains(c) && *c != sample.ground_truth_index)
            .filter(|&c| is_visual(&sample.candidates[c]))
            .collect();
        if let Some(&c) = good.get(rng.below(good.len())).filter(|_| !good.is_empty()) {
            plan.push((
                i,
                Kind::Verify {
                    candidate: c,
                    yes: true,
                },
            ));
        }
        for _ in 0..negatives.min(bad.len()) {
            let c = bad[rng.below(bad.len())];
            plan.push((
                i,
                Kind::Verify {
                    candidate: c,
                    yes: false,
                },
            ));
        }
    }
    rng.shuffle(&mut plan);
    plan
}

/// Swapped prompts for an epoch's plan: for every decision example the same prompt, and for every
/// correct crop the same yes/no question, with a foreign instruction. Returns how many samples
/// found none. The other examples keep their order, so a run without the penalty is unchanged.
fn add_swapped(samples: &[Sample], plan: &mut Vec<(usize, Kind)>, rng: &mut Rng) -> usize {
    let mut peers: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (i, s) in samples.iter().enumerate() {
        let id = s.sample.benchmark.slug().to_string();
        peers.entry(id).or_default().push(i);
    }
    let mut donors: BTreeMap<usize, Option<usize>> = BTreeMap::new();
    let mut out = Vec::with_capacity(plan.len() * 2);
    for &(i, kind) in plan.iter() {
        out.push((i, kind));
        let prompt = match kind {
            Kind::Single => SwappedPrompt::Single,
            Kind::Global => SwappedPrompt::Global,
            Kind::Verify {
                candidate,
                yes: true,
            } => SwappedPrompt::Verify { candidate },
            _ => continue,
        };
        let donor = *donors.entry(i).or_insert_with(|| {
            let peers = &peers[samples[i].sample.benchmark.slug()];
            pick_donor(samples, i, peers, rng)
        });
        if let Some(donor) = donor {
            // Next to its own example, so both pull on the adapters in the same step.
            out.push((i, Kind::Swapped { donor, prompt }));
        }
    }
    *plan = out;
    donors.values().filter(|d| d.is_none()).count()
}

/// The base model's log-probabilities on swapped prompts, by prompt. Kept in a file, so trial runs
/// and the main run share one computation.
#[derive(Debug, Default, Serialize, Deserialize)]
struct SwappedBase {
    /// Checkpoint fingerprint, device and compute path the values belong to.
    key: String,
    log_probs: BTreeMap<String, f32>,
}

impl SwappedBase {
    fn load(path: Option<&Path>, key: String) -> Self {
        path.and_then(|p| std::fs::read_to_string(p).ok())
            .and_then(|text| serde_json::from_str::<Self>(&text).ok())
            .filter(|c| c.key == key)
            .unwrap_or(Self {
                key,
                log_probs: BTreeMap::new(),
            })
    }

    fn id(samples: &[Sample], i: usize, donor: usize, prompt: SwappedPrompt) -> String {
        let (s, d) = (&samples[i].sample, &samples[donor].sample);
        let slug = s.benchmark.slug();
        format!("{slug}|{}|{}|{prompt:?}", s.sample_id, d.sample_id)
    }

    fn save(&self, path: &Path) -> Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let tmp = path.with_extension("json.partial");
        std::fs::write(&tmp, serde_json::to_string(self)?)?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }
}

fn learning_rate(base: f64, step: usize, total: usize, warmup_frac: f64) -> f64 {
    let warmup = ((total as f64 * warmup_frac).ceil() as usize).max(1);
    if step < warmup {
        return base * (step + 1) as f64 / warmup as f64;
    }
    // Cosine decay to a tenth of the base rate.
    let t = (step - warmup) as f64 / (total - warmup).max(1) as f64;
    base * (0.1 + 0.9 * 0.5 * (1.0 + (std::f64::consts::PI * t.min(1.0)).cos()))
}

/// Train adapters on decoder layers of `base_dir` with `mode`'s layer range.
#[allow(clippy::too_many_arguments)]
pub fn train_layer_lora(
    base_dir: &Path,
    data_root: &Path,
    benchmarks: &[BenchmarkId],
    mode: TuneMode,
    cfg: &crate::finetune::FinetuneConfig,
    engine_opts: &EngineOptions,
    use_som: bool,
    guard: &BudgetGuard,
) -> Result<LayerLoraOutput> {
    train_layer_lora_with_local(
        base_dir,
        data_root,
        benchmarks,
        mode,
        cfg,
        engine_opts,
        use_som,
        guard,
        &[],
    )
}

/// A visual decision with a confirmed answer in its own candidate order.
#[derive(Debug, Clone)]
pub struct LocalDecision {
    pub question: DecisionQuestion,
    pub candidates: Vec<sicu_core::types::CandidateBox>,
    pub image: std::sync::Arc<image::DynamicImage>,
    pub answer: usize,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn train_layer_lora_with_local(
    base_dir: &Path,
    data_root: &Path,
    benchmarks: &[BenchmarkId],
    mode: TuneMode,
    cfg: &crate::finetune::FinetuneConfig,
    engine_opts: &EngineOptions,
    use_som: bool,
    guard: &BudgetGuard,
    local: &[LocalDecision],
) -> Result<LayerLoraOutput> {
    anyhow::ensure!(
        mode.is_layer_lora(),
        "{} is not a layer-LoRA mode",
        mode.as_str()
    );
    let settings = &cfg.layer;
    anyhow::ensure!(
        settings.resume_dir.is_none() || settings.save_epochs_dir.is_some(),
        "resuming a run needs a directory for its checkpoints (save_epochs_dir)"
    );
    settings.optimizer.validate()?;
    let engine = DecisionEngine::load(base_dir, engine_opts.clone())?;
    let fmt = crate::planner::fmt_bytes;
    tracing::info!(
        "lora: model loaded, footprint {}",
        fmt(sicu_core::current_footprint_bytes())
    );
    let n_layers = engine.model.cfg.text_config.num_hidden_layers;
    let layers = settings.layers.unwrap_or_else(|| {
        let (a, b) = mode.lora_layers(n_layers as u64);
        (a as usize, b as usize)
    });
    let lora_cfg = LoraConfig {
        rank: cfg.lora_rank.max(1),
        alpha: cfg.lora_alpha,
        layers: Some(layers),
        modules: settings.modules.clone(),
        seed: cfg.seed,
        checkpointing: true,
        scan_chunk: settings.scan_chunk.max(1),
    };
    let mut model = LoraModel::new(
        &engine.model,
        lora_cfg.clone(),
        engine.decision_cfg.attention_mode,
        engine.decision_cfg.temperature,
    )?;
    model.set_optimizer(settings.optimizer.kind())?;
    let (samples, per_benchmark) = if local.is_empty() {
        load_train_samples(data_root, benchmarks, cfg.seed, settings)?
    } else {
        (Vec::new(), Vec::new())
    };
    let sample_count = samples.len() + local.len();
    // Header reads only: the largest screenshot bounds the CPU side of one example.
    let max_image_pixels = samples
        .iter()
        .filter_map(|s| {
            let rel = s.sample.image_path.as_ref()?;
            // By content: some datasets store JPEG data under a .png name.
            let (w, h) = image::ImageReader::open(s.base_dir.join(rel))
                .ok()?
                .with_guessed_format()
                .ok()?
                .into_dimensions()
                .ok()?;
            Some(u64::from(w) * u64::from(h))
        })
        .chain(
            local
                .iter()
                .map(|row| u64::from(row.image.width()) * u64::from(row.image.height())),
        )
        .max()
        .unwrap_or(0);
    tracing::info!("lora: largest train screenshot {max_image_pixels} px");
    let codes = engine.decision_cfg.codes.clone();
    let lr = cfg
        .learning_rate
        .unwrap_or_else(|| crate::finetune::default_learning_rate(mode));
    let optimizer = settings.optimizer.with_lr(lr);
    tracing::info!(
        "lora: optimizer {optimizer}, state {}",
        fmt(model.optimizer_state_bytes() as u64)
    );
    let batch = cfg.batch_size.max(1);
    let mut rng = Rng::new(cfg.seed);
    let mut plans: Vec<Vec<(usize, Kind)>> = (0..cfg.epochs.max(1))
        .map(|e| {
            if local.is_empty() {
                return epoch_plan(&samples, e, settings.verify_negatives, &mut rng);
            }
            let mut plan: Vec<_> = (0..local.len()).map(|i| (i, Kind::Local)).collect();
            rng.shuffle(&mut plan);
            plan
        })
        .collect();
    let examples_per_epoch = plans[0].len();
    // Optimizer steps are cut at `batch` examples of the decision and verify losses; swapped
    // prompts ride along.
    let mut swapped_excluded = 0;
    if settings.swapped_weight > 0.0 {
        let mut rng = Rng::new(cfg.seed ^ 0x5A9D);
        for (e, plan) in plans.iter_mut().enumerate() {
            let left_out = add_swapped(&samples, plan, &mut rng);
            if e == 0 {
                swapped_excluded = left_out;
            }
        }
    }
    let mut steps_left = settings.max_steps.unwrap_or(usize::MAX);
    let plans: Vec<Vec<Vec<(usize, Kind)>>> = plans
        .into_iter()
        .map(|plan| {
            let mut chunks = into_batches(plan, batch);
            chunks.truncate(steps_left);
            steps_left -= chunks.len();
            chunks
        })
        .filter(|chunks| !chunks.is_empty())
        .collect();
    let swapped_per_epoch = plans[0]
        .iter()
        .flatten()
        .filter(|(_, k)| matches!(k, Kind::Swapped { .. }))
        .count();
    let total_steps: usize = plans.iter().map(Vec::len).sum();
    let base_swapped = base_swapped_log_probs(
        base_dir, &engine, &model, &samples, &plans, &codes, use_som, settings,
    )?;
    tracing::info!(
        "lora: {} on layers {}..{} of {}, {} train samples, {} examples per epoch, {} epochs, \
         batch {batch}, lr {lr:e}, {} steps, device {} {:?}",
        mode.as_str(),
        layers.0,
        layers.1,
        n_layers,
        sample_count,
        examples_per_epoch,
        plans.len(),
        total_steps,
        engine.device_name,
        engine.model.dtype
    );
    if settings.swapped_weight > 0.0 {
        tracing::info!(
            "lora: swapped-instruction penalty weight {}, {swapped_per_epoch} prompts in the \
             first epoch, {swapped_excluded} samples left out",
            settings.swapped_weight
        );
    }
    let to_ops = |model: &LoraModel<'_>| -> Result<Vec<WeightEditOp>> {
        Ok(model
            .factors()?
            .into_iter()
            .map(|f| WeightEditOp::LowRankDelta {
                target_file: TargetFile::Model,
                tensor: f.tensor,
                rank: f.rank,
                scale: f.scale,
                u: f.u,
                v: f.v,
            })
            .collect())
    };
    // What another process must agree on to continue this run.
    let run_key = serde_json::json!({
        "base": crate::safety::identify_checkpoint(base_dir).unwrap_or_default(),
        "lora": &lora_cfg,
        "lr": lr,
        "batch": batch,
        "plan": plans.iter().map(Vec::len).collect::<Vec<_>>(),
        "samples": sample_count,
        "warmup_frac": settings.warmup_frac,
        "verify": (settings.verify_weight, settings.verify_negatives),
        "swapped_weight": settings.swapped_weight,
        "checkpoints_per_epoch": settings.checkpoints_per_epoch,
    })
    .to_string();
    let mut run = match &settings.resume_dir {
        Some(dir) => Progress::resume(dir, &run_key, &mut model, settings)?,
        None => Progress::default(),
    };
    run.key = run_key;
    let first_step = run.step;
    let process_start = Instant::now();
    for (epoch, plan) in plans.iter().enumerate().skip(run.epoch) {
        let epoch_start = Instant::now();
        let seconds_before = run.counts.seconds;
        for (chunk_no, chunk) in plan.iter().enumerate().skip(run.chunks_done) {
            let mut grads = model.new_grads()?;
            // Examples are built one at a time, right before their pass: a full-page screenshot
            // takes up to ~0.7 GiB to decode and mark, and a batch holding 16 of them at once
            // added gigabytes to the peak. Weights only need the kinds.
            let weight = |kind: Kind| match kind {
                Kind::Verify { .. } => f64::from(settings.verify_weight),
                Kind::Swapped { .. } => f64::from(settings.swapped_weight),
                _ => 1.0,
            };
            // The swapped penalty does not enter the sum, so its weight changes neither the
            // scale nor the balance of the other two losses.
            let wsum: f64 = chunk
                .iter()
                .filter(|(_, kind)| !matches!(kind, Kind::Swapped { .. }))
                .filter(|(i, kind)| {
                    !matches!(kind, Kind::Verify { .. }) || has_screenshot(&samples[*i])
                })
                .map(|(_, kind)| weight(*kind))
                .sum::<f64>()
                .max(1e-9);
            let loss_before = run.counts.loss_sum;
            let n_loss_before = run.counts.n_loss;
            let step_started = Instant::now();
            for &(i, kind) in chunk {
                let example = if kind == Kind::Local {
                    let row = &local[i];
                    Some((
                        row.question.clone(),
                        Some(sicu_engine::verify::global_image(
                            &row.image,
                            &sicu_engine::verify::global_marks(&row.candidates, &codes),
                        )),
                        vec![row.answer],
                        row.question.options.len(),
                    ))
                } else {
                    build_example(&samples, i, kind, &codes, use_som)?
                };
                let Some((q, img, labels, k)) = example else {
                    continue;
                };
                let w = weight(kind);
                let objective = match kind {
                    Kind::Swapped { donor, prompt } => Objective::NoRise {
                        labels: &labels,
                        base_log_prob: *base_swapped
                            .log_probs
                            .get(&SwappedBase::id(&samples, i, donor, prompt))
                            .context("a swapped prompt has no base probability")?,
                    },
                    _ => Objective::CrossEntropy { labels: &labels },
                };
                // One pool per example: Metal command buffers are autoreleased (see
                // `with_autorelease_pool`).
                let (seq, out) = sicu_engine::with_autorelease_pool(|| -> Result<_> {
                    let input = engine.prepare_train_input(&q, img.as_ref())?;
                    let out =
                        model.accumulate_objective(&input, objective, k, w / wsum, &mut grads)?;
                    Ok((input.ids.len(), out))
                })?;
                drop(img);
                run.max_seq = run.max_seq.max(seq);
                run.seq_sum += seq;
                run.seq_n += 1;
                if !out.loss.is_finite() {
                    return Err(AttemptFailure::Diverged(format!(
                        "loss is {} at step {}",
                        out.loss, run.step
                    ))
                    .into());
                }
                if let Kind::Swapped { .. } = kind {
                    run.counts.sw_n += 1;
                    run.counts.sw_active += usize::from(out.loss > 0.0);
                    run.counts.sw_sum += f64::from(out.loss);
                    continue;
                }
                run.counts.loss_sum += f64::from(out.loss);
                run.counts.n_loss += 1;
                let best = out
                    .probabilities
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map_or(0, |(j, _)| j);
                let ok = labels.contains(&best);
                match kind {
                    Kind::Verify { .. } => {
                        run.counts.ver_n += 1;
                        run.counts.ver_ok += usize::from(ok);
                    }
                    _ => {
                        run.counts.dec_n += 1;
                        run.counts.dec_ok += usize::from(ok);
                    }
                }
            }
            if grads.is_empty() {
                continue;
            }
            let opt = optimizer.with_lr(learning_rate(
                lr,
                run.step,
                total_steps,
                settings.warmup_frac,
            ));
            let norm = model
                .step_with(&mut grads, &opt)
                .map_err(|e| AttemptFailure::Diverged(format!("{e:#}")))?;
            run.step += 1;
            let step = run.step;
            guard.check(&format!("lora step {step}"))?;
            let epoch_end = chunk_no + 1 == plan.len();
            run.counts.seconds = seconds_before + epoch_start.elapsed().as_secs_f64();
            let step_n = run.counts.n_loss.saturating_sub(n_loss_before);
            let step_loss =
                (step_n > 0).then(|| (run.counts.loss_sum - loss_before) / step_n as f64);
            let loss_mean = run.counts.loss_sum / run.counts.n_loss.max(1) as f64;
            let footprint = sicu_core::current_footprint_bytes();
            let peak_now = sicu_core::peak_footprint_bytes();
            if let Some(dir) = &settings.save_epochs_dir {
                append_step_metrics(
                    dir,
                    &serde_json::json!({
                        "epoch": epoch + 1,
                        "step": step,
                        "steps": total_steps,
                        "optimizer": optimizer.kind().as_str(),
                        "lr": opt.lr(),
                        "loss_mean": loss_mean,
                        "step_loss": step_loss,
                        "decision_accuracy_pct": 100.0 * run.counts.dec_ok as f64
                            / run.counts.dec_n.max(1) as f64,
                        "verify_accuracy_pct": 100.0 * run.counts.ver_ok as f64
                            / run.counts.ver_n.max(1) as f64,
                        "swapped_mean_penalty": run.counts.sw_sum
                            / run.counts.sw_n.max(1) as f64,
                        "swapped_active": run.counts.sw_active,
                        "swapped_examples": run.counts.sw_n,
                        "grad_norm": norm,
                        "step_seconds": step_started.elapsed().as_secs_f64(),
                        "seconds": run.counts.seconds,
                        "footprint_bytes": footprint,
                        "peak_bytes": peak_now,
                    }),
                )?;
            }
            if step <= 3 || step % 25 == 0 || step == total_steps {
                let per_step = process_start.elapsed().as_secs_f64() / (step - first_step) as f64;
                tracing::info!(
                    "lora: epoch {} step {step}/{total_steps} loss {:.4} decision {:.1}% verify \
                     {:.1}% swapped +{:.3} ({:.0}% active) grad_norm {norm:.3} lr {:.2e} \
                     {:.2}s/step footprint {} (peak {})",
                    epoch + 1,
                    loss_mean,
                    100.0 * run.counts.dec_ok as f64 / run.counts.dec_n.max(1) as f64,
                    100.0 * run.counts.ver_ok as f64 / run.counts.ver_n.max(1) as f64,
                    run.counts.sw_sum / run.counts.sw_n.max(1) as f64,
                    100.0 * run.counts.sw_active as f64 / run.counts.sw_n.max(1) as f64,
                    opt.lr(),
                    per_step,
                    fmt(footprint),
                    fmt(peak_now)
                );
            }
            if !epoch_end && !is_checkpoint(chunk_no + 1, plan.len(), settings) {
                let pause = settings.pause_at == Some(step);
                // A pause is not a val candidate of the resumed run (that run has no pause), but
                // the adapters are still written so the step can be judged on its own.
                if pause {
                    if let Some(dir) = &settings.save_epochs_dir {
                        let record =
                            epoch_record(epoch + 1, step, false, &run.counts, to_ops(&model)?);
                        save_epoch_recipe(dir, base_dir, mode, &record)?;
                    }
                }
                if step % STATE_EVERY == 0 || pause {
                    run.chunks_done = chunk_no + 1;
                    run.save(settings, &model)?;
                }
                anyhow::ensure!(!pause, "lora: paused at step {step}");
                continue;
            }
            let record = epoch_record(epoch + 1, step, epoch_end, &run.counts, to_ops(&model)?);
            if let Some(dir) = &settings.save_epochs_dir {
                save_epoch_recipe(dir, base_dir, mode, &record)?;
            }
            tracing::info!(
                "lora: epoch {} step {step} done in {:.0}s: loss {:.4}, decision {:.2}% of {}, \
                 verify {:.2}% of {}, swapped +{:.4} on {}",
                record.epoch,
                record.seconds,
                record.mean_loss,
                record.decision_accuracy_pct,
                record.decision_examples,
                record.verify_accuracy_pct,
                record.verify_examples,
                record.swapped_mean_penalty,
                record.swapped_examples
            );
            run.records.push(record);
            run.chunks_done = chunk_no + 1;
            if epoch_end {
                run.epoch = epoch + 1;
                run.chunks_done = 0;
                run.counts = Counts::default();
            }
            run.save(settings, &model)?;
            // Stop after the checkpoint is on disk. A non-checkpoint step stops above, before any
            // record is kept, so resuming still matches a run that was never paused.
            anyhow::ensure!(
                settings.pause_at != Some(step),
                "lora: paused at step {step}"
            );
        }
    }
    let peak = sicu_core::peak_footprint_bytes();
    let estimated = estimate_peak(
        base_dir,
        mode,
        &crate::planner::TrainShape {
            weight_bytes: engine.model.dtype.size_in_bytes() as u64,
            seq_len: run.max_seq as u64,
            batch: batch as u64,
            samples: sample_count as u64,
            lora_rank: lora_cfg.rank as u64,
            scan_chunk: lora_cfg.scan_chunk as u64,
            max_image_pixels,
            gpu_pool: !engine.model.device.is_cpu(),
            optimizer: optimizer.kind(),
        },
    )?;
    tracing::info!(
        "lora: peak {} vs planner estimate {} at {} tokens ({:+.1}%)",
        fmt(peak),
        fmt(estimated),
        run.max_seq,
        100.0 * (estimated as f64 - peak as f64) / peak.max(1) as f64
    );
    Ok(LayerLoraOutput {
        mode,
        layers,
        rank: lora_cfg.rank,
        alpha: lora_cfg.alpha,
        modules: lora_cfg.modules.clone(),
        trainable_params: model.trainable_params(),
        adapters: model.adapter_count(),
        learning_rate: lr,
        optimizer,
        batch_size: batch,
        train_samples: sample_count,
        train_samples_per_benchmark: per_benchmark,
        examples_per_epoch,
        swapped_per_epoch,
        swapped_excluded,
        max_seq_len: run.max_seq,
        mean_seq_len: run.seq_sum as f64 / run.seq_n.max(1) as f64,
        device: engine.device_name.clone(),
        dtype: format!("{:?}", engine.model.dtype).to_lowercase(),
        seconds: run.train_seconds(),
        peak_bytes: peak,
        estimated_peak_bytes: estimated,
        epochs: run.records,
    })
}

/// Optimizer steps between two saves of the resume state.
const STATE_EVERY: usize = 5;
const STATE_FILE: &str = "state.json";

/// Counts of one epoch so far.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct Counts {
    loss_sum: f64,
    n_loss: usize,
    dec_n: usize,
    dec_ok: usize,
    ver_n: usize,
    ver_ok: usize,
    sw_n: usize,
    sw_active: usize,
    sw_sum: f64,
    seconds: f64,
}

/// Where a run is. Saved with the adapters and the optimizer state, so a training process that
/// was stopped (a reboot, a memory guard) continues from its last saved step.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct Progress {
    key: String,
    epoch: usize,
    chunks_done: usize,
    step: usize,
    max_seq: usize,
    seq_sum: usize,
    seq_n: usize,
    counts: Counts,
    records: Vec<LoraEpoch>,
    /// File with the tensors of `step`, next to [`STATE_FILE`].
    tensors: String,
}

impl Progress {
    /// Training time over every process that worked on the run.
    fn train_seconds(&self) -> f64 {
        let done: f64 = self
            .records
            .iter()
            .filter(|r| r.epoch_end)
            .map(|r| r.seconds)
            .sum();
        done + self.counts.seconds
    }

    /// The saved state of the same run in `dir`, with `model` set to it, or a fresh start.
    fn resume(
        dir: &Path,
        key: &str,
        model: &mut LoraModel<'_>,
        settings: &LayerLoraSettings,
    ) -> Result<Self> {
        let path = dir.join(STATE_FILE);
        let Ok(text) = std::fs::read_to_string(&path) else {
            return Ok(Self::default());
        };
        let mut state: Self = serde_json::from_str(&text)
            .with_context(|| format!("{} is no training state", path.display()))?;
        anyhow::ensure!(
            state.key == key,
            "{} belongs to a run with other settings; remove it to start over",
            path.display()
        );
        model.load_state(&dir.join(&state.tensors))?;
        for record in &mut state.records {
            let dir = settings
                .save_epochs_dir
                .as_deref()
                .context("resuming needs the directory of the saved checkpoints")?;
            let path = dir.join(format!("{}.json", recipe_name(record)));
            let recipe: crate::ir::WeightEditRecipe = serde_json::from_str(
                &std::fs::read_to_string(&path)
                    .with_context(|| format!("failed to read {}", path.display()))?,
            )?;
            record.ops = recipe.ops;
        }
        tracing::info!(
            "lora: resumed at step {} from {}",
            state.step,
            dir.display()
        );
        Ok(state)
    }

    fn save(&mut self, settings: &LayerLoraSettings, model: &LoraModel<'_>) -> Result<()> {
        let Some(dir) = &settings.resume_dir else {
            return Ok(());
        };
        std::fs::create_dir_all(dir)?;
        // The tensors go to a new file first; the state file switches to it in one rename.
        let old = std::mem::replace(
            &mut self.tensors,
            format!("state-{}.safetensors", self.step),
        );
        model.save_state(&dir.join(&self.tensors))?;
        let tmp = dir.join("state.json.partial");
        std::fs::write(&tmp, serde_json::to_string(self)?)?;
        std::fs::rename(&tmp, dir.join(STATE_FILE))?;
        if !old.is_empty() && old != self.tensors {
            let _ = std::fs::remove_file(dir.join(old));
        }
        Ok(())
    }
}

/// Cut a plan into optimizer steps of `batch` decision and verify examples. A swapped prompt goes
/// with the example before it and does not count, so the penalty changes neither the number of
/// steps nor what the other losses see in each.
fn into_batches(plan: Vec<(usize, Kind)>, batch: usize) -> Vec<Vec<(usize, Kind)>> {
    let mut out: Vec<Vec<(usize, Kind)>> = Vec::new();
    let mut counted = batch;
    for item in plan {
        if !matches!(item.1, Kind::Swapped { .. }) {
            if counted == batch {
                out.push(Vec::with_capacity(batch * 2));
                counted = 0;
            }
            counted += 1;
        }
        if let Some(last) = out.last_mut() {
            last.push(item);
        }
    }
    out
}

/// Whether `done` of an epoch's `steps` steps is one of its evenly spaced checkpoints.
fn is_checkpoint(done: usize, steps: usize, settings: &LayerLoraSettings) -> bool {
    let n = settings.checkpoints_per_epoch.clamp(1, steps.max(1));
    (1..=n).any(|k| (k * steps).div_ceil(n) == done)
}

/// The base model's log-probability of the original answer on every swapped prompt of `plans`,
/// from the cache where it has them. `model` must not have been trained yet.
#[allow(clippy::too_many_arguments)]
fn base_swapped_log_probs(
    base_dir: &Path,
    engine: &DecisionEngine,
    model: &LoraModel<'_>,
    samples: &[Sample],
    plans: &[Vec<Vec<(usize, Kind)>>],
    codes: &[String],
    use_som: bool,
    settings: &LayerLoraSettings,
) -> Result<SwappedBase> {
    let todo: Vec<(usize, Kind, String)> = plans
        .iter()
        .flatten()
        .flatten()
        .filter_map(|&(i, kind)| match kind {
            Kind::Swapped { donor, prompt } => {
                Some((i, kind, SwappedBase::id(samples, i, donor, prompt)))
            }
            _ => None,
        })
        .collect();
    if todo.is_empty() {
        return Ok(SwappedBase::default());
    }
    let key = format!(
        "{}|{}|{:?}|{}|som={use_som}|{:?}",
        sicu_engine::checkpoint_fingerprint(base_dir)?,
        engine.device_name,
        engine.model.dtype,
        sicu_engine::accel::status_for(&engine.model.device).path(),
        engine.image_profile,
    );
    let path = settings.swapped_cache.as_deref();
    let mut base = SwappedBase::load(path, key);
    let started = Instant::now();
    let (mut computed, wanted) = (0usize, todo.len());
    for (i, kind, id) in todo {
        if base.log_probs.contains_key(&id) {
            continue;
        }
        let Some((q, img, labels, k)) = build_example(samples, i, kind, codes, use_som)? else {
            continue;
        };
        let value = sicu_engine::with_autorelease_pool(|| -> Result<f32> {
            let input = engine.prepare_train_input(&q, img.as_ref())?;
            model.log_prob(&input, &labels, k)
        })?;
        anyhow::ensure!(value.is_finite(), "base probability of {id} is {value}");
        base.log_probs.insert(id, value);
        computed += 1;
        if computed % 50 == 0 {
            if let Some(path) = path {
                base.save(path)?;
            }
            if computed % 500 == 0 {
                tracing::info!("lora: {computed} base probabilities of swapped prompts computed");
            }
        }
    }
    if let (Some(path), true) = (path, computed > 0) {
        base.save(path)?;
    }
    tracing::info!(
        "lora: base probabilities of {wanted} swapped prompts ready ({computed} computed in {:.0}s)",
        started.elapsed().as_secs_f64()
    );
    Ok(base)
}

/// One line of `steps.jsonl`: the loss, the step time and the footprint after an optimizer step.
fn append_step_metrics(dir: &Path, row: &serde_json::Value) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(dir.join("steps.jsonl"))?;
    serde_json::to_writer(&mut file, row)?;
    use std::io::Write;
    file.write_all(b"\n")?;
    Ok(())
}

fn epoch_record(
    epoch: usize,
    step: usize,
    epoch_end: bool,
    counts: &Counts,
    ops: Vec<WeightEditOp>,
) -> LoraEpoch {
    LoraEpoch {
        epoch,
        mean_loss: counts.loss_sum / counts.n_loss.max(1) as f64,
        decision_examples: counts.dec_n,
        decision_accuracy_pct: 100.0 * counts.dec_ok as f64 / counts.dec_n.max(1) as f64,
        verify_examples: counts.ver_n,
        verify_accuracy_pct: 100.0 * counts.ver_ok as f64 / counts.ver_n.max(1) as f64,
        swapped_examples: counts.sw_n,
        swapped_active: counts.sw_active,
        swapped_mean_penalty: counts.sw_sum / counts.sw_n.max(1) as f64,
        steps: step,
        epoch_end,
        seconds: counts.seconds,
        ops,
    }
}

fn recipe_name(record: &LoraEpoch) -> String {
    if record.epoch_end {
        format!("epoch-{}", record.epoch)
    } else {
        format!("epoch-{}-step-{}", record.epoch, record.steps)
    }
}

/// Write one checkpoint's adapters as a recipe that `sicu tune_apply` merges into `base_dir`.
fn save_epoch_recipe(
    dir: &Path,
    base_dir: &Path,
    mode: TuneMode,
    record: &LoraEpoch,
) -> Result<()> {
    let name = recipe_name(record);
    std::fs::create_dir_all(dir)?;
    let base_model = crate::safety::identify_checkpoint(base_dir).unwrap_or_default();
    let recipe = crate::ir::WeightEditRecipe::new(
        format!("{}-{name}", mode.as_str()),
        base_model,
        format!("{} adapters after {name}", mode.as_str()),
        "sicu-tune",
        record.ops.clone(),
    );
    let path = dir.join(format!("{name}.json"));
    let tmp = path.with_extension("json.partial");
    let file = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
    serde_json::to_writer(file, &recipe)?;
    std::fs::rename(&tmp, &path)?;
    tracing::info!("lora: wrote {name} adapters to {}", path.display());
    Ok(())
}

/// The planner's peak for `mode` on `shape`.
fn estimate_peak(
    base_dir: &Path,
    mode: TuneMode,
    shape: &crate::planner::TrainShape,
) -> Result<u64> {
    let fp = crate::planner::ModelFootprint::from_checkpoint(base_dir)?;
    crate::planner::estimate_modes(&fp, shape)
        .into_iter()
        .find(|e| e.mode == mode)
        .map(|e| e.peak_bytes)
        .context("the planner has no estimate for this mode")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn learning_rate_warms_up_and_decays() {
        let lr = |s| learning_rate(1.0, s, 100, 0.05);
        assert!((lr(0) - 0.2).abs() < 1e-9);
        assert!((lr(4) - 1.0).abs() < 1e-9);
        assert!(lr(50) < 1.0 && lr(50) > 0.1);
        assert!((lr(99) - 0.1).abs() < 0.01);
    }

    fn sample(id: &str, instruction: &str, shot: &str, labels: [&str; 2], gt: usize) -> EvalSample {
        use sicu_core::coords::NormalizedBBox;
        let boxes = [(0.1, 0.1, 0.2, 0.2), (0.6, 0.6, 0.7, 0.7)];
        EvalSample {
            sample_id: id.into(),
            benchmark: BenchmarkId::ScreenSpotV2,
            instruction: instruction.into(),
            state_context: String::new(),
            image_path: Some(shot.into()),
            target_bbox: None,
            candidates: labels
                .iter()
                .zip(boxes)
                .map(|(l, (a, b, c, d))| sicu_core::types::CandidateBox {
                    id: (*l).into(),
                    label: (*l).into(),
                    bbox: NormalizedBBox::new(a, b, c, d),
                })
                .collect(),
            ground_truth_index: gt,
            metadata: serde_json::Value::Null,
            dataset_split: Some(DatasetSplit::Train),
        }
    }

    const PLAIN: [&str; 2] = ["UI element 1", "UI element 2"];

    #[test]
    fn foreign_instructions_that_keep_the_answer_are_not_donors() {
        let s = sample("a", "Click undo", "1.png", PLAIN, 0);
        let same = |d: EvalSample| points_to_same_answer(&s, &d);
        assert!(same(sample("b", " click  UNDO", "2.png", PLAIN, 1)));
        assert!(same(sample("c", "Revert the edit", "1.png", PLAIN, 0)));
        assert!(!same(sample("d", "Click redo", "1.png", PLAIN, 1)));
        // Numbered labels say nothing about the element, so another screenshot is fine.
        assert!(!same(sample("e", "Click redo", "2.png", PLAIN, 0)));
        // The same named element on another screenshot.
        let named = sample("f", "Dismiss it", "3.png", ["Close", "Save"], 0);
        let close = sample("g", "Shut the dialog", "4.png", ["Open", "close"], 1);
        assert!(points_to_same_answer(&named, &close));
        // "None of these" stays right under any foreign instruction.
        let mut refuse = sample("h", "Click fly", "5.png", PLAIN, 1);
        refuse.candidates[1].bbox = sicu_core::coords::NormalizedBBox::new(0.0, 0.0, 0.0, 0.0);
        assert!(points_to_same_answer(&refuse, &s));
    }

    #[test]
    fn swapped_prompts_ride_along_without_changing_the_steps() {
        let samples: Vec<Sample> = (0..6)
            .map(|i| Sample {
                sample: sample(
                    &format!("s{i}"),
                    &format!("Click {i}"),
                    &format!("{i}.png"),
                    PLAIN,
                    i % 2,
                ),
                base_dir: PathBuf::new(),
            })
            .collect();
        let plan = epoch_plan(&samples, 0, 1, &mut Rng::new(3));
        let mut swapped = plan.clone();
        assert_eq!(add_swapped(&samples, &mut swapped, &mut Rng::new(4)), 0);
        let is_swapped = |k: &Kind| matches!(k, Kind::Swapped { .. });
        // A decision and a right crop per sample get a swapped prompt, a wrong crop does not.
        assert_eq!(swapped.iter().filter(|(_, k)| is_swapped(k)).count(), 12);
        let rest: Vec<_> = swapped
            .iter()
            .copied()
            .filter(|(_, k)| !is_swapped(k))
            .collect();
        assert_eq!(rest, plan);
        for w in swapped.windows(2) {
            if let (i, Kind::Swapped { donor, .. }) = w[1] {
                assert_eq!(w[0].0, i, "a swapped prompt follows its own example");
                assert_ne!(donor, i);
            }
        }
        let batches = into_batches(swapped, 4);
        let plain: Vec<Vec<_>> = plan.chunks(4).map(<[_]>::to_vec).collect();
        let kept: Vec<Vec<_>> = batches
            .iter()
            .map(|b| b.iter().copied().filter(|(_, k)| !is_swapped(k)).collect())
            .collect();
        assert_eq!(kept, plain);
        assert!(batches.iter().flatten().count() == 30 && !is_swapped(&batches[1][0].1));
    }

    #[test]
    fn checkpoints_are_evenly_spaced_and_end_with_the_epoch() {
        let at = |n: usize, steps: usize| -> Vec<usize> {
            let settings = LayerLoraSettings {
                checkpoints_per_epoch: n,
                ..LayerLoraSettings::default()
            };
            (1..=steps)
                .filter(|&s| is_checkpoint(s, steps, &settings))
                .collect()
        };
        assert_eq!(at(1, 365), [365]);
        assert_eq!(at(3, 90), [30, 60, 90]);
        assert_eq!(at(4, 365), [92, 183, 274, 365]);
        assert_eq!(at(9, 3), [1, 2, 3]);
    }
}
