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
//! The adapters of every epoch become `LowRankDelta` ops; the runner merges each through the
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
use sicu_engine::{DecisionEngine, EngineOptions, LoraConfig, LoraModel, OptimizerConfig};
use std::collections::HashSet;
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
    /// Write every epoch's merged adapters as a `wsp-edit-ir/1` recipe (`epoch-{n}.json`, applied
    /// with `sicu tune_apply`) here, so an epoch the gate rejects can still be measured.
    #[serde(default)]
    pub save_epochs_dir: Option<PathBuf>,
    /// AdamW or Muon with its settings. Its `lr` is replaced at every step by the schedule of the
    /// run's learning rate.
    #[serde(default)]
    pub optimizer: OptimizerConfig,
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
            optimizer: OptimizerConfig::default(),
        }
    }
}

/// One epoch of a layer-LoRA run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoraEpoch {
    pub epoch: usize,
    pub mean_loss: f64,
    pub decision_examples: usize,
    pub decision_accuracy_pct: f64,
    pub verify_examples: usize,
    pub verify_accuracy_pct: f64,
    pub steps: usize,
    pub seconds: f64,
    /// The adapters after this epoch as low-rank deltas of the weights.
    #[serde(skip)]
    pub ops: Vec<WeightEditOp>,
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

#[derive(Debug, Clone, Copy)]
enum Kind {
    /// One-pass Set-of-Marks question.
    Single,
    /// Stage-1 question of the zoom procedures.
    Global,
    /// Yes/no question about one candidate crop.
    Verify { candidate: usize, yes: bool },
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

/// The question, its image, the options that count as correct, and the option count.
fn build_example(
    s: &Sample,
    kind: Kind,
    codes: &[String],
    use_som: bool,
) -> Result<Option<(DecisionQuestion, Option<DynamicImage>, Vec<usize>, usize)>> {
    let sample = &s.sample;
    let mut labels = acceptable_options(sample);
    if labels.is_empty() {
        labels.push(sample.ground_truth_index);
    }
    let k = sample.candidates.len();
    Ok(Some(match kind {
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
    anyhow::ensure!(
        mode.is_layer_lora(),
        "{} is not a layer-LoRA mode",
        mode.as_str()
    );
    let settings = &cfg.layer;
    settings.optimizer.validate()?;
    let started = Instant::now();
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
    let (samples, per_benchmark) = load_train_samples(data_root, benchmarks, cfg.seed, settings)?;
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
    let plans: Vec<Vec<(usize, Kind)>> = (0..cfg.epochs.max(1))
        .map(|e| epoch_plan(&samples, e, settings.verify_negatives, &mut rng))
        .collect();
    let total_steps: usize = plans.iter().map(|p| p.len().div_ceil(batch)).sum();
    tracing::info!(
        "lora: {} on layers {}..{} of {}, {} train samples, {} examples per epoch, {} epochs, \
         batch {batch}, lr {lr:e}, {} steps, device {} {:?}",
        mode.as_str(),
        layers.0,
        layers.1,
        n_layers,
        samples.len(),
        plans[0].len(),
        plans.len(),
        total_steps,
        engine.device_name,
        engine.model.dtype
    );
    let mut epochs = Vec::new();
    let mut step = 0usize;
    let (mut max_seq, mut seq_sum, mut seq_n) = (0usize, 0usize, 0usize);
    for (epoch, plan) in plans.iter().enumerate() {
        let epoch_start = Instant::now();
        let (mut loss_sum, mut n_loss) = (0f64, 0usize);
        let (mut dec_n, mut dec_ok, mut ver_n, mut ver_ok) = (0usize, 0usize, 0usize, 0usize);
        for chunk in plan.chunks(batch) {
            let mut grads = model.new_grads()?;
            // Examples are built one at a time, right before their pass: a full-page screenshot
            // takes up to ~0.7 GiB to decode and mark, and a batch holding 16 of them at once
            // added gigabytes to the peak. Weights only need the kinds.
            let weight = |kind: Kind| match kind {
                Kind::Verify { .. } => f64::from(settings.verify_weight),
                _ => 1.0,
            };
            let wsum: f64 = chunk
                .iter()
                .filter(|(i, kind)| {
                    !matches!(kind, Kind::Verify { .. }) || has_screenshot(&samples[*i])
                })
                .map(|(_, kind)| weight(*kind))
                .sum::<f64>()
                .max(1e-9);
            for &(i, kind) in chunk {
                let Some((q, img, labels, k)) = build_example(&samples[i], kind, &codes, use_som)?
                else {
                    continue;
                };
                let w = weight(kind);
                // One pool per example: Metal command buffers are autoreleased (see
                // `with_autorelease_pool`).
                let (seq, out) = sicu_engine::with_autorelease_pool(|| -> Result<_> {
                    let input = engine.prepare_train_input(&q, img.as_ref())?;
                    let out = model.accumulate(&input, &labels, k, w / wsum, &mut grads)?;
                    Ok((input.ids.len(), out))
                })?;
                drop(img);
                max_seq = max_seq.max(seq);
                seq_sum += seq;
                seq_n += 1;
                if !out.loss.is_finite() {
                    return Err(AttemptFailure::Diverged(format!(
                        "loss is {} at step {step}",
                        out.loss
                    ))
                    .into());
                }
                loss_sum += f64::from(out.loss);
                n_loss += 1;
                let best = out
                    .probabilities
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map_or(0, |(j, _)| j);
                let ok = labels.contains(&best);
                match kind {
                    Kind::Verify { .. } => {
                        ver_n += 1;
                        ver_ok += usize::from(ok);
                    }
                    _ => {
                        dec_n += 1;
                        dec_ok += usize::from(ok);
                    }
                }
            }
            if grads.is_empty() {
                continue;
            }
            let opt = optimizer.with_lr(learning_rate(lr, step, total_steps, settings.warmup_frac));
            let norm = model
                .step_with(&mut grads, &opt)
                .map_err(|e| AttemptFailure::Diverged(format!("{e:#}")))?;
            step += 1;
            guard.check(&format!("lora step {step}"))?;
            if step <= 3 {
                tracing::info!(
                    "lora: step {step}: max {max_seq} tokens so far, footprint {} (peak {})",
                    fmt(sicu_core::current_footprint_bytes()),
                    fmt(sicu_core::peak_footprint_bytes())
                );
            }
            if step % 25 == 0 || step == total_steps {
                let elapsed = started.elapsed().as_secs_f64();
                tracing::info!(
                    "lora: epoch {} step {step}/{total_steps} loss {:.4} decision {:.1}% verify \
                     {:.1}% grad_norm {norm:.3} lr {:.2e} {:.2}s/step footprint {}",
                    epoch + 1,
                    loss_sum / n_loss.max(1) as f64,
                    100.0 * dec_ok as f64 / dec_n.max(1) as f64,
                    100.0 * ver_ok as f64 / ver_n.max(1) as f64,
                    opt.lr(),
                    elapsed / step as f64,
                    crate::planner::fmt_bytes(sicu_core::current_footprint_bytes())
                );
            }
        }
        let ops = model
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
            .collect::<Vec<_>>();
        if let Some(dir) = &settings.save_epochs_dir {
            save_epoch_recipe(dir, base_dir, mode, epoch + 1, &ops)?;
        }
        let record = LoraEpoch {
            epoch: epoch + 1,
            mean_loss: loss_sum / n_loss.max(1) as f64,
            decision_examples: dec_n,
            decision_accuracy_pct: 100.0 * dec_ok as f64 / dec_n.max(1) as f64,
            verify_examples: ver_n,
            verify_accuracy_pct: 100.0 * ver_ok as f64 / ver_n.max(1) as f64,
            steps: step,
            seconds: epoch_start.elapsed().as_secs_f64(),
            ops,
        };
        tracing::info!(
            "lora: epoch {} done in {:.0}s: loss {:.4}, decision {:.2}% of {}, verify {:.2}% of {}",
            record.epoch,
            record.seconds,
            record.mean_loss,
            record.decision_accuracy_pct,
            record.decision_examples,
            record.verify_accuracy_pct,
            record.verify_examples
        );
        epochs.push(record);
    }
    let peak = sicu_core::peak_footprint_bytes();
    let estimated = estimate_peak(
        base_dir,
        mode,
        &crate::planner::TrainShape {
            weight_bytes: engine.model.dtype.size_in_bytes() as u64,
            seq_len: max_seq as u64,
            batch: batch as u64,
            samples: samples.len() as u64,
            lora_rank: lora_cfg.rank as u64,
            scan_chunk: lora_cfg.scan_chunk as u64,
            max_image_pixels,
            gpu_pool: !engine.model.device.is_cpu(),
            optimizer: optimizer.kind(),
        },
    )?;
    tracing::info!(
        "lora: peak {} vs planner estimate {} at {max_seq} tokens ({:+.1}%)",
        fmt(peak),
        fmt(estimated),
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
        train_samples: samples.len(),
        train_samples_per_benchmark: per_benchmark,
        examples_per_epoch: plans[0].len(),
        max_seq_len: max_seq,
        mean_seq_len: seq_sum as f64 / seq_n.max(1) as f64,
        device: engine.device_name.clone(),
        dtype: format!("{:?}", engine.model.dtype).to_lowercase(),
        seconds: started.elapsed().as_secs_f64(),
        peak_bytes: peak,
        estimated_peak_bytes: estimated,
        epochs,
    })
}

/// Write one epoch's adapters as a recipe that `sicu tune_apply` merges into `base_dir`.
fn save_epoch_recipe(
    dir: &Path,
    base_dir: &Path,
    mode: TuneMode,
    epoch: usize,
    ops: &[WeightEditOp],
) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let base_model = crate::safety::identify_checkpoint(base_dir).unwrap_or_default();
    let recipe = crate::ir::WeightEditRecipe::new(
        format!("{}-epoch-{epoch}", mode.as_str()),
        base_model,
        format!("{} adapters after epoch {epoch}", mode.as_str()),
        "sicu-tune",
        ops.to_vec(),
    );
    let path = dir.join(format!("epoch-{epoch}.json"));
    let tmp = path.with_extension("json.partial");
    let file = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
    serde_json::to_writer(file, &recipe)?;
    std::fs::rename(&tmp, &path)?;
    tracing::info!("lora: wrote epoch {epoch} adapters to {}", path.display());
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
}
