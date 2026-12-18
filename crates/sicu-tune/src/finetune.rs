//! Gradient fine-tuning of the decision tail in pure Rust (`candle` autograd, AdamW).
//!
//! The decision is read from the last token after the last decoder layer. That layer's MLP block
//! works token by token, so with the input of the block cached for each training sample (one
//! pass of the frozen backbone, see [`sicu_engine::DecisionOutput::tail_input`]) the rest of the
//! model is a small exact replica:
//!
//! `x -> x + MLP(RMSNorm(x)) -> RMSNorm -> readout -> / temperature -> softmax over the options`
//!
//! Modes differ in what they train: every tail weight at full rank, low-rank adapters merged back
//! into the weights, or the readout alone. The result is a set of whole tensors written through
//! the same copy-on-write writer and NaN/Inf guard as WSP edits, so the checkpoint keeps plain
//! `safetensors` that `candle` and `transformers` load unchanged.

use crate::planner::{AttemptFailure, BudgetGuard, TuneMode};
use crate::writer::{decode_to_f32, TensorUpdates};
use anyhow::{Context, Result};
use candle_core::{DType, Device, Tensor, Var, D};
use candle_nn::{AdamW, Optimizer, ParamsAdamW};
use memmap2::Mmap;
use safetensors::SafeTensors;
use serde::{Deserialize, Serialize};
use sicu_engine::OptimizerKind;
use std::collections::BTreeMap;
use std::fs::File;
use std::path::Path;

/// Logit added to options a sample does not have; finite so gradients stay finite.
const MASKED: f32 = -1e9;

/// One training decision: the cached tail input, how many options it had, and the right one.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrainExample {
    pub tail_input: Vec<f32>,
    pub num_options: usize,
    pub label: usize,
}

impl TrainExample {
    /// Examples from benchmark traces captured with `capture_traces`.
    pub fn from_traces(traces: &[sicu_bench::SampleTrace]) -> Vec<Self> {
        traces
            .iter()
            .filter_map(|t| {
                let x = t.tail_input.as_ref()?;
                (t.ground_truth_index < t.num_options).then(|| Self {
                    tail_input: x.clone(),
                    num_options: t.num_options,
                    label: t.ground_truth_index,
                })
            })
            .collect()
    }
}

/// Hyperparameters of one fine-tune.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FinetuneConfig {
    pub epochs: usize,
    pub batch_size: usize,
    /// `None` uses [`default_learning_rate`] of the mode.
    pub learning_rate: Option<f64>,
    pub lora_rank: usize,
    pub lora_alpha: f32,
    pub seed: u64,
    /// Settings of the layer-LoRA modes (`lora`, `lora_back`).
    #[serde(default)]
    pub layer: crate::lora::LayerLoraSettings,
}

impl Default for FinetuneConfig {
    fn default() -> Self {
        Self {
            epochs: 3,
            batch_size: 16,
            learning_rate: None,
            lora_rank: 16,
            lora_alpha: 16.0,
            seed: 42,
            layer: crate::lora::LayerLoraSettings::default(),
        }
    }
}

/// Conservative step sizes: the tail is already trained, and the gate rejects what overfits.
pub fn default_learning_rate(mode: TuneMode) -> f64 {
    match mode {
        TuneMode::TailFull => 1e-5,
        TuneMode::TailLora => 1e-4,
        TuneMode::Head => 1e-3,
        TuneMode::Lora | TuneMode::LoraBack => 5e-5,
        TuneMode::Wsp => 0.0,
    }
}

/// What a fine-tune produced.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FinetuneOutput {
    pub mode: TuneMode,
    /// Mean training loss before the first step, then after each epoch.
    pub losses: Vec<f32>,
    pub train_accuracy_before_pct: f64,
    pub train_accuracy_after_pct: f64,
    pub trainable_params: usize,
    pub steps: usize,
    pub learning_rate: f64,
    /// What trained it: the tail modes always use AdamW, layer LoRA the configured optimizer.
    #[serde(default)]
    pub optimizer: OptimizerKind,
    /// New values of the trained tensors (merged, for LoRA).
    #[serde(skip)]
    pub updates: TensorUpdates,
    /// Low-rank deltas the writer merges into the weights (layer LoRA).
    #[serde(skip)]
    pub ops: Vec<crate::ir::WeightEditOp>,
}

/// Shapes and constants of the tail, from the checkpoint's config files.
#[derive(Debug, Clone, PartialEq)]
pub struct TailSpec {
    pub layer: usize,
    pub hidden: usize,
    pub intermediate: usize,
    pub readout_rows: usize,
    pub eps: f64,
    pub temperature: f32,
}

impl TailSpec {
    pub fn from_checkpoint(dir: &Path) -> Result<Self> {
        let model = sicu_engine::ModelConfig::from_dir(dir)?;
        let decision = sicu_engine::DecisionConfig::from_dir(dir)?;
        anyhow::ensure!(
            !decision.is_pointer() && !dir.join("pointer.safetensors").is_file(),
            "fine-tuning does not model a pointer readout; use WSP for this model"
        );
        let tc = &model.text_config;
        anyhow::ensure!(tc.num_hidden_layers > 0, "the model has no layers");
        Ok(Self {
            layer: tc.num_hidden_layers - 1,
            hidden: tc.hidden_size,
            intermediate: tc.intermediate_size,
            readout_rows: 255,
            eps: tc.rms_norm_eps,
            temperature: decision.temperature.max(1e-6),
        })
    }

    fn name(&self, part: &str) -> String {
        format!("language_model.layers.{}.{part}", self.layer)
    }

    pub fn post_norm_name(&self) -> String {
        self.name("post_attention_layernorm.weight")
    }
    pub fn gate_name(&self) -> String {
        self.name("mlp.gate_proj.weight")
    }
    pub fn up_name(&self) -> String {
        self.name("mlp.up_proj.weight")
    }
    pub fn down_name(&self) -> String {
        self.name("mlp.down_proj.weight")
    }
    pub const FINAL_NORM: &'static str = "language_model.norm.weight";
    pub const READOUT: &'static str = "weight";
}

/// The tail's weights in F32, row-major.
#[derive(Debug, Clone)]
pub struct TailWeights {
    pub post_norm: Vec<f32>,
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub down: Vec<f32>,
    pub final_norm: Vec<f32>,
    pub readout: Vec<f32>,
}

fn read_tensors(path: &Path, names: &[String]) -> Result<Vec<(Vec<f32>, Vec<usize>)>> {
    // SAFETY: read-only map of a file this process does not modify.
    let mmap = unsafe { Mmap::map(&File::open(path)?)? };
    let st = SafeTensors::deserialize(&mmap)
        .with_context(|| format!("failed to parse {}", path.display()))?;
    names
        .iter()
        .map(|n| {
            let view = st
                .tensor(n)
                .with_context(|| format!("{} has no tensor '{n}'", path.display()))?;
            Ok((
                decode_to_f32(&view.dtype(), view.data())?,
                view.shape().to_vec(),
            ))
        })
        .collect()
}

impl TailWeights {
    pub fn load(dir: &Path, spec: &TailSpec) -> Result<Self> {
        let names = [
            spec.post_norm_name(),
            spec.gate_name(),
            spec.up_name(),
            spec.down_name(),
            TailSpec::FINAL_NORM.to_string(),
        ];
        let mut t = read_tensors(&dir.join("model.safetensors"), &names)?.into_iter();
        let mut next = |expected: &[usize]| -> Result<Vec<f32>> {
            let (values, shape) = t.next().context("missing tail tensor")?;
            anyhow::ensure!(
                shape == expected,
                "tail tensor shape {shape:?} != {expected:?}"
            );
            Ok(values)
        };
        let (h, i) = (spec.hidden, spec.intermediate);
        let post_norm = next(&[h])?;
        let gate = next(&[i, h])?;
        let up = next(&[i, h])?;
        let down = next(&[h, i])?;
        let final_norm = next(&[h])?;
        let (readout, shape) = read_tensors(
            &dir.join("readout.safetensors"),
            &[TailSpec::READOUT.to_string()],
        )?
        .remove(0);
        anyhow::ensure!(
            shape == [spec.readout_rows, h],
            "readout shape {shape:?} != [{}, {h}]",
            spec.readout_rows
        );
        Ok(Self {
            post_norm,
            gate,
            up,
            down,
            final_norm,
            readout,
        })
    }
}

/// A tensor that is trained or held fixed.
enum Param {
    Fixed(Tensor),
    Trained(Var),
}

impl Param {
    fn new(values: &[f32], shape: &[usize], train: bool, dev: &Device) -> Result<Self> {
        let t = Tensor::from_slice(values, shape, dev)?;
        Ok(if train {
            Self::Trained(Var::from_tensor(&t)?)
        } else {
            Self::Fixed(t)
        })
    }

    fn t(&self) -> &Tensor {
        match self {
            Self::Fixed(t) => t,
            Self::Trained(v) => v.as_tensor(),
        }
    }

    fn var(&self) -> Option<Var> {
        match self {
            Self::Trained(v) => Some(v.clone()),
            Self::Fixed(_) => None,
        }
    }
}

/// `x @ W^T + scale * (x @ A^T) @ B^T`.
struct Adapter {
    a: Var,
    b: Var,
}

struct Lora {
    gate: Adapter,
    up: Adapter,
    down: Adapter,
    readout: Adapter,
    scale: f64,
}

/// Deterministic values in `[-scale, scale]` (xorshift), so a run is reproducible.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn uniform(&mut self, scale: f32) -> f32 {
        ((self.next_u64() >> 40) as f32 / (1u64 << 23) as f32 - 1.0) * scale
    }
    fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            let j = (self.next_u64() % (i as u64 + 1)) as usize;
            items.swap(i, j);
        }
    }
}

impl Adapter {
    fn new(out: usize, inp: usize, rank: usize, rng: &mut Rng, dev: &Device) -> Result<Self> {
        let bound = (1.0 / inp as f32).sqrt();
        let a: Vec<f32> = (0..rank * inp).map(|_| rng.uniform(bound)).collect();
        Ok(Self {
            a: Var::from_tensor(&Tensor::from_vec(a, (rank, inp), dev)?)?,
            // Zero B: training starts from the unchanged model.
            b: Var::zeros((out, rank), DType::F32, dev)?,
        })
    }

    fn delta(&self, x: &Tensor, rows: Option<usize>, scale: f64) -> Result<Tensor> {
        let b = match rows {
            Some(k) => self.b.as_tensor().narrow(0, 0, k)?,
            None => self.b.as_tensor().clone(),
        };
        Ok((x.matmul(&self.a.as_tensor().t()?)?.matmul(&b.t()?)? * scale)?)
    }

    /// `W + scale * B @ A`, row-major.
    fn merge(
        &self,
        base: &[f32],
        shape: (usize, usize),
        scale: f64,
        dev: &Device,
    ) -> Result<Vec<f32>> {
        let w = Tensor::from_slice(base, shape, dev)?;
        let delta = (self.b.as_tensor().matmul(self.a.as_tensor())? * scale)?;
        Ok((w + delta)?.flatten_all()?.to_vec1::<f32>()?)
    }
}

/// The replica of the decision tail.
struct TailNet {
    spec: TailSpec,
    post_norm: Param,
    gate: Param,
    up: Param,
    down: Param,
    final_norm: Param,
    readout: Param,
    lora: Option<Lora>,
}

fn rms_norm_1p(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    let var = x.sqr()?.mean_keepdim(D::Minus1)?;
    let inv = (var + eps)?.sqrt()?.recip()?;
    Ok(x.broadcast_mul(&inv)?.broadcast_mul(&(weight + 1.0)?)?)
}

impl TailNet {
    fn new(
        spec: &TailSpec,
        w: &TailWeights,
        mode: TuneMode,
        cfg: &FinetuneConfig,
        dev: &Device,
    ) -> Result<Self> {
        let (h, i, r) = (spec.hidden, spec.intermediate, spec.readout_rows);
        let full = mode == TuneMode::TailFull;
        let head = full || mode == TuneMode::Head;
        let lora = if mode == TuneMode::TailLora {
            let rank = cfg.lora_rank.max(1);
            let mut rng = Rng::new(cfg.seed ^ 0x10_4A);
            Some(Lora {
                gate: Adapter::new(i, h, rank, &mut rng, dev)?,
                up: Adapter::new(i, h, rank, &mut rng, dev)?,
                down: Adapter::new(h, i, rank, &mut rng, dev)?,
                readout: Adapter::new(r, h, rank, &mut rng, dev)?,
                scale: f64::from(cfg.lora_alpha) / rank as f64,
            })
        } else {
            None
        };
        Ok(Self {
            spec: spec.clone(),
            post_norm: Param::new(&w.post_norm, &[h], full, dev)?,
            gate: Param::new(&w.gate, &[i, h], full, dev)?,
            up: Param::new(&w.up, &[i, h], full, dev)?,
            down: Param::new(&w.down, &[h, i], full, dev)?,
            final_norm: Param::new(&w.final_norm, &[h], full, dev)?,
            readout: Param::new(&w.readout, &[r, h], head, dev)?,
            lora,
        })
    }

    fn vars(&self) -> Vec<Var> {
        let mut vars: Vec<Var> = [
            &self.post_norm,
            &self.gate,
            &self.up,
            &self.down,
            &self.final_norm,
            &self.readout,
        ]
        .iter()
        .filter_map(|p| p.var())
        .collect();
        if let Some(l) = &self.lora {
            for a in [&l.gate, &l.up, &l.down, &l.readout] {
                vars.push(a.a.clone());
                vars.push(a.b.clone());
            }
        }
        vars
    }

    /// Logits `[batch, options]` for tail inputs `[batch, hidden]`.
    fn forward(&self, x: &Tensor, options: usize) -> Result<Tensor> {
        let lin = |x: &Tensor,
                   w: &Param,
                   adapter: Option<&Adapter>,
                   rows: Option<usize>|
         -> Result<Tensor> {
            let w = match rows {
                Some(k) => w.t().narrow(0, 0, k)?,
                None => w.t().clone(),
            };
            let y = x.matmul(&w.t()?)?;
            Ok(match (adapter, &self.lora) {
                (Some(a), Some(l)) => (y + a.delta(x, rows, l.scale)?)?,
                _ => y,
            })
        };
        let l = self.lora.as_ref();
        let post = rms_norm_1p(x, self.post_norm.t(), self.spec.eps)?;
        let g = lin(&post, &self.gate, l.map(|l| &l.gate), None)?;
        let u = lin(&post, &self.up, l.map(|l| &l.up), None)?;
        let act = (candle_nn::ops::silu(&g)? * u)?;
        let mlp = lin(&act, &self.down, l.map(|l| &l.down), None)?;
        let out = (x + mlp)?;
        let normed = rms_norm_1p(&out, self.final_norm.t(), self.spec.eps)?;
        let logits = lin(&normed, &self.readout, l.map(|l| &l.readout), Some(options))?;
        Ok((logits / f64::from(self.spec.temperature))?)
    }

    /// Trained tensors by file, merged for LoRA.
    fn updates(&self, base: &TailWeights, dev: &Device) -> Result<TensorUpdates> {
        let (h, i, r) = (
            self.spec.hidden,
            self.spec.intermediate,
            self.spec.readout_rows,
        );
        let mut model: BTreeMap<String, Vec<f32>> = BTreeMap::new();
        let mut readout: BTreeMap<String, Vec<f32>> = BTreeMap::new();
        let values = |p: &Param| -> Result<Vec<f32>> { Ok(p.t().flatten_all()?.to_vec1::<f32>()?) };
        if let Some(l) = &self.lora {
            model.insert(
                self.spec.gate_name(),
                l.gate.merge(&base.gate, (i, h), l.scale, dev)?,
            );
            model.insert(
                self.spec.up_name(),
                l.up.merge(&base.up, (i, h), l.scale, dev)?,
            );
            model.insert(
                self.spec.down_name(),
                l.down.merge(&base.down, (h, i), l.scale, dev)?,
            );
            readout.insert(
                TailSpec::READOUT.into(),
                l.readout.merge(&base.readout, (r, h), l.scale, dev)?,
            );
        } else {
            let named = [
                (self.spec.post_norm_name(), &self.post_norm),
                (self.spec.gate_name(), &self.gate),
                (self.spec.up_name(), &self.up),
                (self.spec.down_name(), &self.down),
                (TailSpec::FINAL_NORM.to_string(), &self.final_norm),
            ];
            for (name, p) in named {
                if p.var().is_some() {
                    model.insert(name, values(p)?);
                }
            }
            if self.readout.var().is_some() {
                readout.insert(TailSpec::READOUT.into(), values(&self.readout)?);
            }
        }
        let mut out = TensorUpdates::new();
        if !model.is_empty() {
            out.insert("model.safetensors".into(), model);
        }
        if !readout.is_empty() {
            out.insert("readout.safetensors".into(), readout);
        }
        Ok(out)
    }
}

/// A batch on the device: inputs, labels, and the mask of options each sample lacks.
struct Batch {
    x: Tensor,
    labels: Tensor,
    mask: Tensor,
    labels_cpu: Vec<u32>,
}

fn make_batch(
    examples: &[&TrainExample],
    options: usize,
    hidden: usize,
    dev: &Device,
) -> Result<Batch> {
    let n = examples.len();
    let mut x = Vec::with_capacity(n * hidden);
    let mut mask = Vec::with_capacity(n * options);
    let mut labels = Vec::with_capacity(n);
    for e in examples {
        x.extend_from_slice(&e.tail_input);
        mask.extend((0..options).map(|j| if j < e.num_options { 0.0 } else { MASKED }));
        labels.push(e.label as u32);
    }
    Ok(Batch {
        x: Tensor::from_vec(x, (n, hidden), dev)?,
        labels: Tensor::from_slice(&labels, n, dev)?,
        mask: Tensor::from_vec(mask, (n, options), dev)?,
        labels_cpu: labels,
    })
}

fn batch_loss(net: &TailNet, b: &Batch, options: usize) -> Result<(Tensor, usize)> {
    let logits = (net.forward(&b.x, options)? + &b.mask)?;
    let log_probs = candle_nn::ops::log_softmax(&logits, D::Minus1)?;
    let loss = candle_nn::loss::nll(&log_probs, &b.labels)?;
    let pred = logits.argmax(D::Minus1)?.to_vec1::<u32>()?;
    let correct = pred
        .iter()
        .zip(&b.labels_cpu)
        .filter(|(p, l)| p == l)
        .count();
    Ok((loss, correct))
}

/// Mean loss and accuracy (%) over all examples, without training.
fn evaluate(net: &TailNet, batches: &[Batch], options: usize) -> Result<(f32, f64)> {
    let (mut total, mut correct, mut n) = (0.0f64, 0usize, 0usize);
    for b in batches {
        let (loss, c) = batch_loss(net, b, options)?;
        let size = b.labels_cpu.len();
        total += f64::from(loss.to_scalar::<f32>()?) * size as f64;
        correct += c;
        n += size;
    }
    Ok((
        (total / n.max(1) as f64) as f32,
        100.0 * correct as f64 / n.max(1) as f64,
    ))
}

/// Decision logits of the unmodified tail for one cached input, to check the replica against the
/// engine.
pub fn replica_logits(dir: &Path, tail_input: &[f32], options: usize) -> Result<Vec<f32>> {
    let spec = TailSpec::from_checkpoint(dir)?;
    let weights = TailWeights::load(dir, &spec)?;
    let dev = Device::Cpu;
    let net = TailNet::new(
        &spec,
        &weights,
        TuneMode::Head,
        &FinetuneConfig::default(),
        &dev,
    )?;
    let x = Tensor::from_slice(tail_input, (1, spec.hidden), &dev)?;
    Ok(net.forward(&x, options)?.flatten_all()?.to_vec1::<f32>()?)
}

/// Fine-tune the tail of the checkpoint at `base_dir` on `examples` with `mode`.
///
/// Checks `guard` before every step and stops with [`AttemptFailure::OutOfMemory`] when the
/// process grows past the budget, or [`AttemptFailure::Diverged`] when the loss is not finite, so
/// the caller can fall back to a weaker mode.
pub fn finetune_tail(
    base_dir: &Path,
    examples: &[TrainExample],
    mode: TuneMode,
    cfg: &FinetuneConfig,
    guard: &BudgetGuard,
) -> Result<FinetuneOutput> {
    anyhow::ensure!(
        mode.is_finetune(),
        "{} is not a fine-tune mode",
        mode.as_str()
    );
    anyhow::ensure!(
        !examples.is_empty(),
        "no training examples with a cached tail input"
    );
    let spec = TailSpec::from_checkpoint(base_dir)?;
    for e in examples {
        anyhow::ensure!(
            e.tail_input.len() == spec.hidden,
            "tail input has {} values, the model's hidden size is {}",
            e.tail_input.len(),
            spec.hidden
        );
        anyhow::ensure!(
            e.label < e.num_options && e.num_options <= spec.readout_rows,
            "example with {} options and label {}",
            e.num_options,
            e.label
        );
    }
    guard.check("before loading the tail")?;
    let weights = TailWeights::load(base_dir, &spec)?;
    let dev = Device::Cpu;
    let net = TailNet::new(&spec, &weights, mode, cfg, &dev)?;
    let vars = net.vars();
    let trainable_params: usize = vars.iter().map(|v| v.elem_count()).sum();
    let lr = cfg
        .learning_rate
        .unwrap_or_else(|| default_learning_rate(mode));
    if cfg.layer.optimizer.kind() != OptimizerKind::AdamW {
        tracing::warn!(
            "finetune {}: the tail modes train with adamw; {} applies to lora and lora_back",
            mode.as_str(),
            cfg.layer.optimizer.kind().as_str()
        );
    }
    let mut opt = AdamW::new(
        vars,
        ParamsAdamW {
            lr,
            weight_decay: 0.0,
            ..Default::default()
        },
    )?;

    let options = examples.iter().map(|e| e.num_options).max().unwrap_or(1);
    let batch_size = cfg.batch_size.max(1);
    let all: Vec<&TrainExample> = examples.iter().collect();
    let eval_batches: Vec<Batch> = all
        .chunks(batch_size)
        .map(|c| make_batch(c, options, spec.hidden, &dev))
        .collect::<Result<_>>()?;
    let (loss0, acc_before) = evaluate(&net, &eval_batches, options)?;
    tracing::info!(
        "finetune {}: {} examples, {trainable_params} trainable params, lr {lr:e}, loss {loss0:.4}, \
         train acc {acc_before:.2}%",
        mode.as_str(),
        examples.len()
    );
    let mut losses = vec![loss0];
    let mut rng = Rng::new(cfg.seed);
    let mut order: Vec<usize> = (0..examples.len()).collect();
    let mut steps = 0usize;
    for epoch in 0..cfg.epochs {
        rng.shuffle(&mut order);
        for chunk in order.chunks(batch_size) {
            guard.check(&format!(
                "{} fine-tune epoch {epoch} step {steps}",
                mode.as_str()
            ))?;
            let picked: Vec<&TrainExample> = chunk.iter().map(|&k| &examples[k]).collect();
            let batch = make_batch(&picked, options, spec.hidden, &dev)?;
            let (loss, _) = batch_loss(&net, &batch, options)?;
            let value = loss.to_scalar::<f32>()?;
            if !value.is_finite() {
                return Err(AttemptFailure::Diverged(format!(
                    "{} fine-tune loss is {value} at step {steps}",
                    mode.as_str()
                ))
                .into());
            }
            opt.backward_step(&loss)?;
            steps += 1;
        }
        let (loss, acc) = evaluate(&net, &eval_batches, options)?;
        tracing::info!(
            "finetune {} epoch {}: loss {loss:.4}, train acc {acc:.2}%",
            mode.as_str(),
            epoch + 1
        );
        losses.push(loss);
    }
    let (_, acc_after) = evaluate(&net, &eval_batches, options)?;
    guard.check("before merging")?;
    let updates = net.updates(&weights, &dev)?;
    Ok(FinetuneOutput {
        mode,
        losses,
        train_accuracy_before_pct: acc_before,
        train_accuracy_after_pct: acc_after,
        trainable_params,
        steps,
        learning_rate: lr,
        optimizer: OptimizerKind::AdamW,
        updates,
        ops: Vec::new(),
    })
}
