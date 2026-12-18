//! Differentiable training path of the decision model with LoRA adapters on many layers.
//!
//! The inference path stays as it is (fused scan kernels, `softmax_last_dim`, the cached prefix).
//! This path shares the very same weight tensors (cloning a `candle` tensor only bumps a reference
//! count, so the frozen weights are not held twice) and recomputes each layer with ordinary
//! differentiable operations: RMSNorm and softmax from primitive ops, attention as two matmuls,
//! and the Gated DeltaNet recurrence through [`crate::gdn::gdn_scan`], whose backward pass keeps
//! one state per chunk of tokens.
//!
//! Low-rank adapters `W + (alpha / r) * B A` are trained in F32 on top of frozen weights in the
//! runtime dtype (BF16 on Metal and CUDA, F32 on the CPU). Gradients are computed one layer at a
//! time (gradient checkpointing): the forward pass keeps only each layer's input, and the backward
//! pass recomputes one layer, backpropagates through it and moves on. Layers below the first adapter
//! are never recomputed.

use super::{FullAttention, GatedDeltaNet, LayerAttn, Qwen35DecisionModel};
use crate::accel::{self, Linear, Op};
use crate::config::AttentionMode;
use crate::gdn::{gdn_scan, DEFAULT_CHUNK};
use anyhow::{Context, Result};
use candle_core::{DType, Device, Tensor, Var, D};
use candle_nn::Module;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::time::Instant;

/// Every projection an adapter can be put on. Full-attention layers have the first four, Gated
/// DeltaNet layers the next three, and every layer the MLP's three.
pub const LORA_MODULES: [&str; 10] = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
];

/// Where adapters go and how they train.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoraConfig {
    pub rank: usize,
    pub alpha: f32,
    /// First decoder layer with adapters and one past the last; `None` puts them on every layer.
    pub layers: Option<(usize, usize)>,
    /// Projections with adapters, names from [`LORA_MODULES`].
    pub modules: Vec<String>,
    pub seed: u64,
    /// Recompute layers in the backward pass instead of keeping their activations.
    pub checkpointing: bool,
    /// Tokens per chunk of the scan's backward pass.
    pub scan_chunk: usize,
}

impl Default for LoraConfig {
    fn default() -> Self {
        Self {
            rank: 16,
            alpha: 16.0,
            layers: None,
            modules: LORA_MODULES.iter().map(|m| m.to_string()).collect(),
            seed: 42,
            checkpointing: true,
            scan_chunk: DEFAULT_CHUNK,
        }
    }
}

impl LoraConfig {
    pub fn scale(&self) -> f64 {
        f64::from(self.alpha) / self.rank.max(1) as f64
    }

    /// The layer range for a model of `layers` layers.
    pub fn layer_range(&self, layers: usize) -> (usize, usize) {
        match self.layers {
            Some((a, b)) => (a.min(layers), b.min(layers)),
            None => (0, layers),
        }
    }
}

/// A prompt ready for the training path: what [`crate::DecisionEngine::prepare_train_input`] gives.
#[derive(Debug, Clone)]
pub struct TrainInput {
    pub ids: Vec<u32>,
    pub positions: Vec<[u32; 3]>,
    pub state_len: usize,
    /// Merged vision features `[image tokens, hidden]`, computed without gradients.
    pub vision: Option<Tensor>,
}

/// One trained low-rank update `W += scale * u v^T`, ready for the checkpoint writer.
#[derive(Debug, Clone)]
pub struct LoraFactor {
    /// Tensor name in `model.safetensors`.
    pub tensor: String,
    pub rows: usize,
    pub cols: usize,
    pub rank: usize,
    pub scale: f32,
    /// `B`, `[rows, rank]` row-major.
    pub u: Vec<f32>,
    /// `A^T`, `[cols, rank]` row-major.
    pub v: Vec<f32>,
}

struct Adapter {
    layer: usize,
    tensor: String,
    a: Var,
    b: Var,
}

/// Gradients summed over the examples of one optimizer step, two per adapter (`A`, `B`).
///
/// The sums live in buffers allocated once, right after a GPU sync, and are updated in place.
/// candle's Metal pool hands a new tensor the smallest free buffer that fits, so a small gradient
/// computed in the middle of a backward pass can land in a large activation buffer; keeping it
/// across layers would keep that buffer.
pub struct LoraGrads {
    sums: Vec<Var>,
    touched: Vec<bool>,
}

impl LoraGrads {
    pub fn is_empty(&self) -> bool {
        !self.touched.iter().any(|&t| t)
    }

    fn get(&self, i: usize) -> Option<&Tensor> {
        self.touched[i].then(|| self.sums[i].as_tensor())
    }
}

/// What one example asks of the model. `labels` are the options that count as correct.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Objective<'a> {
    /// Cross-entropy: `-log p(labels)`.
    CrossEntropy { labels: &'a [usize] },
    /// Penalty of a prompt whose instruction belongs to another sample: the right answer of the
    /// original instruction may not become more likely than the base model makes it,
    /// `max(0, log p(labels) - base_log_prob)`. Nothing is asked below the base probability.
    NoRise {
        labels: &'a [usize],
        base_log_prob: f32,
    },
}

impl<'a> Objective<'a> {
    fn labels(&self) -> &'a [usize] {
        match self {
            Self::CrossEntropy { labels } | Self::NoRise { labels, .. } => labels,
        }
    }
}

/// Loss of one example.
#[derive(Debug, Clone)]
pub struct LossOutput {
    pub loss: f32,
    pub probabilities: Vec<f32>,
}

impl LossOutput {
    /// `log` of the probability mass on `labels`.
    pub fn log_prob(&self, labels: &[usize]) -> f32 {
        log_mass(&self.probabilities, labels)
    }
}

fn log_mass(probabilities: &[f32], labels: &[usize]) -> f32 {
    let mass: f32 = labels.iter().filter_map(|&l| probabilities.get(l)).sum();
    mass.max(f32::MIN_POSITIVE).ln()
}

/// Deterministic uniform values in `[-scale, scale]` (xorshift).
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    fn uniform(&mut self, scale: f32) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 23) as f32 - 1.0) * scale
    }
}

/// AdamW state of one parameter.
struct Moments {
    m: Tensor,
    v: Tensor,
}

/// Optimizer settings.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AdamWConfig {
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub weight_decay: f64,
    /// Clip the global gradient norm to this value (0 disables).
    pub max_grad_norm: f64,
}

impl Default for AdamWConfig {
    fn default() -> Self {
        Self {
            lr: 1e-4,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
            max_grad_norm: 1.0,
        }
    }
}

/// The model with adapters, for training.
pub struct LoraModel<'m> {
    model: &'m Qwen35DecisionModel,
    cfg: LoraConfig,
    mode: AttentionMode,
    temperature: f32,
    adapters: Vec<Adapter>,
    /// Adapter index by layer and projection name.
    by_layer: Vec<HashMap<&'static str, usize>>,
    /// Per Gated DeltaNet layer: convolution taps `[kernel, qkv]`, `A_log` and `dt_bias`.
    gdn_consts: Vec<Option<(Tensor, Tensor, Tensor)>>,
    moments: Vec<Moments>,
    steps: u64,
}

fn module_weights(attn: &LayerAttn) -> Vec<(&'static str, &'static str, &Linear)> {
    match attn {
        LayerAttn::Full(f) => vec![
            ("self_attn", "q_proj", &f.q_proj),
            ("self_attn", "k_proj", &f.k_proj),
            ("self_attn", "v_proj", &f.v_proj),
            ("self_attn", "o_proj", &f.o_proj),
        ],
        LayerAttn::Linear(g) => vec![
            ("linear_attn", "in_proj_qkv", &g.in_proj_qkv),
            ("linear_attn", "in_proj_z", &g.in_proj_z),
            ("linear_attn", "out_proj", &g.out_proj),
        ],
    }
}

impl<'m> LoraModel<'m> {
    /// Adapters on `model` as `cfg` says, `B` zero so the model starts unchanged.
    pub fn new(
        model: &'m Qwen35DecisionModel,
        cfg: LoraConfig,
        mode: AttentionMode,
        temperature: f32,
    ) -> Result<Self> {
        anyhow::ensure!(cfg.rank > 0, "LoRA rank must be positive");
        anyhow::ensure!(
            model.pointer.is_none(),
            "the training path does not model a pointer readout; use WSP for this model"
        );
        for m in &cfg.modules {
            anyhow::ensure!(
                LORA_MODULES.contains(&m.as_str()),
                "unknown LoRA module '{m}' (expected one of {LORA_MODULES:?})"
            );
        }
        let device = &model.device;
        let n_layers = model.layers.len();
        let (first, end) = cfg.layer_range(n_layers);
        anyhow::ensure!(
            first < end,
            "the LoRA layer range {:?} is empty",
            cfg.layers
        );
        let mut rng = Rng::new(cfg.seed ^ 0x10_4A);
        let mut adapters = Vec::new();
        let mut by_layer = vec![HashMap::new(); n_layers];
        let mut gdn_consts = Vec::with_capacity(n_layers);
        for (l, layer) in model.layers.iter().enumerate() {
            gdn_consts.push(match &layer.attn {
                LayerAttn::Linear(g) => Some(gdn_constants(g, device)?),
                LayerAttn::Full(_) => None,
            });
            if l < first || l >= end {
                continue;
            }
            let mut weights = module_weights(&layer.attn);
            weights.extend([
                ("mlp", "gate_proj", &layer.mlp.gate_proj),
                ("mlp", "up_proj", &layer.mlp.up_proj),
                ("mlp", "down_proj", &layer.mlp.down_proj),
            ]);
            for (block, module, linear) in weights {
                if !cfg.modules.iter().any(|m| m == module) {
                    continue;
                }
                let (out, inp) = linear.weight().dims2()?;
                let bound = (1.0 / inp as f32).sqrt();
                let a: Vec<f32> = (0..cfg.rank * inp).map(|_| rng.uniform(bound)).collect();
                by_layer[l].insert(module, adapters.len());
                adapters.push(Adapter {
                    layer: l,
                    tensor: format!("language_model.layers.{l}.{block}.{module}.weight"),
                    a: Var::from_tensor(&Tensor::from_vec(a, (cfg.rank, inp), device)?)?,
                    b: Var::zeros((out, cfg.rank), DType::F32, device)?,
                });
            }
        }
        anyhow::ensure!(
            !adapters.is_empty(),
            "no projection matches the LoRA modules"
        );
        let moments = adapters
            .iter()
            .flat_map(|ad| [&ad.a, &ad.b])
            .map(|v| {
                Ok(Moments {
                    m: v.as_tensor().zeros_like()?,
                    v: v.as_tensor().zeros_like()?,
                })
            })
            .collect::<Result<_>>()?;
        tracing::info!(
            "lora: {} adapters on layers {first}..{end}, rank {}, alpha {}, {} trainable params, \
             checkpointing {}",
            adapters.len(),
            cfg.rank,
            cfg.alpha,
            adapters
                .iter()
                .map(|a| a.a.elem_count() + a.b.elem_count())
                .sum::<usize>(),
            cfg.checkpointing
        );
        Ok(Self {
            model,
            cfg,
            mode,
            temperature: temperature.max(1e-6),
            adapters,
            by_layer,
            gdn_consts,
            moments,
            steps: 0,
        })
    }

    pub fn config(&self) -> &LoraConfig {
        &self.cfg
    }

    pub fn trainable_params(&self) -> usize {
        self.adapters
            .iter()
            .map(|a| a.a.elem_count() + a.b.elem_count())
            .sum()
    }

    pub fn adapter_count(&self) -> usize {
        self.adapters.len()
    }

    /// Wait for the GPU, so the buffers of the layer just computed return to the pool. candle's
    /// Metal allocator only reuses a buffer once no command buffer in flight holds it, so without
    /// this a whole backward pass keeps every buffer it ever allocated.
    fn release(&self) -> Result<()> {
        if !self.model.device.is_cpu() {
            self.model.device.synchronize()?;
        }
        Ok(())
    }

    fn first_adapter_layer(&self) -> usize {
        self.adapters.iter().map(|a| a.layer).min().unwrap_or(0)
    }

    pub fn new_grads(&self) -> Result<LoraGrads> {
        self.release()?;
        let sums = self
            .adapters
            .iter()
            .flat_map(|a| [&a.a, &a.b])
            .map(|v| Var::zeros(v.shape(), DType::F32, v.device()))
            .collect::<candle_core::Result<Vec<_>>>()?;
        Ok(LoraGrads {
            touched: vec![false; sums.len()],
            sums,
        })
    }

    fn lin(&self, layer: usize, module: &str, base: &Linear, x: &Tensor) -> Result<Tensor> {
        let y = frozen_linear(base, x)?;
        let Some(&i) = self.by_layer[layer].get(module) else {
            return Ok(y);
        };
        let ad = &self.adapters[i];
        let (b, t, inp) = x.dims3()?;
        let out = y.dim(2)?;
        let x = x.to_dtype(DType::F32)?.reshape((b * t, inp))?;
        let down = accel::matmul(Op::Lora, &x, &ad.a.as_tensor().t()?)?;
        let delta = accel::matmul(Op::Lora, &down, &ad.b.as_tensor().t()?)?.reshape((b, t, out))?;
        let delta = (delta * self.cfg.scale())?.to_dtype(y.dtype())?;
        Ok((y + delta)?)
    }

    fn gdn(&self, l: usize, g: &GatedDeltaNet, x: &Tensor) -> Result<Tensor> {
        let (_, t, _) = x.dims3()?;
        let w = &g.weights;
        let (nh, dv) = (w.num_heads, w.head_v_dim);
        let f32 = |y: Tensor| -> Result<Tensor> { Ok(y.squeeze(0)?.to_dtype(DType::F32)?) };
        let qkv = f32(self.lin(l, "in_proj_qkv", &g.in_proj_qkv, x)?)?;
        let a = f32(frozen_linear(&g.in_proj_a, x)?)?;
        let b = f32(frozen_linear(&g.in_proj_b, x)?)?;
        let (conv, a_log, dt_bias) = self.gdn_consts[l]
            .as_ref()
            .context("layer has no Gated DeltaNet constants")?;
        let core = gdn_core(
            &qkv,
            &a,
            &b,
            conv,
            a_log,
            dt_bias,
            (nh, w.head_k_dim, dv),
            self.cfg.scan_chunk,
        )?;
        let z = self
            .lin(l, "in_proj_z", &g.in_proj_z, x)?
            .reshape((1, t, nh, dv))?;
        let normed = g
            .norm
            .forward(&core.unsqueeze(0)?, &z)?
            .reshape((1, t, nh * dv))?
            .to_dtype(x.dtype())?;
        self.lin(l, "out_proj", &g.out_proj, &normed)
    }

    fn attention(
        &self,
        l: usize,
        fa: &FullAttention,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (b, seq_len, _) = x.dims3()?;
        let (nh, nkv, hd) = (fa.num_heads, fa.num_kv_heads, fa.head_dim);
        let qp = self
            .lin(l, "q_proj", &fa.q_proj, x)?
            .reshape((b, seq_len, nh, hd * 2))?;
        let q = qp.narrow(3, 0, hd)?;
        let gate = qp.narrow(3, hd, hd)?;
        let q = fa.q_norm.forward(&q)?.transpose(1, 2)?.contiguous()?;
        let k = self
            .lin(l, "k_proj", &fa.k_proj, x)?
            .reshape((b, seq_len, nkv, hd))?;
        let k = fa.k_norm.forward(&k)?.transpose(1, 2)?.contiguous()?;
        let v = self
            .lin(l, "v_proj", &fa.v_proj, x)?
            .reshape((b, seq_len, nkv, hd))?
            .transpose(1, 2)?
            .contiguous()?;
        let q = fa.apply_partial_rope(&q, cos, sin)?;
        let k = fa.apply_partial_rope(&k, cos, sin)?;
        let k = super::repeat_kv(&k, nh / nkv)?;
        let v = super::repeat_kv(&v, nh / nkv)?;
        let scores = (accel::matmul(Op::Attention, &q, &k.transpose(2, 3)?.contiguous()?)?
            * fa.scaling)?
            .to_dtype(DType::F32)?;
        let scores = match mask {
            Some(m) => scores.broadcast_add(m)?,
            None => scores,
        };
        let probs = softmax(&scores)?.to_dtype(v.dtype())?;
        let attn = accel::matmul(Op::Attention, &probs, &v)?
            .transpose(1, 2)?
            .contiguous()?;
        let gate_sig = sigmoid(&gate.to_dtype(DType::F32)?)?.to_dtype(attn.dtype())?;
        let gated = (attn * gate_sig)?.reshape((b, seq_len, nh * hd))?;
        self.lin(l, "o_proj", &fa.o_proj, &gated)
    }

    fn layer(
        &self,
        l: usize,
        hidden: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let layer = &self.model.layers[l];
        let normed = layer.input_layernorm.forward(hidden)?;
        let attn = match &layer.attn {
            LayerAttn::Linear(g) => self.gdn(l, g, &normed)?,
            LayerAttn::Full(fa) => self.attention(l, fa, &normed, cos, sin, mask)?,
        };
        let h = (hidden + attn)?;
        let post = layer.post_attention_layernorm.forward(&h)?;
        let mlp = &layer.mlp;
        let g = self.lin(l, "gate_proj", &mlp.gate_proj, &post)?.silu()?;
        let u = self.lin(l, "up_proj", &mlp.up_proj, &post)?;
        let down = self.lin(l, "down_proj", &mlp.down_proj, &(g * u)?)?;
        Ok((h + down)?)
    }

    /// Option logits `[options]` (after the temperature) from the hidden states `[1, L, D]`.
    fn head(&self, hidden: &Tensor, options: usize) -> Result<Tensor> {
        let len = hidden.dim(1)?;
        let last = self
            .model
            .norm
            .forward(&hidden.narrow(1, len - 1, 1)?)?
            .flatten_all()?
            .to_dtype(DType::F32)?;
        let rows = self.model.readout.narrow(0, 0, options)?;
        let logits = rows.matmul(&last.unsqueeze(1)?)?.flatten_all()?;
        Ok((logits / f64::from(self.temperature))?)
    }

    fn inputs(&self, input: &TrainInput) -> Result<(Tensor, Tensor, Tensor, Option<Tensor>)> {
        anyhow::ensure!(!input.ids.is_empty(), "empty prompt");
        anyhow::ensure!(
            input.ids.len() == input.positions.len(),
            "token ids and positions differ in length"
        );
        let hidden = self.model.embed(&input.ids, input.vision.as_ref())?;
        let (cos, sin) = self.model.build_mrope(&input.positions)?;
        let mask =
            self.model
                .build_full_attn_mask(input.ids.len(), self.mode, Some(input.state_len))?;
        Ok((hidden, cos, sin, mask))
    }

    /// Logits of the options of `input` with the current adapters, without gradients.
    pub fn logits(&self, input: &TrainInput, options: usize) -> Result<Vec<f32>> {
        let (mut h, cos, sin, mask) = self.inputs(input)?;
        for l in 0..self.model.layers.len() {
            h = forward_only(|| self.layer(l, &h, &cos, &sin, mask.as_ref()))?.detach();
            self.release()?;
        }
        Ok(self
            .head(&h, options)?
            .to_device(&Device::Cpu)?
            .to_vec1::<f32>()?)
    }

    /// `log` of the probability mass the current adapters put on `labels`. Before the first step
    /// this is the base model's value, what [`Objective::NoRise`] compares against.
    pub fn log_prob(&self, input: &TrainInput, labels: &[usize], options: usize) -> Result<f32> {
        let logits = self.logits(input, options)?;
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exp: Vec<f32> = logits.iter().map(|l| (l - max).exp()).collect();
        let sum: f32 = exp.iter().sum();
        let probabilities: Vec<f32> = exp.iter().map(|e| e / sum).collect();
        Ok(log_mass(&probabilities, labels))
    }

    /// Cross-entropy of the right answer among `options` (`-log` of the probability mass on
    /// `labels`, every option that counts as correct), and its gradients added to `grads` after
    /// multiplying by `weight` (for example `1 / batch`).
    pub fn accumulate(
        &self,
        input: &TrainInput,
        labels: &[usize],
        options: usize,
        weight: f64,
        grads: &mut LoraGrads,
    ) -> Result<LossOutput> {
        self.accumulate_objective(
            input,
            Objective::CrossEntropy { labels },
            options,
            weight,
            grads,
        )
    }

    /// The loss of `objective` on one prompt, with its gradients added to `grads` after
    /// multiplying by `weight`. A penalty that is not active costs a forward pass only.
    pub fn accumulate_objective(
        &self,
        input: &TrainInput,
        objective: Objective<'_>,
        options: usize,
        weight: f64,
        grads: &mut LoraGrads,
    ) -> Result<LossOutput> {
        let labels = objective.labels();
        anyhow::ensure!(
            !labels.is_empty()
                && labels.iter().all(|&l| l < options)
                && options <= self.model.readout.dim(0)?,
            "labels {labels:?} of {options} options"
        );
        let (hidden, cos, sin, mask) = self.inputs(input)?;
        let first = self.first_adapter_layer();
        let n_layers = self.model.layers.len();
        let mut h = hidden;
        for l in 0..first {
            h = forward_only(|| self.layer(l, &h, &cos, &sin, mask.as_ref()))?.detach();
            self.release()?;
        }
        if !self.cfg.checkpointing {
            let x = Var::from_tensor(&h)?;
            let mut y = x.as_tensor().clone();
            for l in first..n_layers {
                y = self.layer(l, &y, &cos, &sin, mask.as_ref())?;
            }
            let (loss, out) = self.loss(&y, objective, options)?;
            let Some(loss) = loss else { return Ok(out) };
            let store = (loss * weight)?.backward()?;
            self.collect(&store, first..n_layers, grads)?;
            return Ok(out);
        }
        // Forward: keep only the input of every layer that has to be recomputed.
        let mut saved = Vec::with_capacity(n_layers - first);
        for l in first..n_layers {
            saved.push(h.clone());
            h = forward_only(|| self.layer(l, &h, &cos, &sin, mask.as_ref()))?.detach();
            self.release()?;
        }
        let top = Var::from_tensor(&h)?;
        let (loss, out) = self.loss(top.as_tensor(), objective, options)?;
        let Some(loss) = loss else { return Ok(out) };
        let store = (loss * weight)?.backward()?;
        let mut grad = store
            .get(top.as_tensor())
            .context("no gradient reached the last layer")?
            .to_dtype(DType::F32)?
            .detach();
        drop(store);
        // Backward: one layer at a time, from the top.
        for l in (first..n_layers).rev() {
            let x = Var::from_tensor(&saved.pop().context("missing saved layer input")?)?;
            let y = self.layer(l, x.as_tensor(), &cos, &sin, mask.as_ref())?;
            let surrogate = (y.to_dtype(DType::F32)? * &grad)?.sum_all()?;
            let store = surrogate.backward()?;
            self.collect(&store, l..l + 1, grads)?;
            if l > first {
                grad = store
                    .get(x.as_tensor())
                    .context("no gradient reached a layer input")?
                    .to_dtype(DType::F32)?
                    .detach();
            }
            drop((store, y, surrogate, x));
            self.release()?;
        }
        Ok(out)
    }

    /// The loss to backpropagate (`None` when its gradient is zero) and its value.
    fn loss(
        &self,
        hidden: &Tensor,
        objective: Objective<'_>,
        options: usize,
    ) -> Result<(Option<Tensor>, LossOutput)> {
        let labels = objective.labels();
        let logits = self.head(hidden, options)?;
        let log_probs = candle_nn::ops::log_softmax(&logits, D::Minus1)?;
        let log_mass = if let [label] = labels {
            log_probs.narrow(0, *label, 1)?.sum_all()?
        } else {
            let idx = Tensor::from_iter(labels.iter().map(|&l| l as u32), logits.device())?;
            let picked = log_probs.index_select(&idx, 0)?;
            let max = picked.max_keepdim(0)?.detach();
            (picked.broadcast_sub(&max)?.exp()?.sum_keepdim(0)?.log()? + &max)?.sum_all()?
        };
        let probabilities = log_probs
            .detach()
            .exp()?
            .to_device(&Device::Cpu)?
            .to_vec1::<f32>()?;
        let loss = match objective {
            Objective::CrossEntropy { .. } => Some(log_mass.neg()?),
            Objective::NoRise { base_log_prob, .. } => {
                let value = log_mass.to_scalar::<f32>()?;
                // NaN stays active, so a diverged pass is reported instead of skipped.
                let inactive = value <= base_log_prob;
                (!inactive)
                    .then(|| log_mass - f64::from(base_log_prob))
                    .transpose()?
            }
        };
        let value = match &loss {
            Some(l) => l.to_scalar::<f32>()?,
            None => 0.0,
        };
        Ok((
            loss,
            LossOutput {
                loss: value,
                probabilities,
            },
        ))
    }

    fn collect(
        &self,
        store: &candle_core::backprop::GradStore,
        layers: std::ops::Range<usize>,
        grads: &mut LoraGrads,
    ) -> Result<()> {
        for (i, ad) in self.adapters.iter().enumerate() {
            if !layers.contains(&ad.layer) {
                continue;
            }
            for (j, var) in [&ad.a, &ad.b].into_iter().enumerate() {
                let Some(g) = store.get(var.as_tensor()) else {
                    continue;
                };
                let k = 2 * i + j;
                let sum = &grads.sums[k];
                if grads.touched[k] {
                    sum.set(&(sum.as_tensor() + g)?.detach())?;
                } else {
                    sum.set(&g.detach())?;
                    grads.touched[k] = true;
                }
            }
        }
        Ok(())
    }

    /// One AdamW step with the accumulated gradients, which are cleared. Returns the gradient norm
    /// before clipping.
    pub fn step(&mut self, grads: &mut LoraGrads, opt: &AdamWConfig) -> Result<f32> {
        let mut sq = 0f64;
        for k in 0..grads.sums.len() {
            if let Some(g) = grads.get(k) {
                sq += f64::from(g.sqr()?.sum_all()?.to_scalar::<f32>()?);
            }
        }
        let norm = sq.sqrt();
        anyhow::ensure!(norm.is_finite(), "gradient norm is {norm}");
        let clip = if opt.max_grad_norm > 0.0 && norm > opt.max_grad_norm {
            opt.max_grad_norm / norm
        } else {
            1.0
        };
        self.steps += 1;
        let t = self.steps as i32;
        let (bc1, bc2) = (1.0 - opt.beta1.powi(t), 1.0 - opt.beta2.powi(t));
        let vars: Vec<&Var> = self.adapters.iter().flat_map(|a| [&a.a, &a.b]).collect();
        for (k, (var, mom)) in vars.into_iter().zip(&mut self.moments).enumerate() {
            let Some(g) = grads.get(k) else { continue };
            // The sums are variables; detached so the moments do not record the update graph.
            let g = (g.detach() * clip)?;
            mom.m = ((&mom.m * opt.beta1)? + (&g * (1.0 - opt.beta1))?)?;
            mom.v = ((&mom.v * opt.beta2)? + (g.sqr()? * (1.0 - opt.beta2))?)?;
            let update = ((&mom.m / bc1)? / ((&mom.v / bc2)?.sqrt()? + opt.eps)?)?;
            let mut next = var.as_tensor().clone();
            if opt.weight_decay > 0.0 {
                next = (&next * (1.0 - opt.lr * opt.weight_decay))?;
            }
            var.set(&(next - (update * opt.lr)?)?)?;
        }
        grads.touched.fill(false);
        Ok(norm as f32)
    }

    /// The trained updates, `B` and `A^T` per adapted tensor, for merging into the weights.
    pub fn factors(&self) -> Result<Vec<LoraFactor>> {
        self.adapters
            .iter()
            .map(|ad| {
                let (rows, rank) = ad.b.dims2()?;
                let cols = ad.a.dim(1)?;
                Ok(LoraFactor {
                    tensor: ad.tensor.clone(),
                    rows,
                    cols,
                    rank,
                    scale: self.cfg.scale() as f32,
                    u: ad.b.flatten_all()?.to_device(&Device::Cpu)?.to_vec1()?,
                    v: ad
                        .a
                        .t()?
                        .contiguous()?
                        .flatten_all()?
                        .to_device(&Device::Cpu)?
                        .to_vec1()?,
                })
            })
            .collect()
    }

    /// Save the adapters (`<tensor>.lora_a`, `<tensor>.lora_b`) to a safetensors file.
    pub fn save(&self, path: &std::path::Path) -> Result<()> {
        let mut tensors = HashMap::new();
        for ad in &self.adapters {
            tensors.insert(format!("{}.lora_a", ad.tensor), ad.a.as_tensor().clone());
            tensors.insert(format!("{}.lora_b", ad.tensor), ad.b.as_tensor().clone());
        }
        candle_core::safetensors::save(&tensors, path)?;
        Ok(())
    }

    /// Load adapters written by [`Self::save`] with the same configuration.
    pub fn load(&mut self, path: &std::path::Path) -> Result<()> {
        let tensors = candle_core::safetensors::load(path, &self.model.device)?;
        for ad in &self.adapters {
            for (suffix, var) in [("lora_a", &ad.a), ("lora_b", &ad.b)] {
                let t = tensors
                    .get(&format!("{}.{suffix}", ad.tensor))
                    .with_context(|| format!("{} has no {}.{suffix}", path.display(), ad.tensor))?;
                var.set(&t.to_dtype(DType::F32)?)?;
            }
        }
        Ok(())
    }

    /// Save the adapters and the optimizer state, to continue training in another process.
    pub fn save_state(&self, path: &std::path::Path) -> Result<()> {
        let mut tensors = HashMap::new();
        for (i, ad) in self.adapters.iter().enumerate() {
            tensors.insert(format!("{i}.a"), ad.a.as_tensor().clone());
            tensors.insert(format!("{i}.b"), ad.b.as_tensor().clone());
        }
        for (k, mom) in self.moments.iter().enumerate() {
            tensors.insert(format!("{k}.m"), mom.m.clone());
            tensors.insert(format!("{k}.v"), mom.v.clone());
        }
        let steps = Tensor::new(&[self.steps as i64], &Device::Cpu)?;
        tensors.insert("steps".into(), steps);
        candle_core::safetensors::save(&tensors, path)?;
        Ok(())
    }

    /// Continue from [`Self::save_state`] of the same configuration.
    pub fn load_state(&mut self, path: &std::path::Path) -> Result<()> {
        self.release()?;
        let tensors = candle_core::safetensors::load(path, &self.model.device)?;
        let get = |name: String| {
            tensors
                .get(&name)
                .with_context(|| format!("{} has no {name}", path.display()))
        };
        for (i, ad) in self.adapters.iter().enumerate() {
            ad.a.set(get(format!("{i}.a"))?)?;
            ad.b.set(get(format!("{i}.b"))?)?;
        }
        for (k, mom) in self.moments.iter_mut().enumerate() {
            let (m, v) = (get(format!("{k}.m"))?, get(format!("{k}.v"))?);
            anyhow::ensure!(
                m.shape() == mom.m.shape() && v.shape() == mom.v.shape(),
                "optimizer state {k} of {} has another shape",
                path.display()
            );
            (mom.m, mom.v) = (m.clone(), v.clone());
        }
        let steps = get("steps".into())?.to_device(&Device::Cpu)?;
        self.steps = steps.to_vec1::<i64>()?.first().copied().unwrap_or(0) as u64;
        Ok(())
    }

    /// Set every `B` to small random values (tests: an untrained adapter has zero effect).
    pub fn randomize_b(&self, scale: f32, seed: u64) -> Result<()> {
        let mut rng = Rng::new(seed);
        for ad in &self.adapters {
            let (rows, rank) = ad.b.dims2()?;
            let values: Vec<f32> = (0..rows * rank).map(|_| rng.uniform(scale)).collect();
            ad.b.set(&Tensor::from_vec(values, (rows, rank), ad.b.device())?)?;
        }
        Ok(())
    }

    /// `(adapter tensor, A or B, flat index)` handles to every trainable value, for tests.
    pub fn param(&self, adapter: usize, b: bool) -> &Var {
        let ad = &self.adapters[adapter];
        if b {
            &ad.b
        } else {
            &ad.a
        }
    }

    pub fn grad<'g>(&self, grads: &'g LoraGrads, adapter: usize, b: bool) -> Option<&'g Tensor> {
        grads.get(2 * adapter + usize::from(b))
    }
}

/// `x W^T` of a frozen projection whose backward pass computes only the input gradient. candle's
/// matmul backward also builds the gradient of the right-hand side, which for a frozen weight is
/// a weight-sized tensor per projection that nothing reads.
fn frozen_linear(base: &Linear, x: &Tensor) -> Result<Tensor> {
    let values = base.forward(&x.detach())?;
    if !x.track_op() {
        return Ok(values);
    }
    let route = x.apply_op1_arc(std::sync::Arc::new(Box::new(InputGrad {
        weight: base.weight().clone(),
        op: base.op(),
    })))?;
    Ok((values + route)?)
}

/// Zeros of the projection's output shape in the forward pass; `grad W` in the backward pass.
struct InputGrad {
    weight: Tensor,
    op: Op,
}

impl InputGrad {
    fn out_shape(&self, layout: &candle_core::Layout) -> candle_core::Shape {
        let mut dims = layout.dims().to_vec();
        if let Some(last) = dims.last_mut() {
            *last = self.weight.dim(0).unwrap_or(0);
        }
        dims.into()
    }
}

impl candle_core::CustomOp1 for InputGrad {
    fn name(&self) -> &'static str {
        "frozen-linear-input-grad"
    }

    fn cpu_fwd(
        &self,
        storage: &candle_core::CpuStorage,
        layout: &candle_core::Layout,
    ) -> candle_core::Result<(candle_core::CpuStorage, candle_core::Shape)> {
        use candle_core::backend::{BackendDevice, BackendStorage};
        let shape = self.out_shape(layout);
        Ok((storage.device().zeros_impl(&shape, storage.dtype())?, shape))
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    fn metal_fwd(
        &self,
        storage: &candle_core::MetalStorage,
        layout: &candle_core::Layout,
    ) -> candle_core::Result<(candle_core::MetalStorage, candle_core::Shape)> {
        use candle_core::backend::{BackendDevice, BackendStorage};
        let shape = self.out_shape(layout);
        Ok((storage.device().zeros_impl(&shape, storage.dtype())?, shape))
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        storage: &candle_core::CudaStorage,
        layout: &candle_core::Layout,
    ) -> candle_core::Result<(candle_core::CudaStorage, candle_core::Shape)> {
        use candle_core::backend::{BackendDevice, BackendStorage};
        let shape = self.out_shape(layout);
        Ok((storage.device().zeros_impl(&shape, storage.dtype())?, shape))
    }

    fn bwd(
        &self,
        _arg: &Tensor,
        _res: &Tensor,
        grad_res: &Tensor,
    ) -> candle_core::Result<Option<Tensor>> {
        let w = self.weight.to_dtype(grad_res.dtype())?;
        Ok(Some(accel::matmul(self.op, grad_res, &w)?))
    }
}

fn gdn_constants(g: &GatedDeltaNet, device: &Device) -> Result<(Tensor, Tensor, Tensor)> {
    let w = &g.weights;
    let qkv = w.qkv_dim();
    let conv = Tensor::from_slice(w.conv_taps(), (qkv, w.conv_kernel), device)?
        .t()?
        .contiguous()?;
    let a_log = Tensor::from_slice(w.a_log(), w.num_heads, device)?;
    let dt_bias = Tensor::from_slice(w.dt_bias(), w.num_heads, device)?;
    Ok((conv, a_log, dt_bias))
}

/// Softmax over the last dimension from differentiable operations. Rows of `-inf` stay finite as
/// long as one entry is finite.
pub fn softmax(x: &Tensor) -> Result<Tensor> {
    let max = x.max_keepdim(D::Minus1)?.detach();
    let e = x.broadcast_sub(&max)?.exp()?;
    Ok(e.broadcast_div(&e.sum_keepdim(D::Minus1)?)?)
}

fn sigmoid(x: &Tensor) -> Result<Tensor> {
    Ok((x.neg()?.exp()? + 1.0)?.recip()?)
}

/// `log(1 + exp(x))` without overflow: `max(x, 0) + log(1 + exp(-|x|))`.
fn softplus(x: &Tensor) -> Result<Tensor> {
    Ok((x.relu()? + (x.abs()?.neg()?.exp()? + 1.0)?.log()?)?)
}

thread_local! {
    /// Set while a checkpointed forward pass runs whose graph is dropped: its scan needs no
    /// backward, so it takes the kernel that is faster forward.
    static FORWARD_ONLY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Run `f` as a forward pass whose gradient is never taken (see [`FORWARD_ONLY`]).
fn forward_only<T>(f: impl FnOnce() -> T) -> T {
    let before = FORWARD_ONLY.with(|c| c.replace(true));
    let out = f();
    FORWARD_ONLY.with(|c| c.set(before));
    out
}

/// One Gated DeltaNet layer from its raw projections to the scan output `[T, heads, dv]`, all F32
/// and differentiable in every input: `qkv` `[T, qkv]`, `a` and `b` `[T, heads]`, the convolution
/// taps `[kernel, qkv]`, `A_log` and `dt_bias` `[heads]`. Same arithmetic as
/// [`crate::scan::fused_scan`].
#[allow(clippy::too_many_arguments)]
pub fn gdn_core(
    qkv: &Tensor,
    a: &Tensor,
    b: &Tensor,
    conv: &Tensor,
    a_log: &Tensor,
    dt_bias: &Tensor,
    (nh, dk, dv): (usize, usize, usize),
    chunk: usize,
) -> Result<Tensor> {
    let (t, width) = qkv.dims2()?;
    let taps = conv.dim(0)?;
    anyhow::ensure!(width == nh * (2 * dk + dv), "qkv width {width}");
    // Causal depthwise convolution over the sequence padded on the left, then SiLU.
    let padded = Tensor::cat(
        &[
            &Tensor::zeros((taps - 1, width), DType::F32, qkv.device())?,
            qkv,
        ],
        0,
    )?;
    let mut y = padded
        .narrow(0, 0, t)?
        .broadcast_mul(&conv.narrow(0, 0, 1)?)?;
    for tap in 1..taps {
        y = (y + padded
            .narrow(0, tap, t)?
            .broadcast_mul(&conv.narrow(0, tap, 1)?)?)?;
    }
    let y = y.silu()?;
    let q = y.narrow(1, 0, nh * dk)?.reshape((t, nh, dk))?;
    let k = y.narrow(1, nh * dk, nh * dk)?.reshape((t, nh, dk))?;
    let v = y.narrow(1, 2 * nh * dk, nh * dv)?.reshape((t, nh, dv))?;
    let inv_norm = |x: &Tensor| -> Result<Tensor> {
        Ok((x.sqr()?.sum_keepdim(D::Minus1)? + 1e-6)?.sqrt()?.recip()?)
    };
    let q = (q.broadcast_mul(&inv_norm(&q)?)? * (dk as f64).powf(-0.5))?;
    let k = k.broadcast_mul(&inv_norm(&k)?)?;
    let log_decay = softplus(&a.broadcast_add(dt_bias)?)?.broadcast_mul(&a_log.exp()?.neg()?)?;
    let beta = sigmoid(b)?;
    let needs_grad = !FORWARD_ONLY.with(|f| f.get())
        && [qkv, a, b, conv, a_log, dt_bias]
            .iter()
            .any(|t| t.track_op());
    if needs_grad && accel::chunked_gdn_scan(qkv) {
        // Chunked matrix form, on the accelerator path: the same recurrence. Its backward pass
        // is the faster one; a pass without gradients keeps the sequential kernel, which is
        // faster forward (reports/m5-neural-accel-bench.json).
        let heads_first = |x: &Tensor| -> Result<Tensor> { Ok(x.transpose(0, 1)?.contiguous()?) };
        let o = crate::gdn_chunked::gdn_chunked(
            &heads_first(&q)?,
            &heads_first(&k)?,
            &heads_first(&v)?,
            &heads_first(&log_decay)?,
            &heads_first(&beta)?,
            chunk,
        )?;
        return Ok(o.transpose(0, 1)?.contiguous()?);
    }
    let decay = log_decay.exp()?;
    let qk = Tensor::cat(&[&q, &k], 2)?.transpose(0, 1)?;
    let vab = Tensor::cat(&[&v, &decay.unsqueeze(2)?, &beta.unsqueeze(2)?], 2)?.transpose(0, 1)?;
    Ok(gdn_scan(&qk, &vab, chunk)?.transpose(0, 1)?.contiguous()?)
}

/// Forward and backward times (ms) of [`gdn_core`] for one d3.1-nano layer (16 heads, dk = dv =
/// 128, 4 taps) on `tokens` random tokens, for `neural_accel_bench`.
pub fn gdn_scan_bench(
    device: &Device,
    tokens: usize,
    iters: usize,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let (nh, dk, dv, taps) = (16usize, 128usize, 128usize, 4usize);
    let width = nh * (2 * dk + dv);
    let qkv = Var::from_tensor(&Tensor::randn(0f32, 1.0, (tokens, width), device)?)?;
    let a = Var::from_tensor(&Tensor::randn(0f32, 1.0, (tokens, nh), device)?)?;
    let b = Var::from_tensor(&Tensor::randn(0f32, 1.0, (tokens, nh), device)?)?;
    let conv = (Tensor::randn(0f32, 1.0, (taps, width), device)? * 0.5)?;
    let a_log = (Tensor::randn(0f32, 1.0, nh, device)? * 0.1)?;
    let dt_bias = (Tensor::randn(0f32, 1.0, nh, device)? * 0.1)?;
    let probe = Tensor::randn(0f32, 1.0, (tokens, nh, dv), device)?;
    let core = || {
        gdn_core(
            qkv.as_tensor(),
            a.as_tensor(),
            b.as_tensor(),
            &conv,
            &a_log,
            &dt_bias,
            (nh, dk, dv),
            DEFAULT_CHUNK,
        )
    };
    let (mut fwd, mut bwd) = (Vec::new(), Vec::new());
    for i in 0..iters + 2 {
        let start = Instant::now();
        let y = core()?;
        device.synchronize()?;
        let mid = Instant::now();
        let grads = (y * &probe)?.sum_all()?.backward()?;
        device.synchronize()?;
        let end = Instant::now();
        drop(grads);
        if i >= 2 {
            fwd.push((mid - start).as_secs_f64() * 1e3);
            bwd.push((end - mid).as_secs_f64() * 1e3);
        }
    }
    Ok((fwd, bwd))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scan::{fused_scan, ScanInput, ScanState, ScanWeights};

    fn noise(n: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut r = Rng::new(seed);
        (0..n).map(|_| r.uniform(scale)).collect()
    }

    const DIMS: (usize, usize, usize) = (2, 4, 3);
    const TAPS: usize = 4;

    struct Inputs {
        qkv: Vec<f32>,
        a: Vec<f32>,
        b: Vec<f32>,
        conv: Vec<f32>,
        a_log: Vec<f32>,
        dt_bias: Vec<f32>,
    }

    fn inputs(t: usize) -> Inputs {
        let (nh, dk, dv) = DIMS;
        let width = nh * (2 * dk + dv);
        Inputs {
            qkv: noise(t * width, 1, 1.0),
            a: noise(t * nh, 2, 1.0),
            b: noise(t * nh, 3, 1.5),
            conv: noise(width * TAPS, 4, 0.7),
            a_log: noise(nh, 5, 0.8),
            dt_bias: noise(nh, 6, 0.8),
        }
    }

    #[test]
    fn gdn_core_matches_the_fused_inference_scan() {
        let (nh, dk, dv) = DIMS;
        let t = 29;
        let x = inputs(t);
        let w = ScanWeights::new(
            nh,
            dk,
            dv,
            TAPS,
            x.conv.clone(),
            x.a_log.clone(),
            x.dt_bias.clone(),
        )
        .unwrap();
        let expected = fused_scan(
            &w,
            ScanInput {
                seq_len: t,
                qkv: &x.qkv,
                a: &x.a,
                b: &x.b,
            },
            &mut ScanState::zeros(&w),
        );
        let dev = Device::Cpu;
        let width = nh * (2 * dk + dv);
        let conv = Tensor::from_slice(&x.conv, (width, TAPS), &dev)
            .unwrap()
            .t()
            .unwrap();
        let got = gdn_core(
            &Tensor::from_slice(&x.qkv, (t, width), &dev).unwrap(),
            &Tensor::from_slice(&x.a, (t, nh), &dev).unwrap(),
            &Tensor::from_slice(&x.b, (t, nh), &dev).unwrap(),
            &conv.contiguous().unwrap(),
            &Tensor::from_slice(&x.a_log, nh, &dev).unwrap(),
            &Tensor::from_slice(&x.dt_bias, nh, &dev).unwrap(),
            DIMS,
            5,
        )
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
        assert_eq!(got.len(), expected.len());
        for (g, e) in got.iter().zip(&expected) {
            assert!((g - e).abs() < 1e-5, "{g} vs {e}");
        }
    }

    /// Gradients of a weighted sum of the layer output with respect to every input, including the
    /// convolution taps, the gate projections, `A_log` and `dt_bias`, against central differences.
    fn check_layer_gradients(device: &Device) {
        let (nh, dk, dv) = DIMS;
        let t = 21;
        let width = nh * (2 * dk + dv);
        let x = inputs(t);
        let w = noise(t * nh * dv, 9, 1.0);
        let shapes: [(&str, &Vec<f32>, Vec<usize>); 6] = [
            ("qkv", &x.qkv, vec![t, width]),
            ("a", &x.a, vec![t, nh]),
            ("b", &x.b, vec![t, nh]),
            ("conv1d", &x.conv, vec![TAPS, width]),
            ("A_log", &x.a_log, vec![nh]),
            ("dt_bias", &x.dt_bias, vec![nh]),
        ];
        let loss_of = |vals: &[Vec<f32>], dev: &Device| -> (Tensor, Vec<Var>) {
            let vars: Vec<Var> = vals
                .iter()
                .zip(&shapes)
                .map(|(v, (_, _, s))| Var::from_slice(v, s.as_slice(), dev).unwrap())
                .collect();
            let out = gdn_core(
                &vars[0], &vars[1], &vars[2], &vars[3], &vars[4], &vars[5], DIMS, 4,
            )
            .unwrap();
            let wt = Tensor::from_slice(&w, (t, nh, dv), dev).unwrap();
            ((out * wt).unwrap().sum_all().unwrap(), vars)
        };
        // The convolution taps are given `[width, taps]` above; use them as `[taps, width]`.
        let base: Vec<Vec<f32>> = shapes.iter().map(|(_, v, _)| (*v).clone()).collect();
        let (loss, vars) = loss_of(&base, device);
        let grads = loss.backward().unwrap();
        let eval = |vals: &[Vec<f32>]| -> f64 {
            f64::from(loss_of(vals, &Device::Cpu).0.to_scalar::<f32>().unwrap())
        };
        let eps = 1e-2f32;
        for (k, (name, _, _)) in shapes.iter().enumerate() {
            let analytic = grads
                .get(&vars[k])
                .unwrap_or_else(|| panic!("no gradient for {name}"))
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let step = (base[k].len() / 12).max(1);
            for idx in (0..base[k].len()).step_by(step) {
                let mut plus = base.clone();
                let mut minus = base.clone();
                plus[k][idx] += eps;
                minus[k][idx] -= eps;
                let fd = (eval(&plus) - eval(&minus)) / (2.0 * f64::from(eps));
                let a = f64::from(analytic[idx]);
                let err = (a - fd).abs() / (1.0 + fd.abs());
                assert!(
                    err < 5e-3,
                    "{name}[{idx}] on {device:?}: analytic {a} vs numeric {fd}"
                );
            }
        }
    }

    #[test]
    fn gdn_backward_layer_inputs_match_finite_differences_on_cpu() {
        check_layer_gradients(&Device::Cpu);
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn gdn_backward_layer_inputs_match_finite_differences_on_metal() {
        check_layer_gradients(&Device::new_metal(0).unwrap());
    }
}
