use crate::accel::{Linear, Op};
use crate::config::{AttentionMode, ModelConfig, TextConfig};
use crate::scan::{self, fused_scan, ScanInput, ScanState, ScanWeights};
#[cfg(all(feature = "metal", target_os = "macos"))]
use crate::scan_metal::{MetalScan, MetalScanKernels, MetalScanState};
use crate::tensor_file::{EmbeddingRows, TensorFile};
use crate::vision::Qwen35VisionModel;
use anyhow::{Context, Result};
use candle_core::{DType, Device, Module, Tensor, D};
use candle_nn::VarBuilder;
use std::time::Instant;

pub mod muon;
pub mod optim;
pub mod train;

/// A text-layer projection without bias, on the Neural Accelerators when they are on.
fn linear_no_bias(inp: usize, out: usize, vb: VarBuilder) -> candle_core::Result<Linear> {
    Ok(Linear::new(
        candle_nn::linear_no_bias(inp, out, vb)?,
        Op::TextLinear,
    ))
}

/// Zero-centered RMSNorm used by Qwen3.5 (`x_norm * (1.0 + weight)`).
struct RmsNorm1Plus {
    weight_plus_one: Tensor,
    eps: f64,
}

impl RmsNorm1Plus {
    fn load(vb: VarBuilder, dim: usize, eps: f64) -> Result<Self> {
        let w = vb.get(dim, "weight")?.to_dtype(DType::F32)?;
        let weight_plus_one = (w + 1.0)?;
        Ok(Self {
            weight_plus_one,
            eps,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let orig_dtype = x.dtype();
        let xf = x.to_dtype(DType::F32)?;
        let var = xf.sqr()?.mean_keepdim(D::Minus1)?;
        let inv_std = (var + self.eps)?.recip()?.sqrt()?;
        let normed = xf.broadcast_mul(&inv_std)?;
        let out = normed.broadcast_mul(&self.weight_plus_one)?;
        Ok(out.to_dtype(orig_dtype)?)
    }
}

/// Gated RMSNorm used at the end of Qwen3.5 Gated DeltaNet (`norm(x) * weight * silu(z)`).
struct RmsNormGated {
    weight: Tensor,
    eps: f64,
}

impl RmsNormGated {
    fn load(vb: VarBuilder, dim: usize, eps: f64) -> Result<Self> {
        let weight = vb.get(dim, "weight")?.to_dtype(DType::F32)?;
        Ok(Self { weight, eps })
    }

    fn forward(&self, x: &Tensor, z: &Tensor) -> Result<Tensor> {
        let orig_dtype = x.dtype();
        let xf = x.to_dtype(DType::F32)?;
        let zf = z.to_dtype(DType::F32)?;
        let var = xf.sqr()?.mean_keepdim(D::Minus1)?;
        let inv_std = (var + self.eps)?.recip()?.sqrt()?;
        let normed = xf.broadcast_mul(&inv_std)?.broadcast_mul(&self.weight)?;
        let gated = (normed * candle_nn::ops::silu(&zf)?)?;
        Ok(gated.to_dtype(orig_dtype)?)
    }
}

/// Last-token activation probe from the final decoder layer (layer 23), captured only when
/// `capture_hidden` is true so normal inference has zero overhead.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Layer23Probe {
    /// Input to `layers.23.self_attn.o_proj` at the last token `[hidden_size]`.
    pub attn_o_in: Vec<f32>,
    /// Input to `layers.23.mlp.down_proj` at the last token `[intermediate_size]`.
    pub mlp_down_in: Vec<f32>,
    /// Pre-final-norm residual hidden state `h_23` at the last token `[hidden_size]`.
    pub pre_norm_hidden: Vec<f32>,
}

struct SwiGluMlp {
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
}

impl SwiGluMlp {
    fn load(vb: VarBuilder, hidden: usize, inter: usize) -> Result<Self> {
        Ok(Self {
            gate_proj: linear_no_bias(hidden, inter, vb.pp("gate_proj"))?,
            up_proj: linear_no_bias(hidden, inter, vb.pp("up_proj"))?,
            down_proj: linear_no_bias(inter, hidden, vb.pp("down_proj"))?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let g = candle_nn::ops::silu(&self.gate_proj.forward(x)?)?;
        let u = self.up_proj.forward(x)?;
        Ok(self.down_proj.forward(&(g * u)?)?)
    }

    fn forward_with_last_act(&self, x: &Tensor) -> Result<(Tensor, Vec<f32>)> {
        let g = candle_nn::ops::silu(&self.gate_proj.forward(x)?)?;
        let u = self.up_proj.forward(x)?;
        let act = (g * u)?;
        let seq_len = act.dim(1)?;
        let last_act = act
            .narrow(1, seq_len - 1, 1)?
            .squeeze(0)?
            .squeeze(0)?
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?
            .to_vec1::<f32>()?;
        Ok((self.down_proj.forward(&act)?, last_act))
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
type KernelCache = Option<std::sync::Arc<MetalScanKernels>>;
#[cfg(not(all(feature = "metal", target_os = "macos")))]
type KernelCache = ();

/// Qwen3.5 Gated DeltaNet (`linear_attention` layer) in pure Rust `candle` (no FLA / Triton).
struct GatedDeltaNet {
    in_proj_qkv: Linear,
    in_proj_z: Linear,
    in_proj_a: Linear,
    in_proj_b: Linear,
    weights: ScanWeights, // conv taps, A_log and dt_bias in F32 on the CPU
    #[cfg(all(feature = "metal", target_os = "macos"))]
    gpu: Option<MetalScan>,
    norm: RmsNormGated,
    out_proj: Linear,
}

impl GatedDeltaNet {
    fn load(vb: VarBuilder, cfg: &TextConfig, kernels: &mut KernelCache) -> Result<Self> {
        let hidden = cfg.hidden_size;
        let num_heads = cfg.linear_num_key_heads;
        let hk = cfg.linear_key_head_dim;
        let hv = cfg.linear_value_head_dim;
        let qkv_dim = num_heads * hk * 2 + num_heads * hv;
        let z_dim = num_heads * hv;

        let in_proj_qkv = linear_no_bias(hidden, qkv_dim, vb.pp("in_proj_qkv"))?;
        let in_proj_z = linear_no_bias(hidden, z_dim, vb.pp("in_proj_z"))?;
        let in_proj_a = linear_no_bias(hidden, num_heads, vb.pp("in_proj_a"))?;
        let in_proj_b = linear_no_bias(hidden, num_heads, vb.pp("in_proj_b"))?;

        let conv_w = vb
            .get((qkv_dim, 1, cfg.linear_conv_kernel_dim), "conv1d.weight")?
            .squeeze(1)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let a_log = vb
            .get(num_heads, "A_log")?
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?
            .to_vec1::<f32>()?;
        let dt_bias = vb
            .get(num_heads, "dt_bias")?
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?
            .to_vec1::<f32>()?;
        let norm = RmsNormGated::load(vb.pp("norm"), hv, cfg.rms_norm_eps)?;
        let out_proj = linear_no_bias(z_dim, hidden, vb.pp("out_proj"))?;

        let weights = ScanWeights::new(
            num_heads,
            hk,
            hv,
            cfg.linear_conv_kernel_dim,
            conv_w,
            a_log,
            dt_bias,
        )?;
        #[cfg(all(feature = "metal", target_os = "macos"))]
        let gpu = match vb.device() {
            Device::Metal(device) => {
                // All layers have the same shape, so the first one compiles for the rest.
                let compiled = match kernels.take().filter(|k| k.matches(&weights)) {
                    Some(k) => k,
                    None => MetalScanKernels::compile(device, &weights)?,
                };
                *kernels = Some(compiled.clone());
                Some(MetalScan::new(compiled, &weights, vb.device())?)
            }
            _ => None,
        };
        #[cfg(not(all(feature = "metal", target_os = "macos")))]
        let () = kernels;
        Ok(Self {
            in_proj_qkv,
            in_proj_z,
            in_proj_a,
            in_proj_b,
            weights,
            #[cfg(all(feature = "metal", target_os = "macos"))]
            gpu,
            norm,
            out_proj,
        })
    }

    /// Forward `x: [1, L, D]`, continuing from and updating `state`.
    fn forward(&self, x: &Tensor, state: &mut ScanState) -> Result<Tensor> {
        let (b, seq_len, _d) = x.dims3()?;
        anyhow::ensure!(b == 1, "single-forward-pass engine expects batch_size=1");
        let dev = x.device();
        let orig_dtype = x.dtype();
        let (nh, dv) = (self.weights.num_heads, self.weights.head_v_dim);
        let qkv_dim = self.weights.qkv_dim();

        let z = self.in_proj_z.forward(x)?; // stays on the device for the gated RMSNorm

        // One device-to-CPU copy for all three projections: every copy waits for the GPU.
        let projected = Tensor::cat(
            &[
                self.in_proj_qkv.forward(x)?.flatten_all()?,
                self.in_proj_a.forward(x)?.flatten_all()?,
                self.in_proj_b.forward(x)?.flatten_all()?,
            ],
            0,
        )?
        .to_dtype(DType::F32)?
        .to_vec1::<f32>()?;
        let (qkv, rest) = projected.split_at(seq_len * qkv_dim);
        let (a, b) = rest.split_at(seq_len * nh);
        let input = ScanInput { seq_len, qkv, a, b };

        let start = Instant::now();
        let out = fused_scan(&self.weights, input, state);
        scan::add_scan_time(start.elapsed());

        let core = Tensor::from_vec(out, (1, seq_len, nh, dv), dev)?;
        let z = z.reshape((1, seq_len, nh, dv))?;
        let normed = self
            .norm
            .forward(&core, &z)?
            .reshape((1, seq_len, nh * dv))?
            .to_dtype(orig_dtype)?;
        Ok(self.out_proj.forward(&normed)?)
    }

    /// Like [`Self::forward`], entirely on the GPU.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    fn forward_gpu(
        &self,
        gpu: &MetalScan,
        x: &Tensor,
        state: &mut MetalScanState,
    ) -> Result<Tensor> {
        let (b, seq_len, _d) = x.dims3()?;
        anyhow::ensure!(b == 1, "single-forward-pass engine expects batch_size=1");
        let shape = (1, seq_len, self.weights.num_heads, self.weights.head_v_dim);
        let qkv = self.in_proj_qkv.forward(x)?.flatten_all()?;
        let a = self.in_proj_a.forward(x)?.flatten_all()?;
        let b = self.in_proj_b.forward(x)?.flatten_all()?;

        // The GPU runs asynchronously; only a measurement waits for it.
        let start = if scan::is_timing_gpu() {
            x.device().synchronize()?;
            Some(Instant::now())
        } else {
            None
        };
        let core = gpu.forward(&qkv, &a, &b, state)?;
        if let Some(start) = start {
            x.device().synchronize()?;
            scan::add_scan_time(start.elapsed());
        }

        let z = self.in_proj_z.forward(x)?.reshape(shape)?;
        let normed = self
            .norm
            .forward(&core.reshape(shape)?, &z)?
            .reshape((1, seq_len, shape.2 * shape.3))?
            .to_dtype(x.dtype())?;
        Ok(self.out_proj.forward(&normed)?)
    }

    /// The layer as it was before the fused scan, kept unchanged so that `perf_bench` measures
    /// against the real original instead of an improved copy of it.
    fn forward_original(&self, x: &Tensor) -> Result<Tensor> {
        // x: [1, L, D]
        let (b, seq_len, _d) = x.dims3()?;
        anyhow::ensure!(b == 1, "single-forward-pass engine expects batch_size=1");
        let dev = x.device();
        let orig_dtype = x.dtype();

        let qkv_proj = self
            .in_proj_qkv
            .forward(x)?
            .squeeze(0)?
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?;
        let a_raw = self
            .in_proj_a
            .forward(x)?
            .squeeze(0)?
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?;
        let b_raw = self
            .in_proj_b
            .forward(x)?
            .squeeze(0)?
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?;
        let z = self.in_proj_z.forward(x)?; // keep on device for gated RMSNorm

        let qkv_dim = self.weights.num_heads * self.weights.head_k_dim * 2
            + self.weights.num_heads * self.weights.head_v_dim;
        let qkv_vec = qkv_proj.flatten_all()?.to_vec1::<f32>()?;
        let conv_w = self.weights.conv_taps().to_vec();
        let a_vec = a_raw.flatten_all()?.to_vec1::<f32>()?;
        let b_vec = b_raw.flatten_all()?.to_vec1::<f32>()?;

        let start = Instant::now();
        // 1. Causal depthwise conv1d + SiLU on qkv_vec [L, qkv_dim]
        let k_len = self.weights.conv_kernel;
        let mut qkv_conv = vec![0f32; seq_len * qkv_dim];
        for t in 0..seq_len {
            let dst_base = t * qkv_dim;
            for tap in 0..k_len {
                let src_t_i = (t as isize) + (tap as isize) - ((k_len - 1) as isize);
                if src_t_i >= 0 {
                    let src_base = (src_t_i as usize) * qkv_dim;
                    for c in 0..qkv_dim {
                        qkv_conv[dst_base + c] += qkv_vec[src_base + c] * conv_w[c * k_len + tap];
                    }
                }
            }
            // SiLU activation in-place
            for c in 0..qkv_dim {
                let v = qkv_conv[dst_base + c];
                qkv_conv[dst_base + c] = v / (1.0 + (-v).exp());
            }
        }

        // 2. Recurrent Gated Delta Rule scan per head in F32
        let nh = self.weights.num_heads;
        let dk = self.weights.head_k_dim;
        let dv = self.weights.head_v_dim;
        let q_off = 0usize;
        let k_off = nh * dk;
        let v_off = nh * dk * 2;
        let q_scale = (dk as f32).powf(-0.5);

        let mut out_vec = vec![0f32; seq_len * nh * dv];
        let mut state = vec![0f32; dk * dv];
        let mut q_buf = vec![0f32; dk];
        let mut k_buf = vec![0f32; dk];
        let mut v_pred = vec![0f32; dv];

        for h in 0..nh {
            state.fill(0.0);
            let neg_exp_a = -(self.weights.a_log()[h].exp());
            let dt_b = self.weights.dt_bias()[h];

            for t in 0..seq_len {
                let base = t * qkv_dim;
                let qb = base + q_off + h * dk;
                let kb = base + k_off + h * dk;
                let vb = base + v_off + h * dv;

                // L2 normalize q and k (eps = 1e-6), scale q by 1/sqrt(dk)
                let mut q_norm_sq = 0f32;
                let mut k_norm_sq = 0f32;
                for i in 0..dk {
                    let qv = qkv_conv[qb + i];
                    let kv = qkv_conv[kb + i];
                    q_norm_sq += qv * qv;
                    k_norm_sq += kv * kv;
                }
                let inv_q = q_scale / (q_norm_sq + 1e-6).sqrt();
                let inv_k = 1.0 / (k_norm_sq + 1e-6).sqrt();
                for i in 0..dk {
                    q_buf[i] = qkv_conv[qb + i] * inv_q;
                    k_buf[i] = qkv_conv[kb + i] * inv_k;
                }

                // g = -exp(A_log) * softplus(a + dt_bias), decay = exp(g)
                let x_a = a_vec[t * nh + h] + dt_b;
                let sp = if x_a > 20.0 {
                    x_a
                } else {
                    (1.0 + x_a.exp()).ln()
                };
                let decay = (neg_exp_a * sp).exp();
                let beta = 1.0 / (1.0 + (-b_vec[t * nh + h]).exp());

                // Decay state and compute v_pred = S^T @ k
                v_pred.fill(0.0);
                for i in 0..dk {
                    let ki = k_buf[i];
                    let row = &mut state[i * dv..(i + 1) * dv];
                    for j in 0..dv {
                        let s_ij = row[j] * decay;
                        row[j] = s_ij;
                        v_pred[j] += s_ij * ki;
                    }
                }

                // Delta update: S += k @ (beta * (v - v_pred))^T, and readout o = S^T @ q
                let out_base = (t * nh + h) * dv;
                let out_slice = &mut out_vec[out_base..out_base + dv];
                for j in 0..dv {
                    v_pred[j] = beta * (qkv_conv[vb + j] - v_pred[j]);
                    out_slice[j] = 0.0;
                }
                for i in 0..dk {
                    let ki = k_buf[i];
                    let qi = q_buf[i];
                    let row = &mut state[i * dv..(i + 1) * dv];
                    for j in 0..dv {
                        let s_ij = row[j] + ki * v_pred[j];
                        row[j] = s_ij;
                        out_slice[j] += s_ij * qi;
                    }
                }
            }
        }

        scan::add_scan_time(start.elapsed());

        let core = Tensor::from_vec(out_vec, (1, seq_len, nh, dv), dev)?;
        let z_reshaped = z.reshape((1, seq_len, nh, dv))?;
        let normed = self
            .norm
            .forward(&core, &z_reshaped)?
            .reshape((1, seq_len, nh * dv))?
            .to_dtype(orig_dtype)?;
        Ok(self.out_proj.forward(&normed)?)
    }
}

/// Qwen3.5 Full Attention layer (GQA with output gate, Q/K RMSNorm, partial MRoPE).
struct FullAttention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    q_norm: RmsNorm1Plus,
    k_norm: RmsNorm1Plus,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    scaling: f64,
}

impl FullAttention {
    fn load(vb: VarBuilder, cfg: &TextConfig) -> Result<Self> {
        let hidden = cfg.hidden_size;
        let nh = cfg.num_attention_heads;
        let nkv = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        let q_out = if cfg.attn_output_gate {
            nh * hd * 2
        } else {
            nh * hd
        };
        let rotary_dim = ((hd as f64) * cfg.partial_rotary_factor).round() as usize;

        Ok(Self {
            q_proj: linear_no_bias(hidden, q_out, vb.pp("q_proj"))?,
            k_proj: linear_no_bias(hidden, nkv * hd, vb.pp("k_proj"))?,
            v_proj: linear_no_bias(hidden, nkv * hd, vb.pp("v_proj"))?,
            o_proj: linear_no_bias(nh * hd, hidden, vb.pp("o_proj"))?,
            q_norm: RmsNorm1Plus::load(vb.pp("q_norm"), hd, cfg.rms_norm_eps)?,
            k_norm: RmsNorm1Plus::load(vb.pp("k_norm"), hd, cfg.rms_norm_eps)?,
            num_heads: nh,
            num_kv_heads: nkv,
            head_dim: hd,
            rotary_dim,
            scaling: (hd as f64).powf(-0.5),
        })
    }

    fn apply_partial_rope(&self, t: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        // t: [1, H, L, hd], cos/sin: [1, 1, L, rotary_dim]
        let rd = self.rotary_dim;
        let orig_dtype = t.dtype();
        let t_rot = t.narrow(D::Minus1, 0, rd)?.to_dtype(DType::F32)?;
        let t_pass = t.narrow(D::Minus1, rd, self.head_dim - rd)?;
        let half = rd / 2;
        let x1 = t_rot.narrow(D::Minus1, 0, half)?;
        let x2 = t_rot.narrow(D::Minus1, half, half)?;
        let rot_half = Tensor::cat(&[&x2.neg()?, &x1], D::Minus1)?;
        let rotated =
            (t_rot.broadcast_mul(cos)? + rot_half.broadcast_mul(sin)?)?.to_dtype(orig_dtype)?;
        Ok(Tensor::cat(&[&rotated, &t_pass], D::Minus1)?)
    }

    /// `past` holds the rotated keys and the values of the tokens before `x`; it is replaced by
    /// those of all tokens including `x`.
    fn forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        attn_mask: Option<&Tensor>,
        past: &mut Option<(Tensor, Tensor)>,
    ) -> Result<Tensor> {
        let (b, seq_len, _d) = x.dims3()?;
        let qp =
            self.q_proj
                .forward(x)?
                .reshape((b, seq_len, self.num_heads, self.head_dim * 2))?;
        let q = qp.narrow(3, 0, self.head_dim)?;
        let gate = qp.narrow(3, self.head_dim, self.head_dim)?;

        let q = self.q_norm.forward(&q)?.transpose(1, 2)?.contiguous()?;
        let k = self
            .k_norm
            .forward(&self.k_proj.forward(x)?.reshape((
                b,
                seq_len,
                self.num_kv_heads,
                self.head_dim,
            ))?)?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .v_proj
            .forward(x)?
            .reshape((b, seq_len, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let q = self.apply_partial_rope(&q, cos, sin)?;
        let k = self.apply_partial_rope(&k, cos, sin)?;

        let (k, v) = match past.take() {
            Some((pk, pv)) => (Tensor::cat(&[&pk, &k], 2)?, Tensor::cat(&[&pv, &v], 2)?),
            None => (k, v),
        };
        *past = Some((k.clone(), v.clone()));

        // Repeat KV heads
        let repeat = self.num_heads / self.num_kv_heads;
        let k = repeat_kv(&k, repeat)?;
        let v = repeat_kv(&v, repeat)?;

        let scores = (crate::accel::matmul(Op::Attention, &q, &k.transpose(2, 3)?.contiguous()?)?
            * self.scaling)?
            .to_dtype(DType::F32)?;
        let scores = match attn_mask {
            Some(m) => scores.broadcast_add(m)?,
            None => scores,
        };
        let probs = candle_nn::ops::softmax_last_dim(&scores)?.to_dtype(v.dtype())?;
        let attn = crate::accel::matmul(Op::Attention, &probs, &v)?
            .transpose(1, 2)?
            .contiguous()?;

        // Output gate: attn * sigmoid(gate)
        let gate_sig =
            candle_nn::ops::sigmoid(&gate.to_dtype(DType::F32)?)?.to_dtype(attn.dtype())?;
        let gated = (attn * gate_sig)?.reshape((b, seq_len, self.num_heads * self.head_dim))?;
        Ok(self.o_proj.forward(&gated)?)
    }

    fn forward_with_last_in(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        attn_mask: Option<&Tensor>,
        past: &mut Option<(Tensor, Tensor)>,
    ) -> Result<(Tensor, Vec<f32>)> {
        let (b, seq_len, _) = x.dims3()?;
        let qg = self.q_proj.forward(x)?;
        let qg = qg.reshape((b, seq_len, self.num_heads, self.head_dim * 2))?;
        let q = qg.narrow(3, 0, self.head_dim)?.contiguous()?;
        let gate = qg.narrow(3, self.head_dim, self.head_dim)?.contiguous()?;

        let k = self
            .k_proj
            .forward(x)?
            .reshape((b, seq_len, self.num_kv_heads, self.head_dim))?;
        let v = self
            .v_proj
            .forward(x)?
            .reshape((b, seq_len, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let q = self.q_norm.forward(&q)?.transpose(1, 2)?.contiguous()?;
        let k = self.k_norm.forward(&k)?.transpose(1, 2)?.contiguous()?;

        let q = self.apply_partial_rope(&q, cos, sin)?;
        let k = self.apply_partial_rope(&k, cos, sin)?;
        let (k, v) = match past.as_ref() {
            Some((pk, pv)) => (Tensor::cat(&[pk, &k], 2)?, Tensor::cat(&[pv, &v], 2)?),
            None => (k, v),
        };
        *past = Some((k.clone(), v.clone()));

        let repeat = self.num_heads / self.num_kv_heads;
        let k = repeat_kv(&k, repeat)?;
        let v = repeat_kv(&v, repeat)?;

        let scores = (crate::accel::matmul(Op::Attention, &q, &k.transpose(2, 3)?.contiguous()?)?
            * self.scaling)?
            .to_dtype(DType::F32)?;
        let scores = match attn_mask {
            Some(m) => scores.broadcast_add(m)?,
            None => scores,
        };
        let probs = candle_nn::ops::softmax_last_dim(&scores)?.to_dtype(v.dtype())?;
        let attn = crate::accel::matmul(Op::Attention, &probs, &v)?
            .transpose(1, 2)?
            .contiguous()?;

        let gate_sig =
            candle_nn::ops::sigmoid(&gate.to_dtype(DType::F32)?)?.to_dtype(attn.dtype())?;
        let gated = (attn * gate_sig)?.reshape((b, seq_len, self.num_heads * self.head_dim))?;
        let last_in = gated
            .narrow(1, seq_len - 1, 1)?
            .squeeze(0)?
            .squeeze(0)?
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?
            .to_vec1::<f32>()?;
        Ok((self.o_proj.forward(&gated)?, last_in))
    }
}

fn repeat_kv(x: &Tensor, n_rep: usize) -> Result<Tensor> {
    if n_rep == 1 {
        return Ok(x.clone());
    }
    let (b, n_kv, l, d) = x.dims4()?;
    let expanded = x
        .unsqueeze(2)?
        .expand((b, n_kv, n_rep, l, d))?
        .reshape((b, n_kv * n_rep, l, d))?
        .contiguous()?;
    Ok(expanded)
}

/// What one layer has to remember about the tokens it has already seen.
#[derive(Debug, Clone)]
enum LayerState {
    Linear(ScanState),
    #[cfg(all(feature = "metal", target_os = "macos"))]
    LinearGpu(MetalScanState),
    Full(Option<(Tensor, Tensor)>),
}

/// Layer states after a run of tokens, so that later tokens can continue from there.
#[derive(Debug, Clone)]
pub struct PrefixState {
    layers: Vec<LayerState>,
    len: usize,
}

impl PrefixState {
    /// Number of tokens this state covers.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn size_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| match l {
                LayerState::Linear(s) => s.size_bytes(),
                #[cfg(all(feature = "metal", target_os = "macos"))]
                LayerState::LinearGpu(s) => s.size_bytes(),
                LayerState::Full(Some((k, v))) => {
                    (k.elem_count() + v.elem_count()) * k.dtype().size_in_bytes()
                }
                LayerState::Full(None) => 0,
            })
            .sum()
    }
}

enum LayerAttn {
    Linear(GatedDeltaNet),
    Full(FullAttention),
}

struct DecoderLayer {
    input_layernorm: RmsNorm1Plus,
    attn: LayerAttn,
    post_attention_layernorm: RmsNorm1Plus,
    mlp: SwiGluMlp,
}

impl DecoderLayer {
    fn load(
        vb: VarBuilder,
        cfg: &TextConfig,
        is_linear: bool,
        kernels: &mut KernelCache,
    ) -> Result<Self> {
        let input_layernorm =
            RmsNorm1Plus::load(vb.pp("input_layernorm"), cfg.hidden_size, cfg.rms_norm_eps)?;
        let attn = if is_linear {
            LayerAttn::Linear(GatedDeltaNet::load(vb.pp("linear_attn"), cfg, kernels)?)
        } else {
            LayerAttn::Full(FullAttention::load(vb.pp("self_attn"), cfg)?)
        };
        let post_attention_layernorm = RmsNorm1Plus::load(
            vb.pp("post_attention_layernorm"),
            cfg.hidden_size,
            cfg.rms_norm_eps,
        )?;
        let mlp = SwiGluMlp::load(vb.pp("mlp"), cfg.hidden_size, cfg.intermediate_size)?;
        Ok(Self {
            input_layernorm,
            attn,
            post_attention_layernorm,
            mlp,
        })
    }

    fn empty_state(&self) -> Result<LayerState> {
        Ok(match &self.attn {
            LayerAttn::Linear(gdn) => {
                #[cfg(all(feature = "metal", target_os = "macos"))]
                if let Some(gpu) = &gdn.gpu {
                    return Ok(LayerState::LinearGpu(gpu.empty_state()?));
                }
                LayerState::Linear(ScanState::zeros(&gdn.weights))
            }
            LayerAttn::Full(_) => LayerState::Full(None),
        })
    }

    fn forward(
        &self,
        hidden: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        full_mask: Option<&Tensor>,
        state: &mut LayerState,
        original_scan: bool,
    ) -> Result<Tensor> {
        Ok(self
            .forward_split(hidden, cos, sin, full_mask, state, original_scan)?
            .1)
    }

    /// The layer output and, before it, the residual stream after attention: the input of the
    /// layer's MLP block, from which the rest of the layer is computed token by token.
    fn forward_split(
        &self,
        hidden: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        full_mask: Option<&Tensor>,
        state: &mut LayerState,
        original_scan: bool,
    ) -> Result<(Tensor, Tensor)> {
        let normed = self.input_layernorm.forward(hidden)?;
        let attn_out = match (&self.attn, state) {
            (LayerAttn::Linear(gdn), _) if original_scan => gdn.forward_original(&normed)?,
            (LayerAttn::Linear(gdn), LayerState::Linear(s)) => gdn.forward(&normed, s)?,
            #[cfg(all(feature = "metal", target_os = "macos"))]
            (LayerAttn::Linear(gdn), LayerState::LinearGpu(s)) => match &gdn.gpu {
                Some(gpu) => gdn.forward_gpu(gpu, &normed, s)?,
                None => anyhow::bail!("layer state does not belong to this model"),
            },
            (LayerAttn::Full(fa), LayerState::Full(past)) => {
                fa.forward(&normed, cos, sin, full_mask, past)?
            }
            _ => anyhow::bail!("layer state does not belong to this model"),
        };
        let h = (hidden + attn_out)?;
        let post = self.post_attention_layernorm.forward(&h)?;
        let mlp_out = self.mlp.forward(&post)?;
        let out = (&h + mlp_out)?;
        Ok((h, out))
    }

    fn forward_with_probe(
        &self,
        hidden: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        full_mask: Option<&Tensor>,
        state: &mut LayerState,
    ) -> Result<(Tensor, Layer23Probe, Tensor)> {
        let normed = self.input_layernorm.forward(hidden)?;
        let (attn_out, attn_o_in) = match (&self.attn, state) {
            (LayerAttn::Full(fa), LayerState::Full(past)) => {
                fa.forward_with_last_in(&normed, cos, sin, full_mask, past)?
            }
            (LayerAttn::Linear(gdn), LayerState::Linear(s)) => {
                (gdn.forward(&normed, s)?, Vec::new())
            }
            #[cfg(all(feature = "metal", target_os = "macos"))]
            (LayerAttn::Linear(gdn), LayerState::LinearGpu(s)) => match &gdn.gpu {
                Some(gpu) => (gdn.forward_gpu(gpu, &normed, s)?, Vec::new()),
                None => anyhow::bail!("layer state does not belong to this model"),
            },
            _ => anyhow::bail!("layer state does not belong to this model"),
        };
        let h = (hidden + attn_out)?;
        let post = self.post_attention_layernorm.forward(&h)?;
        let (mlp_out, mlp_down_in) = self.mlp.forward_with_last_act(&post)?;
        let out = (&h + mlp_out)?;
        let seq_len = out.dim(1)?;
        let pre_norm_hidden = out
            .narrow(1, seq_len - 1, 1)?
            .squeeze(0)?
            .squeeze(0)?
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?
            .to_vec1::<f32>()?;
        Ok((
            out,
            Layer23Probe {
                attn_o_in,
                mlp_down_in,
                pre_norm_hidden,
            },
            h,
        ))
    }
}

/// Optional PointerReadout used by `omlab/VLX-Decide-1.0-2B`.
pub struct PointerReadout {
    pub query: Tensor, // [dim, hidden] F32
    pub key: Tensor,   // [dim, hidden] F32
    pub gate: f32,
    pub dim: usize,
}

impl PointerReadout {
    pub fn load(path: &std::path::Path, device: &Device) -> Result<Self> {
        let file = TensorFile::open(path)?;
        let vb = VarBuilder::from_backend(file.backend(), DType::F32, device.clone());
        let query = vb.get_unchecked_dtype("query.weight", DType::F32)?;
        let key = vb.get_unchecked_dtype("key.weight", DType::F32)?;
        let gate_t = vb.get_unchecked_dtype("gate", DType::F32)?;
        let gate = gate_t.to_device(&Device::Cpu)?.to_vec1::<f32>()?[0];
        let (dim, _hidden) = query.dims2()?;
        Ok(Self {
            query,
            key,
            gate,
            dim,
        })
    }

    /// Compute additive pointer logits `[num_options]` from `last_hidden [hidden]` and `option_hiddens [num_options, hidden]`.
    pub fn score(&self, last_hidden: &Tensor, option_hiddens: &Tensor) -> Result<Tensor> {
        let q = last_hidden.unsqueeze(0)?.matmul(&self.query.t()?)?; // [1, dim]
        let k = option_hiddens.matmul(&self.key.t()?)?; // [K, dim]
        let scale = (self.dim as f64).powf(-0.5) * (self.gate as f64);
        let scores = (q.matmul(&k.t()?)?.squeeze(0)? * scale)?; // [K]
        Ok(scores)
    }
}

/// Complete native Rust `Qwen3_5Model` + `Readout` (+ optional `PointerReadout`).
pub struct Qwen35DecisionModel {
    pub cfg: ModelConfig,
    embed_tokens: EmbeddingRows,
    layers: Vec<DecoderLayer>,
    norm: RmsNorm1Plus,
    pub vision: Option<Qwen35VisionModel>,
    pub readout: Tensor, // [255, hidden] F32
    pub pointer: Option<PointerReadout>,
    inv_freq: Vec<f32>,
    rotary_dim: usize,
    pub device: Device,
    pub dtype: DType,
}

impl Qwen35DecisionModel {
    pub fn load(
        model_dir: &std::path::Path,
        cfg: ModelConfig,
        device: &Device,
        dtype: DType,
        load_vision: bool,
    ) -> Result<Self> {
        let model_path = model_dir.join("model.safetensors");
        let readout_path = model_dir.join("readout.safetensors");
        let pointer_path = model_dir.join("pointer.safetensors");

        // Tensors are read one at a time: a memory map would stay resident next to the weights.
        let model_file = TensorFile::open(&model_path)?;
        let vb = VarBuilder::from_backend(model_file.backend(), dtype, device.clone());
        let lm_vb = vb.pp("language_model");
        let tc = &cfg.text_config;

        let embed_tokens = EmbeddingRows::open(
            &model_file,
            "language_model.embed_tokens.weight",
            tc.vocab_size,
            tc.hidden_size,
        )?;
        let mut layers = Vec::with_capacity(tc.num_hidden_layers);
        let mut kernels = KernelCache::default();
        for i in 0..tc.num_hidden_layers {
            let is_linear = tc
                .layer_types
                .get(i)
                .map(|s| s == "linear_attention")
                .unwrap_or((i + 1) % 4 != 0);
            layers.push(DecoderLayer::load(
                lm_vb.pp(format!("layers.{i}")),
                tc,
                is_linear,
                &mut kernels,
            )?);
        }
        let norm = RmsNorm1Plus::load(lm_vb.pp("norm"), tc.hidden_size, tc.rms_norm_eps)?;

        let vision = if load_vision {
            if let Some(vc) = &cfg.vision_config {
                Some(Qwen35VisionModel::load(vb.pp("visual"), vc)?)
            } else {
                None
            }
        } else {
            None
        };

        model_file.release_scratch();

        let readout = VarBuilder::from_backend(
            TensorFile::open(&readout_path)?.backend(),
            DType::F32,
            device.clone(),
        )
        .get((255, tc.hidden_size), "weight")
        .context("failed to load readout.safetensors weight")?;

        let pointer = if pointer_path.is_file() {
            Some(PointerReadout::load(&pointer_path, device)?)
        } else {
            None
        };

        let rotary_dim = ((tc.head_dim as f64) * tc.partial_rotary_factor).round() as usize;
        let theta = tc.rope_parameters.rope_theta;
        let inv_freq: Vec<f32> = (0..(rotary_dim / 2))
            .map(|i| (1.0 / theta.powf((2 * i) as f64 / rotary_dim as f64)) as f32)
            .collect();

        Ok(Self {
            cfg,
            embed_tokens,
            layers,
            norm,
            vision,
            readout,
            pointer,
            inv_freq,
            rotary_dim,
            device: device.clone(),
            dtype,
        })
    }

    fn build_mrope(&self, positions_3d: &[[u32; 3]]) -> Result<(Tensor, Tensor)> {
        let seq_len = positions_3d.len();
        let half = self.rotary_dim / 2;
        let section = &self.cfg.text_config.rope_parameters.mrope_section;
        let interleaved = self.cfg.text_config.rope_parameters.mrope_interleaved;

        // Precompute which axis (0=T, 1=H, 2=W) each frequency index belongs to.
        let mut axis_for_freq = vec![0usize; half];
        if interleaved && section.len() == 3 {
            // Interleaved MRoPE: T at 0,3,6..., H at 1,4,7..., W at 2,5,8... up to section limits.
            for (idx, axis) in axis_for_freq.iter_mut().enumerate() {
                let c1 = section[1] * 3;
                let c2 = section[2] * 3;
                if idx % 3 == 1 && idx < c1 {
                    *axis = 1;
                } else if idx % 3 == 2 && idx < c2 {
                    *axis = 2;
                } else {
                    *axis = 0;
                }
            }
        } else if section.len() == 3 {
            let s0 = section[0].min(half);
            let s1 = (s0 + section[1]).min(half);
            for i in s0..s1 {
                axis_for_freq[i] = 1;
            }
            for i in s1..half {
                axis_for_freq[i] = 2;
            }
        }

        let mut cos_v = Vec::with_capacity(seq_len * self.rotary_dim);
        let mut sin_v = Vec::with_capacity(seq_len * self.rotary_dim);
        for pos in positions_3d {
            let mut angles = Vec::with_capacity(half);
            for (i, &inv) in self.inv_freq.iter().enumerate() {
                let p = pos[axis_for_freq[i]] as f32;
                angles.push(p * inv);
            }
            for _ in 0..2 {
                for &a in &angles {
                    cos_v.push(a.cos());
                    sin_v.push(a.sin());
                }
            }
        }

        let cos = Tensor::from_vec(cos_v, (1, 1, seq_len, self.rotary_dim), &self.device)?;
        let sin = Tensor::from_vec(sin_v, (1, 1, seq_len, self.rotary_dim), &self.device)?;
        Ok((cos, sin))
    }

    fn build_full_attn_mask(
        &self,
        seq_len: usize,
        mode: AttentionMode,
        state_len: Option<usize>,
    ) -> Result<Option<Tensor>> {
        match mode {
            AttentionMode::NoncausalFullAttention => Ok(None),
            AttentionMode::Causal => {
                let mut mask = vec![0f32; seq_len * seq_len];
                for i in 0..seq_len {
                    for j in (i + 1)..seq_len {
                        mask[i * seq_len + j] = f32::NEG_INFINITY;
                    }
                }
                Ok(Some(Tensor::from_vec(
                    mask,
                    (1, 1, seq_len, seq_len),
                    &self.device,
                )?))
            }
            AttentionMode::PrefixBidir => {
                let Some(sl) = state_len else {
                    return Ok(None);
                };
                let sl = sl.min(seq_len);
                let mut mask = vec![0f32; seq_len * seq_len];
                // State tokens [0..sl) cannot attend to question tokens [sl..seq_len)
                for i in 0..sl {
                    for j in sl..seq_len {
                        mask[i * seq_len + j] = f32::NEG_INFINITY;
                    }
                }
                Ok(Some(Tensor::from_vec(
                    mask,
                    (1, 1, seq_len, seq_len),
                    &self.device,
                )?))
            }
        }
    }

    /// Token embeddings `[1, L, D]` with the vision features written over the image placeholders.
    fn embed(&self, input_ids: &[u32], vision_embeds: Option<&Tensor>) -> Result<Tensor> {
        let seq_len = input_ids.len();
        let hidden = self
            .embed_tokens
            .lookup(input_ids, self.dtype, &self.device)?;
        let image_tok = self.cfg.image_token_id;
        let n_img = input_ids.iter().filter(|&&t| t == image_tok).count();
        let Some(v_emb) = vision_embeds else {
            anyhow::ensure!(n_img == 0, "image tokens without vision features");
            return Ok(hidden);
        };
        let v_emb = v_emb.to_dtype(self.dtype)?;
        let (n_vis, d) = v_emb.dims2()?;
        anyhow::ensure!(
            n_img == n_vis,
            "image token count ({n_img}) != vision features ({n_vis})"
        );
        if n_img == 0 {
            return Ok(hidden);
        }
        let first = input_ids.iter().position(|&t| t == image_tok).unwrap_or(0);
        anyhow::ensure!(
            input_ids[first..first + n_img]
                .iter()
                .all(|&t| t == image_tok),
            "image tokens are not contiguous"
        );
        let h2d = hidden.squeeze(0)?;
        let mut segs: Vec<Tensor> = Vec::with_capacity(3);
        if first > 0 {
            segs.push(h2d.narrow(0, 0, first)?);
        }
        segs.push(v_emb);
        let after = first + n_img;
        if after < seq_len {
            segs.push(h2d.narrow(0, after, seq_len - after)?);
        }
        Ok(Tensor::cat(&segs, 0)?.reshape((1, seq_len, d))?)
    }

    /// Run the backbone over a whole prompt and return final-norm hidden states `[1, L, D]`.
    pub fn forward_hidden(
        &self,
        input_ids: &[u32],
        vision_embeds: Option<&Tensor>,
        positions_3d: &[[u32; 3]],
        attention_mode: AttentionMode,
        state_len: Option<usize>,
        original_scan: bool,
    ) -> Result<Tensor> {
        let (hidden, _) = self.forward_hidden_tail(
            input_ids,
            vision_embeds,
            positions_3d,
            attention_mode,
            state_len,
            original_scan,
            false,
        )?;
        Ok(hidden)
    }

    /// [`Self::forward_hidden`], and with `capture_tail` also the input of the last layer's MLP
    /// block `[1, L, D]`, from which fine-tuning recomputes the decision.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_hidden_tail(
        &self,
        input_ids: &[u32],
        vision_embeds: Option<&Tensor>,
        positions_3d: &[[u32; 3]],
        attention_mode: AttentionMode,
        state_len: Option<usize>,
        original_scan: bool,
        capture_tail: bool,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let mut hidden = self.embed(input_ids, vision_embeds)?;
        let (cos, sin) = self.build_mrope(positions_3d)?;
        let mask = self.build_full_attn_mask(input_ids.len(), attention_mode, state_len)?;
        let mut tail = None;
        let last = self.layers.len().saturating_sub(1);
        for (i, layer) in self.layers.iter().enumerate() {
            let mut state = layer.empty_state()?;
            let (h, out) = layer.forward_split(
                &hidden,
                &cos,
                &sin,
                mask.as_ref(),
                &mut state,
                original_scan,
            )?;
            if capture_tail && i == last {
                tail = Some(h);
            }
            hidden = out;
        }
        Ok((self.norm.forward(&hidden)?, tail))
    }

    /// Run the tokens up to the end of the state in `prefix_bidir` mode.
    ///
    /// They cannot attend to the question, so the returned layer states do not depend on it and
    /// any question about the same screen can continue from them with [`Self::forward_suffix`].
    pub fn forward_prefix(
        &self,
        input_ids: &[u32],
        vision_embeds: Option<&Tensor>,
        positions_3d: &[[u32; 3]],
    ) -> Result<PrefixState> {
        let mut hidden = self.embed(input_ids, vision_embeds)?;
        let (cos, sin) = self.build_mrope(positions_3d)?;
        let mut layers = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let mut state = layer.empty_state()?;
            hidden = layer.forward(&hidden, &cos, &sin, None, &mut state, false)?;
            layers.push(state);
        }
        Ok(PrefixState {
            layers,
            len: input_ids.len(),
        })
    }

    /// Continue from `prefix` with the question tokens, which attend to everything, and return
    /// their final-norm hidden states, the optional last-layer activation probe and, with
    /// `capture_tail`, the input of the last layer's MLP block for the question tokens.
    pub fn forward_suffix_probed(
        &self,
        prefix: &PrefixState,
        input_ids: &[u32],
        positions_3d: &[[u32; 3]],
        capture_probe: bool,
        capture_tail: bool,
    ) -> Result<(Tensor, Option<Layer23Probe>, Option<Tensor>)> {
        anyhow::ensure!(
            prefix.layers.len() == self.layers.len(),
            "prefix state does not belong to this model"
        );
        let mut hidden = self.embed(input_ids, None)?;
        let (cos, sin) = self.build_mrope(positions_3d)?;
        let n_layers = self.layers.len();
        let mut probe = None;
        let mut tail = None;
        for (idx, (layer, state)) in self.layers.iter().zip(&prefix.layers).enumerate() {
            let mut state = state.clone();
            let last = idx + 1 == n_layers;
            if capture_probe && last {
                let (h_out, p, h) =
                    layer.forward_with_probe(&hidden, &cos, &sin, None, &mut state)?;
                hidden = h_out;
                probe = Some(p);
                if capture_tail {
                    tail = Some(h);
                }
            } else {
                let (h, out) = layer.forward_split(&hidden, &cos, &sin, None, &mut state, false)?;
                if capture_tail && last {
                    tail = Some(h);
                }
                hidden = out;
            }
        }
        Ok((self.norm.forward(&hidden)?, probe, tail))
    }

    pub fn forward_suffix(
        &self,
        prefix: &PrefixState,
        input_ids: &[u32],
        positions_3d: &[[u32; 3]],
    ) -> Result<Tensor> {
        Ok(self
            .forward_suffix_probed(prefix, input_ids, positions_3d, false, false)?
            .0)
    }

    /// [`Self::forward_suffix`], and with `capture_tail` also the input of the last layer's MLP
    /// block for the question tokens.
    pub fn forward_suffix_tail(
        &self,
        prefix: &PrefixState,
        input_ids: &[u32],
        positions_3d: &[[u32; 3]],
        capture_tail: bool,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let (hidden, _, tail) =
            self.forward_suffix_probed(prefix, input_ids, positions_3d, false, capture_tail)?;
        Ok((hidden, tail))
    }

    /// Run a whole prompt in `prefix_bidir` mode and keep the hidden states that enter the layers in
    /// `at`, as little-endian BF16 rows `[L, D]`. Used to fit weight edits outside the engine.
    pub fn capture_layer_inputs(
        &self,
        input_ids: &[u32],
        vision_embeds: Option<&Tensor>,
        positions_3d: &[[u32; 3]],
        state_len: usize,
        at: &[usize],
    ) -> Result<(Tensor, Vec<Vec<u8>>)> {
        let mut hidden = self.embed(input_ids, vision_embeds)?;
        let (cos, sin) = self.build_mrope(positions_3d)?;
        let mask = self.build_full_attn_mask(
            input_ids.len(),
            AttentionMode::PrefixBidir,
            Some(state_len),
        )?;
        let mut captured = Vec::with_capacity(at.len());
        for (idx, layer) in self.layers.iter().enumerate() {
            if at.contains(&idx) {
                let rows = hidden
                    .flatten_all()?
                    .to_dtype(DType::F32)?
                    .to_device(&Device::Cpu)?
                    .to_vec1::<f32>()?;
                captured.push(
                    rows.iter()
                        .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
                        .collect(),
                );
            }
            let mut state = layer.empty_state()?;
            hidden = layer.forward(&hidden, &cos, &sin, mask.as_ref(), &mut state, false)?;
        }
        Ok((self.norm.forward(&hidden)?, captured))
    }

    /// Run the backbone over a whole prompt and optionally capture the last layer's activations
    /// and the input of its MLP block.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_hidden_probed(
        &self,
        input_ids: &[u32],
        vision_embeds: Option<&Tensor>,
        positions_3d: &[[u32; 3]],
        attention_mode: AttentionMode,
        state_len: Option<usize>,
        original_scan: bool,
        capture_probe: bool,
        capture_tail: bool,
    ) -> Result<(Tensor, Option<Layer23Probe>, Option<Tensor>)> {
        let mut hidden = self.embed(input_ids, vision_embeds)?;
        let (cos, sin) = self.build_mrope(positions_3d)?;
        let mask = self.build_full_attn_mask(input_ids.len(), attention_mode, state_len)?;
        let n_layers = self.layers.len();
        let mut probe = None;
        let mut tail = None;
        for (idx, layer) in self.layers.iter().enumerate() {
            let mut state = layer.empty_state()?;
            let last = idx + 1 == n_layers;
            if capture_probe && !original_scan && last {
                let (h_out, p, h) =
                    layer.forward_with_probe(&hidden, &cos, &sin, mask.as_ref(), &mut state)?;
                hidden = h_out;
                probe = Some(p);
                if capture_tail {
                    tail = Some(h);
                }
            } else {
                let (h, out) = layer.forward_split(
                    &hidden,
                    &cos,
                    &sin,
                    mask.as_ref(),
                    &mut state,
                    original_scan,
                )?;
                if capture_tail && last {
                    tail = Some(h);
                }
                hidden = out;
            }
        }
        Ok((self.norm.forward(&hidden)?, probe, tail))
    }
}
