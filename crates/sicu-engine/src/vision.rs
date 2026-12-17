use crate::accel::{Linear, Op};
use crate::config::VisionConfig;
use anyhow::Result;
use candle_core::{DType, Device, Module, Tensor, D};
use candle_nn::{layer_norm, LayerNorm, VarBuilder};

/// A vision encoder projection with bias, on the Neural Accelerators when they are on.
fn linear(inp: usize, out: usize, vb: VarBuilder) -> candle_core::Result<Linear> {
    Ok(Linear::new(
        candle_nn::linear(inp, out, vb)?,
        Op::VisionLinear,
    ))
}

fn gelu_pytorch_tanh(x: &Tensor) -> candle_core::Result<Tensor> {
    x.gelu()
}

fn rotate_half(x: &Tensor) -> candle_core::Result<Tensor> {
    let last_dim = x.dim(D::Minus1)?;
    let half = last_dim / 2;
    let x1 = x.narrow(D::Minus1, 0, half)?;
    let x2 = x.narrow(D::Minus1, half, half)?;
    Tensor::cat(&[&x2.neg()?, &x1], D::Minus1)
}

fn apply_rotary_pos_emb_vision(
    q: &Tensor,
    k: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
) -> candle_core::Result<(Tensor, Tensor)> {
    // q, k: [N, num_heads, head_dim]
    // cos, sin: [N, 1, head_dim]
    let q_f32 = q.to_dtype(DType::F32)?;
    let k_f32 = k.to_dtype(DType::F32)?;
    let q_emb = (q_f32.broadcast_mul(cos)? + rotate_half(&q_f32)?.broadcast_mul(sin)?)?;
    let k_emb = (k_f32.broadcast_mul(cos)? + rotate_half(&k_f32)?.broadcast_mul(sin)?)?;
    Ok((q_emb.to_dtype(q.dtype())?, k_emb.to_dtype(k.dtype())?))
}

struct VisionAttention {
    qkv: Linear,
    proj: Linear,
    num_heads: usize,
    head_dim: usize,
}

impl VisionAttention {
    fn load(vb: VarBuilder, hidden_size: usize, num_heads: usize) -> Result<Self> {
        let qkv = linear(hidden_size, hidden_size * 3, vb.pp("qkv"))?;
        let proj = linear(hidden_size, hidden_size, vb.pp("proj"))?;
        Ok(Self {
            qkv,
            proj,
            num_heads,
            head_dim: hidden_size / num_heads,
        })
    }

    fn forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        fused_attention: bool,
    ) -> Result<Tensor> {
        let (seq_len, _d) = x.dims2()?;
        let qkv = self
            .qkv
            .forward(x)?
            .reshape((seq_len, 3, self.num_heads, self.head_dim))?;
        let q = qkv.narrow(1, 0, 1)?.squeeze(1)?; // [N, H, D]
        let k = qkv.narrow(1, 1, 1)?.squeeze(1)?;
        let v = qkv.narrow(1, 2, 1)?.squeeze(1)?;

        let (q, k) = apply_rotary_pos_emb_vision(&q, &k, cos, sin)?;
        // [H, N, D]
        let q = q.transpose(0, 1)?.contiguous()?;
        let k = k.transpose(0, 1)?.contiguous()?;
        let v = v.transpose(0, 1)?.contiguous()?;

        let scale = (self.head_dim as f64).powf(-0.5);
        // Chunked attention for memory efficiency when seq_len > 512.
        let chunk = 512usize;
        let attn_out = if fused_attention && x.device().is_metal() {
            // The kernel is twice as fast in F32 as in BF16, conversions included.
            let f32 = |t: &Tensor| t.unsqueeze(0)?.to_dtype(DType::F32);
            let (q, k, values) = (f32(&q)?, f32(&k)?, f32(&v)?);
            candle_nn::ops::sdpa(&q, &k, &values, None, false, scale as f32, 1.0)?
                .squeeze(0)?
                .to_dtype(v.dtype())?
        } else if seq_len <= chunk {
            let kt = k.transpose(1, 2)?.contiguous()?;
            let scores = (q.matmul(&kt)? * scale)?;
            let probs = candle_nn::ops::softmax_last_dim(&scores.to_dtype(DType::F32)?)?
                .to_dtype(v.dtype())?;
            probs.matmul(&v)?
        } else {
            let kt = k.transpose(1, 2)?.contiguous()?;
            let mut parts = Vec::new();
            let mut start = 0;
            while start < seq_len {
                let len = chunk.min(seq_len - start);
                let qc = q.narrow(1, start, len)?.contiguous()?;
                let scores = (qc.matmul(&kt)? * scale)?;
                let probs = candle_nn::ops::softmax_last_dim(&scores.to_dtype(DType::F32)?)?
                    .to_dtype(v.dtype())?;
                parts.push(probs.matmul(&v)?);
                start += len;
            }
            Tensor::cat(&parts, 1)?
        };

        let out = attn_out
            .transpose(0, 1)?
            .contiguous()?
            .reshape((seq_len, self.num_heads * self.head_dim))?;
        Ok(self.proj.forward(&out)?)
    }
}

struct VisionMlp {
    fc1: Linear,
    fc2: Linear,
}

impl VisionMlp {
    fn load(vb: VarBuilder, hidden_size: usize, intermediate_size: usize) -> Result<Self> {
        let fc1 = linear(hidden_size, intermediate_size, vb.pp("linear_fc1"))?;
        let fc2 = linear(intermediate_size, hidden_size, vb.pp("linear_fc2"))?;
        Ok(Self { fc1, fc2 })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = gelu_pytorch_tanh(&self.fc1.forward(x)?)?;
        Ok(self.fc2.forward(&h)?)
    }
}

struct VisionBlock {
    norm1: LayerNorm,
    attn: VisionAttention,
    norm2: LayerNorm,
    mlp: VisionMlp,
}

impl VisionBlock {
    fn load(vb: VarBuilder, cfg: &VisionConfig) -> Result<Self> {
        let norm1 = layer_norm(cfg.hidden_size, 1e-6, vb.pp("norm1"))?;
        let attn = VisionAttention::load(vb.pp("attn"), cfg.hidden_size, cfg.num_heads)?;
        let norm2 = layer_norm(cfg.hidden_size, 1e-6, vb.pp("norm2"))?;
        let mlp = VisionMlp::load(vb.pp("mlp"), cfg.hidden_size, cfg.intermediate_size)?;
        Ok(Self {
            norm1,
            attn,
            norm2,
            mlp,
        })
    }

    fn forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        fused_attention: bool,
    ) -> Result<Tensor> {
        let h = self
            .attn
            .forward(&self.norm1.forward(x)?, cos, sin, fused_attention)?;
        let x = (x + h)?;
        let m = self.mlp.forward(&self.norm2.forward(&x)?)?;
        Ok((x + m)?)
    }
}

pub struct Qwen35VisionModel {
    patch_weight: Tensor, // [hidden_size, 1536]
    patch_bias: Tensor,   // [hidden_size]
    pos_embed: Vec<f32>,  // [num_position_embeddings, hidden_size] on the CPU
    blocks: Vec<VisionBlock>,
    merger_norm: LayerNorm,
    merger_fc1: Linear,
    merger_fc2: Linear,
    cfg: VisionConfig,
}

impl Qwen35VisionModel {
    pub fn load(vb: VarBuilder, cfg: &VisionConfig) -> Result<Self> {
        let patch_dim = cfg.in_channels * cfg.temporal_patch_size * cfg.patch_size * cfg.patch_size;
        let pw_raw = vb.get(
            (
                cfg.hidden_size,
                cfg.in_channels,
                cfg.temporal_patch_size,
                cfg.patch_size,
                cfg.patch_size,
            ),
            "patch_embed.proj.weight",
        )?;
        let patch_weight = pw_raw.reshape((cfg.hidden_size, patch_dim))?;
        let patch_bias = vb.get(cfg.hidden_size, "patch_embed.proj.bias")?;
        let pos_embed = vb
            .get(
                (cfg.num_position_embeddings, cfg.hidden_size),
                "pos_embed.weight",
            )?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;

        let mut blocks = Vec::with_capacity(cfg.depth);
        for i in 0..cfg.depth {
            blocks.push(VisionBlock::load(vb.pp(format!("blocks.{i}")), cfg)?);
        }

        let merge_dim = cfg.hidden_size * cfg.spatial_merge_size * cfg.spatial_merge_size;
        let merger_norm = layer_norm(cfg.hidden_size, 1e-6, vb.pp("merger.norm"))?;
        let merger_fc1 = linear(merge_dim, merge_dim, vb.pp("merger.linear_fc1"))?;
        let merger_fc2 = linear(merge_dim, cfg.out_hidden_size, vb.pp("merger.linear_fc2"))?;

        Ok(Self {
            patch_weight,
            patch_bias,
            pos_embed,
            blocks,
            merger_norm,
            merger_fc1,
            merger_fc2,
            cfg: cfg.clone(),
        })
    }

    fn interpolate_pos_embed(
        &self,
        grid_h: usize,
        grid_w: usize,
        device: &Device,
    ) -> Result<Tensor> {
        let num_grid = (self.cfg.num_position_embeddings as f64).sqrt().round() as usize;
        let d = self.cfg.hidden_size;
        let merge = self.cfg.spatial_merge_size;

        // Compute bilinear interpolation indices and weights in F32 on CPU, then gather on device.
        let pos_vec = &self.pos_embed;

        let mut out = vec![0f32; grid_h * grid_w * d];
        let mut idx_out = 0usize;

        for bh in 0..(grid_h / merge) {
            for bw in 0..(grid_w / merge) {
                for mh in 0..merge {
                    for mw in 0..merge {
                        let h = bh * merge + mh;
                        let w = bw * merge + mw;
                        let fy = if grid_h > 1 {
                            (h as f32) * ((num_grid - 1) as f32) / ((grid_h - 1) as f32)
                        } else {
                            0.0
                        };
                        let fx = if grid_w > 1 {
                            (w as f32) * ((num_grid - 1) as f32) / ((grid_w - 1) as f32)
                        } else {
                            0.0
                        };
                        let y0 = (fy.floor() as usize).min(num_grid - 1);
                        let x0 = (fx.floor() as usize).min(num_grid - 1);
                        let y1 = (y0 + 1).min(num_grid - 1);
                        let x1 = (x0 + 1).min(num_grid - 1);
                        let dy = fy - y0 as f32;
                        let dx = fx - x0 as f32;
                        let w00 = (1.0 - dy) * (1.0 - dx);
                        let w01 = (1.0 - dy) * dx;
                        let w10 = dy * (1.0 - dx);
                        let w11 = dy * dx;

                        let o00 = (y0 * num_grid + x0) * d;
                        let o01 = (y0 * num_grid + x1) * d;
                        let o10 = (y1 * num_grid + x0) * d;
                        let o11 = (y1 * num_grid + x1) * d;
                        let dst = idx_out * d;
                        for k in 0..d {
                            out[dst + k] = w00 * pos_vec[o00 + k]
                                + w01 * pos_vec[o01 + k]
                                + w10 * pos_vec[o10 + k]
                                + w11 * pos_vec[o11 + k];
                        }
                        idx_out += 1;
                    }
                }
            }
        }

        let t = Tensor::from_vec(out, (grid_h * grid_w, d), device)?;
        Ok(t.to_dtype(self.patch_weight.dtype())?)
    }

    fn build_2d_rope(
        &self,
        grid_h: usize,
        grid_w: usize,
        device: &Device,
    ) -> Result<(Tensor, Tensor)> {
        let head_dim = self.cfg.hidden_size / self.cfg.num_heads;
        let half_dim = head_dim / 2; // 32
        let freq_len = half_dim / 2; // 16
        let merge = self.cfg.spatial_merge_size;
        let theta = 10_000.0f64;

        let inv_freq: Vec<f32> = (0..freq_len)
            .map(|i| (1.0 / theta.powf((2 * i) as f64 / half_dim as f64)) as f32)
            .collect();

        let n = grid_h * grid_w;
        let mut cos_v = Vec::with_capacity(n * head_dim);
        let mut sin_v = Vec::with_capacity(n * head_dim);

        for bh in 0..(grid_h / merge) {
            for bw in 0..(grid_w / merge) {
                for mh in 0..merge {
                    for mw in 0..merge {
                        let r = (bh * merge + mh) as f32;
                        let c = (bw * merge + mw) as f32;
                        let mut angles = Vec::with_capacity(half_dim);
                        for &f in &inv_freq {
                            angles.push(r * f);
                        }
                        for &f in &inv_freq {
                            angles.push(c * f);
                        }
                        // Duplicate to head_dim for rotate_half
                        for _ in 0..2 {
                            for &a in &angles {
                                cos_v.push(a.cos());
                                sin_v.push(a.sin());
                            }
                        }
                    }
                }
            }
        }

        let cos = Tensor::from_vec(cos_v, (n, 1, head_dim), device)?;
        let sin = Tensor::from_vec(sin_v, (n, 1, head_dim), device)?;
        Ok((cos, sin))
    }

    /// Forward pass returning merged visual embeddings `[num_vision_tokens, out_hidden_size]`.
    ///
    /// `fused_attention` uses the single attention kernel of the Metal backend; without it the
    /// scores are materialized step by step, as on the CPU and in the original implementation.
    pub fn forward(
        &self,
        pixel_values: &Tensor,
        grid_thw: (usize, usize, usize),
        fused_attention: bool,
    ) -> Result<Tensor> {
        let (_t, grid_h, grid_w) = grid_thw;
        let device = self.patch_weight.device();
        let dtype = self.patch_weight.dtype();

        let pv = pixel_values.to_dtype(dtype)?;
        let mut x = crate::accel::matmul(Op::VisionLinear, &pv, &self.patch_weight.t()?)?
            .broadcast_add(&self.patch_bias)?;

        let pos = self.interpolate_pos_embed(grid_h, grid_w, device)?;
        x = (x + pos)?;

        let (cos, sin) = self.build_2d_rope(grid_h, grid_w, device)?;
        for block in &self.blocks {
            x = block.forward(&x, &cos, &sin, fused_attention)?;
        }

        // Spatial merger: norm -> reshape [N/4, 4*D] -> fc1 -> gelu -> fc2
        let x = self.merger_norm.forward(&x)?;
        let merge_sq = self.cfg.spatial_merge_size * self.cfg.spatial_merge_size;
        let num_merged = (grid_h * grid_w) / merge_sq;
        let x = x.reshape((num_merged, merge_sq * self.cfg.hidden_size))?;
        let x = gelu_pytorch_tanh(&self.merger_fc1.forward(&x)?)?;
        Ok(self.merger_fc2.forward(&x)?)
    }
}
