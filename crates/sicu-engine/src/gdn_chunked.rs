//! The Gated Delta Rule scan in chunked matrix form, for training on the Neural Accelerators.
//!
//! [`crate::gdn::gdn_scan`] carries every state column through the tokens one by one. This form
//! instead splits the sequence into chunks of `C` tokens and turns the work inside a chunk into
//! products of `C x C`, `C x dk` and `dk x dv` matrices ([`crate::accel::matmul`], op
//! [`Op::GdnChunk`]); only the state passes from chunk to chunk. Gradients come from candle's
//! autograd through those products and two custom ops, [`tri_inv`] and [`chunk_states`].
//!
//! Per head and chunk, with `g_t` the running sum of `log alpha` inside the chunk, `G[t, s] =
//! exp(g_t - g_s)` for `s <= t`, and `S0` the state at the chunk start (the same recurrence as
//! [`crate::gdn`]):
//!
//! ```text
//! (I + L) D = diag(beta) (V - diag(exp g) K S0),   L[t, s] = beta_t G[t, s] k_t . k_s  (s < t)
//! O  = diag(exp g) Q S0 + (G o Q K^T)_{s <= t} D
//! S1 = exp(g_last) S0 + (diag(exp(g_last - g)) K)^T D
//! ```
//!
//! `D` is affine in `S0`, so `S1 = A S0 + B` with `A` and `B` from batched products over all
//! chunks; [`chunk_states`] runs that recurrence, one product per chunk. Everything else is
//! batched over all chunks.
//!
//! Every exponent is at most zero, so nothing overflows however strong the decay.

use crate::accel::{self, Op};
use candle_core::{CpuStorage, CustomOp1, DType, Device, Layout, Result, Shape, Tensor, D};

/// `(I + L)^-1` of the strictly lower triangle of every `[C, C]` matrix of `l: [.., C, C]` (the
/// diagonal and upper triangle of `l` are ignored), by forward substitution. Differentiable:
/// `dL = -(T^T dT T^T)` on the strictly lower triangle.
pub fn tri_inv(l: &Tensor) -> Result<Tensor> {
    l.contiguous()?.apply_op1(TriInv)
}

struct TriInv;

fn dims(l: &Layout) -> Result<(usize, usize)> {
    let d = l.dims();
    let r = d.len();
    if r < 2 || d[r - 1] != d[r - 2] || !l.is_contiguous() {
        candle_core::bail!("tri_inv: expected contiguous [.., C, C], got {d:?}");
    }
    Ok((d[..r - 2].iter().product(), d[r - 1]))
}

fn cpu_tri_inv(l: &[f32], batch: usize, c: usize) -> Vec<f32> {
    let mut t = vec![0f32; batch * c * c];
    for b in 0..batch {
        let l = &l[b * c * c..(b + 1) * c * c];
        let t = &mut t[b * c * c..(b + 1) * c * c];
        for j in 0..c {
            t[j * c + j] = 1.0;
            for i in j + 1..c {
                let mut sum = 0f32;
                for s in j..i {
                    sum += l[i * c + s] * t[s * c + j];
                }
                t[i * c + j] = -sum;
            }
        }
    }
    t
}

impl CustomOp1 for TriInv {
    fn name(&self) -> &'static str {
        "tri-inv"
    }

    fn cpu_fwd(&self, s: &CpuStorage, l: &Layout) -> Result<(CpuStorage, Shape)> {
        let (batch, c) = dims(l)?;
        let all = s.as_slice::<f32>()?;
        let start = l.start_offset();
        let out = cpu_tri_inv(&all[start..start + batch * c * c], batch, c);
        Ok((CpuStorage::F32(out), l.shape().clone()))
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    fn metal_fwd(
        &self,
        s: &candle_core::MetalStorage,
        l: &Layout,
    ) -> Result<(candle_core::MetalStorage, Shape)> {
        let (batch, c) = dims(l)?;
        metal::tri_inv(s, l, batch, c)
    }

    fn bwd(&self, _arg: &Tensor, t: &Tensor, grad: &Tensor) -> Result<Option<Tensor>> {
        let tt = t.transpose(D::Minus2, D::Minus1)?;
        let g = accel::matmul(Op::GdnChunk, &accel::matmul(Op::GdnChunk, &tt, grad)?, &tt)?;
        let strict = strict_lower(grad.dim(D::Minus1)?, grad.device())?;
        Ok(Some(g.neg()?.broadcast_mul(&strict)?))
    }
}

/// States at the start of every chunk of `S_{c+1} = A_c S_c + B_c`, `S_0 = 0`, for `a:
/// [N, nc, dk, dk]` and `b: [N, nc, dk, dv]`. One product per chunk, outside autograd; the
/// gradient is attached by hand: with `H_c = dS_c + A_c^T H_{c+1}` (`H_nc = 0`),
/// `dB_c = H_{c+1}` and `dA_c = H_{c+1} S_c^T`.
pub fn chunk_states(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let states = recurrence(&a.detach(), &b.detach(), false)?;
    if !(a.track_op() || b.track_op()) {
        return Ok(states);
    }
    a.apply_op3_arc(b, &states, std::sync::Arc::new(Box::new(AttachStates)))
}

/// `reverse: false`: `S_0 = 0, S_{c+1} = A_c S_c + B_c`, returns `S_0 .. S_{nc-1}`.
/// `reverse: true`: `H_nc = 0, H_c = B_c + A_c^T H_{c+1}`, returns `H_0 .. H_{nc-1}`.
fn recurrence(a: &Tensor, b: &Tensor, reverse: bool) -> Result<Tensor> {
    let (n, nc, dk, _) = a.dims4()?;
    let dv = b.dim(3)?;
    let mut s = Tensor::zeros((n, dk, dv), DType::F32, a.device())?;
    let mut out = vec![s.clone(); nc];
    let order: Vec<usize> = if reverse {
        (0..nc).rev().collect()
    } else {
        (0..nc).collect()
    };
    for c in order {
        let ac = a.narrow(1, c, 1)?.squeeze(1)?;
        let ac = if reverse { ac.transpose(1, 2)? } else { ac };
        let bc = b.narrow(1, c, 1)?.squeeze(1)?;
        if !reverse {
            out[c] = s.clone();
        }
        s = (accel::matmul(Op::GdnChunk, &ac, &s)? + bc)?;
        if reverse {
            out[c] = s.clone();
        }
    }
    Tensor::stack(&out, 1)
}

/// `(A, B, states) -> states`, carrying [`chunk_states`]'s gradient.
struct AttachStates;

impl candle_core::CustomOp3 for AttachStates {
    fn name(&self) -> &'static str {
        "chunk-states"
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
        s: &CpuStorage,
        l: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        use candle_core::backend::BackendStorage;
        Ok((s.try_clone(l)?, l.shape().clone()))
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    fn metal_fwd(
        &self,
        _: &candle_core::MetalStorage,
        _: &Layout,
        _: &candle_core::MetalStorage,
        _: &Layout,
        s: &candle_core::MetalStorage,
        l: &Layout,
    ) -> Result<(candle_core::MetalStorage, Shape)> {
        use candle_core::backend::BackendStorage;
        Ok((s.try_clone(l)?, l.shape().clone()))
    }

    fn bwd(
        &self,
        a: &Tensor,
        _b: &Tensor,
        states: &Tensor,
        _res: &Tensor,
        grad: &Tensor,
    ) -> Result<(Option<Tensor>, Option<Tensor>, Option<Tensor>)> {
        let h = recurrence(&a.detach(), &grad.detach(), true)?;
        let nc = h.dim(1)?;
        // dB_c = H_{c+1}, zero past the last chunk.
        let next = if nc > 1 {
            Tensor::cat(
                &[&h.narrow(1, 1, nc - 1)?, &h.narrow(1, 0, 1)?.zeros_like()?],
                1,
            )?
        } else {
            h.zeros_like()?
        };
        let da = accel::matmul(Op::GdnChunk, &next, &states.detach().transpose(2, 3)?)?;
        Ok((Some(da), Some(next), None))
    }
}

/// `[C, C]` mask of `s < t` (row `t`, column `s`).
fn strict_lower(c: usize, device: &Device) -> Result<Tensor> {
    let v: Vec<f32> = (0..c * c)
        .map(|i| f32::from(u8::from(i % c < i / c)))
        .collect();
    Tensor::from_vec(v, (c, c), device)
}

/// `[C, C]` mask of `s <= t`.
fn lower(c: usize, device: &Device) -> Result<Tensor> {
    let v: Vec<f32> = (0..c * c)
        .map(|i| f32::from(u8::from(i % c <= i / c)))
        .collect();
    Tensor::from_vec(v, (c, c), device)
}

/// The scan output `[N, T, dv]` for `q`, `k`: `[N, T, dk]` (normalized; `q` scaled), `v`:
/// `[N, T, dv]`, `log_alpha` and `beta`: `[N, T]`, all F32, in chunks of `chunk` tokens.
/// Differentiable in every input.
pub fn gdn_chunked(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    log_alpha: &Tensor,
    beta: &Tensor,
    chunk: usize,
) -> Result<Tensor> {
    let (n, t, dk) = q.dims3()?;
    let dv = v.dim(2)?;
    let c = chunk.max(1);
    let nc = t.div_ceil(c).max(1);
    let pad = nc * c - t;
    let device = q.device();
    let mm = |a: &Tensor, b: &Tensor| accel::matmul(Op::GdnChunk, a, b);
    // Padded tokens change nothing: k = v = q = 0, alpha = 1, beta = 0.
    let padded = |x: &Tensor, w: usize| -> Result<Tensor> {
        let x = if pad > 0 {
            let z = Tensor::zeros((n, pad, w), DType::F32, device)?;
            Tensor::cat(&[x, &z], 1)?
        } else {
            x.clone()
        };
        x.reshape((n, nc, c, w))
    };
    let q = padded(q, dk)?;
    let k = padded(k, dk)?;
    let v = padded(v, dv)?;
    let la = padded(&log_alpha.unsqueeze(2)?, 1)?.squeeze(3)?; // [N, nc, C]
    let beta = padded(&beta.unsqueeze(2)?, 1)?; // [N, nc, C, 1]

    // g_t = sum_{s <= t} log alpha_s, as a product with the upper triangle of ones.
    let upper = lower(c, device)?.t()?.contiguous()?;
    let g = mm(&la.unsqueeze(2)?, &upper)?.squeeze(2)?; // [N, nc, C]
    let incl = lower(c, device)?;
    let strict = strict_lower(c, device)?;
    // exp(g_t - g_s) where s <= t, else exactly 0 (the exponent is pushed far below zero).
    let diff = g.unsqueeze(3)?.broadcast_sub(&g.unsqueeze(2)?)?;
    let gamma = diff
        .broadcast_mul(&incl)?
        .broadcast_add(&((&incl - 1.0)? * 1e4)?)?
        .exp()?; // [N, nc, C, C]
    let eg = g.exp()?.unsqueeze(3)?; // [N, nc, C, 1]
    let g_last = g.narrow(2, c - 1, 1)?; // [N, nc, 1]
    let to_end = g_last.broadcast_sub(&g)?.exp()?.unsqueeze(3)?; // [N, nc, C, 1]

    let kt = k.transpose(2, 3)?;
    let l = (gamma.broadcast_mul(&strict)? * mm(&k, &kt)?)?.broadcast_mul(&beta)?;
    let tinv = tri_inv(&l)?;
    let u = mm(&tinv, &v.broadcast_mul(&beta)?)?; // [N, nc, C, dv]
    let wk = mm(&tinv, &k.broadcast_mul(&(&beta * &eg)?)?)?; // [N, nc, C, dk]
    let p = (gamma.broadcast_mul(&incl)? * mm(&q, &kt)?)?; // [N, nc, C, C]
    let qg = q.broadcast_mul(&eg)?;
    let kd = k.broadcast_mul(&to_end)?;
    let decay_last = g_last.exp()?.unsqueeze(3)?; // [N, nc, 1, 1]

    // From chunk to chunk: S' = decay S + Kd^T (U - Wk S) = A S + B, with A and B of every chunk
    // in two batched products; only the recurrence itself is sequential.
    let kdt = kd.transpose(2, 3)?; // [N, nc, dk, C]
    let eye = Tensor::eye(dk, DType::F32, device)?;
    let a = (eye.broadcast_mul(&decay_last)? - mm(&kdt, &wk)?)?; // [N, nc, dk, dk]
    let b = mm(&kdt, &u)?; // [N, nc, dk, dv]
    let starts = chunk_states(&a, &b)?; // [N, nc, dk, dv]
    let deltas = (u - mm(&wk, &starts)?)?; // [N, nc, C, dv]
    let o = (mm(&qg, &starts)? + mm(&p, &deltas)?)?;
    o.reshape((n, nc * c, dv))?.narrow(1, 0, t)
}

#[cfg(all(feature = "metal", target_os = "macos"))]
mod metal {
    use candle_core::backend::BackendStorage;
    use candle_core::{DType, Layout, MetalDevice, MetalStorage, Result, Shape};
    use candle_metal_kernels::metal::{ComputeCommandEncoder, ComputePipeline};
    use objc2_metal::MTLSize;
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};

    const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

// One thread per matrix and column j: column j of (I + L)^-1 by forward substitution.
kernel void tri_inv(
    device const float* l [[buffer(0)]],
    device float* t [[buffer(1)]],
    constant uint2& dims [[buffer(2)]],
    uint2 pos [[thread_position_in_grid]]) {
    const uint j = pos.x, b = pos.y, c = dims.y;
    if (j >= c || b >= dims.x) return;
    device const float* lb = l + ulong(b) * c * c;
    device float* tb = t + ulong(b) * c * c;
    for (uint i = 0; i < j; i++) tb[i * c + j] = 0.0f;
    tb[j * c + j] = 1.0f;
    for (uint i = j + 1; i < c; i++) {
        float sum = 0.0f;
        for (uint s = j; s < i; s++) sum = fma(lb[i * c + s], tb[s * c + j], sum);
        tb[i * c + j] = -sum;
    }
}
"#;

    fn pipeline(device: &MetalDevice, name: &'static str) -> Result<ComputePipeline> {
        static CACHE: OnceLock<Mutex<HashMap<(u64, &'static str), ComputePipeline>>> =
            OnceLock::new();
        let key = (device.device().registry_id(), name);
        let cache = CACHE.get_or_init(Default::default);
        if let Some(p) = cache.lock().unwrap().get(&key) {
            return Ok(p.clone());
        }
        let err = |e: String| candle_core::Error::Metal(e.into());
        let library = device
            .device()
            .new_library_with_source(SOURCE, None)
            .map_err(|e| err(format!("gdn chunk kernels: {e:?}")))?;
        let function = library
            .get_function(name, None)
            .map_err(|e| err(format!("{name} function: {e:?}")))?;
        let p = device
            .device()
            .new_compute_pipeline_state_with_function(&function)
            .map_err(|e| err(format!("{name} pipeline: {e:?}")))?;
        cache.lock().unwrap().insert(key, p.clone());
        Ok(p)
    }

    pub(super) fn tri_inv(
        s: &MetalStorage,
        l: &Layout,
        batch: usize,
        c: usize,
    ) -> Result<(MetalStorage, Shape)> {
        if s.dtype() != DType::F32 {
            candle_core::bail!("tri_inv: Metal input must be F32, got {:?}", s.dtype());
        }
        let device = s.device();
        let len = batch * c * c;
        let out = device.new_buffer(len.max(1), DType::F32, "tri-inv")?;
        if len > 0 {
            let p = pipeline(device, "tri_inv")?;
            let guard = device.command_encoder()?;
            let enc: &ComputeCommandEncoder = guard.as_ref();
            enc.set_label("tri-inv");
            enc.set_compute_pipeline_state(&p);
            enc.set_input_buffer(0, Some(s.buffer()), l.start_offset() * 4);
            enc.set_output_buffer(1, Some(&out), 0);
            enc.set_bytes(2, &[batch as u32, c as u32]);
            let size = |w, h| MTLSize {
                width: w,
                height: h,
                depth: 1,
            };
            enc.dispatch_threads(size(c, batch), size(c.min(64), 1));
        }
        Ok((
            MetalStorage::new(out, device.clone(), len, DType::F32),
            l.shape().clone(),
        ))
    }
}
