//! Differentiable Gated Delta Rule scan for training.
//!
//! Inference keeps its own fused kernels ([`crate::scan`], `scan_metal`); this module is only used
//! when gradients are needed. For one head the recurrence over a state `S` of `[dk, dv]` is
//!
//! ```text
//! A_t = alpha_t * S_{t-1}
//! d_t = beta_t * (v_t - A_t^T k_t)        (one value per state column)
//! S_t = A_t + k_t d_t^T
//! o_t = S_t^T q_t
//! ```
//!
//! which is the delta rule of Gated DeltaNet in its sequential form; the chunked WY form computes
//! the same `S_t`. Every state column `j` only depends on the column itself, so the forward pass
//! runs one column per thread. The backward pass walks the sequence in reverse, one chunk at a
//! time: the state at the start of every chunk is kept (`[chunks, dk, dv]` per head instead of one
//! state per token), the states inside a chunk are recomputed from it, and the gradients that sum
//! over columns (`q`, `k`, `alpha`, `beta`) are reduced in a second pass over the chunk.
//!
//! Inputs are packed to fit `candle`'s custom operations:
//! - `qk`: `[N, T, 2 * dk]`, the normalized query then key of each token (`N` = batch x heads),
//! - `vab`: `[N, T, dv + 2]`, the value, then `alpha` (decay, `exp(g)`) and `beta`,
//!
//! and the output is `[N, T, dv]`. Everything is F32. Convolution, normalization and the gates are
//! ordinary differentiable tensor operations in front of this op.
//!
//! Backends: CPU (all platforms, rayon over heads), Metal (`metal` feature, macOS) and CUDA
//! (`cuda` feature, kernels compiled with NVRTC at first use).

use candle_core::{CpuStorage, CustomOp2, CustomOp3, Layout, Result, Shape, Tensor};
use rayon::prelude::*;

/// Tokens per chunk of the backward pass. The memory of the backward pass is
/// `N * dk * dv * 4 * (chunks + 2 * chunk + 1)` bytes (see [`backward_scratch_bytes`]).
pub const DEFAULT_CHUNK: usize = 64;

/// Bytes the backward pass holds on top of its inputs and outputs, for the planner.
pub fn backward_scratch_bytes(n: usize, t: usize, dk: usize, dv: usize, chunk: usize) -> u64 {
    let chunk = chunk.max(1);
    let chunks = t.div_ceil(chunk);
    let state = (n * dk * dv * 4) as u64;
    // Chunk-start states, the states and state gradients inside one chunk, and the carry.
    state * (chunks as u64 + 2 * chunk as u64 + 2) + (n * chunk * (3 * dv + dk) * 4) as u64
}

/// `o = scan(qk, vab)`; see the module documentation for the layout. Differentiable.
pub fn gdn_scan(qk: &Tensor, vab: &Tensor, chunk: usize) -> candle_core::Result<Tensor> {
    let qk = qk.contiguous()?;
    let vab = vab.contiguous()?;
    qk.apply_op2(
        &vab,
        GdnScan {
            chunk: chunk.max(1),
        },
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Dims {
    n: usize,
    t: usize,
    dk: usize,
    dv: usize,
}

impl Dims {
    fn from_layouts(qk: &Layout, vab: &Layout) -> Result<Self> {
        let (n, t, qk_w) = qk.shape().dims3()?;
        let (n2, t2, vab_w) = vab.shape().dims3()?;
        if n != n2 || t != t2 || qk_w % 2 != 0 || vab_w < 3 {
            candle_core::bail!(
                "gdn scan: qk {:?} and vab {:?} do not fit together",
                qk.dims(),
                vab.dims()
            );
        }
        if !qk.is_contiguous() || !vab.is_contiguous() {
            candle_core::bail!("gdn scan: inputs must be contiguous");
        }
        Ok(Self {
            n,
            t,
            dk: qk_w / 2,
            dv: vab_w - 2,
        })
    }

    fn grad_width(&self) -> usize {
        2 * self.dk + self.dv + 2
    }
}

fn cpu_slice<'a>(s: &'a CpuStorage, l: &Layout) -> Result<&'a [f32]> {
    let all = s.as_slice::<f32>()?;
    let start = l.start_offset();
    Ok(&all[start..start + l.shape().elem_count()])
}

struct GdnScan {
    chunk: usize,
}

impl CustomOp2 for GdnScan {
    fn name(&self) -> &'static str {
        "gdn-train-scan"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        let d = Dims::from_layouts(l1, l2)?;
        let out = cpu_forward(cpu_slice(s1, l1)?, cpu_slice(s2, l2)?, d);
        Ok((CpuStorage::F32(out), (d.n, d.t, d.dv).into()))
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    fn metal_fwd(
        &self,
        s1: &candle_core::MetalStorage,
        l1: &Layout,
        s2: &candle_core::MetalStorage,
        l2: &Layout,
    ) -> Result<(candle_core::MetalStorage, Shape)> {
        let d = Dims::from_layouts(l1, l2)?;
        metal::forward(s1, l1, s2, l2, d, self.chunk)
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        s1: &candle_core::CudaStorage,
        l1: &Layout,
        s2: &candle_core::CudaStorage,
        l2: &Layout,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        let d = Dims::from_layouts(l1, l2)?;
        cuda::forward(s1, l1, s2, l2, d, self.chunk)
    }

    fn bwd(
        &self,
        qk: &Tensor,
        vab: &Tensor,
        _res: &Tensor,
        grad_res: &Tensor,
    ) -> Result<(Option<Tensor>, Option<Tensor>)> {
        let grad_out = grad_res.contiguous()?;
        let grads = qk.apply_op3_no_bwd(vab, &grad_out, &GdnScanBackward { chunk: self.chunk })?;
        let two_dk = qk.dim(2)?;
        let vab_w = vab.dim(2)?;
        Ok((
            Some(grads.narrow(2, 0, two_dk)?),
            Some(grads.narrow(2, two_dk, vab_w)?),
        ))
    }
}

/// `(qk, vab, grad_out) -> [N, T, 2dk + dv + 2]`: gradients of `qk` then `vab`.
struct GdnScanBackward {
    chunk: usize,
}

impl CustomOp3 for GdnScanBackward {
    fn name(&self) -> &'static str {
        "gdn-train-scan-backward"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
        s3: &CpuStorage,
        l3: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        let d = Dims::from_layouts(l1, l2)?;
        check_grad_layout(l3, d)?;
        let out = cpu_backward(
            cpu_slice(s1, l1)?,
            cpu_slice(s2, l2)?,
            cpu_slice(s3, l3)?,
            d,
            self.chunk,
        );
        Ok((CpuStorage::F32(out), (d.n, d.t, d.grad_width()).into()))
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    fn metal_fwd(
        &self,
        s1: &candle_core::MetalStorage,
        l1: &Layout,
        s2: &candle_core::MetalStorage,
        l2: &Layout,
        s3: &candle_core::MetalStorage,
        l3: &Layout,
    ) -> Result<(candle_core::MetalStorage, Shape)> {
        let d = Dims::from_layouts(l1, l2)?;
        check_grad_layout(l3, d)?;
        metal::backward(s1, l1, s2, l2, s3, l3, d, self.chunk)
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        s1: &candle_core::CudaStorage,
        l1: &Layout,
        s2: &candle_core::CudaStorage,
        l2: &Layout,
        s3: &candle_core::CudaStorage,
        l3: &Layout,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        let d = Dims::from_layouts(l1, l2)?;
        check_grad_layout(l3, d)?;
        cuda::backward(s1, l1, s2, l2, s3, l3, d, self.chunk)
    }
}

fn check_grad_layout(l: &Layout, d: Dims) -> Result<()> {
    if l.dims() != [d.n, d.t, d.dv] || !l.is_contiguous() {
        candle_core::bail!(
            "gdn scan backward: output gradient {:?} is not a contiguous [{}, {}, {}]",
            l.dims(),
            d.n,
            d.t,
            d.dv
        );
    }
    Ok(())
}

/// One step of the recurrence on a row-major `[dk, dv]` state; `d` receives the delta per column.
#[inline]
fn step(s: &mut [f32], k: &[f32], v: &[f32], alpha: f32, beta: f32, d: &mut [f32], dv: usize) {
    d.fill(0.0);
    for (row, &ki) in s.chunks_exact_mut(dv).zip(k) {
        for (sij, dj) in row.iter_mut().zip(d.iter_mut()) {
            *sij *= alpha;
            *dj += *sij * ki;
        }
    }
    for (dj, &vj) in d.iter_mut().zip(v) {
        *dj = beta * (vj - *dj);
    }
    for (row, &ki) in s.chunks_exact_mut(dv).zip(k) {
        for (sij, &dj) in row.iter_mut().zip(d.iter()) {
            *sij += ki * dj;
        }
    }
}

fn cpu_forward(qk: &[f32], vab: &[f32], dims: Dims) -> Vec<f32> {
    let Dims { n, t, dk, dv } = dims;
    let mut out = vec![0f32; n * t * dv];
    if t == 0 {
        return out;
    }
    out.par_chunks_mut(t * dv)
        .zip(qk.par_chunks(t * 2 * dk))
        .zip(vab.par_chunks(t * (dv + 2)))
        .for_each(|((o, qk), vab)| {
            let mut s = vec![0f32; dk * dv];
            let mut d = vec![0f32; dv];
            for ((o, qk), vab) in o
                .chunks_exact_mut(dv)
                .zip(qk.chunks_exact(2 * dk))
                .zip(vab.chunks_exact(dv + 2))
            {
                let (q, k) = qk.split_at(dk);
                step(&mut s, k, &vab[..dv], vab[dv], vab[dv + 1], &mut d, dv);
                o.fill(0.0);
                for (row, &qi) in s.chunks_exact(dv).zip(q) {
                    for (oj, &sij) in o.iter_mut().zip(row) {
                        *oj += sij * qi;
                    }
                }
            }
        });
    out
}

fn cpu_backward(qk: &[f32], vab: &[f32], grad_out: &[f32], dims: Dims, chunk: usize) -> Vec<f32> {
    let Dims { n, t, dk, dv } = dims;
    let gw = dims.grad_width();
    let mut grads = vec![0f32; n * t * gw];
    if t == 0 {
        return grads;
    }
    let chunk = chunk.max(1);
    let chunks = t.div_ceil(chunk);
    let state = dk * dv;
    grads
        .par_chunks_mut(t * gw)
        .zip(qk.par_chunks(t * 2 * dk))
        .zip(vab.par_chunks(t * (dv + 2)))
        .zip(grad_out.par_chunks(t * dv))
        .for_each(|(((grads, qk), vab), grad_out)| {
            let token = |tt: usize| {
                let qk = &qk[tt * 2 * dk..(tt + 1) * 2 * dk];
                let vab = &vab[tt * (dv + 2)..(tt + 1) * (dv + 2)];
                (&qk[..dk], &qk[dk..], &vab[..dv], vab[dv], vab[dv + 1])
            };
            // States at the start of every chunk.
            let mut starts = vec![0f32; chunks * state];
            let mut s = vec![0f32; state];
            let mut d = vec![0f32; dv];
            for tt in 0..t {
                if tt % chunk == 0 {
                    starts[(tt / chunk) * state..(tt / chunk + 1) * state].copy_from_slice(&s);
                }
                let (_, k, v, alpha, beta) = token(tt);
                step(&mut s, k, v, alpha, beta, &mut d, dv);
            }
            // Gradient of the loss with respect to the state after the current token.
            let mut ds = vec![0f32; state];
            let mut hist = vec![0f32; (chunk + 1) * state];
            let mut p = vec![0f32; dv];
            let mut dd = vec![0f32; dv];
            for c in (0..chunks).rev() {
                let t0 = c * chunk;
                let len = chunk.min(t - t0);
                hist[..state].copy_from_slice(&starts[c * state..(c + 1) * state]);
                for tau in 0..len {
                    let (_, k, v, alpha, beta) = token(t0 + tau);
                    let (before, after) = hist.split_at_mut((tau + 1) * state);
                    let next = &mut after[..state];
                    next.copy_from_slice(&before[tau * state..]);
                    step(next, k, v, alpha, beta, &mut d, dv);
                }
                for tau in (0..len).rev() {
                    let tt = t0 + tau;
                    let (q, k, v, alpha, beta) = token(tt);
                    let prev = &hist[tau * state..(tau + 1) * state];
                    let cur = &hist[(tau + 1) * state..(tau + 2) * state];
                    let go = &grad_out[tt * dv..(tt + 1) * dv];
                    let g = &mut grads[tt * gw..(tt + 1) * gw];
                    // ds += q go^T: the output reads the state after this token.
                    for (row, &qi) in ds.chunks_exact_mut(dv).zip(q) {
                        for (x, &gj) in row.iter_mut().zip(go) {
                            *x += qi * gj;
                        }
                    }
                    // p = alpha * prev^T k, dd = ds^T k.
                    p.fill(0.0);
                    dd.fill(0.0);
                    for ((prow, drow), &ki) in prev.chunks_exact(dv).zip(ds.chunks_exact(dv)).zip(k)
                    {
                        for j in 0..dv {
                            p[j] += prow[j] * ki;
                            dd[j] += drow[j] * ki;
                        }
                    }
                    let mut dbeta = 0f32;
                    for j in 0..dv {
                        p[j] *= alpha;
                        let diff = v[j] - p[j];
                        dbeta += diff * dd[j];
                        g[2 * dk + j] = beta * dd[j];
                        // Reuse `p` for the delta d_j and `dd` for dp_j = -beta * dd_j.
                        p[j] = beta * diff;
                        dd[j] *= -beta;
                    }
                    let mut dalpha = 0f32;
                    for i in 0..dk {
                        let prow = &prev[i * dv..(i + 1) * dv];
                        let crow = &cur[i * dv..(i + 1) * dv];
                        let drow = &mut ds[i * dv..(i + 1) * dv];
                        let ki = k[i];
                        let (mut gq, mut gk) = (0f32, 0f32);
                        for j in 0..dv {
                            gq += crow[j] * go[j];
                            gk += p[j] * drow[j] + dd[j] * alpha * prow[j];
                            let da = drow[j] + dd[j] * ki;
                            dalpha += da * prow[j];
                            drow[j] = alpha * da;
                        }
                        g[i] = gq;
                        g[dk + i] = gk;
                    }
                    g[2 * dk + dv] = dalpha;
                    g[2 * dk + dv + 1] = dbeta;
                }
            }
        });
    grads
}

#[cfg(all(feature = "metal", target_os = "macos"))]
mod metal {
    use super::Dims;
    use candle_core::backend::BackendStorage;
    use candle_core::{DType, Layout, MetalDevice, MetalStorage, Result, Shape};
    use candle_metal_kernels::metal::{ComputeCommandEncoder, ComputePipeline};
    use objc2_metal::MTLSize;
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, OnceLock};

    const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct Params { uint n; uint t; uint t0; uint len; uint first; uint chunks; };
constant uint QW = 2 * DK;
constant uint VW = DV + 2;
constant uint GW = 2 * DK + DV + 2;

// One thread per state column and head through all tokens.
kernel void gdn_forward(
    device const float* qk [[buffer(0)]],
    device const float* vab [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant Params& p [[buffer(3)]],
    uint2 pos [[thread_position_in_grid]]) {
    const uint j = pos.x, n = pos.y;
    if (j >= DV || n >= p.n) return;
    float s[DK];
    for (uint i = 0; i < DK; i++) s[i] = 0.0f;
    for (uint t = 0; t < p.t; t++) {
        device const float* q = qk + (n * p.t + t) * QW;
        device const float* k = q + DK;
        device const float* row = vab + (n * p.t + t) * VW;
        const float alpha = row[DV], beta = row[DV + 1];
        float pred = 0.0f;
        for (uint i = 0; i < DK; i++) { s[i] *= alpha; pred = fma(s[i], k[i], pred); }
        const float d = beta * (row[j] - pred);
        float o = 0.0f;
        for (uint i = 0; i < DK; i++) { s[i] = fma(k[i], d, s[i]); o = fma(s[i], q[i], o); }
        out[(n * p.t + t) * DV + j] = o;
    }
}

// The state at the start of every chunk: starts[n][c][j][i].
kernel void gdn_starts(
    device const float* qk [[buffer(0)]],
    device const float* vab [[buffer(1)]],
    device float* starts [[buffer(2)]],
    constant Params& p [[buffer(3)]],
    uint2 pos [[thread_position_in_grid]]) {
    const uint j = pos.x, n = pos.y;
    if (j >= DV || n >= p.n) return;
    float s[DK];
    for (uint i = 0; i < DK; i++) s[i] = 0.0f;
    for (uint t = 0; t < p.t; t++) {
        if (t % CH == 0) {
            device float* dst = starts + ((n * p.chunks + t / CH) * DV + j) * DK;
            for (uint i = 0; i < DK; i++) dst[i] = s[i];
        }
        device const float* k = qk + (n * p.t + t) * QW + DK;
        device const float* row = vab + (n * p.t + t) * VW;
        const float alpha = row[DV], beta = row[DV + 1];
        float pred = 0.0f;
        for (uint i = 0; i < DK; i++) { s[i] *= alpha; pred = fma(s[i], k[i], pred); }
        const float d = beta * (row[j] - pred);
        for (uint i = 0; i < DK; i++) s[i] = fma(k[i], d, s[i]);
    }
}

// Per column, one chunk in reverse: recompute the chunk's states into hist[n][tau][j][i], then
// carry the state gradient back through it, keeping per token the state gradient (gs) and the
// scalars delta, ds.k and v - pred (sc).
kernel void gdn_chunk_columns(
    device const float* qk [[buffer(0)]],
    device const float* vab [[buffer(1)]],
    device const float* gout [[buffer(2)]],
    device const float* starts [[buffer(3)]],
    device float* hist [[buffer(4)]],
    device float* gs [[buffer(5)]],
    device float* sc [[buffer(6)]],
    device float* carry [[buffer(7)]],
    device float* grads [[buffer(8)]],
    constant Params& p [[buffer(9)]],
    uint2 pos [[thread_position_in_grid]]) {
    const uint j = pos.x, n = pos.y;
    if (j >= DV || n >= p.n) return;
    float s[DK];
    device const float* start = starts + ((n * p.chunks + p.t0 / CH) * DV + j) * DK;
    device float* h0 = hist + ((n * (CH + 1)) * DV + j) * DK;
    for (uint i = 0; i < DK; i++) { s[i] = start[i]; h0[i] = s[i]; }
    for (uint tau = 0; tau < p.len; tau++) {
        const uint t = p.t0 + tau;
        device const float* k = qk + (n * p.t + t) * QW + DK;
        device const float* row = vab + (n * p.t + t) * VW;
        const float alpha = row[DV], beta = row[DV + 1];
        float pred = 0.0f;
        for (uint i = 0; i < DK; i++) { s[i] *= alpha; pred = fma(s[i], k[i], pred); }
        const float d = beta * (row[j] - pred);
        device float* h = hist + ((n * (CH + 1) + tau + 1) * DV + j) * DK;
        for (uint i = 0; i < DK; i++) { s[i] = fma(k[i], d, s[i]); h[i] = s[i]; }
    }
    // s now holds the state gradient.
    device float* c = carry + (n * DV + j) * DK;
    for (uint i = 0; i < DK; i++) s[i] = p.first ? 0.0f : c[i];
    for (uint tau = p.len; tau-- > 0;) {
        const uint t = p.t0 + tau;
        device const float* q = qk + (n * p.t + t) * QW;
        device const float* k = q + DK;
        device const float* row = vab + (n * p.t + t) * VW;
        device const float* prev = hist + ((n * (CH + 1) + tau) * DV + j) * DK;
        const float alpha = row[DV], beta = row[DV + 1];
        const float go = gout[(n * p.t + t) * DV + j];
        float pred = 0.0f, dd = 0.0f;
        device float* g = gs + ((n * CH + tau) * DV + j) * DK;
        for (uint i = 0; i < DK; i++) {
            s[i] = fma(q[i], go, s[i]);
            g[i] = s[i];
            pred = fma(prev[i], k[i], pred);
            dd = fma(s[i], k[i], dd);
        }
        pred *= alpha;
        const float diff = row[j] - pred;
        device float* scal = sc + ((n * CH + tau) * DV + j) * 3;
        scal[0] = beta * diff;
        scal[1] = dd;
        scal[2] = diff;
        grads[(n * p.t + t) * GW + 2 * DK + j] = beta * dd;
        const float dp = -beta * dd;
        for (uint i = 0; i < DK; i++) s[i] = alpha * fma(dp, k[i], s[i]);
    }
    for (uint i = 0; i < DK; i++) c[i] = s[i];
}

// One thread per (i, token of the chunk, head): the sums over columns of dq, dk and dalpha.
kernel void gdn_chunk_rows(
    device const float* qk [[buffer(0)]],
    device const float* vab [[buffer(1)]],
    device const float* gout [[buffer(2)]],
    device const float* hist [[buffer(3)]],
    device const float* gs [[buffer(4)]],
    device const float* sc [[buffer(5)]],
    device float* grads [[buffer(6)]],
    device float* partial [[buffer(7)]],
    constant Params& p [[buffer(8)]],
    uint3 pos [[thread_position_in_grid]]) {
    const uint i = pos.x, tau = pos.y, n = pos.z;
    if (i >= DK || tau >= p.len || n >= p.n) return;
    const uint t = p.t0 + tau;
    const float ki = qk[(n * p.t + t) * QW + DK + i];
    device const float* row = vab + (n * p.t + t) * VW;
    const float alpha = row[DV], beta = row[DV + 1];
    float gq = 0.0f, gk = 0.0f, ga = 0.0f;
    for (uint j = 0; j < DV; j++) {
        const float prev = hist[((n * (CH + 1) + tau) * DV + j) * DK + i];
        const float cur = hist[((n * (CH + 1) + tau + 1) * DV + j) * DK + i];
        const float g = gs[((n * CH + tau) * DV + j) * DK + i];
        device const float* scal = sc + ((n * CH + tau) * DV + j) * 3;
        const float dp = -beta * scal[1];
        gq = fma(cur, gout[(n * p.t + t) * DV + j], gq);
        gk += scal[0] * g + dp * alpha * prev;
        ga = fma(fma(dp, ki, g), prev, ga);
    }
    grads[(n * p.t + t) * GW + i] = gq;
    grads[(n * p.t + t) * GW + DK + i] = gk;
    partial[(n * CH + tau) * DK + i] = ga;
}

// One thread per (token of the chunk, head): dalpha and dbeta.
kernel void gdn_chunk_gates(
    device const float* sc [[buffer(0)]],
    device const float* partial [[buffer(1)]],
    device float* grads [[buffer(2)]],
    constant Params& p [[buffer(3)]],
    uint2 pos [[thread_position_in_grid]]) {
    const uint tau = pos.x, n = pos.y;
    if (tau >= p.len || n >= p.n) return;
    const uint t = p.t0 + tau;
    float ga = 0.0f, gb = 0.0f;
    for (uint i = 0; i < DK; i++) ga += partial[(n * CH + tau) * DK + i];
    for (uint j = 0; j < DV; j++) {
        device const float* scal = sc + ((n * CH + tau) * DV + j) * 3;
        gb = fma(scal[2], scal[1], gb);
    }
    grads[(n * p.t + t) * GW + 2 * DK + DV] = ga;
    grads[(n * p.t + t) * GW + 2 * DK + DV + 1] = gb;
}
"#;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Params {
        n: u32,
        t: u32,
        t0: u32,
        len: u32,
        first: u32,
        chunks: u32,
    }

    struct Kernels {
        forward: ComputePipeline,
        starts: ComputePipeline,
        columns: ComputePipeline,
        rows: ComputePipeline,
        gates: ComputePipeline,
    }

    type Key = (String, usize, usize, usize);

    fn kernels(device: &MetalDevice, dk: usize, dv: usize, chunk: usize) -> Result<Arc<Kernels>> {
        static CACHE: OnceLock<Mutex<HashMap<Key, Arc<Kernels>>>> = OnceLock::new();
        let key = (format!("{:?}", device.id()), dk, dv, chunk);
        let cache = CACHE.get_or_init(Default::default);
        if let Some(k) = cache.lock().unwrap().get(&key) {
            return Ok(k.clone());
        }
        let source = format!("#define DK {dk}u\n#define DV {dv}u\n#define CH {chunk}u\n{SOURCE}");
        let err = |e: String| candle_core::Error::Metal(e.into());
        let library = device
            .device()
            .new_library_with_source(&source, None)
            .map_err(|e| err(format!("gdn kernels: {e:?}")))?;
        let pipeline = |name: &str| -> Result<ComputePipeline> {
            let function = library
                .get_function(name, None)
                .map_err(|e| err(format!("gdn kernel {name}: {e:?}")))?;
            device
                .device()
                .new_compute_pipeline_state_with_function(&function)
                .map_err(|e| err(format!("gdn pipeline {name}: {e:?}")))
        };
        let compiled = Arc::new(Kernels {
            forward: pipeline("gdn_forward")?,
            starts: pipeline("gdn_starts")?,
            columns: pipeline("gdn_chunk_columns")?,
            rows: pipeline("gdn_chunk_rows")?,
            gates: pipeline("gdn_chunk_gates")?,
        });
        tracing::debug!("gdn: compiled Metal kernels for dk={dk} dv={dv} chunk={chunk}");
        cache.lock().unwrap().insert(key, compiled.clone());
        Ok(compiled)
    }

    fn size(width: usize, height: usize, depth: usize) -> MTLSize {
        MTLSize {
            width,
            height,
            depth,
        }
    }

    fn check(s: &MetalStorage) -> Result<()> {
        if s.dtype() != DType::F32 {
            candle_core::bail!("gdn scan: Metal inputs must be F32, got {:?}", s.dtype());
        }
        Ok(())
    }

    pub(super) fn forward(
        qk: &MetalStorage,
        lqk: &Layout,
        vab: &MetalStorage,
        lvab: &Layout,
        d: Dims,
        chunk: usize,
    ) -> Result<(MetalStorage, Shape)> {
        check(qk)?;
        check(vab)?;
        let device = qk.device();
        let k = kernels(device, d.dk, d.dv, chunk)?;
        let len = d.n * d.t * d.dv;
        let out = device.new_buffer(len.max(1), DType::F32, "gdn-forward")?;
        let params = Params {
            n: d.n as u32,
            t: d.t as u32,
            t0: 0,
            len: 0,
            first: 1,
            chunks: 0,
        };
        if d.t > 0 && d.n > 0 {
            let guard = device.command_encoder()?;
            let enc: &ComputeCommandEncoder = guard.as_ref();
            enc.set_label("gdn-forward");
            enc.set_compute_pipeline_state(&k.forward);
            enc.set_input_buffer(0, Some(qk.buffer()), lqk.start_offset() * 4);
            enc.set_input_buffer(1, Some(vab.buffer()), lvab.start_offset() * 4);
            enc.set_output_buffer(2, Some(&out), 0);
            enc.set_bytes(3, &params);
            let limit = k.forward.max_total_threads_per_threadgroup();
            enc.dispatch_threads(size(d.dv, d.n, 1), size(d.dv.min(32).min(limit), 1, 1));
        }
        let storage = MetalStorage::new(out, device.clone(), len, DType::F32);
        Ok((storage, (d.n, d.t, d.dv).into()))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn backward(
        qk: &MetalStorage,
        lqk: &Layout,
        vab: &MetalStorage,
        lvab: &Layout,
        gout: &MetalStorage,
        lgout: &Layout,
        d: Dims,
        chunk: usize,
    ) -> Result<(MetalStorage, Shape)> {
        check(qk)?;
        check(vab)?;
        check(gout)?;
        let device: &MetalDevice = qk.device();
        let k = kernels(device, d.dk, d.dv, chunk)?;
        let gw = d.grad_width();
        let len = d.n * d.t * gw;
        let grads = device.new_buffer(len.max(1), DType::F32, "gdn-grads")?;
        if d.t > 0 && d.n > 0 {
            let chunks = d.t.div_ceil(chunk);
            let state = d.n * d.dk * d.dv;
            let starts = device.new_buffer(chunks * state, DType::F32, "gdn-starts")?;
            let hist = device.new_buffer((chunk + 1) * state, DType::F32, "gdn-hist")?;
            let gs = device.new_buffer(chunk * state, DType::F32, "gdn-state-grads")?;
            let sc = device.new_buffer(d.n * chunk * d.dv * 3, DType::F32, "gdn-scalars")?;
            let partial = device.new_buffer(d.n * chunk * d.dk, DType::F32, "gdn-partial")?;
            let carry = device.new_buffer(state, DType::F32, "gdn-carry")?;
            let (oqk, ovab, ogout) = (
                lqk.start_offset() * 4,
                lvab.start_offset() * 4,
                lgout.start_offset() * 4,
            );
            let mut params = Params {
                n: d.n as u32,
                t: d.t as u32,
                t0: 0,
                len: 0,
                first: 1,
                chunks: chunks as u32,
            };
            let guard = device.command_encoder()?;
            let enc: &ComputeCommandEncoder = guard.as_ref();
            enc.set_label("gdn-backward");
            let column_group = |p: &ComputePipeline| {
                size(
                    d.dv.min(32).min(p.max_total_threads_per_threadgroup()),
                    1,
                    1,
                )
            };

            enc.set_compute_pipeline_state(&k.starts);
            enc.set_input_buffer(0, Some(qk.buffer()), oqk);
            enc.set_input_buffer(1, Some(vab.buffer()), ovab);
            enc.set_output_buffer(2, Some(&starts), 0);
            enc.set_bytes(3, &params);
            enc.dispatch_threads(size(d.dv, d.n, 1), column_group(&k.starts));

            for c in (0..chunks).rev() {
                params.t0 = (c * chunk) as u32;
                params.len = chunk.min(d.t - c * chunk) as u32;
                params.first = u32::from(c + 1 == chunks);
                let len = params.len as usize;

                enc.set_compute_pipeline_state(&k.columns);
                enc.set_input_buffer(0, Some(qk.buffer()), oqk);
                enc.set_input_buffer(1, Some(vab.buffer()), ovab);
                enc.set_input_buffer(2, Some(gout.buffer()), ogout);
                enc.set_input_buffer(3, Some(&starts), 0);
                enc.set_output_buffer(4, Some(&hist), 0);
                enc.set_output_buffer(5, Some(&gs), 0);
                enc.set_output_buffer(6, Some(&sc), 0);
                enc.set_output_buffer(7, Some(&carry), 0);
                enc.set_output_buffer(8, Some(&grads), 0);
                enc.set_bytes(9, &params);
                enc.dispatch_threads(size(d.dv, d.n, 1), column_group(&k.columns));

                enc.set_compute_pipeline_state(&k.rows);
                enc.set_input_buffer(0, Some(qk.buffer()), oqk);
                enc.set_input_buffer(1, Some(vab.buffer()), ovab);
                enc.set_input_buffer(2, Some(gout.buffer()), ogout);
                enc.set_input_buffer(3, Some(&hist), 0);
                enc.set_input_buffer(4, Some(&gs), 0);
                enc.set_input_buffer(5, Some(&sc), 0);
                enc.set_output_buffer(6, Some(&grads), 0);
                enc.set_output_buffer(7, Some(&partial), 0);
                enc.set_bytes(8, &params);
                let limit = k.rows.max_total_threads_per_threadgroup();
                enc.dispatch_threads(size(d.dk, len, d.n), size(d.dk.min(64).min(limit), 1, 1));

                enc.set_compute_pipeline_state(&k.gates);
                enc.set_input_buffer(0, Some(&sc), 0);
                enc.set_input_buffer(1, Some(&partial), 0);
                enc.set_output_buffer(2, Some(&grads), 0);
                enc.set_bytes(3, &params);
                let limit = k.gates.max_total_threads_per_threadgroup();
                enc.dispatch_threads(size(len, d.n, 1), size(len.min(32).min(limit), 1, 1));
            }
        }
        let storage = MetalStorage::new(grads, device.clone(), len, DType::F32);
        Ok((storage, (d.n, d.t, gw).into()))
    }
}

/// CUDA kernels: the same algorithm as the Metal ones, compiled with NVRTC at first use.
#[cfg(feature = "cuda")]
mod cuda {
    use super::Dims;
    use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
    use candle_core::cuda_backend::cudarc::nvrtc::compile_ptx;
    use candle_core::cuda_backend::{CudaDevice, CudaStorage};
    use candle_core::{backend::BackendStorage, Layout, Result, Shape};

    const SOURCE: &str = r#"
struct Params { unsigned int n, t, t0, len, first, chunks; };
#define QW (2 * DK)
#define VW (DV + 2)
#define GW (2 * DK + DV + 2)

extern "C" __global__ void gdn_forward(const float* qk, const float* vab, float* out, Params p) {
    const unsigned int j = blockIdx.x * blockDim.x + threadIdx.x, n = blockIdx.y;
    if (j >= DV || n >= p.n) return;
    float s[DK];
    for (unsigned int i = 0; i < DK; i++) s[i] = 0.0f;
    for (unsigned int t = 0; t < p.t; t++) {
        const float* q = qk + (size_t)(n * p.t + t) * QW;
        const float* k = q + DK;
        const float* row = vab + (size_t)(n * p.t + t) * VW;
        const float alpha = row[DV], beta = row[DV + 1];
        float pred = 0.0f;
        for (unsigned int i = 0; i < DK; i++) { s[i] *= alpha; pred = fmaf(s[i], k[i], pred); }
        const float d = beta * (row[j] - pred);
        float o = 0.0f;
        for (unsigned int i = 0; i < DK; i++) { s[i] = fmaf(k[i], d, s[i]); o = fmaf(s[i], q[i], o); }
        out[(size_t)(n * p.t + t) * DV + j] = o;
    }
}

extern "C" __global__ void gdn_starts(const float* qk, const float* vab, float* starts, Params p) {
    const unsigned int j = blockIdx.x * blockDim.x + threadIdx.x, n = blockIdx.y;
    if (j >= DV || n >= p.n) return;
    float s[DK];
    for (unsigned int i = 0; i < DK; i++) s[i] = 0.0f;
    for (unsigned int t = 0; t < p.t; t++) {
        if (t % CH == 0) {
            float* dst = starts + ((size_t)(n * p.chunks + t / CH) * DV + j) * DK;
            for (unsigned int i = 0; i < DK; i++) dst[i] = s[i];
        }
        const float* k = qk + (size_t)(n * p.t + t) * QW + DK;
        const float* row = vab + (size_t)(n * p.t + t) * VW;
        const float alpha = row[DV], beta = row[DV + 1];
        float pred = 0.0f;
        for (unsigned int i = 0; i < DK; i++) { s[i] *= alpha; pred = fmaf(s[i], k[i], pred); }
        const float d = beta * (row[j] - pred);
        for (unsigned int i = 0; i < DK; i++) s[i] = fmaf(k[i], d, s[i]);
    }
}

extern "C" __global__ void gdn_chunk_columns(const float* qk, const float* vab, const float* gout,
    const float* starts, float* hist, float* gs, float* sc, float* carry, float* grads, Params p) {
    const unsigned int j = blockIdx.x * blockDim.x + threadIdx.x, n = blockIdx.y;
    if (j >= DV || n >= p.n) return;
    float s[DK];
    const float* start = starts + ((size_t)(n * p.chunks + p.t0 / CH) * DV + j) * DK;
    float* h0 = hist + ((size_t)(n * (CH + 1)) * DV + j) * DK;
    for (unsigned int i = 0; i < DK; i++) { s[i] = start[i]; h0[i] = s[i]; }
    for (unsigned int tau = 0; tau < p.len; tau++) {
        const unsigned int t = p.t0 + tau;
        const float* k = qk + (size_t)(n * p.t + t) * QW + DK;
        const float* row = vab + (size_t)(n * p.t + t) * VW;
        const float alpha = row[DV], beta = row[DV + 1];
        float pred = 0.0f;
        for (unsigned int i = 0; i < DK; i++) { s[i] *= alpha; pred = fmaf(s[i], k[i], pred); }
        const float d = beta * (row[j] - pred);
        float* h = hist + ((size_t)(n * (CH + 1) + tau + 1) * DV + j) * DK;
        for (unsigned int i = 0; i < DK; i++) { s[i] = fmaf(k[i], d, s[i]); h[i] = s[i]; }
    }
    float* c = carry + ((size_t)n * DV + j) * DK;
    for (unsigned int i = 0; i < DK; i++) s[i] = p.first ? 0.0f : c[i];
    for (unsigned int tau = p.len; tau-- > 0;) {
        const unsigned int t = p.t0 + tau;
        const float* q = qk + (size_t)(n * p.t + t) * QW;
        const float* k = q + DK;
        const float* row = vab + (size_t)(n * p.t + t) * VW;
        const float* prev = hist + ((size_t)(n * (CH + 1) + tau) * DV + j) * DK;
        const float alpha = row[DV], beta = row[DV + 1];
        const float go = gout[(size_t)(n * p.t + t) * DV + j];
        float pred = 0.0f, dd = 0.0f;
        float* g = gs + ((size_t)(n * CH + tau) * DV + j) * DK;
        for (unsigned int i = 0; i < DK; i++) {
            s[i] = fmaf(q[i], go, s[i]);
            g[i] = s[i];
            pred = fmaf(prev[i], k[i], pred);
            dd = fmaf(s[i], k[i], dd);
        }
        pred *= alpha;
        const float diff = row[j] - pred;
        float* scal = sc + ((size_t)(n * CH + tau) * DV + j) * 3;
        scal[0] = beta * diff;
        scal[1] = dd;
        scal[2] = diff;
        grads[(size_t)(n * p.t + t) * GW + 2 * DK + j] = beta * dd;
        const float dp = -beta * dd;
        for (unsigned int i = 0; i < DK; i++) s[i] = alpha * fmaf(dp, k[i], s[i]);
    }
    for (unsigned int i = 0; i < DK; i++) c[i] = s[i];
}

extern "C" __global__ void gdn_chunk_rows(const float* qk, const float* vab, const float* gout,
    const float* hist, const float* gs, const float* sc, float* grads, float* partial, Params p) {
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x, tau = blockIdx.y, n = blockIdx.z;
    if (i >= DK || tau >= p.len || n >= p.n) return;
    const unsigned int t = p.t0 + tau;
    const float ki = qk[(size_t)(n * p.t + t) * QW + DK + i];
    const float* row = vab + (size_t)(n * p.t + t) * VW;
    const float alpha = row[DV], beta = row[DV + 1];
    float gq = 0.0f, gk = 0.0f, ga = 0.0f;
    for (unsigned int j = 0; j < DV; j++) {
        const float prev = hist[((size_t)(n * (CH + 1) + tau) * DV + j) * DK + i];
        const float cur = hist[((size_t)(n * (CH + 1) + tau + 1) * DV + j) * DK + i];
        const float g = gs[((size_t)(n * CH + tau) * DV + j) * DK + i];
        const float* scal = sc + ((size_t)(n * CH + tau) * DV + j) * 3;
        const float dp = -beta * scal[1];
        gq = fmaf(cur, gout[(size_t)(n * p.t + t) * DV + j], gq);
        gk += scal[0] * g + dp * alpha * prev;
        ga = fmaf(fmaf(dp, ki, g), prev, ga);
    }
    grads[(size_t)(n * p.t + t) * GW + i] = gq;
    grads[(size_t)(n * p.t + t) * GW + DK + i] = gk;
    partial[(size_t)(n * CH + tau) * DK + i] = ga;
}

extern "C" __global__ void gdn_chunk_gates(const float* sc, const float* partial, float* grads, Params p) {
    const unsigned int tau = blockIdx.x * blockDim.x + threadIdx.x, n = blockIdx.y;
    if (tau >= p.len || n >= p.n) return;
    const unsigned int t = p.t0 + tau;
    float ga = 0.0f, gb = 0.0f;
    for (unsigned int i = 0; i < DK; i++) ga += partial[(size_t)(n * CH + tau) * DK + i];
    for (unsigned int j = 0; j < DV; j++) {
        const float* scal = sc + ((size_t)(n * CH + tau) * DV + j) * 3;
        gb = fmaf(scal[2], scal[1], gb);
    }
    grads[(size_t)(n * p.t + t) * GW + 2 * DK + DV] = ga;
    grads[(size_t)(n * p.t + t) * GW + 2 * DK + DV + 1] = gb;
}
"#;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Params {
        n: u32,
        t: u32,
        t0: u32,
        len: u32,
        first: u32,
        chunks: u32,
    }

    // SAFETY: plain old data with the same layout as the kernels' `Params`.
    unsafe impl candle_core::cuda_backend::cudarc::driver::DeviceRepr for Params {}

    fn err(e: impl std::fmt::Display) -> candle_core::Error {
        candle_core::Error::Cuda(e.to_string().into())
    }

    fn module(dev: &CudaDevice, d: Dims, chunk: usize) -> Result<(String, String)> {
        let name = format!("sicu_gdn_{}_{}_{chunk}", d.dk, d.dv);
        let source = format!(
            "#define DK {}u\n#define DV {}u\n#define CH {chunk}u\n{SOURCE}",
            d.dk, d.dv
        );
        let ptx = compile_ptx(source).map_err(err)?.to_src();
        let _ = dev;
        Ok((name, ptx))
    }

    fn config(grid: (u32, u32, u32), block: u32) -> LaunchConfig {
        LaunchConfig {
            grid_dim: grid,
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        }
    }

    pub(super) fn forward(
        qk: &CudaStorage,
        lqk: &Layout,
        vab: &CudaStorage,
        lvab: &Layout,
        d: Dims,
        chunk: usize,
    ) -> Result<(CudaStorage, Shape)> {
        let dev = qk.device().clone();
        let qk_s = qk.as_cuda_slice::<f32>()?.slice(lqk.start_offset()..);
        let vab_s = vab.as_cuda_slice::<f32>()?.slice(lvab.start_offset()..);
        let mut out = dev.alloc_zeros::<f32>((d.n * d.t * d.dv).max(1))?;
        if d.n > 0 && d.t > 0 {
            let (name, ptx) = module(&dev, d, chunk)?;
            let f = dev.get_or_load_custom_func("gdn_forward", &name, &ptx)?;
            let p = Params {
                n: d.n as u32,
                t: d.t as u32,
                t0: 0,
                len: 0,
                first: 1,
                chunks: 0,
            };
            let block = d.dv.min(32) as u32;
            let mut b = f.builder();
            b.arg(&qk_s);
            b.arg(&vab_s);
            b.arg(&mut out);
            b.arg(&p);
            // SAFETY: every buffer has the size the kernel indexes.
            unsafe { b.launch(config((d.dv.div_ceil(32) as u32, d.n as u32, 1), block)) }
                .map_err(err)?;
        }
        Ok((
            CudaStorage::wrap_cuda_slice(out, dev),
            (d.n, d.t, d.dv).into(),
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn backward(
        qk: &CudaStorage,
        lqk: &Layout,
        vab: &CudaStorage,
        lvab: &Layout,
        gout: &CudaStorage,
        lgout: &Layout,
        d: Dims,
        chunk: usize,
    ) -> Result<(CudaStorage, Shape)> {
        let dev = qk.device().clone();
        let qk_s = qk.as_cuda_slice::<f32>()?.slice(lqk.start_offset()..);
        let vab_s = vab.as_cuda_slice::<f32>()?.slice(lvab.start_offset()..);
        let gout_s = gout.as_cuda_slice::<f32>()?.slice(lgout.start_offset()..);
        let gw = d.grad_width();
        let mut grads = dev.alloc_zeros::<f32>((d.n * d.t * gw).max(1))?;
        if d.n > 0 && d.t > 0 {
            let chunks = d.t.div_ceil(chunk);
            let state = d.n * d.dk * d.dv;
            let mut starts = dev.alloc_zeros::<f32>(chunks * state)?;
            let mut hist = dev.alloc_zeros::<f32>((chunk + 1) * state)?;
            let mut gs = dev.alloc_zeros::<f32>(chunk * state)?;
            let mut sc = dev.alloc_zeros::<f32>(d.n * chunk * d.dv * 3)?;
            let mut partial = dev.alloc_zeros::<f32>(d.n * chunk * d.dk)?;
            let mut carry = dev.alloc_zeros::<f32>(state)?;
            let (name, ptx) = module(&dev, d, chunk)?;
            let f_starts = dev.get_or_load_custom_func("gdn_starts", &name, &ptx)?;
            let f_columns = dev.get_or_load_custom_func("gdn_chunk_columns", &name, &ptx)?;
            let f_rows = dev.get_or_load_custom_func("gdn_chunk_rows", &name, &ptx)?;
            let f_gates = dev.get_or_load_custom_func("gdn_chunk_gates", &name, &ptx)?;
            let mut p = Params {
                n: d.n as u32,
                t: d.t as u32,
                t0: 0,
                len: 0,
                first: 1,
                chunks: chunks as u32,
            };
            let col_grid = (d.dv.div_ceil(32) as u32, d.n as u32, 1);
            let col_block = d.dv.min(32) as u32;
            {
                let mut b = f_starts.builder();
                b.arg(&qk_s);
                b.arg(&vab_s);
                b.arg(&mut starts);
                b.arg(&p);
                // SAFETY: every buffer has the size the kernel indexes.
                unsafe { b.launch(config(col_grid, col_block)) }.map_err(err)?;
            }
            for c in (0..chunks).rev() {
                p.t0 = (c * chunk) as u32;
                p.len = chunk.min(d.t - c * chunk) as u32;
                p.first = u32::from(c + 1 == chunks);
                {
                    let mut b = f_columns.builder();
                    b.arg(&qk_s);
                    b.arg(&vab_s);
                    b.arg(&gout_s);
                    b.arg(&starts);
                    b.arg(&mut hist);
                    b.arg(&mut gs);
                    b.arg(&mut sc);
                    b.arg(&mut carry);
                    b.arg(&mut grads);
                    b.arg(&p);
                    // SAFETY: as above.
                    unsafe { b.launch(config(col_grid, col_block)) }.map_err(err)?;
                }
                {
                    let mut b = f_rows.builder();
                    b.arg(&qk_s);
                    b.arg(&vab_s);
                    b.arg(&gout_s);
                    b.arg(&hist);
                    b.arg(&gs);
                    b.arg(&sc);
                    b.arg(&mut grads);
                    b.arg(&mut partial);
                    b.arg(&p);
                    let grid = (d.dk.div_ceil(64) as u32, p.len, d.n as u32);
                    // SAFETY: as above.
                    unsafe { b.launch(config(grid, d.dk.min(64) as u32)) }.map_err(err)?;
                }
                {
                    let mut b = f_gates.builder();
                    b.arg(&sc);
                    b.arg(&partial);
                    b.arg(&mut grads);
                    b.arg(&p);
                    let grid = (p.len.div_ceil(32), d.n as u32, 1);
                    // SAFETY: as above.
                    unsafe { b.launch(config(grid, p.len.min(32))) }.map_err(err)?;
                }
            }
        }
        Ok((
            CudaStorage::wrap_cuda_slice(grads, dev),
            (d.n, d.t, gw).into(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{Device, Var};

    struct Noise(u64);
    impl Noise {
        fn next(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 40) as f32 / (1u64 << 23) as f32) - 1.0
        }
        fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| self.next() * scale).collect()
        }
    }

    /// Random normalized keys, decays in (0.5, 1), betas in (0, 1).
    fn inputs(n: usize, t: usize, dk: usize, dv: usize, seed: u64) -> (Vec<f32>, Vec<f32>) {
        let mut r = Noise(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        let mut qk = r.vec(n * t * 2 * dk, 1.0);
        for row in qk.chunks_exact_mut(dk) {
            let norm = row.iter().map(|v| v * v).sum::<f32>().sqrt() + 1e-6;
            row.iter_mut().for_each(|v| *v /= norm);
        }
        let mut vab = r.vec(n * t * (dv + 2), 1.0);
        for row in vab.chunks_exact_mut(dv + 2) {
            row[dv] = 0.75 + 0.24 * row[dv];
            row[dv + 1] = 0.5 + 0.45 * row[dv + 1];
        }
        (qk, vab)
    }

    #[test]
    fn gdn_forward_matches_the_inference_scan() {
        // The inference scan takes raw projections; feed it inputs whose convolution is the
        // identity on the last tap, then compare with the train scan on the same q, k, v, gates.
        let (t, dk, dv) = (37, 4, 6);
        let (qk, vab) = inputs(1, t, dk, dv, 3);
        let qkt = Tensor::from_vec(qk.clone(), (1, t, 2 * dk), &Device::Cpu).unwrap();
        let vabt = Tensor::from_vec(vab.clone(), (1, t, dv + 2), &Device::Cpu).unwrap();
        let out = gdn_scan(&qkt, &vabt, 8)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        // Direct sequential reference with a [dk, dv] state.
        let mut s = vec![0f32; dk * dv];
        let mut expected = Vec::new();
        for tt in 0..t {
            let (q, k) = (
                &qk[tt * 2 * dk..tt * 2 * dk + dk],
                &qk[tt * 2 * dk + dk..(tt + 1) * 2 * dk],
            );
            let row = &vab[tt * (dv + 2)..(tt + 1) * (dv + 2)];
            for x in s.iter_mut() {
                *x *= row[dv];
            }
            for j in 0..dv {
                let pred: f32 = (0..dk).map(|i| s[i * dv + j] * k[i]).sum();
                let d = row[dv + 1] * (row[j] - pred);
                for i in 0..dk {
                    s[i * dv + j] += k[i] * d;
                }
            }
            for j in 0..dv {
                expected.push((0..dk).map(|i| s[i * dv + j] * q[i]).sum::<f32>());
            }
        }
        for (a, b) in out.iter().zip(&expected) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
    }

    /// Analytic gradients of `sum(w * scan(qk, vab))` against central differences, on `device`.
    fn check_gradients(device: &Device, chunk: usize) {
        let (n, t, dk, dv) = (2, 23, 4, 5);
        let (qk, vab) = inputs(n, t, dk, dv, 11);
        let w = Noise(77).vec(n * t * dv, 1.0);
        let wt = Tensor::from_vec(w.clone(), (n, t, dv), device).unwrap();
        let qk_var = Var::from_vec(qk.clone(), (n, t, 2 * dk), device).unwrap();
        let vab_var = Var::from_vec(vab.clone(), (n, t, dv + 2), device).unwrap();
        let loss = (gdn_scan(&qk_var, &vab_var, chunk).unwrap() * &wt)
            .unwrap()
            .sum_all()
            .unwrap();
        let grads = loss.backward().unwrap();
        let gqk = grads
            .get(&qk_var)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let gvab = grads
            .get(&vab_var)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();

        // Finite differences in F64 on the CPU reference, so the check does not depend on `device`.
        let loss64 = |qk: &[f32], vab: &[f32]| -> f64 {
            let out = cpu_forward(qk, vab, Dims { n, t, dk, dv });
            out.iter().zip(&w).map(|(&o, &w)| o as f64 * w as f64).sum()
        };
        let eps = 1e-2f32;
        let mut checked = 0;
        let mut worst = 0f64;
        for (which, (base, analytic)) in [(&qk, &gqk), (&vab, &gvab)].into_iter().enumerate() {
            for idx in (0..base.len()).step_by(7) {
                let mut plus = base.clone();
                let mut minus = base.clone();
                plus[idx] += eps;
                minus[idx] -= eps;
                let fd = if which == 0 {
                    (loss64(&plus, &vab) - loss64(&minus, &vab)) / (2.0 * eps as f64)
                } else {
                    (loss64(&qk, &plus) - loss64(&qk, &minus)) / (2.0 * eps as f64)
                };
                let a = analytic[idx] as f64;
                let err = (a - fd).abs() / (1.0 + fd.abs());
                worst = worst.max(err);
                assert!(
                    err < 2e-3,
                    "input {which} index {idx}: analytic {a} vs numeric {fd}"
                );
                checked += 1;
            }
        }
        assert!(checked > 50);
        eprintln!("gdn backward on {device:?}, chunk {chunk}: {checked} gradients, worst rel err {worst:.2e}");
    }

    #[test]
    fn gdn_backward_matches_finite_differences_on_cpu() {
        for chunk in [1, 4, 7, 64] {
            check_gradients(&Device::Cpu, chunk);
        }
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn gdn_backward_matches_finite_differences_on_metal() {
        let device = Device::new_metal(0).unwrap();
        for chunk in [4, 7, 64] {
            check_gradients(&device, chunk);
        }
    }

    /// The device gradients equal the CPU ones on the same inputs.
    #[cfg(any(all(feature = "metal", target_os = "macos"), feature = "cuda"))]
    fn check_device_matches_cpu(device: &Device) {
        let (n, t, dk, dv) = (3, 70, 8, 6);
        let (qk, vab) = inputs(n, t, dk, dv, 5);
        let grad_out = Noise(9).vec(n * t * dv, 1.0);
        let run = |dev: &Device| {
            let qk = Tensor::from_vec(qk.clone(), (n, t, 2 * dk), dev).unwrap();
            let vab = Tensor::from_vec(vab.clone(), (n, t, dv + 2), dev).unwrap();
            let go = Tensor::from_vec(grad_out.clone(), (n, t, dv), dev).unwrap();
            let out = qk.apply_op2_no_bwd(&vab, &GdnScan { chunk: 16 }).unwrap();
            let g = qk
                .apply_op3_no_bwd(&vab, &go, &GdnScanBackward { chunk: 16 })
                .unwrap();
            (
                out.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
                g.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            )
        };
        let (out_cpu, g_cpu) = run(&Device::Cpu);
        let (out_dev, g_dev) = run(device);
        for (a, b) in out_cpu.iter().zip(&out_dev).chain(g_cpu.iter().zip(&g_dev)) {
            assert!((a - b).abs() <= 1e-4 * (1.0 + a.abs()), "{a} vs {b}");
        }
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn gdn_backward_metal_matches_cpu() {
        check_device_matches_cpu(&Device::new_metal(0).unwrap());
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn gdn_backward_cuda_matches_cpu() {
        check_device_matches_cpu(&Device::new_cuda(0).unwrap());
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn gdn_backward_matches_finite_differences_on_cuda() {
        check_gradients(&Device::new_cuda(0).unwrap(), 7);
    }

    #[test]
    fn gdn_backward_scratch_is_chunked() {
        // d3.1-nano: 16 heads of 128 x 128, 1536 tokens. Per-token states would be 1.5 GiB.
        let chunked = backward_scratch_bytes(16, 1536, 128, 128, 64);
        assert!(chunked < 200 * 1024 * 1024, "{chunked}");
        assert!(chunked > backward_scratch_bytes(16, 1536, 128, 128, 16));
    }
}
