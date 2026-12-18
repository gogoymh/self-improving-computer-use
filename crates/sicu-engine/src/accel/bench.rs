//! Measurements behind [`super::prefers_accel`]: the same products on the accelerator path and on
//! candle's matmul, and the Gated DeltaNet training scan, in one process.

use super::{with_path, Op};
use candle_core::{DType, Device, Result, Tensor};
use serde::Serialize;
use std::time::Instant;

/// Median and 90th percentile of `samples` (milliseconds).
pub fn median_p90(samples: &[f64]) -> (f64, f64) {
    let mut s = samples.to_vec();
    s.sort_by(f64::total_cmp);
    if s.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    let p90 = s[((s.len() as f64 * 0.9).ceil() as usize).clamp(1, s.len()) - 1];
    (s[s.len() / 2], p90)
}

/// Time `f` (which must leave work queued on `device`) `iters` times after `warmup` runs.
pub fn time_ms(
    device: &Device,
    warmup: usize,
    iters: usize,
    mut f: impl FnMut() -> Result<()>,
) -> Result<Vec<f64>> {
    for _ in 0..warmup {
        f()?;
    }
    device.synchronize()?;
    let mut out = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t = Instant::now();
        f()?;
        device.synchronize()?;
        out.push(t.elapsed().as_secs_f64() * 1e3);
    }
    Ok(out)
}

#[derive(Debug, Clone, Serialize)]
pub struct PathTiming {
    pub median_ms: f64,
    pub p90_ms: f64,
    pub tflops: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct MatmulCase {
    pub op: &'static str,
    pub name: String,
    pub dtype: String,
    /// `[batch, m, k, n]`.
    pub shape: [usize; 4],
    pub iterations: usize,
    pub accel_on: PathTiming,
    pub accel_off: PathTiming,
    pub speedup: f64,
    /// Largest difference between the two paths relative to the largest magnitude of the result.
    pub max_rel_diff: f32,
}

struct Case {
    op: Op,
    name: &'static str,
    dtype: DType,
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    /// The right operand is a `[n, k]` weight used transposed, as in a projection.
    weight: bool,
}

/// The products of d3.1-nano (hidden 2048, MLP 6144, GDN qkv 6144 with 16 heads of 128, full
/// attention 8 heads of 256, vision hidden 1024 / MLP 4096, LoRA rank 16) at `tokens` rows.
fn cases(tokens: usize) -> Vec<Case> {
    let c = |op, name, dtype, batch, m, k, n, weight| Case {
        op,
        name,
        dtype,
        batch,
        m,
        k,
        n,
        weight,
    };
    let (bf, f) = (DType::BF16, DType::F32);
    let t = tokens;
    vec![
        c(Op::TextLinear, "mlp_up x W^T", bf, 1, t, 2048, 6144, true),
        c(Op::TextLinear, "mlp_down x W^T", bf, 1, t, 6144, 2048, true),
        c(Op::TextLinear, "gdn_qkv x W^T", bf, 1, t, 2048, 6144, true),
        c(
            Op::TextLinear,
            "mlp_up dX = dY W",
            bf,
            1,
            t,
            6144,
            2048,
            false,
        ),
        c(
            Op::TextLinear,
            "decode-size x W^T",
            bf,
            1,
            16,
            2048,
            6144,
            true,
        ),
        c(Op::Lora, "lora x A^T", f, 1, t, 2048, 16, true),
        c(Op::Lora, "lora (xA^T) B^T", f, 1, t, 16, 6144, true),
        c(Op::Lora, "lora dB = dY^T (xA^T)", f, 1, 6144, t, 16, false),
        c(Op::Lora, "lora dA = dH^T x", f, 1, 16, t, 2048, false),
        // Muon on all 150 adapters of d3.1-nano, two factors each.
        c(Op::Lora, "muon gram M M^T", f, 1, 16, 2048, 16, true),
        c(Op::MuonGram, "muon P P", f, 300, 16, 16, 16, false),
        c(Op::Lora, "muon Q M", f, 1, 16, 16, 2048, false),
        c(Op::Attention, "attn Q K^T", bf, 8, t, 256, t, true),
        c(Op::Attention, "attn P V", bf, 8, t, t, 256, false),
        c(
            Op::GdnChunk,
            "gdn chunk K K^T",
            f,
            16 * t.div_ceil(64),
            64,
            128,
            64,
            true,
        ),
        c(
            Op::GdnChunk,
            "gdn chunk K^T U",
            f,
            16 * t.div_ceil(64),
            128,
            64,
            128,
            false,
        ),
        c(
            Op::VisionLinear,
            "vision_mlp x W^T",
            bf,
            1,
            4 * t,
            1024,
            4096,
            true,
        ),
        c(
            Op::VisionLinear,
            "vision_qkv x W^T",
            bf,
            1,
            4 * t,
            1024,
            3072,
            true,
        ),
    ]
}

/// Every case on both paths. Needs a Metal device for the accelerator half.
pub fn matmul_suite(device: &Device, tokens: usize, iters: usize) -> Result<Vec<MatmulCase>> {
    let mut out = Vec::new();
    for case in cases(tokens) {
        let a =
            Tensor::randn(0f32, 1.0, (case.batch, case.m, case.k), device)?.to_dtype(case.dtype)?;
        let b = if case.weight {
            Tensor::randn(0f32, 1.0, (case.batch, case.n, case.k), device)?
                .to_dtype(case.dtype)?
                .transpose(1, 2)?
        } else {
            Tensor::randn(0f32, 1.0, (case.batch, case.k, case.n), device)?.to_dtype(case.dtype)?
        };
        let run = |on: bool| -> Result<(Vec<f64>, Tensor)> {
            with_path(on, || {
                let mut last = None;
                let times = time_ms(device, 3, iters, || {
                    last = Some(super::matmul(case.op, &a, &b)?);
                    Ok(())
                })?;
                Ok((times, last.expect("at least one run")))
            })
        };
        let (on, y_on) = run(true)?;
        let (off, y_off) = run(false)?;
        let flops = 2.0 * (case.batch * case.m * case.k * case.n) as f64;
        let timing = |t: &[f64]| {
            let (median_ms, p90_ms) = median_p90(t);
            PathTiming {
                median_ms,
                p90_ms,
                tflops: flops / (median_ms * 1e-3) / 1e12,
            }
        };
        let (y_on, y_off) = (y_on.to_dtype(DType::F32)?, y_off.to_dtype(DType::F32)?);
        let scale = y_off.abs()?.max_all()?.to_scalar::<f32>()?.max(1e-12);
        let diff = (y_on - y_off)?.abs()?.max_all()?.to_scalar::<f32>()?;
        let (accel_on, accel_off) = (timing(&on), timing(&off));
        let speedup = accel_off.median_ms / accel_on.median_ms;
        tracing::info!(
            "accel bench: {} {:?} [{}, {}, {}, {}]: on {:.3} ms ({:.1} TFLOPS), off {:.3} ms \
             ({:.1} TFLOPS), x{speedup:.2}",
            case.name,
            case.dtype,
            case.batch,
            case.m,
            case.k,
            case.n,
            accel_on.median_ms,
            accel_on.tflops,
            accel_off.median_ms,
            accel_off.tflops
        );
        out.push(MatmulCase {
            op: case.op.name(),
            name: case.name.to_string(),
            dtype: format!("{:?}", case.dtype).to_lowercase(),
            shape: [case.batch, case.m, case.k, case.n],
            iterations: iters,
            accel_on,
            accel_off,
            speedup,
            max_rel_diff: diff / scale,
        });
    }
    out.push(merge_case(iters)?);
    Ok(out)
}

/// Merging a rank-16 LoRA delta into a 6144 x 2048 F32 weight held in memory, as the checkpoint
/// writer does: [`super::add_low_rank`] on the GPU (copies in and out included) against the CPU
/// threads.
fn merge_case(iters: usize) -> Result<MatmulCase> {
    let (rows, cols, rank) = (6144usize, 2048usize, 16usize);
    let mut seed = 0x9e37_79b9u32;
    let mut rand = |n: usize| -> Vec<f32> {
        (0..n)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                seed as f32 / u32::MAX as f32 - 0.5
            })
            .collect()
    };
    let (u, v, base) = (rand(rows * rank), rand(cols * rank), rand(rows * cols));
    let run = |on: bool| -> Result<(Vec<f64>, Vec<f32>)> {
        with_path(on, || {
            let mut w = base.clone();
            let mut times = Vec::with_capacity(iters);
            for i in 0..iters + 3 {
                w.copy_from_slice(&base);
                let t = Instant::now();
                super::add_low_rank(&mut w, &u, &v, (rows, cols, rank), 0.5)?;
                if i >= 3 {
                    times.push(t.elapsed().as_secs_f64() * 1e3);
                }
            }
            Ok((times, w))
        })
    };
    let (on, w_on) = run(true)?;
    let (off, w_off) = run(false)?;
    let flops = 2.0 * (rows * rank * cols) as f64;
    let timing = |t: &[f64]| {
        let (median_ms, p90_ms) = median_p90(t);
        PathTiming {
            median_ms,
            p90_ms,
            tflops: flops / (median_ms * 1e-3) / 1e12,
        }
    };
    let scale = w_off.iter().fold(0f32, |m, x| m.max(x.abs())).max(1e-12);
    let diff = w_on
        .iter()
        .zip(&w_off)
        .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
    let (accel_on, accel_off) = (timing(&on), timing(&off));
    tracing::info!(
        "accel bench: lora merge: on {:.3} ms, off (cpu) {:.3} ms",
        accel_on.median_ms,
        accel_off.median_ms
    );
    Ok(MatmulCase {
        op: Op::LoraMerge.name(),
        name: "merge W += s B A (cpu weight, gpu vs cpu threads)".into(),
        dtype: "f32".into(),
        shape: [1, rows, rank, cols],
        iterations: iters,
        speedup: accel_off.median_ms / accel_on.median_ms,
        accel_on,
        accel_off,
        max_rel_diff: diff / scale,
    })
}
