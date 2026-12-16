//! Causal depthwise convolution + Gated Delta Rule scan on the CPU.
//!
//! The scan is the only recurrent part of the model and used to take about 82% of a decision as a
//! single-threaded loop. [`fused_scan`] is the only production path. [`reference_scan`] is the
//! original loop, kept so that the parity tests have something to compare with.
//!
//! Every column of a head's state only depends on that head's keys, queries and gates. The state is
//! therefore stored in blocks of [`LANES`] columns, and each block runs through the whole sequence
//! as its own task: its accumulators stay in registers, its 8 KB of state stay in the L1 cache, and
//! many small tasks spread evenly over fast and slow cores.

use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Columns per state block.
const LANES: usize = 16;
type Block = [f32; LANES];

/// Layer constants of one Gated DeltaNet layer.
#[derive(Debug, Clone)]
pub struct ScanWeights {
    pub num_heads: usize,
    pub head_k_dim: usize,
    pub head_v_dim: usize,
    pub conv_kernel: usize,
    /// Depthwise convolution taps, `[qkv_dim, kernel]`.
    conv: Vec<f32>,
    /// The same taps as `[kernel, qkv_dim]`, so a row update reads both operands contiguously.
    conv_by_tap: Vec<f32>,
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
}

impl ScanWeights {
    pub fn new(
        num_heads: usize,
        head_k_dim: usize,
        head_v_dim: usize,
        conv_kernel: usize,
        conv: Vec<f32>,
        a_log: Vec<f32>,
        dt_bias: Vec<f32>,
    ) -> anyhow::Result<Self> {
        let qkv_dim = num_heads * (2 * head_k_dim + head_v_dim);
        anyhow::ensure!(
            conv_kernel >= 1 && conv.len() == qkv_dim * conv_kernel,
            "conv weight has {} values, expected {qkv_dim} x {conv_kernel}",
            conv.len()
        );
        anyhow::ensure!(
            a_log.len() == num_heads && dt_bias.len() == num_heads,
            "A_log and dt_bias need one value per head"
        );
        let mut conv_by_tap = vec![0f32; conv.len()];
        for (channel, taps) in conv.chunks_exact(conv_kernel).enumerate() {
            for (tap, &w) in taps.iter().enumerate() {
                conv_by_tap[tap * qkv_dim + channel] = w;
            }
        }
        Ok(Self {
            num_heads,
            head_k_dim,
            head_v_dim,
            conv_kernel,
            conv,
            conv_by_tap,
            a_log,
            dt_bias,
        })
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) fn conv_by_tap(&self) -> &[f32] {
        &self.conv_by_tap
    }

    pub(crate) fn conv_taps(&self) -> &[f32] {
        &self.conv
    }

    pub(crate) fn a_log(&self) -> &[f32] {
        &self.a_log
    }

    pub(crate) fn dt_bias(&self) -> &[f32] {
        &self.dt_bias
    }

    pub fn qkv_dim(&self) -> usize {
        self.num_heads * (2 * self.head_k_dim + self.head_v_dim)
    }
}

/// Per-token projections of one layer, all row-major with one row per token.
#[derive(Debug, Clone, Copy)]
pub struct ScanInput<'a> {
    pub seq_len: usize,
    /// `[seq_len, qkv_dim]`
    pub qkv: &'a [f32],
    /// `[seq_len, num_heads]`
    pub a: &'a [f32],
    /// `[seq_len, num_heads]`
    pub b: &'a [f32],
}

/// Everything a later token needs to know about the tokens before it.
#[derive(Debug, Clone, PartialEq)]
pub struct ScanState {
    /// Last `kernel - 1` raw qkv rows (zero rows where the sequence had not started).
    conv_tail: Vec<f32>,
    /// `[num_heads, blocks of head_v_dim, head_k_dim]`, the last block padded with zeros.
    blocks: Vec<Block>,
}

impl ScanState {
    pub fn zeros(w: &ScanWeights) -> Self {
        Self {
            conv_tail: vec![0f32; (w.conv_kernel - 1) * w.qkv_dim()],
            blocks: vec![[0f32; LANES]; w.num_heads * w.head_v_dim.div_ceil(LANES) * w.head_k_dim],
        }
    }

    pub fn size_bytes(&self) -> usize {
        (self.conv_tail.len() + self.blocks.len() * LANES) * std::mem::size_of::<f32>()
    }
}

static SCAN_NANOS: AtomicU64 = AtomicU64::new(0);

/// Total time spent in either scan since the process started (used by `perf_bench`).
pub fn total_scan_nanos() -> u64 {
    SCAN_NANOS.load(Ordering::Relaxed)
}

static TIME_GPU: AtomicBool = AtomicBool::new(false);

/// Make GPU scans wait for the GPU before and after each layer, so that [`total_scan_nanos`]
/// includes them. This slows a decision down and is meant for `perf_bench`.
pub fn set_gpu_timing(on: bool) {
    TIME_GPU.store(on, Ordering::Relaxed);
}

#[cfg(all(feature = "metal", target_os = "macos"))]
pub(crate) fn is_timing_gpu() -> bool {
    TIME_GPU.load(Ordering::Relaxed)
}

pub(crate) fn add_scan_time(elapsed: std::time::Duration) {
    SCAN_NANOS.fetch_add(elapsed.as_nanos() as u64, Ordering::Relaxed);
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

fn sum_squares(x: &[f32]) -> f32 {
    x.iter().map(|v| v * v).sum()
}

/// `a * b + c`, fused where the instruction set has it. Elsewhere `mul_add` is a slow library call.
#[inline(always)]
fn madd(a: f32, b: f32, c: f32) -> f32 {
    if cfg!(any(target_arch = "aarch64", target_feature = "fma")) {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

/// Run one block of state columns through all tokens.
///
/// `keys` and `queries` are `[seq_len, head_k_dim]` and normalized; `gates` holds decay, beta and
/// the dot product of key and query per token. `values(t)` returns the block's columns of the value.
fn scan_block(
    state: &mut [Block],
    keys: &[f32],
    queries: &[f32],
    gates: &[[f32; 3]],
    values: impl Fn(usize) -> Block,
) -> Vec<Block> {
    let dk = state.len();
    let mut out = Vec::with_capacity(gates.len());
    // The update of the previous token is applied lazily, together with the next decay.
    let mut pending_key: &[f32] = &vec![0f32; dk];
    let mut pending: Block = [0f32; LANES];
    let tokens = keys.chunks_exact(dk).zip(queries.chunks_exact(dk));
    for (t, ((key, query), &[decay, beta, k_dot_q])) in tokens.zip(gates).enumerate() {
        let mut predicted: Block = [0f32; LANES];
        let mut read: Block = [0f32; LANES];
        for (((s, &pk), &k), &q) in state.iter_mut().zip(pending_key).zip(key).zip(query) {
            for j in 0..LANES {
                s[j] = madd(pk, pending[j], s[j]) * decay;
                predicted[j] = madd(s[j], k, predicted[j]);
                read[j] = madd(s[j], q, read[j]);
            }
        }
        let value = values(t);
        for j in 0..LANES {
            pending[j] = beta * (value[j] - predicted[j]);
            read[j] = madd(k_dot_q, pending[j], read[j]);
        }
        pending_key = key;
        out.push(read);
    }
    for (s, &pk) in state.iter_mut().zip(pending_key) {
        for j in 0..LANES {
            s[j] = madd(pk, pending[j], s[j]);
        }
    }
    out
}

/// Scan `input` starting from `state` and leave the state after the last token in `state`.
///
/// Returns `[seq_len, num_heads, head_v_dim]`. Splitting a sequence at any token and carrying
/// `state` gives bit-identical output.
pub fn fused_scan(w: &ScanWeights, input: ScanInput<'_>, state: &mut ScanState) -> Vec<f32> {
    let (nh, dk, dv) = (w.num_heads, w.head_k_dim, w.head_v_dim);
    let qkv_dim = w.qkv_dim();
    let seq_len = input.seq_len;
    let history = w.conv_kernel - 1;
    assert_eq!(input.qkv.len(), seq_len * qkv_dim, "qkv shape");
    assert_eq!(input.a.len(), seq_len * nh, "a shape");
    assert_eq!(input.b.len(), seq_len * nh, "b shape");
    if seq_len == 0 {
        return Vec::new();
    }

    let tail = &state.conv_tail;
    // Row `t` of the sequence extended to the left by `history` carried rows.
    let raw_row = |t: usize| -> &[f32] {
        if t < history {
            &tail[t * qkv_dim..(t + 1) * qkv_dim]
        } else {
            &input.qkv[(t - history) * qkv_dim..(t - history + 1) * qkv_dim]
        }
    };

    // Convolution and SiLU.
    let mut conv = vec![0f32; seq_len * qkv_dim];
    conv.par_chunks_mut(qkv_dim)
        .enumerate()
        .for_each(|(t, dst)| {
            for (tap, taps) in w.conv_by_tap.chunks_exact(qkv_dim).enumerate() {
                for ((d, &x), &c) in dst.iter_mut().zip(raw_row(t + tap)).zip(taps) {
                    *d = madd(x, c, *d);
                }
            }
            for d in dst.iter_mut() {
                let v = *d;
                *d = v / (1.0 + (-v).exp());
            }
        });

    // Normalized queries and keys and the scalar gates, one contiguous run per head.
    struct Head {
        keys: Vec<f32>,
        queries: Vec<f32>,
        gates: Vec<[f32; 3]>,
    }
    let q_scale = (dk as f32).powf(-0.5);
    let heads: Vec<Head> = (0..nh)
        .into_par_iter()
        .map(|h| {
            let neg_exp_a = -(w.a_log[h].exp());
            let mut head = Head {
                keys: Vec::with_capacity(seq_len * dk),
                queries: Vec::with_capacity(seq_len * dk),
                gates: Vec::with_capacity(seq_len),
            };
            for (t, row) in conv.chunks_exact(qkv_dim).enumerate() {
                let q = &row[h * dk..(h + 1) * dk];
                let k = &row[(nh + h) * dk..(nh + h + 1) * dk];
                let inv_q = q_scale / (sum_squares(q) + 1e-6).sqrt();
                let inv_k = 1.0 / (sum_squares(k) + 1e-6).sqrt();
                head.queries.extend(q.iter().map(|v| v * inv_q));
                head.keys.extend(k.iter().map(|v| v * inv_k));
                let k_dot_q: f32 = head.keys[t * dk..]
                    .iter()
                    .zip(&head.queries[t * dk..])
                    .map(|(k, q)| k * q)
                    .sum();
                let decay = (neg_exp_a * softplus(input.a[t * nh + h] + w.dt_bias[h])).exp();
                let beta = 1.0 / (1.0 + (-input.b[t * nh + h]).exp());
                head.gates.push([decay, beta, k_dot_q]);
            }
            head
        })
        .collect();

    let blocks_per_head = dv.div_ceil(LANES);
    let columns: Vec<Vec<Block>> = state
        .blocks
        .par_chunks_mut(dk)
        .enumerate()
        .map(|(i, block)| {
            let (h, first) = (i / blocks_per_head, i % blocks_per_head * LANES);
            let width = LANES.min(dv - first);
            let offset = 2 * nh * dk + h * dv + first;
            let head = &heads[h];
            scan_block(block, &head.keys, &head.queries, &head.gates, |t| {
                let mut value = [0f32; LANES];
                let src = t * qkv_dim + offset;
                value[..width].copy_from_slice(&conv[src..src + width]);
                value
            })
        })
        .collect();

    state.conv_tail = (seq_len..seq_len + history)
        .flat_map(|t| raw_row(t).iter().copied())
        .collect();

    let mut out = vec![0f32; seq_len * nh * dv];
    out.par_chunks_mut(nh * dv)
        .enumerate()
        .for_each(|(t, row)| {
            for (head, blocks) in row
                .chunks_exact_mut(dv)
                .zip(columns.chunks_exact(blocks_per_head))
            {
                for (dst, block) in head.chunks_mut(LANES).zip(blocks) {
                    dst.copy_from_slice(&block[t][..dst.len()]);
                }
            }
        });
    out
}

/// The original single-threaded scan from an empty state.
pub fn reference_scan(w: &ScanWeights, input: ScanInput<'_>) -> Vec<f32> {
    let (nh, dk, dv, k_len) = (w.num_heads, w.head_k_dim, w.head_v_dim, w.conv_kernel);
    let qkv_dim = w.qkv_dim();
    let seq_len = input.seq_len;

    let mut qkv_conv = vec![0f32; seq_len * qkv_dim];
    for t in 0..seq_len {
        let dst_base = t * qkv_dim;
        for tap in 0..k_len {
            let src_t = (t as isize) + (tap as isize) - ((k_len - 1) as isize);
            if src_t >= 0 {
                let src_base = (src_t as usize) * qkv_dim;
                for c in 0..qkv_dim {
                    qkv_conv[dst_base + c] += input.qkv[src_base + c] * w.conv[c * k_len + tap];
                }
            }
        }
        for c in 0..qkv_dim {
            let v = qkv_conv[dst_base + c];
            qkv_conv[dst_base + c] = v / (1.0 + (-v).exp());
        }
    }

    let k_off = nh * dk;
    let v_off = nh * dk * 2;
    let q_scale = (dk as f32).powf(-0.5);
    let mut out = vec![0f32; seq_len * nh * dv];
    let mut state = vec![0f32; dk * dv];
    let mut q_buf = vec![0f32; dk];
    let mut k_buf = vec![0f32; dk];
    let mut v_pred = vec![0f32; dv];

    for h in 0..nh {
        state.fill(0.0);
        let neg_exp_a = -(w.a_log[h].exp());
        for t in 0..seq_len {
            let base = t * qkv_dim;
            let qb = base + h * dk;
            let kb = base + k_off + h * dk;
            let vb = base + v_off + h * dv;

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

            let decay = (neg_exp_a * softplus(input.a[t * nh + h] + w.dt_bias[h])).exp();
            let beta = 1.0 / (1.0 + (-input.b[t * nh + h]).exp());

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

            let out_base = (t * nh + h) * dv;
            let out_slice = &mut out[out_base..out_base + dv];
            for j in 0..dv {
                v_pred[j] = beta * (qkv_conv[vb + j] - v_pred[j]);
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
    out
}
