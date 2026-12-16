use anyhow::{Context, Result};
use half::bf16;
use memmap2::Mmap;
use rayon::prelude::*;
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use sicu_bench::SampleTrace;
use std::fs::File;
use std::path::Path;

/// Summary of Exploration-only probing diagnostics (option-index bias, row norms, channel SNR).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExplorationProbeSummary {
    pub sample_count: usize,
    pub correct_count: usize,
    pub accuracy_pct: f64,
    pub readout_row_norms_0_7: Vec<f32>,
    pub predicted_index_hist: Vec<usize>,
    pub gt_index_hist: Vec<usize>,
    pub helpful_channels_count: usize,
    pub harmful_channels_count: usize,
    pub top_harmful_channels: Vec<(usize, f32)>,
    pub top_helpful_channels: Vec<(usize, f32)>,
}

/// Load `readout.safetensors` `weight` tensor `[rows, cols]` as `Vec<f32>`.
pub fn load_readout_f32(model_dir: &Path) -> Result<(Vec<f32>, usize, usize)> {
    let path = model_dir.join("readout.safetensors");
    let file = File::open(&path).with_context(|| format!("failed to open {}", path.display()))?;
    let mmap = unsafe { Mmap::map(&file)? };
    let st = SafeTensors::deserialize(&mmap)?;
    let view = st.tensor("weight")?;
    let shape = view.shape();
    anyhow::ensure!(shape.len() == 2, "expected 2D readout weight");
    let rows = shape[0];
    let cols = shape[1];
    let data: Vec<f32> = view
        .data()
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    Ok((data, rows, cols))
}

/// Load `language_model.norm.weight` from `model.safetensors` as `Vec<f32>`.
pub fn load_norm_weight_f32(model_dir: &Path) -> Result<Vec<f32>> {
    let path = model_dir.join("model.safetensors");
    let file = File::open(&path).with_context(|| format!("failed to open {}", path.display()))?;
    let mmap = unsafe { Mmap::map(&file)? };
    let st = SafeTensors::deserialize(&mmap)?;
    let view = st.tensor("language_model.norm.weight")?;
    let data: Vec<f32> = match view.dtype() {
        Dtype::BF16 => view
            .data()
            .chunks_exact(2)
            .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
            .collect(),
        Dtype::F32 => view
            .data()
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        other => anyhow::bail!("unsupported norm dtype: {other:?}"),
    };
    Ok(data)
}

/// Modified Gram-Schmidt orthonormal basis `U` (`[dim * r]`, row-major) spanning rows `0..r` of `w`.
pub fn orthonormal_basis_from_rows(w: &[f32], num_rows: usize, dim: usize) -> Vec<f32> {
    let r = num_rows;
    let mut cols: Vec<Vec<f64>> = Vec::with_capacity(r);
    for i in 0..r {
        let mut v: Vec<f64> = w[i * dim..(i + 1) * dim]
            .iter()
            .map(|&x| x as f64)
            .collect();
        for prev in &cols {
            let dot: f64 = v.iter().zip(prev.iter()).map(|(a, b)| a * b).sum();
            for (vj, &pj) in v.iter_mut().zip(prev.iter()) {
                *vj -= dot * pj;
            }
        }
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > 1e-12 {
            for x in &mut v {
                *x /= norm;
            }
        }
        cols.push(v);
    }
    let mut u_flat = vec![0.0f32; dim * r];
    for d in 0..dim {
        for k in 0..r {
            u_flat[d * r + k] = cols[k][d] as f32;
        }
    }
    u_flat
}

/// Weights that give every benchmark the same total mass (sums to 1).
fn benchmark_balanced_weights(traces: &[&SampleTrace]) -> Vec<f64> {
    use std::collections::HashMap;
    let mut counts: HashMap<String, usize> = HashMap::new();
    for t in traces {
        *counts.entry(format!("{:?}", t.benchmark)).or_default() += 1;
    }
    let n_b = counts.len().max(1) as f64;
    traces
        .iter()
        .map(|t| {
            let c = counts[&format!("{:?}", t.benchmark)] as f64;
            1.0 / (c * n_b)
        })
        .collect()
}

/// Fit an exact rank-`active_rows` L2-regularized cross-entropy delta on `readout.safetensors`
/// (`[rows, cols]`) jointly on multiple-choice `mc_traces` and binary yes/no `zoom_traces`.
/// Returns `(u_flat [rows * rank], v_flat [cols * rank])` for `WeightEditOp::LowRankDelta`.
#[allow(clippy::too_many_arguments)]
pub fn fit_readout_margin_delta(
    mc_traces: &[SampleTrace],
    zoom_traces: &[SampleTrace],
    swapped_traces: &[SampleTrace],
    readout_w: &[f32],
    rows: usize,
    cols: usize,
    active_rows: usize,
    lambda: f64,
    alpha_zoom: f64,
    alpha_swap: f64,
    steps: usize,
    lr: f64,
) -> (Vec<f32>, Vec<f32>) {
    let r = active_rows.min(rows);
    let mut dw = vec![0.0f64; r * cols];
    let mut m = vec![0.0f64; r * cols];
    let mut v = vec![0.0f64; r * cols];

    let mc_valid: Vec<&SampleTrace> = mc_traces
        .iter()
        .filter(|t| t.last_hidden.as_ref().is_some_and(|h| h.len() == cols) && t.num_options >= 2)
        .collect();
    let z_valid: Vec<&SampleTrace> = zoom_traces
        .iter()
        .filter(|t| t.last_hidden.as_ref().is_some_and(|h| h.len() == cols) && t.num_options == 2)
        .collect();
    let sw_valid: Vec<&SampleTrace> = swapped_traces
        .iter()
        .filter(|t| t.last_hidden.as_ref().is_some_and(|h| h.len() == cols) && t.num_options >= 2)
        .collect();

    if mc_valid.is_empty() && z_valid.is_empty() {
        return (vec![0.0f32; rows * r], vec![0.0f32; cols * r]);
    }

    let mc_w = benchmark_balanced_weights(&mc_valid);
    let sw_w = benchmark_balanced_weights(&sw_valid);
    let inv_z = alpha_zoom / (z_valid.len().max(1) as f64);
    let inv_sw_scale = alpha_swap;

    // Precompute base logits (W_0 @ h) directly so we match exact unscaled readout dot products
    let mc_base: Vec<Vec<f64>> = mc_valid
        .par_iter()
        .map(|tr| {
            let h = tr.last_hidden.as_ref().unwrap();
            let k = tr.num_options.min(r);
            (0..k)
                .map(|c| {
                    let row = &readout_w[c * cols..(c + 1) * cols];
                    row.iter()
                        .zip(h.iter())
                        .map(|(&a, &b)| (a as f64) * (b as f64))
                        .sum()
                })
                .collect()
        })
        .collect();

    let z_base: Vec<[f64; 2]> = z_valid
        .par_iter()
        .map(|tr| {
            let h = tr.last_hidden.as_ref().unwrap();
            let mut out = [0.0f64; 2];
            for c in 0..2 {
                let row = &readout_w[c * cols..(c + 1) * cols];
                out[c] = row
                    .iter()
                    .zip(h.iter())
                    .map(|(&a, &b)| (a as f64) * (b as f64))
                    .sum();
            }
            out
        })
        .collect();

    let sw_base: Vec<Vec<f64>> = sw_valid
        .par_iter()
        .map(|tr| {
            let h = tr.last_hidden.as_ref().unwrap();
            let k = tr.num_options.min(r);
            (0..k)
                .map(|c| {
                    let row = &readout_w[c * cols..(c + 1) * cols];
                    row.iter()
                        .zip(h.iter())
                        .map(|(&a, &b)| (a as f64) * (b as f64))
                        .sum()
                })
                .collect()
        })
        .collect();

    let beta1 = 0.9f64;
    let beta2 = 0.999f64;
    let eps = 1e-8f64;

    for step in 1..=steps {
        let mc_grad = mc_valid
            .par_iter()
            .zip(mc_base.par_iter())
            .zip(mc_w.par_iter())
            .fold(
                || vec![0.0f64; r * cols],
                |mut acc, ((tr, base_l), w)| {
                    let h = tr.last_hidden.as_ref().unwrap();
                    let k = base_l.len();
                    let mut logits = [0.0f64; 16];
                    let mut max_l = f64::NEG_INFINITY;
                    for c in 0..k {
                        let drow = &dw[c * cols..(c + 1) * cols];
                        let delta: f64 = drow
                            .iter()
                            .zip(h.iter())
                            .map(|(&w, &hv)| w * (hv as f64))
                            .sum();
                        logits[c] = base_l[c] + delta;
                        if logits[c] > max_l {
                            max_l = logits[c];
                        }
                    }
                    let mut sum_e = 0.0f64;
                    for c in 0..k {
                        logits[c] = (logits[c] - max_l).exp();
                        sum_e += logits[c];
                    }
                    for c in 0..k {
                        let p = logits[c] / sum_e;
                        let target = if c == tr.ground_truth_index { 1.0 } else { 0.0 };
                        let diff = (p - target) * *w;
                        let arow = &mut acc[c * cols..(c + 1) * cols];
                        for j in 0..cols {
                            arow[j] += diff * (h[j] as f64);
                        }
                    }
                    acc
                },
            )
            .reduce(
                || vec![0.0f64; r * cols],
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(b.iter()) {
                        *x += *y;
                    }
                    a
                },
            );

        let mut grad = mc_grad;
        if !z_valid.is_empty() && alpha_zoom > 0.0 {
            let z_grad = z_valid
                .par_iter()
                .zip(z_base.par_iter())
                .fold(
                    || vec![0.0f64; 2 * cols],
                    |mut acc, (tr, base_l)| {
                        let h = tr.last_hidden.as_ref().unwrap();
                        let mut l0 = base_l[0];
                        let mut l1 = base_l[1];
                        for j in 0..cols {
                            let hj = h[j] as f64;
                            l0 += dw[j] * hj;
                            l1 += dw[cols + j] * hj;
                        }
                        let m_l = l0.max(l1);
                        let e0 = (l0 - m_l).exp();
                        let e1 = (l1 - m_l).exp();
                        let p0 = e0 / (e0 + e1);
                        let p1 = e1 / (e0 + e1);
                        let d0 = (p0 - if tr.ground_truth_index == 0 { 1.0 } else { 0.0 }) * inv_z;
                        let d1 = (p1 - if tr.ground_truth_index == 1 { 1.0 } else { 0.0 }) * inv_z;
                        for j in 0..cols {
                            let hj = h[j] as f64;
                            acc[j] += d0 * hj;
                            acc[cols + j] += d1 * hj;
                        }
                        acc
                    },
                )
                .reduce(
                    || vec![0.0f64; 2 * cols],
                    |mut a, b| {
                        for (x, y) in a.iter_mut().zip(b.iter()) {
                            *x += *y;
                        }
                        a
                    },
                );
            for j in 0..(2 * cols) {
                grad[j] += z_grad[j];
            }
        }

        // Swapped-instruction traces: pull the distribution toward uniform so the edit
        // cannot raise confidence in the original box when the instruction is someone else's.
        if !sw_valid.is_empty() && alpha_swap > 0.0 {
            let sw_grad = sw_valid
                .par_iter()
                .zip(sw_base.par_iter())
                .zip(sw_w.par_iter())
                .fold(
                    || vec![0.0f64; r * cols],
                    |mut acc, ((tr, base_l), w)| {
                        let h = tr.last_hidden.as_ref().unwrap();
                        let k = base_l.len();
                        let mut logits = [0.0f64; 16];
                        let mut max_l = f64::NEG_INFINITY;
                        for c in 0..k {
                            let drow = &dw[c * cols..(c + 1) * cols];
                            let delta: f64 = drow
                                .iter()
                                .zip(h.iter())
                                .map(|(&w, &hv)| w * (hv as f64))
                                .sum();
                            logits[c] = base_l[c] + delta;
                            if logits[c] > max_l {
                                max_l = logits[c];
                            }
                        }
                        let mut sum_e = 0.0f64;
                        for c in 0..k {
                            logits[c] = (logits[c] - max_l).exp();
                            sum_e += logits[c];
                        }
                        let target = 1.0 / (k as f64);
                        for c in 0..k {
                            let p = logits[c] / sum_e;
                            let diff = (p - target) * *w * inv_sw_scale;
                            let arow = &mut acc[c * cols..(c + 1) * cols];
                            for j in 0..cols {
                                arow[j] += diff * (h[j] as f64);
                            }
                        }
                        acc
                    },
                )
                .reduce(
                    || vec![0.0f64; r * cols],
                    |mut a, b| {
                        for (x, y) in a.iter_mut().zip(b.iter()) {
                            *x += *y;
                        }
                        a
                    },
                );
            for j in 0..grad.len() {
                grad[j] += sw_grad[j];
            }
        }

        let bc1 = 1.0 - beta1.powi(step as i32);
        let bc2 = 1.0 - beta2.powi(step as i32);
        let cur_lr =
            lr * 0.5 * (1.0 + (std::f64::consts::PI * (step as f64) / (steps as f64)).cos());
        for i in 0..dw.len() {
            let g = grad[i] + lambda * dw[i];
            m[i] = beta1 * m[i] + (1.0 - beta1) * g;
            v[i] = beta2 * v[i] + (1.0 - beta2) * g * g;
            let m_hat = m[i] / bc1;
            let v_hat = v[i] / bc2;
            dw[i] -= cur_lr * m_hat / (v_hat.sqrt() + eps);
        }
    }

    // Exact rank-r factorization: U = [I_r; 0], V = dw^T ([cols * r])
    let mut u_flat = vec![0.0f32; rows * r];
    for k in 0..r {
        u_flat[k * r + k] = 1.0;
    }
    let mut v_flat = vec![0.0f32; cols * r];
    for k in 0..r {
        for j in 0..cols {
            v_flat[j * r + k] = dw[k * cols + j] as f32;
        }
    }
    (u_flat, v_flat)
}

/// Fit a rank-`r` low-rank delta `U @ V^T` on a layer-23 output projection
/// (`layers.23.mlp.down_proj.weight` when `use_mlp = true`, or `layers.23.self_attn.o_proj.weight`
/// when `use_mlp = false`), where `U` (`[hidden, r]`) is the orthonormal basis of `readout_w[0..r]`
/// and `V` (`[feat_dim, r]`) is optimized via L2-regularized cross-entropy on `mc_traces` + `zoom_traces`.
#[allow(clippy::too_many_arguments)]
pub fn fit_layer23_lowrank_delta(
    mc_traces: &[SampleTrace],
    zoom_traces: &[SampleTrace],
    readout_w: &[f32],
    norm_w: &[f32],
    hidden_size: usize,
    active_rows: usize,
    use_mlp: bool,
    lambda: f64,
    alpha_zoom: f64,
    steps: usize,
    lr: f64,
) -> (Vec<f32>, Vec<f32>) {
    let r = active_rows;
    let u_flat = orthonormal_basis_from_rows(readout_w, r, hidden_size);

    // Precompute M0[c, k] = sum_d readout_w[c, d] * (1 + norm_w[d]) * U[d, k]
    let mut m0 = vec![0.0f64; r * r];
    for c in 0..r {
        let wrow = &readout_w[c * hidden_size..(c + 1) * hidden_size];
        for k in 0..r {
            let mut s = 0.0f64;
            for d in 0..hidden_size {
                s += (wrow[d] as f64) * (1.0 + norm_w[d] as f64) * (u_flat[d * r + k] as f64);
            }
            m0[c * r + k] = s;
        }
    }

    fn extract_layer23<'a>(
        tr: &'a SampleTrace,
        use_mlp: bool,
        hidden_size: usize,
    ) -> Option<(&'a [f32], f64)> {
        let p = tr.layer23_probe.as_ref()?;
        let x = if use_mlp {
            p.mlp_down_in.as_slice()
        } else {
            p.attn_o_in.as_slice()
        };
        if x.is_empty() || p.pre_norm_hidden.len() != hidden_size {
            return None;
        }
        let mean_sq = p
            .pre_norm_hidden
            .iter()
            .map(|&v| (v as f64) * (v as f64))
            .sum::<f64>()
            / (hidden_size as f64);
        let inv_rms = 1.0 / (mean_sq + 1e-6).sqrt();
        Some((x, inv_rms))
    }

    let mc_items: Vec<(&SampleTrace, &[f32], f64, Vec<f64>)> = mc_traces
        .iter()
        .filter_map(|tr| {
            let (x, inv_rms) = extract_layer23(tr, use_mlp, hidden_size)?;
            let h = tr.last_hidden.as_ref()?;
            if tr.num_options < 2 || h.len() != hidden_size {
                return None;
            }
            let k = tr.num_options.min(r);
            let base_l: Vec<f64> = (0..k)
                .map(|c| {
                    readout_w[c * hidden_size..(c + 1) * hidden_size]
                        .iter()
                        .zip(h.iter())
                        .map(|(&a, &b)| (a as f64) * (b as f64))
                        .sum()
                })
                .collect();
            Some((tr, x, inv_rms, base_l))
        })
        .collect();

    let z_items: Vec<(&SampleTrace, &[f32], f64, [f64; 2])> = zoom_traces
        .iter()
        .filter_map(|tr| {
            let (x, inv_rms) = extract_layer23(tr, use_mlp, hidden_size)?;
            let h = tr.last_hidden.as_ref()?;
            if tr.num_options != 2 || h.len() != hidden_size {
                return None;
            }
            let mut base_l = [0.0f64; 2];
            for c in 0..2 {
                base_l[c] = readout_w[c * hidden_size..(c + 1) * hidden_size]
                    .iter()
                    .zip(h.iter())
                    .map(|(&a, &b)| (a as f64) * (b as f64))
                    .sum();
            }
            Some((tr, x, inv_rms, base_l))
        })
        .collect();

    let feat_dim = mc_items
        .first()
        .map(|t| t.1.len())
        .or_else(|| z_items.first().map(|t| t.1.len()))
        .unwrap_or(0);
    if feat_dim == 0 {
        return (u_flat, Vec::new());
    }

    // Store V as [r * feat_dim] for fast dot products
    let mut v_mat = vec![0.0f64; r * feat_dim];
    let mut m_opt = vec![0.0f64; r * feat_dim];
    let mut v_opt = vec![0.0f64; r * feat_dim];
    let inv_mc = 1.0 / (mc_items.len().max(1) as f64);
    let inv_z = alpha_zoom / (z_items.len().max(1) as f64);
    let beta1 = 0.9f64;
    let beta2 = 0.999f64;
    let eps = 1e-8f64;

    for step in 1..=steps {
        let mut grad = mc_items
            .par_iter()
            .fold(
                || vec![0.0f64; r * feat_dim],
                |mut acc, (tr, x, inv_rms, base_l)| {
                    let k_opt = base_l.len();
                    let mut z = [0.0f64; 16];
                    for k in 0..r {
                        let vrow = &v_mat[k * feat_dim..(k + 1) * feat_dim];
                        z[k] = vrow
                            .iter()
                            .zip(x.iter())
                            .map(|(&w, &xj)| w * (xj as f64))
                            .sum();
                    }
                    let mut logits = [0.0f64; 16];
                    let mut max_l = f64::NEG_INFINITY;
                    for c in 0..k_opt {
                        let mut dl = 0.0f64;
                        for k in 0..r {
                            dl += m0[c * r + k] * z[k];
                        }
                        logits[c] = base_l[c] + inv_rms * dl;
                        if logits[c] > max_l {
                            max_l = logits[c];
                        }
                    }
                    let mut sum_e = 0.0f64;
                    for c in 0..k_opt {
                        logits[c] = (logits[c] - max_l).exp();
                        sum_e += logits[c];
                    }
                    let mut dz = [0.0f64; 16];
                    for c in 0..k_opt {
                        let p = logits[c] / sum_e;
                        let target = if c == tr.ground_truth_index { 1.0 } else { 0.0 };
                        let diff = (p - target) * inv_mc * inv_rms;
                        for k in 0..r {
                            dz[k] += diff * m0[c * r + k];
                        }
                    }
                    for k in 0..r {
                        let dzk = dz[k];
                        let arow = &mut acc[k * feat_dim..(k + 1) * feat_dim];
                        for j in 0..feat_dim {
                            arow[j] += dzk * (x[j] as f64);
                        }
                    }
                    acc
                },
            )
            .reduce(
                || vec![0.0f64; r * feat_dim],
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(b.iter()) {
                        *x += *y;
                    }
                    a
                },
            );

        if !z_items.is_empty() && alpha_zoom > 0.0 {
            let z_grad = z_items
                .par_iter()
                .fold(
                    || vec![0.0f64; r * feat_dim],
                    |mut acc, (tr, x, inv_rms, base_l)| {
                        let mut z = [0.0f64; 16];
                        for k in 0..r {
                            let vrow = &v_mat[k * feat_dim..(k + 1) * feat_dim];
                            z[k] = vrow
                                .iter()
                                .zip(x.iter())
                                .map(|(&w, &xj)| w * (xj as f64))
                                .sum();
                        }
                        let mut l = [base_l[0], base_l[1]];
                        for c in 0..2 {
                            let mut dl = 0.0f64;
                            for k in 0..r {
                                dl += m0[c * r + k] * z[k];
                            }
                            l[c] += inv_rms * dl;
                        }
                        let m_l = l[0].max(l[1]);
                        let e0 = (l[0] - m_l).exp();
                        let e1 = (l[1] - m_l).exp();
                        let p = [e0 / (e0 + e1), e1 / (e0 + e1)];
                        let mut dz = [0.0f64; 16];
                        for c in 0..2 {
                            let target = if c == tr.ground_truth_index { 1.0 } else { 0.0 };
                            let diff = (p[c] - target) * inv_z * inv_rms;
                            for k in 0..r {
                                dz[k] += diff * m0[c * r + k];
                            }
                        }
                        for k in 0..r {
                            let dzk = dz[k];
                            let arow = &mut acc[k * feat_dim..(k + 1) * feat_dim];
                            for j in 0..feat_dim {
                                arow[j] += dzk * (x[j] as f64);
                            }
                        }
                        acc
                    },
                )
                .reduce(
                    || vec![0.0f64; r * feat_dim],
                    |mut a, b| {
                        for (x, y) in a.iter_mut().zip(b.iter()) {
                            *x += *y;
                        }
                        a
                    },
                );
            for i in 0..grad.len() {
                grad[i] += z_grad[i];
            }
        }

        let bc1 = 1.0 - beta1.powi(step as i32);
        let bc2 = 1.0 - beta2.powi(step as i32);
        let cur_lr =
            lr * 0.5 * (1.0 + (std::f64::consts::PI * (step as f64) / (steps as f64)).cos());
        for i in 0..v_mat.len() {
            let g = grad[i] + lambda * v_mat[i];
            m_opt[i] = beta1 * m_opt[i] + (1.0 - beta1) * g;
            v_opt[i] = beta2 * v_opt[i] + (1.0 - beta2) * g * g;
            let m_hat = m_opt[i] / bc1;
            let v_hat = v_opt[i] / bc2;
            v_mat[i] -= cur_lr * m_hat / (v_hat.sqrt() + eps);
        }
    }

    // Transpose V to [feat_dim * r] row-major as expected by WeightEditOp::LowRankDelta
    let mut v_flat = vec![0.0f32; feat_dim * r];
    for j in 0..feat_dim {
        for k in 0..r {
            v_flat[j * r + k] = v_mat[k * feat_dim + j] as f32;
        }
    }
    (u_flat, v_flat)
}

/// Fast exact offline preview of a fitted v2 recipe (`readout_w_eff`, optional `mlp23` U/V,
/// optional `attn23` U/V) on probed `val` MC and zoom traces.
#[allow(clippy::too_many_arguments)]
pub fn preview_v2_on_traces(
    mc_traces: &[SampleTrace],
    zoom_traces: &[SampleTrace],
    readout_w_eff: &[f32],
    norm_w: &[f32],
    hidden_size: usize,
    mlp_uv: Option<(&[f32], &[f32], usize, f32)>,
    attn_uv: Option<(&[f32], &[f32], usize, f32)>,
) -> serde_json::Value {
    let apply_lr = |dst: &mut [f32], x: &[f32], u: &[f32], v: &[f32], r: usize, scale: f32| {
        if scale.abs() < 1e-9 || x.is_empty() || v.is_empty() {
            return;
        }
        let mut z = vec![0.0f64; r];
        let feat_dim = x.len();
        for j in 0..feat_dim {
            let xj = x[j] as f64;
            let vrow = &v[j * r..(j + 1) * r];
            for k in 0..r {
                z[k] += (vrow[k] as f64) * xj;
            }
        }
        for d in 0..dst.len() {
            let urow = &u[d * r..(d + 1) * r];
            let mut s = 0.0f64;
            for k in 0..r {
                s += (urow[k] as f64) * z[k];
            }
            dst[d] += (scale as f64 * s) as f32;
        }
    };

    // Edited-head decision: whether it is correct, and the 0-based rank of the ground truth.
    let score_trace = |tr: &SampleTrace| -> Option<(bool, usize)> {
        let h_final = if mlp_uv.is_some() || attn_uv.is_some() {
            let p = tr.layer23_probe.as_ref()?;
            let mut h23 = p.pre_norm_hidden.clone();
            if let Some((u, v, r, sc)) = mlp_uv {
                apply_lr(&mut h23, &p.mlp_down_in, u, v, r, sc);
            }
            if let Some((u, v, r, sc)) = attn_uv {
                apply_lr(&mut h23, &p.attn_o_in, u, v, r, sc);
            }
            let mean_sq =
                h23.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / (hidden_size as f64);
            let inv_rms = (1.0 / (mean_sq + 1e-6).sqrt()) as f32;
            let mut hf = vec![0.0f32; hidden_size];
            for d in 0..hidden_size {
                hf[d] = h23[d] * inv_rms * (1.0 + norm_w[d]);
            }
            hf
        } else {
            tr.last_hidden.clone()?
        };
        if h_final.len() != hidden_size {
            return None;
        }
        let k = tr.num_options.min(readout_w_eff.len() / hidden_size);
        if k < 2 {
            return None;
        }
        let mut order: Vec<(usize, f32)> = (0..k)
            .map(|c| {
                let row = &readout_w_eff[c * hidden_size..(c + 1) * hidden_size];
                let l: f32 = row.iter().zip(h_final.iter()).map(|(&a, &b)| a * b).sum();
                (c, l)
            })
            .collect();
        order.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.0.cmp(&b.0))
        });
        let rank = order
            .iter()
            .position(|(c, _)| *c == tr.ground_truth_index)
            .unwrap_or(k);
        let best = order.first().map(|(c, _)| *c).unwrap_or(usize::MAX);
        Some((best == tr.ground_truth_index, rank))
    };

    use std::collections::BTreeMap;
    // edited correct, n, base correct
    let mut by_b: BTreeMap<String, [usize; 3]> = BTreeMap::new();
    let mut exp_accs = Vec::new();
    let mut hold_accs = Vec::new();
    let mut base_accs = Vec::new();
    let mut base_hold = Vec::new();
    let mut n_scored = 0usize;
    let mut recall2 = 0usize;
    let mut recall3 = 0usize;
    for tr in mc_traces {
        if let Some((ok, rank)) = score_trace(tr) {
            let e = by_b
                .entry(format!("{:?}", tr.benchmark))
                .or_insert([0, 0, 0]);
            e[1] += 1;
            if ok {
                e[0] += 1;
            }
            if tr.predicted_index == tr.ground_truth_index {
                e[2] += 1;
            }
            n_scored += 1;
            if rank < 2 {
                recall2 += 1;
            }
            if rank < 3 {
                recall3 += 1;
            }
        }
    }
    let mut all_accs = Vec::new();
    let mut per_bench = BTreeMap::new();
    for (b, counts) in &by_b {
        let (c, n, base_c) = (counts[0], counts[1], counts[2]);
        let acc = 100.0 * (c as f64) / (n as f64);
        let base_acc = 100.0 * (base_c as f64) / (n as f64);
        all_accs.push(acc);
        base_accs.push(base_acc);
        per_bench.insert(
            b.clone(),
            serde_json::json!({
                "edited_pct": (acc * 100.0).round() / 100.0,
                "base_pct": (base_acc * 100.0).round() / 100.0,
                "n": n,
            }),
        );
        if b == "UiVision" || b == "VenusBenchGd" || b == "OmniAct" {
            hold_accs.push(acc);
            base_hold.push(base_acc);
        } else {
            exp_accs.push(acc);
        }
    }
    let mean = |xs: &[f64]| {
        if xs.is_empty() {
            0.0
        } else {
            (xs.iter().sum::<f64>() / xs.len() as f64 * 100.0).round() / 100.0
        }
    };
    let pct = |c: usize, n: usize| {
        if n == 0 {
            0.0
        } else {
            ((100.0 * c as f64 / n as f64) * 100.0).round() / 100.0
        }
    };

    let mut z_ok = 0usize;
    let mut z_n = 0usize;
    let mut z_base = 0usize;
    for tr in zoom_traces {
        if let Some((ok, _)) = score_trace(tr) {
            z_n += 1;
            if ok {
                z_ok += 1;
            }
            if tr.predicted_index == tr.ground_truth_index {
                z_base += 1;
            }
        }
    }
    serde_json::json!({
        "macro_overall_pct": mean(&all_accs),
        "macro_exp_pct": mean(&exp_accs),
        "macro_holdout_pct": mean(&hold_accs),
        "base_macro_overall_pct": mean(&base_accs),
        "base_macro_holdout_pct": mean(&base_hold),
        "zoom_acc_pct": pct(z_ok, z_n),
        "base_zoom_acc_pct": pct(z_base, z_n),
        "recall_at_1_pct": pct(by_b.values().map(|c| c[0]).sum::<usize>(), n_scored),
        "recall_at_2_pct": pct(recall2, n_scored),
        "recall_at_3_pct": pct(recall3, n_scored),
        "n_scored": n_scored,
        "per_bench": per_bench,
    })
}

/// Exact power-iteration truncated SVD of a 2D matrix `mat` (`[rows, cols]`).
/// Returns `(u_flat [rows * rank], v_flat [cols * rank])` where `sum_k u[i,k] * v[j,k] ≈ mat[i,j]`.
/// (Singular values `sigma_k` are folded into `v_flat` so `LowRankDelta` with `scale = 1.0` recovers the rank-r matrix.)
pub fn truncated_svd(mat: &[f32], rows: usize, cols: usize, rank: usize) -> (Vec<f32>, Vec<f32>) {
    let mut residual = mat.to_vec();
    let mut u_flat = vec![0.0f32; rows * rank];
    let mut v_flat = vec![0.0f32; cols * rank];

    for r in 0..rank {
        // Initialize v with the row of maximum L2 norm
        let mut best_row = 0usize;
        let mut best_norm_sq = 0.0f32;
        for i in 0..rows {
            let row = &residual[i * cols..(i + 1) * cols];
            let nsq: f32 = row.iter().map(|x| x * x).sum();
            if nsq > best_norm_sq {
                best_norm_sq = nsq;
                best_row = i;
            }
        }
        if best_norm_sq < 1e-14 {
            break;
        }
        let mut v = residual[best_row * cols..(best_row + 1) * cols].to_vec();
        let mut u = vec![0.0f32; rows];

        for _ in 0..20 {
            let vn = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            if vn < 1e-12 {
                break;
            }
            for x in &mut v {
                *x /= vn;
            }
            // u = R @ v
            for i in 0..rows {
                let row = &residual[i * cols..(i + 1) * cols];
                u[i] = row.iter().zip(v.iter()).map(|(a, b)| a * b).sum();
            }
            let un = u.iter().map(|x| x * x).sum::<f32>().sqrt();
            if un < 1e-12 {
                break;
            }
            for x in &mut u {
                *x /= un;
            }
            // v = R^T @ u
            v.fill(0.0);
            for i in 0..rows {
                let ui = u[i];
                let row = &residual[i * cols..(i + 1) * cols];
                for j in 0..cols {
                    v[j] += ui * row[j];
                }
            }
        }

        let sigma = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if sigma < 1e-12 {
            break;
        }
        for x in &mut v {
            *x /= sigma;
        }
        for i in 0..rows {
            u_flat[i * rank + r] = u[i];
        }
        for j in 0..cols {
            v_flat[j * rank + r] = v[j] * sigma;
        }
        // Deflate: residual -= sigma * u * v^T
        for i in 0..rows {
            let ui_sig = u[i] * sigma;
            let row = &mut residual[i * cols..(i + 1) * cols];
            for j in 0..cols {
                row[j] -= ui_sig * v[j];
            }
        }
    }

    (u_flat, v_flat)
}

/// Option-index-invariant per-channel margin attribution:
/// For each Exploration sample `i` with hidden state `h_i`, GT option `g_i`, and hardest competing
/// wrong option `w_i = argmax_{c != g_i} logit_i[c]`, computes
/// `c_{i, d} = (W[g_i, d] - W[w_i, d]) * h_i[d]`.
/// Returns per-channel `(mean_contrib, t_stat)` across all samples with `last_hidden`.
pub fn compute_channel_margin_snr(
    traces: &[SampleTrace],
    readout_w: &[f32],
    hidden_size: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut sum = vec![0.0f64; hidden_size];
    let mut sum_sq = vec![0.0f64; hidden_size];
    let mut n = 0usize;

    for tr in traces {
        let Some(h) = &tr.last_hidden else {
            continue;
        };
        if h.len() != hidden_size || tr.num_options < 2 {
            continue;
        }
        let g = tr.ground_truth_index;
        // Find hardest wrong option
        let mut best_w = None;
        let mut best_w_logit = f32::NEG_INFINITY;
        for c in 0..tr.num_options {
            if c == g {
                continue;
            }
            let l = tr.logits.get(c).copied().unwrap_or(f32::NEG_INFINITY);
            if l > best_w_logit {
                best_w_logit = l;
                best_w = Some(c);
            }
        }
        let Some(w) = best_w else {
            continue;
        };
        let wg = &readout_w[g * hidden_size..(g + 1) * hidden_size];
        let ww = &readout_w[w * hidden_size..(w + 1) * hidden_size];
        // Weight harder / failed samples slightly more (smooth margin weight)
        let gt_logit = tr.logits.get(g).copied().unwrap_or(0.0);
        let margin = gt_logit - best_w_logit;
        let sample_w = if margin <= 0.0 {
            1.5f64
        } else if margin < 1.0 {
            1.0f64
        } else {
            0.5f64
        };
        for d in 0..hidden_size {
            let c_id = ((wg[d] - ww[d]) * h[d]) as f64 * sample_w;
            sum[d] += c_id;
            sum_sq[d] += c_id * c_id;
        }
        n += 1;
    }

    if n < 2 {
        return (vec![0.0; hidden_size], vec![0.0; hidden_size]);
    }
    let nf = n as f64;
    let mut means = vec![0.0f32; hidden_size];
    let mut t_stats = vec![0.0f32; hidden_size];
    for d in 0..hidden_size {
        let mean = sum[d] / nf;
        let var = ((sum_sq[d] / nf) - mean * mean).max(1e-12);
        let se = (var / nf).sqrt();
        means[d] = mean as f32;
        t_stats[d] = (mean / se) as f32;
    }
    (means, t_stats)
}

/// Build an option-index-invariant per-channel scale vector `[hidden_size]` using Scalpel pruning
/// and gentle SNR-proportional gain modulation:
/// - Channels with `t_stat < -prune_t` are dampened to `dampen_floor` (e.g. 0.0 or 0.3).
/// - Channels with `t_stat > boost_t` are gently boosted up to `max_gain`.
pub fn build_scalpel_channel_scales(
    t_stats: &[f32],
    prune_t: f32,
    dampen_floor: f32,
    boost_t: f32,
    max_gain: f32,
) -> Vec<f32> {
    t_stats
        .iter()
        .map(|&t| {
            if t < -prune_t {
                dampen_floor
            } else if t > boost_t {
                let extra = ((t - boost_t) / (boost_t.max(0.5))).min(1.0);
                1.0 + extra * (max_gain - 1.0)
            } else {
                1.0
            }
        })
        .collect()
}

/// Fit smooth L2-regularized, option-index-invariant diagonal channel scales `d in R^{hidden_size}`
/// maximizing pairwise logistic margin
/// `sum_{i, c != g_i} log sigmoid(d · ((W[g_i] - W[c]) * h_i)) - 0.5 * lambda * ||d - 1||^2`
/// strictly on `train` traces.
pub fn fit_l2_diagonal_channel_scales(
    traces: &[SampleTrace],
    readout_w: &[f32],
    hidden_size: usize,
    lambda: f64,
    steps: usize,
    lr: f64,
) -> Vec<f32> {
    let mut pairs: Vec<Vec<f32>> = Vec::new();
    let mut n_samples = 0usize;
    for tr in traces {
        let Some(h) = &tr.last_hidden else {
            continue;
        };
        if h.len() != hidden_size || tr.num_options < 2 {
            continue;
        }
        let g = tr.ground_truth_index;
        let wg = &readout_w[g * hidden_size..(g + 1) * hidden_size];
        n_samples += 1;
        for c in 0..tr.num_options {
            if c == g {
                continue;
            }
            let wc = &readout_w[c * hidden_size..(c + 1) * hidden_size];
            let mut feat = Vec::with_capacity(hidden_size);
            for j in 0..hidden_size {
                feat.push((wg[j] - wc[j]) * h[j]);
            }
            pairs.push(feat);
        }
    }
    if n_samples == 0 || pairs.is_empty() {
        return vec![1.0f32; hidden_size];
    }

    let mut d = vec![1.0f64; hidden_size];
    let mut grad = vec![0.0f64; hidden_size];
    let inv_n = 1.0 / (n_samples as f64);

    for _ in 0..steps {
        for j in 0..hidden_size {
            grad[j] = -lambda * (d[j] - 1.0);
        }
        for x in &pairs {
            let mut z = 0.0f64;
            for j in 0..hidden_size {
                z += (x[j] as f64) * d[j];
            }
            let z_clamped = z.clamp(-20.0, 20.0);
            let sig = 1.0 / (1.0 + (-z_clamped).exp());
            let w = 1.0 - sig;
            for j in 0..hidden_size {
                grad[j] += w * (x[j] as f64);
            }
        }
        for j in 0..hidden_size {
            d[j] = (d[j] + lr * grad[j] * inv_n).clamp(0.2, 2.5);
        }
    }

    d.into_iter().map(|v| v as f32).collect()
}

/// Apply `RowNormalize` in-memory to a copy of `readout_w` (`[rows, cols]`) so downstream
/// channel solvers see the exact post-normalization readout geometry.
pub fn apply_row_normalize_preview(
    readout_w: &[f32],
    rows: usize,
    cols: usize,
    row_start: usize,
    row_end: usize,
    norm_alpha: f32,
    center_alpha: f32,
) -> Vec<f32> {
    let mut out = readout_w.to_vec();
    let r0 = row_start.min(rows);
    let r1 = row_end.min(rows);
    if r1 <= r0 {
        return out;
    }
    let count = (r1 - r0) as f32;
    if center_alpha.abs() > 0.0 {
        let mut mean = vec![0.0f32; cols];
        for r in r0..r1 {
            let row = &out[r * cols..(r + 1) * cols];
            for j in 0..cols {
                mean[j] += row[j];
            }
        }
        for m in &mut mean {
            *m /= count;
        }
        for r in r0..r1 {
            let row = &mut out[r * cols..(r + 1) * cols];
            for j in 0..cols {
                row[j] -= center_alpha * mean[j];
            }
        }
    }
    if norm_alpha.abs() > 0.0 {
        let mut norms = Vec::with_capacity(r1 - r0);
        let mut sum_norm = 0.0f32;
        for r in r0..r1 {
            let row = &out[r * cols..(r + 1) * cols];
            let n = row.iter().map(|x| x * x).sum::<f32>().sqrt();
            norms.push(n);
            sum_norm += n;
        }
        let mean_norm = sum_norm / count;
        for (idx, r) in (r0..r1).enumerate() {
            let n = norms[idx];
            if n > 1e-8 {
                let target = n * (1.0 - norm_alpha) + mean_norm * norm_alpha;
                let ratio = target / n;
                let row = &mut out[r * cols..(r + 1) * cols];
                for v in row.iter_mut() {
                    *v *= ratio;
                }
            }
        }
    }
    out
}

/// Analyze Exploration traces and readout geometry for diagnostic reporting.
pub fn analyze_exploration_probe(
    traces: &[SampleTrace],
    readout_w: &[f32],
    hidden_size: usize,
) -> ExplorationProbeSummary {
    let mut pred_hist = vec![0usize; 8];
    let mut gt_hist = vec![0usize; 8];
    let mut correct = 0usize;
    for tr in traces {
        if tr.predicted_index == tr.ground_truth_index {
            correct += 1;
        }
        if tr.predicted_index < 8 {
            pred_hist[tr.predicted_index] += 1;
        }
        if tr.ground_truth_index < 8 {
            gt_hist[tr.ground_truth_index] += 1;
        }
    }

    let mut row_norms = Vec::with_capacity(8);
    for r in 0..8 {
        let row = &readout_w[r * hidden_size..(r + 1) * hidden_size];
        row_norms.push(row.iter().map(|x| x * x).sum::<f32>().sqrt());
    }

    let (_means, t_stats) = compute_channel_margin_snr(traces, readout_w, hidden_size);
    let mut indexed: Vec<(usize, f32)> = t_stats.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    let top_harmful = indexed.iter().take(10).copied().collect();
    let top_helpful = indexed.iter().rev().take(10).copied().collect();
    let harmful_count = t_stats.iter().filter(|&&t| t < -1.5).count();
    let helpful_count = t_stats.iter().filter(|&&t| t > 1.5).count();

    let n = traces.len();
    ExplorationProbeSummary {
        sample_count: n,
        correct_count: correct,
        accuracy_pct: if n > 0 {
            (correct as f64 / n as f64) * 100.0
        } else {
            0.0
        },
        readout_row_norms_0_7: row_norms,
        predicted_index_hist: pred_hist,
        gt_index_hist: gt_hist,
        helpful_channels_count: helpful_count,
        harmful_channels_count: harmful_count,
        top_harmful_channels: top_harmful,
        top_helpful_channels: top_helpful,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_truncated_svd_exact_rank2_reconstruction() {
        // Construct an exact rank-2 4x5 matrix: A = u1 v1^T + u2 v2^T
        let rows = 4;
        let cols = 5;
        let u1 = [1.0f32, -1.0, 2.0, 0.5];
        let v1 = [0.5f32, 1.0, -0.5, 2.0, 1.5];
        let u2 = [0.5f32, 2.0, 1.0, -1.5];
        let v2 = [1.5f32, -1.0, 1.0, 0.5, -0.5];
        let mut mat = vec![0.0f32; rows * cols];
        for i in 0..rows {
            for j in 0..cols {
                mat[i * cols + j] = u1[i] * v1[j] + u2[i] * v2[j];
            }
        }
        let (u_flat, v_flat) = truncated_svd(&mat, rows, cols, 2);
        let mut max_err = 0.0f32;
        for i in 0..rows {
            for j in 0..cols {
                let recon = u_flat[i * 2] * v_flat[j * 2] + u_flat[i * 2 + 1] * v_flat[j * 2 + 1];
                max_err = max_err.max((recon - mat[i * cols + j]).abs());
            }
        }
        assert!(
            max_err < 1e-4,
            "truncated_svd reconstruction error too high: {max_err}"
        );
    }

    #[test]
    fn test_row_normalize_preview_and_l2_channel_scales() {
        // 2 rows, 4 cols with unequal norms
        let w = vec![
            3.0f32, 4.0, 0.0, 0.0, // norm = 5
            0.0, 0.0, 0.6, 0.8, // norm = 1
        ];
        let normed = apply_row_normalize_preview(&w, 2, 4, 0, 2, 1.0, 0.0);
        let n0 = normed[0..4].iter().map(|x| x * x).sum::<f32>().sqrt();
        let n1 = normed[4..8].iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((n0 - 3.0).abs() < 1e-5);
        assert!((n1 - 3.0).abs() < 1e-5);

        let trace = SampleTrace {
            sample_id: "s1".into(),
            benchmark: sicu_core::types::BenchmarkId::ScreenSpotV2,
            num_options: 2,
            ground_truth_index: 0,
            predicted_index: 1,
            logits: vec![0.1, 0.9],
            probabilities: vec![0.3, 0.7],
            last_hidden: Some(vec![1.0, 1.0, -1.0, -1.0]),
            layer23_probe: None,
            tail_input: None,
        };
        let scales = fit_l2_diagonal_channel_scales(&[trace], &normed, 4, 10.0, 20, 0.05);
        assert_eq!(scales.len(), 4);
        assert!(scales
            .iter()
            .all(|v| v.is_finite() && *v >= 0.2 && *v <= 2.5));
    }
}
