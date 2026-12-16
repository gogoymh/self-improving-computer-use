use anyhow::{Context, Result};
use memmap2::Mmap;
use safetensors::SafeTensors;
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
            tail_input: None,
        };
        let scales = fit_l2_diagonal_channel_scales(&[trace], &normed, 4, 10.0, 20, 0.05);
        assert_eq!(scales.len(), 4);
        assert!(scales
            .iter()
            .all(|v| v.is_finite() && *v >= 0.2 && *v <= 2.5));
    }
}
