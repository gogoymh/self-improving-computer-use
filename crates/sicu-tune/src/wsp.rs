//! The WSP path: training-free Weight-Edit IR hypotheses fitted on train traces.

use crate::ir::{TargetFile, WeightEditOp};
use crate::probe::{apply_row_normalize_preview, fit_l2_diagonal_channel_scales, truncated_svd};
use sicu_bench::SampleTrace;

/// Construct deep WeightLoop / HypoLoop Weight-Edit IR hypotheses spanning both
/// `model.safetensors` (vision merger, late-layer full-attention/MLP, final RMSNorm) and
/// `readout.safetensors` (geometric row-norm debiasing, option-invariant channel scaling,
/// and exact truncated-SVD contrastive readout deltas).
/// Strictly uses Exploration 5 traces only — never peeks at Holdout 3.
pub fn build_wsp_hypotheses(
    traces: &[SampleTrace],
    readout_w: &[f32],
    readout_rows: usize,
    readout_cols: usize,
    hidden_size: usize,
    base_temp: f32,
    max_iterations: usize,
) -> Vec<(String, Vec<WeightEditOp>)> {
    let mut out = Vec::new();
    let cal_temp = (base_temp * 0.85).clamp(0.5, 2.0);

    // Precompute Exploration-only option-index-invariant L2-regularized channel scales
    let w_norm_0_8_c05 =
        apply_row_normalize_preview(readout_w, readout_rows, readout_cols, 0, 8, 1.0, 0.5);
    let diag_c05_lam25 =
        fit_l2_diagonal_channel_scales(traces, &w_norm_0_8_c05, hidden_size, 25.0, 50, 0.05);
    let norm_shift_c05: Vec<f32> = diag_c05_lam25.iter().map(|&g| g - 1.0).collect();

    let w_norm_0_16_c00 =
        apply_row_normalize_preview(readout_w, readout_rows, readout_cols, 0, 16, 1.0, 0.0);
    let diag_c00_lam25 =
        fit_l2_diagonal_channel_scales(traces, &w_norm_0_16_c00, hidden_size, 25.0, 50, 0.05);

    // Exact truncated rank-8 SVD contrastive delta on readout.safetensors (Exploration only)
    let num_codes = readout_rows.min(255);
    let mut row_grad = vec![0.0f32; num_codes * hidden_size];
    let mut active_count = 0usize;
    for tr in traces {
        if let Some(h) = &tr.last_hidden {
            if h.len() != hidden_size {
                continue;
            }
            let h_norm = h.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
            active_count += 1;
            for c in 0..tr.num_options.min(num_codes) {
                let target = if c == tr.ground_truth_index { 1.0 } else { 0.0 };
                let p = tr.probabilities.get(c).copied().unwrap_or(0.0);
                let err = target - p;
                let row = &mut row_grad[c * hidden_size..(c + 1) * hidden_size];
                for j in 0..hidden_size {
                    row[j] += err * (h[j] / h_norm);
                }
            }
        }
    }
    if active_count > 0 {
        let inv_n = 1.0 / (active_count as f32);
        for x in &mut row_grad {
            *x *= inv_n;
        }
    }
    let svd_rank = 8usize;
    let (u_svd, v_svd) = truncated_svd(&row_grad, num_codes, hidden_size, svd_rank);

    // Precompute Train-only option-index-invariant L2-regularized sparse RMSNorm channel scales
    // (no RowNormalize — preserves base readout geometry while sharpening discriminative channels)
    let diag_raw_lam40 =
        fit_l2_diagonal_channel_scales(traces, readout_w, hidden_size, 40.0, 50, 0.05);
    let sparse_top512 = sparsify_channel_scales(&diag_raw_lam40, 512, 0.15);
    let sparse_top512_shift: Vec<f32> = sparse_top512.iter().map(|&g| g - 1.0).collect();

    let diag_raw_lam80 =
        fit_l2_diagonal_channel_scales(traces, readout_w, hidden_size, 80.0, 50, 0.05);
    let sparse_top256 = sparsify_channel_scales(&diag_raw_lam80, 256, 0.10);
    let sparse_top256_shift: Vec<f32> = sparse_top256.iter().map(|&g| g - 1.0).collect();

    // Hypothesis 1: Train-fitted sparse backbone final RMSNorm channel scalpel (top_k=512, lam=40, clip=0.15)
    // + temperature calibration (0.85).
    out.push((
        "Train-fitted sparse backbone final RMSNorm channel scalpel (top_k=512, lam=40, clip=0.15) + temp (0.85)"
            .to_string(),
        vec![
            WeightEditOp::VectorAffine {
                target_file: TargetFile::Model,
                tensor: "language_model.norm.weight".to_string(),
                scale: sparse_top512.clone(),
                shift: sparse_top512_shift.clone(),
            },
            WeightEditOp::TemperatureSet {
                temperature: cal_temp,
            },
        ],
    ));

    // Hypothesis 2: Conservative sparse RMSNorm channel scalpel (top_k=256, lam=80, clip=0.10) + temp (0.85).
    out.push((
        "Conservative sparse backbone final RMSNorm channel scalpel (top_k=256, lam=80, clip=0.10) + temp (0.85)"
            .to_string(),
        vec![
            WeightEditOp::VectorAffine {
                target_file: TargetFile::Model,
                tensor: "language_model.norm.weight".to_string(),
                scale: sparse_top256,
                shift: sparse_top256_shift,
            },
            WeightEditOp::TemperatureSet {
                temperature: cal_temp,
            },
        ],
    ));

    // Hypothesis 3: Vision Merger gentle boost (1.08x) + sparse RMSNorm channel scalpel (top_k=512, lam=40) + temp (0.85).
    out.push((
        "Vision merger (1.08x) + sparse backbone final RMSNorm scalpel (top_k=512, lam=40) + temp (0.85)"
            .to_string(),
        vec![
            WeightEditOp::Scale {
                target_file: TargetFile::Model,
                tensor: "visual.merger.linear_fc2.weight".to_string(),
                factor: 1.08,
            },
            WeightEditOp::Scale {
                target_file: TargetFile::Model,
                tensor: "visual.merger.linear_fc2.bias".to_string(),
                factor: 1.08,
            },
            WeightEditOp::VectorAffine {
                target_file: TargetFile::Model,
                tensor: "language_model.norm.weight".to_string(),
                scale: sparse_top512,
                shift: sparse_top512_shift,
            },
            WeightEditOp::TemperatureSet {
                temperature: cal_temp,
            },
        ],
    ));

    // Hypothesis 4: Zero-parameter geometric readout debiasing (rows 0..8, center=0.5, norm=1.0)
    // + temperature calibration (0.85). Zero fitted parameters, eliminates early-option bias.
    out.push((
        "Geometric readout debiasing (RowNormalize 0..8, center=0.5, norm=1.0) + temperature (0.85)"
            .to_string(),
        vec![
            WeightEditOp::RowNormalize {
                target_file: TargetFile::Readout,
                tensor: "weight".to_string(),
                row_start: 0,
                row_end: 8,
                norm_alpha: 1.0,
                center_alpha: 0.5,
            },
            WeightEditOp::TemperatureSet {
                temperature: cal_temp,
            },
        ],
    ));

    // Hypothesis 2: Deep Backbone Final RMSNorm (`language_model.norm.weight` in `model.safetensors`)
    // option-invariant L2 diagonal channel weighting (lam=25) + geometric readout debiasing + temp (0.85).
    out.push((
        "Backbone final RMSNorm channel scalpel (L2 lam=25) + readout RowNormalize (0..8, c=0.5) + temp (0.85)"
            .to_string(),
        vec![
            WeightEditOp::VectorAffine {
                target_file: TargetFile::Model,
                tensor: "language_model.norm.weight".to_string(),
                scale: diag_c05_lam25.clone(),
                shift: norm_shift_c05.clone(),
            },
            WeightEditOp::RowNormalize {
                target_file: TargetFile::Readout,
                tensor: "weight".to_string(),
                row_start: 0,
                row_end: 8,
                norm_alpha: 1.0,
                center_alpha: 0.5,
            },
            WeightEditOp::TemperatureSet {
                temperature: cal_temp,
            },
        ],
    ));

    // Hypothesis 3: Vision Merger boost (`visual.merger.linear_fc2` 1.15x) + Final Full-Attention
    // (`layers.23.self_attn.o_proj` 1.12x) in `model.safetensors` + readout debiasing + RMSNorm scalpel.
    out.push((
        "Vision merger (1.15x) + L23 full-attn o_proj (1.12x) + final RMSNorm scalpel + readout RowNormalize"
            .to_string(),
        vec![
            WeightEditOp::Scale {
                target_file: TargetFile::Model,
                tensor: "visual.merger.linear_fc2.weight".to_string(),
                factor: 1.15,
            },
            WeightEditOp::Scale {
                target_file: TargetFile::Model,
                tensor: "visual.merger.linear_fc2.bias".to_string(),
                factor: 1.15,
            },
            WeightEditOp::Scale {
                target_file: TargetFile::Model,
                tensor: "language_model.layers.23.self_attn.o_proj.weight".to_string(),
                factor: 1.12,
            },
            WeightEditOp::VectorAffine {
                target_file: TargetFile::Model,
                tensor: "language_model.norm.weight".to_string(),
                scale: diag_c05_lam25.clone(),
                shift: norm_shift_c05.clone(),
            },
            WeightEditOp::RowNormalize {
                target_file: TargetFile::Readout,
                tensor: "weight".to_string(),
                row_start: 0,
                row_end: 8,
                norm_alpha: 1.0,
                center_alpha: 0.5,
            },
            WeightEditOp::TemperatureSet {
                temperature: cal_temp,
            },
        ],
    ));

    // Hypothesis 4: Vision Merger (1.10x) + L23 Full-Attention (1.10x) + L23 MLP dampen (0.92x)
    // + final RMSNorm scalpel + readout RowNormalize + gentle rank-8 exact SVD contrastive alignment.
    out.push((
        "Vision merger (1.10x) + L23 attn (1.10x) / MLP (0.92x) + RMSNorm scalpel + rank-8 SVD readout"
            .to_string(),
        vec![
            WeightEditOp::Scale {
                target_file: TargetFile::Model,
                tensor: "visual.merger.linear_fc2.weight".to_string(),
                factor: 1.10,
            },
            WeightEditOp::Scale {
                target_file: TargetFile::Model,
                tensor: "visual.merger.linear_fc2.bias".to_string(),
                factor: 1.10,
            },
            WeightEditOp::Scale {
                target_file: TargetFile::Model,
                tensor: "language_model.layers.23.self_attn.o_proj.weight".to_string(),
                factor: 1.10,
            },
            WeightEditOp::Scale {
                target_file: TargetFile::Model,
                tensor: "language_model.layers.23.mlp.down_proj.weight".to_string(),
                factor: 0.92,
            },
            WeightEditOp::VectorAffine {
                target_file: TargetFile::Model,
                tensor: "language_model.norm.weight".to_string(),
                scale: diag_c05_lam25,
                shift: norm_shift_c05,
            },
            WeightEditOp::RowNormalize {
                target_file: TargetFile::Readout,
                tensor: "weight".to_string(),
                row_start: 0,
                row_end: 8,
                norm_alpha: 1.0,
                center_alpha: 0.5,
            },
            WeightEditOp::LowRankDelta {
                target_file: TargetFile::Readout,
                tensor: "weight".to_string(),
                rank: svd_rank,
                scale: 0.08,
                u: u_svd,
                v: v_svd,
            },
            WeightEditOp::TemperatureSet {
                temperature: cal_temp,
            },
        ],
    ));

    // Hypothesis 5: Pure readout geometric norm equalization (rows 0..16, center=0.0, norm=1.0)
    // + option-invariant L2 diagonal ColumnScale (lam=25) + temperature (0.85).
    out.push((
        "Readout RowNormalize (0..16, norm=1.0) + L2 diagonal ColumnScale (lam=25) + temp (0.85)"
            .to_string(),
        vec![
            WeightEditOp::RowNormalize {
                target_file: TargetFile::Readout,
                tensor: "weight".to_string(),
                row_start: 0,
                row_end: 16,
                norm_alpha: 1.0,
                center_alpha: 0.0,
            },
            WeightEditOp::ColumnScale {
                target_file: TargetFile::Readout,
                tensor: "weight".to_string(),
                scales: diag_c00_lam25,
            },
            WeightEditOp::TemperatureSet {
                temperature: cal_temp,
            },
        ],
    ));

    // Hypothesis 6: Vision Merger stronger boost (1.25x) + L19 & L23 Full-Attention boost (1.08x)
    // + geometric readout debiasing (0..16, norm=1.0) + temperature (0.85).
    out.push((
        "Vision merger (1.25x) + L19/L23 full-attn o_proj (1.08x) + readout RowNormalize (0..16)"
            .to_string(),
        vec![
            WeightEditOp::Scale {
                target_file: TargetFile::Model,
                tensor: "visual.merger.linear_fc2.weight".to_string(),
                factor: 1.25,
            },
            WeightEditOp::Scale {
                target_file: TargetFile::Model,
                tensor: "visual.merger.linear_fc2.bias".to_string(),
                factor: 1.25,
            },
            WeightEditOp::Scale {
                target_file: TargetFile::Model,
                tensor: "language_model.layers.19.self_attn.o_proj.weight".to_string(),
                factor: 1.08,
            },
            WeightEditOp::Scale {
                target_file: TargetFile::Model,
                tensor: "language_model.layers.23.self_attn.o_proj.weight".to_string(),
                factor: 1.08,
            },
            WeightEditOp::RowNormalize {
                target_file: TargetFile::Readout,
                tensor: "weight".to_string(),
                row_start: 0,
                row_end: 16,
                norm_alpha: 1.0,
                center_alpha: 0.0,
            },
            WeightEditOp::TemperatureSet {
                temperature: cal_temp,
            },
        ],
    ));

    out.into_iter().take(max_iterations).collect()
}

/// Keep only the top-`top_k` channels with the largest `|scale - 1.0|` deviation,
/// clamping deviations to `[-max_clip, +max_clip]` and setting all other channels to `1.0`.
pub fn sparsify_channel_scales(scales: &[f32], top_k: usize, max_clip: f32) -> Vec<f32> {
    let mut ranked: Vec<(usize, f32)> = scales
        .iter()
        .enumerate()
        .map(|(i, &s)| (i, (s - 1.0).abs()))
        .collect();
    ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let mut out = vec![1.0f32; scales.len()];
    for (idx, _) in ranked.into_iter().take(top_k) {
        let delta = (scales[idx] - 1.0).clamp(-max_clip, max_clip);
        out[idx] = 1.0 + delta;
    }
    out
}
