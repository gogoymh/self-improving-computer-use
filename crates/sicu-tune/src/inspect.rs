use anyhow::{Context, Result};
use half::{bf16, f16};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorStats {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub num_elements: usize,
    pub l2_norm: f64,
    pub mean: f64,
    pub std: f64,
    pub min: f64,
    pub max: f64,
    pub nan_count: usize,
    pub inf_count: usize,
}

/// Inspect tensor statistics via zero-copy mmap without loading the full model into RAM.
pub fn inspect_safetensors(path: &Path, filter_prefix: Option<&str>) -> Result<Vec<TensorStats>> {
    let file = File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    let mmap = unsafe { Mmap::map(&file)? };
    let st = SafeTensors::deserialize(&mmap)?;

    let mut names: Vec<String> = st.names().into_iter().map(|s| s.to_string()).collect();
    names.sort();

    let mut out = Vec::new();
    for name in names {
        if let Some(prefix) = filter_prefix {
            if !name.contains(prefix) {
                continue;
            }
        }
        let view = st.tensor(&name)?;
        let stats = compute_view_stats(&name, view.dtype(), view.shape(), view.data());
        out.push(stats);
    }
    Ok(out)
}

pub fn compute_view_stats(name: &str, dtype: Dtype, shape: &[usize], raw: &[u8]) -> TensorStats {
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    let mut nan_count = 0usize;
    let mut inf_count = 0usize;
    let mut n = 0usize;

    let mut push = |v: f64| {
        n += 1;
        if v.is_nan() {
            nan_count += 1;
        } else if v.is_infinite() {
            inf_count += 1;
        } else {
            sum += v;
            sum_sq += v * v;
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
        }
    };

    match dtype {
        Dtype::F32 => {
            for chunk in raw.chunks_exact(4) {
                let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as f64;
                push(v);
            }
        }
        Dtype::BF16 => {
            for chunk in raw.chunks_exact(2) {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                push(bf16::from_bits(bits).to_f64());
            }
        }
        Dtype::F16 => {
            for chunk in raw.chunks_exact(2) {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                push(f16::from_bits(bits).to_f64());
            }
        }
        _ => {
            n = shape.iter().product();
        }
    }

    let valid = n.saturating_sub(nan_count + inf_count);
    let mean = if valid > 0 { sum / valid as f64 } else { 0.0 };
    let var = if valid > 0 {
        (sum_sq / valid as f64 - mean * mean).max(0.0)
    } else {
        0.0
    };

    TensorStats {
        name: name.to_string(),
        dtype: format!("{dtype:?}"),
        shape: shape.to_vec(),
        num_elements: n,
        l2_norm: sum_sq.sqrt(),
        mean,
        std: var.sqrt(),
        min: if valid > 0 { min_v } else { 0.0 },
        max: if valid > 0 { max_v } else { 0.0 },
        nan_count,
        inf_count,
    }
}
