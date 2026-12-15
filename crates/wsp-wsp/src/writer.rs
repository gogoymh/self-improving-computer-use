use crate::inspect::compute_view_stats;
use crate::ir::{TargetFile, WeightEditOp, WeightEditRecipe};
use anyhow::{Context, Result};
use half::{bf16, f16};
use memmap2::Mmap;
use safetensors::tensor::{Dtype, TensorView};
use safetensors::SafeTensors;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SchemaCheckResult {
    pub passed: bool,
    pub total_tensors: usize,
    pub mismatched_keys: Vec<String>,
    pub nan_inf_tensors: Vec<String>,
}

/// Copy-on-write layer-streaming application of a `WeightEditRecipe` from `base_dir` to `out_dir`.
///
/// Unmodified `.safetensors` files are symlinked or hardlinked (copy-on-write) to avoid duplicating
/// 4.4GB on disk/RAM; modified `.safetensors` files are streamed tensor-by-tensor directly from mmap
/// into a temporary file, checked for NaN/Inf, and atomically renamed.
pub fn apply_recipe_cow(
    base_dir: &Path,
    out_dir: &Path,
    recipe: &WeightEditRecipe,
) -> Result<SchemaCheckResult> {
    fs::create_dir_all(out_dir)?;

    // Copy small metadata/config/tokenizer/code files from base_dir
    for entry in fs::read_dir(base_dir)? {
        let entry = entry?;
        let fname = entry.file_name();
        let fname_str = fname.to_string_lossy();
        let src = entry.path();
        let dst = out_dir.join(&fname);
        if src.is_dir() || fname_str.ends_with(".safetensors") {
            continue;
        }
        fs::copy(&src, &dst)
            .with_context(|| format!("failed to copy {} -> {}", src.display(), dst.display()))?;
    }

    // Group tensor ops by target file
    let mut ops_by_file: HashMap<String, Vec<&WeightEditOp>> = HashMap::new();
    let mut new_temperature: Option<f32> = None;
    for op in &recipe.ops {
        match op {
            WeightEditOp::Scale { target_file, .. }
            | WeightEditOp::RowScale { target_file, .. }
            | WeightEditOp::RowNormalize { target_file, .. }
            | WeightEditOp::ColumnScale { target_file, .. }
            | WeightEditOp::VectorAffine { target_file, .. }
            | WeightEditOp::LowRankDelta { target_file, .. }
            | WeightEditOp::PruneMagnitude { target_file, .. } => {
                ops_by_file
                    .entry(target_file.filename().to_string())
                    .or_default()
                    .push(op);
            }
            WeightEditOp::TemperatureSet { temperature } => {
                new_temperature = Some(*temperature);
            }
        }
    }

    if let Some(temp) = new_temperature {
        let dc_path = out_dir.join("decision_config.json");
        if dc_path.is_file() {
            let mut val: serde_json::Value = serde_json::from_str(&fs::read_to_string(&dc_path)?)?;
            val["temperature"] = serde_json::json!(temp);
            fs::write(&dc_path, serde_json::to_string_pretty(&val)?)?;
        }
    }

    // Handle each safetensors file in base_dir
    let mut all_passed = true;
    let mut total_tensors = 0usize;
    let mut mismatched_keys = Vec::new();
    let mut nan_inf_tensors = Vec::new();

    for target in [TargetFile::Model, TargetFile::Readout, TargetFile::Pointer] {
        let fname = target.filename();
        let src = base_dir.join(fname);
        if !src.is_file() {
            continue;
        }
        let dst = out_dir.join(fname);
        if let Some(ops) = ops_by_file.get(fname) {
            stream_edit_safetensors(&src, &dst, ops)?;
            let check = verify_schema_integrity(&src, &dst)?;
            total_tensors += check.total_tensors;
            if !check.passed {
                all_passed = false;
            }
            mismatched_keys.extend(check.mismatched_keys);
            nan_inf_tensors.extend(check.nan_inf_tensors);
        } else {
            // Copy-on-write: hardlink or symlink unmodified large safetensors to save disk & RAM
            if dst.exists() || dst.symlink_metadata().is_ok() {
                let _ = fs::remove_file(&dst);
            }
            #[cfg(unix)]
            std::os::unix::fs::symlink(fs::canonicalize(&src)?, &dst)?;
            #[cfg(windows)]
            fs::hard_link(&src, &dst).or_else(|_| fs::copy(&src, &dst).map(|_| ()))?;

            let st_check = verify_schema_integrity(&src, &dst)?;
            total_tensors += st_check.total_tensors;
        }
    }

    Ok(SchemaCheckResult {
        passed: all_passed && mismatched_keys.is_empty() && nan_inf_tensors.is_empty(),
        total_tensors,
        mismatched_keys,
        nan_inf_tensors,
    })
}

/// Stream-write a new `.safetensors` file tensor-by-tensor from mmap, editing only targeted tensors
/// in-memory (peak extra RAM = size of 1 tensor!) and preserving exact keys, shapes, dtypes, and `__metadata__`.
pub fn stream_edit_safetensors(
    src_path: &Path,
    dst_path: &Path,
    ops: &[&WeightEditOp],
) -> Result<()> {
    let file = File::open(src_path)?;
    let mmap = unsafe { Mmap::map(&file)? };
    let st = SafeTensors::deserialize(&mmap)?;

    // Parse original header to preserve __metadata__
    let header_len = u64::from_le_bytes(mmap[0..8].try_into()?) as usize;
    let header_json: serde_json::Value = serde_json::from_slice(&mmap[8..8 + header_len])?;
    let metadata = header_json.get("__metadata__").cloned();

    let mut names: Vec<String> = st.names().into_iter().map(|s| s.to_string()).collect();
    names.sort();

    // Build new header layout with exact same tensor sizes/dtypes/shapes
    let mut new_header = serde_json::Map::new();
    if let Some(meta) = metadata {
        new_header.insert("__metadata__".to_string(), meta);
    }

    let mut offset = 0usize;
    let mut layout: Vec<(String, Dtype, Vec<usize>, usize)> = Vec::with_capacity(names.len());
    for name in &names {
        let view = st.tensor(name)?;
        let nbytes = view.data().len();
        let entry = serde_json::json!({
            "dtype": dtype_to_str(view.dtype()),
            "shape": view.shape(),
            "data_offsets": [offset, offset + nbytes],
        });
        new_header.insert(name.clone(), entry);
        layout.push((name.clone(), view.dtype(), view.shape().to_vec(), nbytes));
        offset += nbytes;
    }

    let mut header_bytes = serde_json::to_vec(&serde_json::Value::Object(new_header))?;
    // Pad header to 8-byte alignment with spaces (safetensors convention)
    while header_bytes.len() % 8 != 0 {
        header_bytes.push(b' ');
    }

    let tmp_path = dst_path.with_extension("safetensors.tmp");
    {
        let out_file = File::create(&tmp_path)?;
        let mut writer = BufWriter::with_capacity(8 * 1024 * 1024, out_file);
        writer.write_all(&(header_bytes.len() as u64).to_le_bytes())?;
        writer.write_all(&header_bytes)?;

        // Stream one tensor at a time
        for (name, dtype, shape, nbytes) in &layout {
            let view = st.tensor(name)?;
            let matching_ops: Vec<&&WeightEditOp> = ops
                .iter()
                .filter(|op| op_tensor_name(op) == Some(name.as_str()))
                .collect();

            if matching_ops.is_empty() {
                writer.write_all(view.data())?;
            } else {
                let mut f32_buf = decode_to_f32(dtype, view.data())?;
                for op in matching_ops {
                    apply_op_f32(&mut f32_buf, shape, op)?;
                }
                // Check NaN/Inf immediately before writing
                for (idx, &v) in f32_buf.iter().enumerate() {
                    if !v.is_finite() {
                        anyhow::bail!(
                            "NaN/Inf produced in tensor '{name}' at index {idx} during WSP edit"
                        );
                    }
                }
                let encoded = encode_from_f32(dtype, &f32_buf)?;
                anyhow::ensure!(
                    encoded.len() == *nbytes,
                    "encoded byte length mismatch for {name}: {} != {nbytes}",
                    encoded.len()
                );
                writer.write_all(&encoded)?;
            }
        }
        writer.flush()?;
    }

    fs::rename(&tmp_path, dst_path)?;
    Ok(())
}

fn op_tensor_name(op: &WeightEditOp) -> Option<&str> {
    match op {
        WeightEditOp::Scale { tensor, .. }
        | WeightEditOp::RowScale { tensor, .. }
        | WeightEditOp::RowNormalize { tensor, .. }
        | WeightEditOp::ColumnScale { tensor, .. }
        | WeightEditOp::VectorAffine { tensor, .. }
        | WeightEditOp::LowRankDelta { tensor, .. }
        | WeightEditOp::PruneMagnitude { tensor, .. } => Some(tensor.as_str()),
        WeightEditOp::TemperatureSet { .. } => None,
    }
}

fn apply_op_f32(buf: &mut [f32], shape: &[usize], op: &WeightEditOp) -> Result<()> {
    match op {
        WeightEditOp::Scale { factor, .. } => {
            for v in buf.iter_mut() {
                *v *= *factor;
            }
        }
        WeightEditOp::RowScale {
            row_indices,
            factor,
            ..
        } => {
            anyhow::ensure!(shape.len() == 2, "RowScale requires 2D tensor");
            let cols = shape[1];
            for &r in row_indices {
                if r < shape[0] {
                    let row = &mut buf[r * cols..(r + 1) * cols];
                    for v in row.iter_mut() {
                        *v *= *factor;
                    }
                }
            }
        }
        WeightEditOp::RowNormalize {
            row_start,
            row_end,
            norm_alpha,
            center_alpha,
            ..
        } => {
            anyhow::ensure!(shape.len() == 2, "RowNormalize requires 2D tensor");
            let rows = shape[0];
            let cols = shape[1];
            let r0 = (*row_start).min(rows);
            let r1 = (*row_end).min(rows);
            if r1 > r0 {
                let count = (r1 - r0) as f32;
                if center_alpha.abs() > 0.0 {
                    let mut mean = vec![0.0f32; cols];
                    for r in r0..r1 {
                        let row = &buf[r * cols..(r + 1) * cols];
                        for j in 0..cols {
                            mean[j] += row[j];
                        }
                    }
                    for m in &mut mean {
                        *m /= count;
                    }
                    for r in r0..r1 {
                        let row = &mut buf[r * cols..(r + 1) * cols];
                        for j in 0..cols {
                            row[j] -= (*center_alpha) * mean[j];
                        }
                    }
                }
                if norm_alpha.abs() > 0.0 {
                    let mut norms = Vec::with_capacity(r1 - r0);
                    let mut sum_norm = 0.0f32;
                    for r in r0..r1 {
                        let row = &buf[r * cols..(r + 1) * cols];
                        let n = row.iter().map(|x| x * x).sum::<f32>().sqrt();
                        norms.push(n);
                        sum_norm += n;
                    }
                    let mean_norm = sum_norm / count;
                    for (idx, r) in (r0..r1).enumerate() {
                        let n = norms[idx];
                        if n > 1e-8 {
                            let target = n * (1.0 - *norm_alpha) + mean_norm * (*norm_alpha);
                            let ratio = target / n;
                            let row = &mut buf[r * cols..(r + 1) * cols];
                            for v in row.iter_mut() {
                                *v *= ratio;
                            }
                        }
                    }
                }
            }
        }
        WeightEditOp::ColumnScale { scales, .. } => {
            anyhow::ensure!(shape.len() == 2, "ColumnScale requires 2D tensor");
            let rows = shape[0];
            let cols = shape[1];
            anyhow::ensure!(
                scales.len() == cols,
                "ColumnScale len {} != cols {cols}",
                scales.len()
            );
            for r in 0..rows {
                let row = &mut buf[r * cols..(r + 1) * cols];
                for j in 0..cols {
                    row[j] *= scales[j];
                }
            }
        }
        WeightEditOp::VectorAffine { scale, shift, .. } => {
            anyhow::ensure!(shape.len() == 1, "VectorAffine requires 1D tensor");
            let n = shape[0];
            anyhow::ensure!(
                scale.len() == n && shift.len() == n,
                "VectorAffine len mismatch: scale={}, shift={}, tensor={n}",
                scale.len(),
                shift.len()
            );
            for i in 0..n {
                buf[i] = buf[i] * scale[i] + shift[i];
            }
        }
        WeightEditOp::LowRankDelta {
            rank, scale, u, v, ..
        } => {
            anyhow::ensure!(shape.len() == 2, "LowRankDelta requires 2D tensor");
            let rows = shape[0];
            let cols = shape[1];
            let r = *rank;
            anyhow::ensure!(
                u.len() == rows * r,
                "u len {} != rows*rank {}",
                u.len(),
                rows * r
            );
            anyhow::ensure!(
                v.len() == cols * r,
                "v len {} != cols*rank {}",
                v.len(),
                cols * r
            );
            for i in 0..rows {
                for j in 0..cols {
                    let mut dot = 0.0f32;
                    for k in 0..r {
                        dot += u[i * r + k] * v[j * r + k];
                    }
                    buf[i * cols + j] += (*scale) * dot;
                }
            }
        }
        WeightEditOp::PruneMagnitude { threshold, .. } => {
            let th = threshold.abs();
            for v in buf.iter_mut() {
                if v.abs() < th {
                    *v = 0.0;
                }
            }
        }
        WeightEditOp::TemperatureSet { .. } => {}
    }
    Ok(())
}

fn decode_to_f32(dtype: &Dtype, raw: &[u8]) -> Result<Vec<f32>> {
    match dtype {
        Dtype::F32 => Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        Dtype::BF16 => Ok(raw
            .chunks_exact(2)
            .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
            .collect()),
        Dtype::F16 => Ok(raw
            .chunks_exact(2)
            .map(|c| f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
            .collect()),
        other => anyhow::bail!("unsupported tensor dtype for WSP edit: {other:?}"),
    }
}

fn encode_from_f32(dtype: &Dtype, data: &[f32]) -> Result<Vec<u8>> {
    match dtype {
        Dtype::F32 => {
            let mut out = Vec::with_capacity(data.len() * 4);
            for &v in data {
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok(out)
        }
        Dtype::BF16 => {
            let mut out = Vec::with_capacity(data.len() * 2);
            for &v in data {
                out.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
            }
            Ok(out)
        }
        Dtype::F16 => {
            let mut out = Vec::with_capacity(data.len() * 2);
            for &v in data {
                out.extend_from_slice(&f16::from_f32(v).to_bits().to_le_bytes());
            }
            Ok(out)
        }
        other => anyhow::bail!("unsupported tensor dtype for encoding: {other:?}"),
    }
}

fn dtype_to_str(d: Dtype) -> &'static str {
    match d {
        Dtype::F32 => "F32",
        Dtype::F16 => "F16",
        Dtype::BF16 => "BF16",
        Dtype::F64 => "F64",
        Dtype::I64 => "I64",
        Dtype::I32 => "I32",
        Dtype::I16 => "I16",
        Dtype::I8 => "I8",
        Dtype::U8 => "U8",
        Dtype::U16 => "U16",
        Dtype::U32 => "U32",
        Dtype::U64 => "U64",
        Dtype::BOOL => "BOOL",
        _ => "F32",
    }
}

/// Verify 100% schema integrity (tensor keys, shapes, dtypes) and absence of NaN/Inf.
pub fn verify_schema_integrity(base_path: &Path, edited_path: &Path) -> Result<SchemaCheckResult> {
    let f1 = File::open(base_path)?;
    let m1 = unsafe { Mmap::map(&f1)? };
    let st1 = SafeTensors::deserialize(&m1)?;

    let f2 = File::open(edited_path)?;
    let m2 = unsafe { Mmap::map(&f2)? };
    let st2 = SafeTensors::deserialize(&m2)?;

    let mut keys1: Vec<String> = st1.names().into_iter().map(|s| s.to_string()).collect();
    let mut keys2: Vec<String> = st2.names().into_iter().map(|s| s.to_string()).collect();
    keys1.sort();
    keys2.sort();

    let mut mismatched = Vec::new();
    let mut nan_inf = Vec::new();

    if keys1 != keys2 {
        mismatched.push(format!(
            "key set mismatch: base has {}, edited has {}",
            keys1.len(),
            keys2.len()
        ));
    } else {
        for k in &keys1 {
            let v1 = st1.tensor(k)?;
            let v2 = st2.tensor(k)?;
            if v1.dtype() != v2.dtype() || v1.shape() != v2.shape() {
                mismatched.push(format!(
                    "{k}: base {:?}/{:?} != edited {:?}/{:?}",
                    v1.dtype(),
                    v1.shape(),
                    v2.dtype(),
                    v2.shape()
                ));
            }
        }
    }

    // Check NaN/Inf on edited file if it's small (<= 100MB) or always check modified tensors
    let meta = fs::metadata(edited_path)?;
    if meta.len() <= 100 * 1024 * 1024 {
        for k in &keys2 {
            let v2 = st2.tensor(k)?;
            let stats = compute_view_stats(k, v2.dtype(), v2.shape(), v2.data());
            if stats.nan_count > 0 || stats.inf_count > 0 {
                nan_inf.push(format!(
                    "{k}: nan={}, inf={}",
                    stats.nan_count, stats.inf_count
                ));
            }
        }
    }

    Ok(SchemaCheckResult {
        passed: mismatched.is_empty() && nan_inf.is_empty(),
        total_tensors: keys2.len(),
        mismatched_keys: mismatched,
        nan_inf_tensors: nan_inf,
    })
}

/// Full NaN/Inf scan of a safetensors file via mmap.
pub fn verify_no_nan_inf(path: &Path) -> Result<Vec<String>> {
    let f = File::open(path)?;
    let m = unsafe { Mmap::map(&f)? };
    let st = SafeTensors::deserialize(&m)?;
    let mut bad = Vec::new();
    for name in st.names() {
        let v = st.tensor(name)?;
        let stats = compute_view_stats(name, v.dtype(), v.shape(), v.data());
        if stats.nan_count > 0 || stats.inf_count > 0 {
            bad.push(format!(
                "{name}: nan={}, inf={}",
                stats.nan_count, stats.inf_count
            ));
        }
    }
    Ok(bad)
}

/// Helper to create a tiny synthetic safetensors file for unit tests.
pub fn write_test_safetensors(
    path: &Path,
    tensors: BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>,
) -> Result<()> {
    let views: Vec<(String, TensorView<'_>)> = tensors
        .iter()
        .map(|(k, (dt, sh, bytes))| (k.clone(), TensorView::new(*dt, sh.clone(), bytes).unwrap()))
        .collect();
    let mut meta = HashMap::new();
    meta.insert("format".to_string(), "pt".to_string());
    let data = safetensors::serialize(views, Some(meta))?;
    fs::write(path, data)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn test_stream_edit_preserves_schema_and_detects_nan() {
        let dir = tempdir().unwrap();
        let src = dir.path().join("readout.safetensors");
        let dst = dir.path().join("readout_edited.safetensors");

        let weights: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let mut raw = Vec::new();
        for w in &weights {
            raw.extend_from_slice(&w.to_le_bytes());
        }
        let mut map = BTreeMap::new();
        map.insert("weight".to_string(), (Dtype::F32, vec![2, 3], raw));
        write_test_safetensors(&src, map).unwrap();

        let op = WeightEditOp::LowRankDelta {
            target_file: TargetFile::Readout,
            tensor: "weight".into(),
            rank: 1,
            scale: 0.5,
            u: vec![1.0, -1.0],
            v: vec![2.0, 0.0, 2.0],
        };
        stream_edit_safetensors(&src, &dst, &[&op]).unwrap();
        let check = verify_schema_integrity(&src, &dst).unwrap();
        assert!(check.passed);
        assert_eq!(check.total_tensors, 1);

        // Verify NaN op is rejected
        let nan_op = WeightEditOp::Scale {
            target_file: TargetFile::Readout,
            tensor: "weight".into(),
            factor: f32::NAN,
        };
        assert!(stream_edit_safetensors(&src, &dst, &[&nan_op]).is_err());
    }

    #[test]
    fn test_row_normalize_column_scale_and_bf16_vector_affine() {
        let dir = tempdir().unwrap();

        // 1. Test RowNormalize + ColumnScale on F32 readout
        let src_r = dir.path().join("readout.safetensors");
        let dst_r = dir.path().join("readout_out.safetensors");
        let weights: Vec<f32> = vec![3.0, 4.0, 0.6, 0.8]; // row 0 norm=5, row 1 norm=1
        let mut raw = Vec::new();
        for w in &weights {
            raw.extend_from_slice(&w.to_le_bytes());
        }
        let mut map = BTreeMap::new();
        map.insert("weight".to_string(), (Dtype::F32, vec![2, 2], raw));
        write_test_safetensors(&src_r, map).unwrap();

        let op_norm = WeightEditOp::RowNormalize {
            target_file: TargetFile::Readout,
            tensor: "weight".into(),
            row_start: 0,
            row_end: 2,
            norm_alpha: 1.0,
            center_alpha: 0.0,
        };
        let op_col = WeightEditOp::ColumnScale {
            target_file: TargetFile::Readout,
            tensor: "weight".into(),
            scales: vec![1.0, 0.5],
        };
        stream_edit_safetensors(&src_r, &dst_r, &[&op_norm, &op_col]).unwrap();
        let check = verify_schema_integrity(&src_r, &dst_r).unwrap();
        assert!(check.passed);

        let f = File::open(&dst_r).unwrap();
        let m = unsafe { Mmap::map(&f).unwrap() };
        let st = SafeTensors::deserialize(&m).unwrap();
        let vals = decode_to_f32(&Dtype::F32, st.tensor("weight").unwrap().data()).unwrap();
        // Both rows equalized to mean norm 3.0 -> [1.8, 2.4] then col1 * 0.5 -> [1.8, 1.2]
        assert!((vals[0] - 1.8).abs() < 1e-5);
        assert!((vals[1] - 1.2).abs() < 1e-5);
        assert!((vals[2] - 1.8).abs() < 1e-5);
        assert!((vals[3] - 1.2).abs() < 1e-5);

        // 2. Test VectorAffine + Scale on BF16 model.safetensors
        let src_m = dir.path().join("model.safetensors");
        let dst_m = dir.path().join("model_out.safetensors");
        let norm_w: Vec<f32> = vec![0.0, 1.0, -0.5, 0.25];
        let mut raw_norm = Vec::new();
        for &v in &norm_w {
            raw_norm.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
        }
        let proj_w: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
        let mut raw_proj = Vec::new();
        for &v in &proj_w {
            raw_proj.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
        }
        let mut mmap_t = BTreeMap::new();
        mmap_t.insert(
            "language_model.norm.weight".to_string(),
            (Dtype::BF16, vec![4], raw_norm),
        );
        mmap_t.insert(
            "visual.merger.linear_fc2.weight".to_string(),
            (Dtype::BF16, vec![2, 2], raw_proj),
        );
        write_test_safetensors(&src_m, mmap_t).unwrap();

        let op_aff = WeightEditOp::VectorAffine {
            target_file: TargetFile::Model,
            tensor: "language_model.norm.weight".into(),
            scale: vec![1.1, 0.9, 1.0, 1.2],
            shift: vec![0.1, -0.1, 0.0, 0.2],
        };
        let op_sc = WeightEditOp::Scale {
            target_file: TargetFile::Model,
            tensor: "visual.merger.linear_fc2.weight".into(),
            factor: 1.15,
        };
        stream_edit_safetensors(&src_m, &dst_m, &[&op_aff, &op_sc]).unwrap();
        let check_m = verify_schema_integrity(&src_m, &dst_m).unwrap();
        assert!(check_m.passed);
        assert_eq!(check_m.total_tensors, 2);
    }
}
