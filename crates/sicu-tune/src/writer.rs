use crate::ir::{TargetFile, WeightEditOp, WeightEditRecipe, RECIPE_SCHEMA};
use crate::safety::{check_paths, identify_checkpoint, Staging, LEGACY_MARKER_FILE, MARKER_FILE};
use anyhow::{Context, Result};
use half::{bf16, f16};
use memmap2::Mmap;
use rayon::prelude::*;
use safetensors::tensor::{Dtype, TensorView};
use safetensors::SafeTensors;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Arc;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorDeltaStat {
    pub file: String,
    pub tensor: String,
    pub dtype: String,
    pub total_elements: usize,
    pub changed_elements: usize,
    pub max_abs_diff: f32,
    pub mean_abs_diff: f32,
    pub l2_norm_diff: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SchemaCheckResult {
    pub passed: bool,
    pub total_tensors: usize,
    pub mismatched_keys: Vec<String>,
    pub nan_inf_tensors: Vec<String>,
    #[serde(default)]
    pub tensor_deltas: Vec<TensorDeltaStat>,
}

impl SchemaCheckResult {
    /// Returns true if no weight tensor actually changed after dtype conversion/rounding.
    pub fn is_weight_noop(&self) -> bool {
        self.tensor_deltas.iter().all(|d| d.changed_elements == 0)
    }
}

/// New values for whole tensors, by weight file and tensor name, in row-major F32.
pub type TensorUpdates = BTreeMap<String, BTreeMap<String, Vec<f32>>>;

/// One change to a checkpoint: tensors replaced by fine-tuning, then Weight-Edit IR operations.
///
/// Fine-tuning and WSP produce the same kind of edit, so both go through the same validation,
/// NaN/Inf and schema guard, and copy-on-write writer.
#[derive(Debug, Clone, Default)]
pub struct CheckpointEdit {
    /// Identity of the checkpoint the edit applies to (see [`identify_checkpoint`]).
    pub base_model: String,
    /// Identity of the result.
    pub edit_id: String,
    /// Whole tensors replaced first (fine-tuned or merged LoRA weights). Shared, because every
    /// WSP candidate after a fine-tune carries the same tensors.
    pub updates: Arc<TensorUpdates>,
    /// WSP operations applied after the updates.
    pub ops: Vec<WeightEditOp>,
}

impl CheckpointEdit {
    pub fn from_recipe(recipe: &WeightEditRecipe) -> Self {
        Self {
            base_model: recipe.base_model.clone(),
            edit_id: recipe.recipe_id.clone(),
            updates: Arc::default(),
            ops: recipe.ops.clone(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.ops.is_empty() && self.updates.values().all(|t| t.is_empty())
    }
}

/// Apply a `WeightEditRecipe` to `base_dir` and put the result at `out_dir`.
///
/// Unmodified `.safetensors` files are linked to save 4.4 GB of disk; modified ones are streamed
/// tensor by tensor. Everything is checked and written in a staging directory next to `out_dir`,
/// which is then swapped in with a rename: `out_dir` either keeps its old content or has the
/// complete new checkpoint. `base_dir` is never written to.
///
/// Returns `passed: false` without touching `out_dir` when a tensor contains NaN or Inf, also one
/// that the recipe did not change. Any other problem is an error.
pub fn apply_recipe_cow(
    base_dir: &Path,
    out_dir: &Path,
    recipe: &WeightEditRecipe,
) -> Result<SchemaCheckResult> {
    validate_recipe(base_dir, recipe)?;
    apply_edit_cow(base_dir, out_dir, &CheckpointEdit::from_recipe(recipe))
}

/// Apply fine-tuned tensors and WSP operations to `base_dir` and put the result at `out_dir`,
/// with the same guarantees as [`apply_recipe_cow`].
pub fn apply_edit_cow(
    base_dir: &Path,
    out_dir: &Path,
    edit: &CheckpointEdit,
) -> Result<SchemaCheckResult> {
    check_paths(base_dir, out_dir)?;
    validate_edit(base_dir, edit)?;
    let staging = Staging::create(out_dir, &edit.base_model, &edit.edit_id)?;
    let check = write_checkpoint(base_dir, staging.path(), edit)?;
    tracing::info!(
        "checkpoint edit {}: {} tensors checked, passed={}, {} replaced, {} ops",
        edit.edit_id,
        check.total_tensors,
        check.passed,
        edit.updates.values().map(|t| t.len()).sum::<usize>(),
        edit.ops.len()
    );
    if check.passed {
        staging.commit(out_dir)?;
    }
    Ok(check)
}

fn target_of(op: &WeightEditOp) -> Option<TargetFile> {
    match op {
        WeightEditOp::Scale { target_file, .. }
        | WeightEditOp::RowScale { target_file, .. }
        | WeightEditOp::RowNormalize { target_file, .. }
        | WeightEditOp::ColumnScale { target_file, .. }
        | WeightEditOp::VectorAffine { target_file, .. }
        | WeightEditOp::LowRankDelta { target_file, .. }
        | WeightEditOp::PruneMagnitude { target_file, .. } => Some(*target_file),
        WeightEditOp::TemperatureSet { .. } | WeightEditOp::AddPointer { .. } => None,
    }
}

/// Decode the `query` and `key` matrices of an `AddPointer` op to F32 and check their shape.
pub fn decode_pointer(op: &WeightEditOp) -> Result<Option<(Vec<f32>, Vec<f32>)>> {
    use base64::Engine as _;
    let WeightEditOp::AddPointer {
        dim,
        hidden,
        gate,
        query_bf16_b64,
        key_bf16_b64,
    } = op
    else {
        return Ok(None);
    };
    anyhow::ensure!(
        *dim > 0 && *hidden > 0,
        "pointer dim and hidden must be positive"
    );
    anyhow::ensure!(
        gate.is_finite() && *gate != 0.0,
        "pointer gate must be a finite non-zero number, got {gate}"
    );
    let decode = |name: &str, b64: &str| -> Result<Vec<f32>> {
        let raw = base64::engine::general_purpose::STANDARD
            .decode(b64)
            .with_context(|| format!("pointer {name} is not valid base64"))?;
        anyhow::ensure!(
            raw.len() == dim * hidden * 2,
            "pointer {name} has {} BF16 values, expected {dim} x {hidden}",
            raw.len() / 2
        );
        let values = decode_to_f32(&Dtype::BF16, &raw)?;
        anyhow::ensure!(
            values.iter().all(|v| v.is_finite()),
            "pointer {name} contains NaN or Inf"
        );
        Ok(values)
    };
    Ok(Some((
        decode("query", query_bf16_b64)?,
        decode("key", key_bf16_b64)?,
    )))
}

fn hidden_size(base_dir: &Path) -> Result<usize> {
    let config: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(base_dir.join("config.json"))?)?;
    config
        .pointer("/text_config/hidden_size")
        .or_else(|| config.get("hidden_size"))
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .context("config.json has no hidden_size")
}

/// Reject a recipe that does not fit `base_dir` before anything is written.
pub fn validate_recipe(base_dir: &Path, recipe: &WeightEditRecipe) -> Result<()> {
    anyhow::ensure!(
        recipe.schema_version == RECIPE_SCHEMA,
        "recipe schema_version is '{}', expected '{RECIPE_SCHEMA}'",
        recipe.schema_version
    );
    validate_edit(base_dir, &CheckpointEdit::from_recipe(recipe))
}

/// Tensor names (and element counts) of each weight file that an edit touches.
fn tensor_index(base_dir: &Path, file: &str) -> Result<HashMap<String, usize>> {
    let path = base_dir.join(file);
    anyhow::ensure!(
        path.is_file(),
        "the edit changes {file}, which the base does not have"
    );
    let mmap = unsafe { Mmap::map(&File::open(&path)?)? };
    Ok(SafeTensors::deserialize(&mmap)?
        .tensors()
        .into_iter()
        .map(|(name, view)| (name, view.shape().iter().product()))
        .collect())
}

/// Reject an edit that does not fit `base_dir` before anything is written.
pub fn validate_edit(base_dir: &Path, edit: &CheckpointEdit) -> Result<()> {
    let base = identify_checkpoint(base_dir)?;
    anyhow::ensure!(
        edit.base_model == base,
        "the edit is for base model '{}' but {} is '{base}'",
        edit.base_model,
        base_dir.display()
    );
    let known_files = [
        TargetFile::Model.filename(),
        TargetFile::Readout.filename(),
        TargetFile::Pointer.filename(),
    ];
    let mut tensors: HashMap<String, HashMap<String, usize>> = HashMap::new();
    for (file, updates) in edit.updates.iter() {
        anyhow::ensure!(
            known_files.contains(&file.as_str()),
            "the edit replaces tensors of unknown file '{file}'"
        );
        if !tensors.contains_key(file) {
            tensors.insert(file.clone(), tensor_index(base_dir, file)?);
        }
        for (name, values) in updates {
            let expected = tensors[file]
                .get(name)
                .with_context(|| format!("the edit replaces unknown tensor '{name}' in {file}"))?;
            anyhow::ensure!(
                values.len() == *expected,
                "the edit gives {} values for '{name}' in {file}, which has {expected}",
                values.len()
            );
        }
    }
    for op in &edit.ops {
        if let WeightEditOp::TemperatureSet { temperature } = op {
            anyhow::ensure!(
                temperature.is_finite() && *temperature > 0.0,
                "temperature must be a positive number, got {temperature}"
            );
            anyhow::ensure!(
                base_dir.join("decision_config.json").is_file(),
                "the recipe sets a temperature but the base has no decision_config.json"
            );
        }
        if let WeightEditOp::AddPointer { hidden, .. } = op {
            anyhow::ensure!(
                !base_dir.join("pointer.safetensors").exists(),
                "the recipe adds a pointer but the base already has pointer.safetensors"
            );
            let base_hidden = hidden_size(base_dir)?;
            anyhow::ensure!(
                *hidden == base_hidden,
                "the pointer is for hidden size {hidden} but the base has {base_hidden}"
            );
            decode_pointer(op)?;
        }
        let (Some(target), Some(tensor)) = (target_of(op), op_tensor_name(op)) else {
            continue;
        };
        let file = target.filename();
        if !tensors.contains_key(file) {
            tensors.insert(file.to_string(), tensor_index(base_dir, file)?);
        }
        anyhow::ensure!(
            tensors[file].contains_key(tensor),
            "the recipe edits unknown tensor '{tensor}' in {file}"
        );
    }
    Ok(())
}

fn write_checkpoint(
    base_dir: &Path,
    out_dir: &Path,
    edit: &CheckpointEdit,
) -> Result<SchemaCheckResult> {
    let mut weight_files = Vec::new();
    for entry in fs::read_dir(base_dir)? {
        let entry = entry?;
        let src = entry.path();
        let name = entry.file_name();
        let name = name.to_string_lossy().into_owned();
        // The marker is written by the staging step. The manifest holds hashes of the base files;
        // `model_publish` writes the one that fits the edited checkpoint.
        if src.is_dir()
            || name == MARKER_FILE
            || name == LEGACY_MARKER_FILE
            || name == "MODEL_MANIFEST.json"
        {
            continue;
        }
        if name.ends_with(".safetensors") {
            weight_files.push(name);
            continue;
        }
        let dst = out_dir.join(&name);
        fs::copy(&src, &dst)
            .with_context(|| format!("failed to copy {} -> {}", src.display(), dst.display()))?;
    }
    weight_files.sort();

    let temperature = edit.ops.iter().rev().find_map(|op| match op {
        WeightEditOp::TemperatureSet { temperature } => Some(*temperature),
        _ => None,
    });
    if let Some(temperature) = temperature {
        let path = out_dir.join("decision_config.json");
        let mut config: serde_json::Value = serde_json::from_str(&fs::read_to_string(&path)?)?;
        config["temperature"] = serde_json::json!(temperature);
        // Replace rather than rewrite: a copy can inherit read-only permissions.
        fs::remove_file(&path)?;
        fs::write(&path, serde_json::to_string_pretty(&config)?)?;
    }

    let mut total_tensors = 0usize;
    let mut mismatched_keys = Vec::new();
    let mut nan_inf_tensors = Vec::new();
    let mut tensor_deltas = Vec::new();
    for name in &weight_files {
        let (src, dst) = (base_dir.join(name), out_dir.join(name));
        let ops: Vec<&WeightEditOp> = edit
            .ops
            .iter()
            .filter(|op| target_of(op).is_some_and(|t| t.filename() == name))
            .collect();
        let no_updates = BTreeMap::new();
        let updates = edit.updates.get(name).unwrap_or(&no_updates);
        if ops.is_empty() && updates.is_empty() {
            #[cfg(unix)]
            std::os::unix::fs::symlink(fs::canonicalize(&src)?, &dst)?;
            #[cfg(not(unix))]
            fs::hard_link(&src, &dst).or_else(|_| fs::copy(&src, &dst).map(|_| ()))?;
        } else {
            let mut deltas = stream_edit_tensors(&src, &dst, &ops, updates)?;
            for d in &mut deltas {
                d.file = name.clone();
            }
            tensor_deltas.extend(deltas);
        }
        let check = verify_schema_integrity(&src, &dst)?;
        total_tensors += check.total_tensors;
        mismatched_keys.extend(check.mismatched_keys);
        nan_inf_tensors.extend(check.nan_inf_tensors.iter().map(|t| format!("{name}: {t}")));
    }

    for op in &edit.ops {
        let Some((query, key)) = decode_pointer(op)? else {
            continue;
        };
        let WeightEditOp::AddPointer {
            dim, hidden, gate, ..
        } = op
        else {
            continue;
        };
        let name = TargetFile::Pointer.filename();
        let tensors: Vec<(&str, Vec<usize>, &[f32])> = vec![
            ("gate", vec![1], std::slice::from_ref(gate)),
            ("key.weight", vec![*dim, *hidden], &key),
            ("query.weight", vec![*dim, *hidden], &query),
        ];
        write_f32_safetensors(&out_dir.join(name), &tensors)?;
        total_tensors += tensors.len();
        for (tensor, _, values) in &tensors {
            let l2: f64 = values.iter().map(|v| (*v as f64) * (*v as f64)).sum();
            let abs_sum: f64 = values.iter().map(|v| v.abs() as f64).sum();
            tensor_deltas.push(TensorDeltaStat {
                file: name.to_string(),
                tensor: tensor.to_string(),
                dtype: "F32".to_string(),
                total_elements: values.len(),
                changed_elements: values.iter().filter(|v| **v != 0.0).count(),
                max_abs_diff: values.iter().fold(0.0f32, |m, v| m.max(v.abs())),
                mean_abs_diff: (abs_sum / values.len().max(1) as f64) as f32,
                l2_norm_diff: l2.sqrt(),
            });
        }
        tracing::info!(dim, hidden, gate, "wsp: wrote new {name}");
    }

    Ok(SchemaCheckResult {
        passed: mismatched_keys.is_empty() && nan_inf_tensors.is_empty(),
        total_tensors,
        mismatched_keys,
        nan_inf_tensors,
        tensor_deltas,
    })
}

/// Stream-write a new `.safetensors` file tensor-by-tensor from mmap, editing only targeted tensors
/// in-memory (peak extra RAM = size of 1 tensor!) and preserving exact keys, shapes, dtypes, and `__metadata__`.
/// Returns post-dtype-conversion delta statistics for every edited tensor.
pub fn stream_edit_safetensors(
    src_path: &Path,
    dst_path: &Path,
    ops: &[&WeightEditOp],
) -> Result<Vec<TensorDeltaStat>> {
    stream_edit_tensors(src_path, dst_path, ops, &BTreeMap::new())
}

/// [`stream_edit_safetensors`] that first replaces the tensors named in `updates` (F32 values,
/// converted to each tensor's own dtype), then applies `ops`. Returns post-dtype-conversion delta
/// statistics for every tensor it rewrote.
pub fn stream_edit_tensors(
    src_path: &Path,
    dst_path: &Path,
    ops: &[&WeightEditOp],
    updates: &BTreeMap<String, Vec<f32>>,
) -> Result<Vec<TensorDeltaStat>> {
    let file = File::open(src_path)?;
    let mmap = unsafe { Mmap::map(&file)? };
    let st = SafeTensors::deserialize(&mmap)?;

    // Parse original header to preserve __metadata__
    let header_len = u64::from_le_bytes(mmap[0..8].try_into()?) as usize;
    let header_json: serde_json::Value = serde_json::from_slice(&mmap[8..8 + header_len])?;
    let metadata = header_json.get("__metadata__").cloned();

    let mut names: Vec<String> = st.names().into_iter().map(|s| s.to_string()).collect();
    names.sort();
    for op in ops {
        let tensor = op_tensor_name(op).context("operation has no target tensor")?;
        anyhow::ensure!(
            names.iter().any(|n| n == tensor),
            "unknown tensor '{tensor}' in {}",
            src_path.display()
        );
    }
    for tensor in updates.keys() {
        anyhow::ensure!(
            names.iter().any(|n| n == tensor),
            "unknown tensor '{tensor}' in {}",
            src_path.display()
        );
    }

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
            "dtype": dtype_to_str(view.dtype())?,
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

    let mut deltas = Vec::new();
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

            let update = updates.get(name);
            if matching_ops.is_empty() && update.is_none() {
                writer.write_all(view.data())?;
            } else {
                let orig_raw = view.data();
                let orig_f32 = decode_to_f32(dtype, orig_raw)?;
                let mut f32_buf = match update {
                    Some(values) => {
                        let expected: usize = shape.iter().product();
                        anyhow::ensure!(
                            values.len() == expected,
                            "{} values for tensor '{name}' of {expected}",
                            values.len()
                        );
                        values.clone()
                    }
                    None => orig_f32.clone(),
                };
                for op in matching_ops {
                    apply_op_f32(&mut f32_buf, shape, op)?;
                }
                let encoded = encode_from_f32(dtype, &f32_buf)?;
                // Check the stored values: a finite F32 can overflow to Inf in BF16 or F16.
                let (nan, inf) = count_non_finite(*dtype, &encoded);
                anyhow::ensure!(
                    nan + inf == 0,
                    "NaN/Inf produced in tensor '{name}' during the edit (nan={nan}, inf={inf} \
                     after conversion to {dtype:?})"
                );
                anyhow::ensure!(
                    encoded.len() == *nbytes,
                    "encoded byte length mismatch for {name}: {} != {nbytes}",
                    encoded.len()
                );
                // Compute real post-rounding delta stats by decoding the stored bytes.
                let stored_f32 = decode_to_f32(dtype, &encoded)?;
                let elem_bytes = match dtype {
                    Dtype::F32 => 4usize,
                    Dtype::BF16 | Dtype::F16 => 2usize,
                    _ => 4usize,
                };
                let mut changed_elements = 0usize;
                let mut max_abs_diff = 0.0f32;
                let mut sum_abs_diff = 0.0f64;
                let mut sum_sq_diff = 0.0f64;
                for (i, (&a, &b)) in orig_f32.iter().zip(stored_f32.iter()).enumerate() {
                    let s = i * elem_bytes;
                    if orig_raw[s..s + elem_bytes] != encoded[s..s + elem_bytes] {
                        changed_elements += 1;
                    }
                    let d = (b - a).abs();
                    if d > max_abs_diff {
                        max_abs_diff = d;
                    }
                    sum_abs_diff += d as f64;
                    sum_sq_diff += (d as f64) * (d as f64);
                }
                let total_elements = orig_f32.len();
                let mean_abs_diff = if total_elements > 0 {
                    (sum_abs_diff / total_elements as f64) as f32
                } else {
                    0.0
                };
                deltas.push(TensorDeltaStat {
                    file: src_path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("")
                        .to_string(),
                    tensor: name.clone(),
                    dtype: dtype_to_str(*dtype)?.to_string(),
                    total_elements,
                    changed_elements,
                    max_abs_diff,
                    mean_abs_diff,
                    l2_norm_diff: sum_sq_diff.sqrt(),
                });
                writer.write_all(&encoded)?;
            }
        }
        writer.flush()?;
        writer.get_ref().sync_all()?;
    }

    fs::rename(&tmp_path, dst_path)?;
    Ok(deltas)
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
        WeightEditOp::TemperatureSet { .. } | WeightEditOp::AddPointer { .. } => None,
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
                anyhow::ensure!(r < shape[0], "RowScale row {r} of {}", shape[0]);
                for v in &mut buf[r * cols..(r + 1) * cols] {
                    *v *= *factor;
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
            let (r0, r1) = (*row_start, *row_end);
            anyhow::ensure!(
                r0 < r1 && r1 <= rows,
                "RowNormalize rows {r0}..{r1} of {rows}"
            );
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
            use rayon::prelude::*;
            buf.par_chunks_mut(cols).enumerate().for_each(|(i, row)| {
                let ui = &u[i * r..(i + 1) * r];
                for (j, w) in row.iter_mut().enumerate() {
                    let vj = &v[j * r..(j + 1) * r];
                    let dot: f32 = ui.iter().zip(vj).map(|(a, b)| a * b).sum();
                    *w += (*scale) * dot;
                }
            });
        }
        WeightEditOp::PruneMagnitude { threshold, .. } => {
            let th = threshold.abs();
            for v in buf.iter_mut() {
                if v.abs() < th {
                    *v = 0.0;
                }
            }
        }
        WeightEditOp::TemperatureSet { .. } | WeightEditOp::AddPointer { .. } => {}
    }
    Ok(())
}

/// Write a new F32 safetensors file with tensors in the given (sorted) order.
fn write_f32_safetensors(path: &Path, tensors: &[(&str, Vec<usize>, &[f32])]) -> Result<()> {
    let mut header = serde_json::Map::new();
    let mut offset = 0usize;
    for (name, shape, values) in tensors {
        let n: usize = shape.iter().product();
        anyhow::ensure!(n == values.len(), "tensor {name} has the wrong length");
        header.insert(
            name.to_string(),
            serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [offset, offset + 4 * n]}),
        );
        offset += 4 * n;
    }
    let mut header_bytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
    while header_bytes.len() % 8 != 0 {
        header_bytes.push(b' ');
    }
    let mut w = BufWriter::new(File::create(path)?);
    w.write_all(&(header_bytes.len() as u64).to_le_bytes())?;
    w.write_all(&header_bytes)?;
    for (_, _, values) in tensors {
        for v in values.iter() {
            w.write_all(&v.to_le_bytes())?;
        }
    }
    w.flush()?;
    Ok(())
}

pub(crate) fn decode_to_f32(dtype: &Dtype, raw: &[u8]) -> Result<Vec<f32>> {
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
        other => anyhow::bail!("unsupported tensor dtype for an edit: {other:?}"),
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

fn dtype_to_str(d: Dtype) -> Result<&'static str> {
    Ok(match d {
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
        other => anyhow::bail!("unsupported tensor dtype {other:?}"),
    })
}

/// Count NaN and Inf in raw little-endian tensor data, on all cores.
fn count_non_finite(dtype: Dtype, raw: &[u8]) -> (usize, usize) {
    /// `exponent` selects the bits that are all set only in NaN and Inf.
    fn count<const N: usize>(
        raw: &[u8],
        to_bits: impl Fn([u8; N]) -> u64 + Sync,
        exponent: u64,
        mantissa: u64,
    ) -> (usize, usize) {
        raw.par_chunks(N << 18)
            .map(|chunk| {
                let (mut non_finite, mut nan) = (0usize, 0usize);
                for bytes in chunk.chunks_exact(N) {
                    let bits = to_bits(bytes.try_into().expect("chunk has N bytes"));
                    let special = bits & exponent == exponent;
                    non_finite += usize::from(special);
                    nan += usize::from(special && bits & mantissa != 0);
                }
                (nan, non_finite - nan)
            })
            .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1))
    }
    let u16_bits = |b: [u8; 2]| u64::from(u16::from_le_bytes(b));
    match dtype {
        Dtype::F64 => count::<8>(raw, u64::from_le_bytes, 0x7FF << 52, (1 << 52) - 1),
        Dtype::F32 => {
            let bits = |b: [u8; 4]| u64::from(u32::from_le_bytes(b));
            count::<4>(raw, bits, 0xFF << 23, (1 << 23) - 1)
        }
        Dtype::BF16 => count::<2>(raw, u16_bits, 0xFF << 7, (1 << 7) - 1),
        Dtype::F16 => count::<2>(raw, u16_bits, 0x1F << 10, (1 << 10) - 1),
        _ => (0, 0),
    }
}

fn non_finite_tensors(st: &SafeTensors<'_>) -> Result<Vec<String>> {
    let mut names = st.names();
    names.sort();
    let mut bad = Vec::new();
    for name in names {
        let view = st.tensor(name)?;
        let (nan, inf) = count_non_finite(view.dtype(), view.data());
        if nan + inf > 0 {
            bad.push(format!("{name}: nan={nan}, inf={inf}"));
        }
    }
    Ok(bad)
}

/// Verify schema integrity (tensor keys, shapes, dtypes) and scan every value for NaN/Inf,
/// whatever the file size.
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

    let nan_inf = non_finite_tensors(&st2)?;
    Ok(SchemaCheckResult {
        passed: mismatched.is_empty() && nan_inf.is_empty(),
        total_tensors: keys2.len(),
        mismatched_keys: mismatched,
        nan_inf_tensors: nan_inf,
        tensor_deltas: Vec::new(),
    })
}

/// Full NaN/Inf scan of a safetensors file via mmap.
pub fn verify_no_nan_inf(path: &Path) -> Result<Vec<String>> {
    let f = File::open(path)?;
    let m = unsafe { Mmap::map(&f)? };
    let st = SafeTensors::deserialize(&m)?;
    non_finite_tensors(&st)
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
        let deltas = stream_edit_safetensors(&src_m, &dst_m, &[&op_aff, &op_sc]).unwrap();
        assert_eq!(deltas.len(), 2);
        assert!(deltas.iter().all(|d| d.changed_elements > 0));
        let check_m = verify_schema_integrity(&src_m, &dst_m).unwrap();
        assert!(check_m.passed);
        assert_eq!(check_m.total_tensors, 2);

        // 3. Test BF16 rounding no-op detection: a tiny scale (1.0001) rounds back to identical BF16 bits
        let dst_noop = dir.path().join("model_noop.safetensors");
        let tiny_op = WeightEditOp::Scale {
            target_file: TargetFile::Model,
            tensor: "visual.merger.linear_fc2.weight".into(),
            factor: 1.0001,
        };
        let noop_deltas = stream_edit_safetensors(&src_m, &dst_noop, &[&tiny_op]).unwrap();
        assert_eq!(noop_deltas.len(), 1);
        assert_eq!(noop_deltas[0].changed_elements, 0);
    }
}
