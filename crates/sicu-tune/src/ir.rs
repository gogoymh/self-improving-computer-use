use serde::{Deserialize, Serialize};

pub const RECIPE_SCHEMA: &str = "wsp-edit-ir/1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TargetFile {
    Model,
    Readout,
    Pointer,
}

impl TargetFile {
    pub fn filename(self) -> &'static str {
        match self {
            TargetFile::Model => "model.safetensors",
            TargetFile::Readout => "readout.safetensors",
            TargetFile::Pointer => "pointer.safetensors",
        }
    }
}

/// Declarative Weight-Edit IR operations executed by the Rust WSP engine.
/// Supports both `model.safetensors` (vision merger/projector, late-layer attention/MLP,
/// final RMSNorm) and `readout.safetensors` (geometric debiasing, channel weighting,
/// low-rank SVD contrastive/ridge deltas, and Scalpel magnitude pruning).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum WeightEditOp {
    /// Multiply all elements of `tensor` by `factor`.
    Scale {
        target_file: TargetFile,
        tensor: String,
        factor: f32,
    },
    /// Multiply selected rows of a 2D tensor by `factor`.
    RowScale {
        target_file: TargetFile,
        tensor: String,
        row_indices: Vec<usize>,
        factor: f32,
    },
    /// Geometric row debiasing on `[row_start..row_end)` of a 2D tensor `[rows, cols]`:
    /// 1) Optionally subtract `center_alpha * mean_row` (removes shared common-mode drift).
    /// 2) Optionally blend each row's L2 norm toward the group mean norm by `norm_alpha`.
    RowNormalize {
        target_file: TargetFile,
        tensor: String,
        row_start: usize,
        row_end: usize,
        norm_alpha: f32,
        center_alpha: f32,
    },
    /// Multiply each column `j` of a 2D tensor `[rows, cols]` by `scales[j]`
    /// (enables option-index-invariant Scalpel channel pruning & discriminative weighting).
    ColumnScale {
        target_file: TargetFile,
        tensor: String,
        scales: Vec<f32>,
    },
    /// Element-wise affine transform `w[i] = w[i] * scale[i] + shift[i]` on a 1D tensor
    /// (e.g., Qwen3.5 `RmsNorm1Plus` `language_model.norm.weight` or `visual.merger.norm.weight`).
    VectorAffine {
        target_file: TargetFile,
        tensor: String,
        scale: Vec<f32>,
        shift: Vec<f32>,
    },
    /// Add a rank-r low-rank delta `scale * (u @ v^T)` to a 2D tensor `[rows, cols]`.
    /// `u` is flattened `[rows * rank]`, `v` is flattened `[cols * rank]`.
    LowRankDelta {
        target_file: TargetFile,
        tensor: String,
        rank: usize,
        scale: f32,
        u: Vec<f32>,
        v: Vec<f32>,
    },
    /// Zero out elements with `|w| < threshold` (Scalpel magnitude pruning).
    PruneMagnitude {
        target_file: TargetFile,
        tensor: String,
        threshold: f32,
    },
    /// Update `temperature` in `decision_config.json`.
    TemperatureSet { temperature: f32 },
    /// Create `pointer.safetensors` for a base that has none. Each option gets the extra logit
    /// `gate / sqrt(dim) * (query h) . (key o_i)`, where `h` is the last hidden state and `o_i` the
    /// hidden state at option i's last token. `query` and `key` are `[dim, hidden]` row-major,
    /// stored as little-endian BF16 bytes in standard base64. `model.safetensors` and
    /// `readout.safetensors` stay byte-identical.
    AddPointer {
        dim: usize,
        hidden: usize,
        gate: f32,
        query_bf16_b64: String,
        key_bf16_b64: String,
    },
}

/// Reproducible declarative Weight-Edit IR recipe.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WeightEditRecipe {
    pub schema_version: String,
    pub recipe_id: String,
    pub base_model: String,
    pub description: String,
    pub agent_backend: String,
    pub ops: Vec<WeightEditOp>,
}

impl WeightEditRecipe {
    pub fn new(
        recipe_id: impl Into<String>,
        base_model: impl Into<String>,
        description: impl Into<String>,
        agent_backend: impl Into<String>,
        ops: Vec<WeightEditOp>,
    ) -> Self {
        Self {
            schema_version: RECIPE_SCHEMA.to_string(),
            recipe_id: recipe_id.into(),
            base_model: base_model.into(),
            description: description.into(),
            agent_backend: agent_backend.into(),
            ops,
        }
    }
}
