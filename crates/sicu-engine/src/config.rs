use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttentionMode {
    Causal,
    NoncausalFullAttention,
    PrefixBidir,
}

impl Default for AttentionMode {
    fn default() -> Self {
        Self::NoncausalFullAttention
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ModelConfig {
    #[serde(default = "default_model_type")]
    pub model_type: String,
    #[serde(default = "default_image_token_id")]
    pub image_token_id: u32,
    #[serde(default = "default_vision_start_token_id")]
    pub vision_start_token_id: u32,
    #[serde(default = "default_vision_end_token_id")]
    pub vision_end_token_id: u32,
    pub text_config: TextConfig,
    pub vision_config: Option<VisionConfig>,
}

fn default_model_type() -> String {
    "qwen3_5".to_string()
}
fn default_image_token_id() -> u32 {
    248056
}
fn default_vision_start_token_id() -> u32 {
    248053
}
fn default_vision_end_token_id() -> u32 {
    248054
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct RopeParameters {
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default = "default_partial_rotary")]
    pub partial_rotary_factor: f64,
    #[serde(default = "default_mrope_interleaved")]
    pub mrope_interleaved: bool,
    #[serde(default = "default_mrope_section")]
    pub mrope_section: Vec<usize>,
}

fn default_rope_theta() -> f64 {
    10_000_000.0
}
fn default_partial_rotary() -> f64 {
    0.25
}
fn default_mrope_interleaved() -> bool {
    true
}
fn default_mrope_section() -> Vec<usize> {
    vec![11, 11, 10]
}

impl Default for RopeParameters {
    fn default() -> Self {
        Self {
            rope_theta: default_rope_theta(),
            partial_rotary_factor: default_partial_rotary(),
            mrope_interleaved: default_mrope_interleaved(),
            mrope_section: default_mrope_section(),
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TextConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    #[serde(default = "default_head_dim")]
    pub head_dim: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    pub vocab_size: usize,
    #[serde(default)]
    pub layer_types: Vec<String>,
    #[serde(default = "default_linear_conv_kernel")]
    pub linear_conv_kernel_dim: usize,
    #[serde(default = "default_linear_head_dim")]
    pub linear_key_head_dim: usize,
    #[serde(default = "default_linear_num_heads")]
    pub linear_num_key_heads: usize,
    #[serde(default = "default_linear_head_dim")]
    pub linear_value_head_dim: usize,
    #[serde(default = "default_linear_num_heads")]
    pub linear_num_value_heads: usize,
    #[serde(default = "default_partial_rotary")]
    pub partial_rotary_factor: f64,
    #[serde(default)]
    pub rope_parameters: RopeParameters,
    #[serde(default = "default_true")]
    pub attn_output_gate: bool,
}

fn default_head_dim() -> usize {
    256
}
fn default_rms_norm_eps() -> f64 {
    1e-6
}
fn default_linear_conv_kernel() -> usize {
    4
}
fn default_linear_head_dim() -> usize {
    128
}
fn default_linear_num_heads() -> usize {
    16
}
fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct VisionConfig {
    pub depth: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub out_hidden_size: usize,
    #[serde(default = "default_patch_size")]
    pub patch_size: usize,
    #[serde(default = "default_spatial_merge_size")]
    pub spatial_merge_size: usize,
    #[serde(default = "default_temporal_patch_size")]
    pub temporal_patch_size: usize,
    #[serde(default = "default_num_pos_emb")]
    pub num_position_embeddings: usize,
    #[serde(default = "default_in_channels")]
    pub in_channels: usize,
}

fn default_patch_size() -> usize {
    16
}
fn default_spatial_merge_size() -> usize {
    2
}
fn default_temporal_patch_size() -> usize {
    2
}
fn default_num_pos_emb() -> usize {
    2304
}
fn default_in_channels() -> usize {
    3
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct DecisionConfig {
    pub format_version: u32,
    pub format_id: String,
    pub codes: Vec<String>,
    pub token_ids: Vec<u32>,
    #[serde(default = "default_temperature")]
    pub temperature: f32,
    #[serde(default)]
    pub attention_mode: AttentionMode,
    #[serde(default = "default_pooling")]
    pub pooling: String,
    #[serde(default)]
    pub arch: Option<String>,
    #[serde(default)]
    pub pointer_pool: Option<String>,
    #[serde(default)]
    pub pointer_dim: Option<usize>,
    #[serde(default)]
    pub base_model: Option<String>,
}

fn default_temperature() -> f32 {
    1.0
}
fn default_pooling() -> String {
    "last".to_string()
}

impl DecisionConfig {
    pub fn is_pointer(&self) -> bool {
        self.arch.as_deref() == Some("pointer")
    }
}

impl ModelConfig {
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("failed to read {}", path.display()))?;
        let cfg: Self = serde_json::from_str(&text)
            .with_context(|| format!("failed to parse {}", path.display()))?;
        Ok(cfg)
    }
}

impl DecisionConfig {
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let path = dir.join("decision_config.json");
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("failed to read {}", path.display()))?;
        let cfg: Self = serde_json::from_str(&text)
            .with_context(|| format!("failed to parse {}", path.display()))?;
        Ok(cfg)
    }
}
