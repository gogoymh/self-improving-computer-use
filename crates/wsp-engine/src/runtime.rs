use crate::config::{DecisionConfig, ModelConfig};
use crate::image_prep::{preprocess_image, ImageProfile};
use crate::model::Qwen35DecisionModel;
use anyhow::{Context, Result};
use candle_core::{DType, Device, Tensor};
use image::DynamicImage;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::time::Instant;
use tokenizers::Tokenizer;
use wsp_core::memory::MemoryTracker;
use wsp_core::prompt::{
    format_chat_prompt, option_char_spans, state_end_char, DecisionQuestion, PromptConfig,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceChoice {
    Cpu,
    Metal,
    Cuda,
    Auto,
}

impl DeviceChoice {
    pub fn from_str_name(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "cpu" => Self::Cpu,
            "metal" | "mps" => Self::Metal,
            "cuda" => Self::Cuda,
            _ => Self::Auto,
        }
    }

    pub fn resolve(self) -> Result<(Device, DType, &'static str)> {
        match self {
            DeviceChoice::Cpu => Ok((Device::Cpu, DType::F32, "cpu")),
            DeviceChoice::Metal => {
                #[cfg(feature = "metal")]
                {
                    let dev = Device::new_metal(0)?;
                    return Ok((dev, DType::BF16, "metal"));
                }
                #[cfg(not(feature = "metal"))]
                anyhow::bail!("metal feature not enabled; rebuild with --features metal")
            }
            DeviceChoice::Cuda => {
                #[cfg(feature = "cuda")]
                {
                    let dev = Device::new_cuda(0)?;
                    return Ok((dev, DType::BF16, "cuda"));
                }
                #[cfg(not(feature = "cuda"))]
                anyhow::bail!("cuda feature not enabled; rebuild with --features cuda")
            }
            DeviceChoice::Auto => {
                #[cfg(feature = "metal")]
                if let Ok(dev) = Device::new_metal(0) {
                    return Ok((dev, DType::BF16, "metal"));
                }
                #[cfg(feature = "cuda")]
                if let Ok(dev) = Device::new_cuda(0) {
                    return Ok((dev, DType::BF16, "cuda"));
                }
                Ok((Device::Cpu, DType::F32, "cpu"))
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct EngineOptions {
    pub device: DeviceChoice,
    pub image_profile: ImageProfile,
    pub load_vision: bool,
}

impl Default for EngineOptions {
    fn default() -> Self {
        Self {
            device: DeviceChoice::Auto,
            image_profile: ImageProfile::FastCpu,
            load_vision: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct DecisionOutput {
    pub best_index: usize,
    pub best_key: String,
    pub probabilities: Vec<f32>,
    pub logits: Vec<f32>,
    pub latency_ms: f64,
    pub input_tokens: usize,
    /// Optional last-token hidden state `[hidden_size]` (F32) for WSP probing.
    pub last_hidden: Option<Vec<f32>>,
}

pub struct DecisionEngine {
    pub model_dir: PathBuf,
    pub model_name: String,
    pub checkpoint_sha256: String,
    pub device_name: String,
    pub decision_cfg: DecisionConfig,
    pub model: Qwen35DecisionModel,
    pub tokenizer: Tokenizer,
    pub image_profile: ImageProfile,
    pub memory: MemoryTracker,
}

impl DecisionEngine {
    pub fn load(model_dir: impl AsRef<Path>, opts: EngineOptions) -> Result<Self> {
        let dir = model_dir.as_ref().to_path_buf();
        let memory = MemoryTracker::new();
        let (device, dtype, device_name) = opts.device.resolve()?;
        let model_cfg = ModelConfig::from_dir(&dir)?;
        let decision_cfg = DecisionConfig::from_dir(&dir)?;
        let tok_path = dir.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tok_path)
            .map_err(|e| anyhow::anyhow!("failed to load tokenizer {}: {e}", tok_path.display()))?;

        let checkpoint_sha256 = hash_file_head(&dir.join("model.safetensors"))?;
        let model_name = dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("unknown")
            .to_string();

        let model = Qwen35DecisionModel::load(&dir, model_cfg, &device, dtype, opts.load_vision)?;
        memory.sample();

        Ok(Self {
            model_dir: dir,
            model_name,
            checkpoint_sha256,
            device_name: device_name.to_string(),
            decision_cfg,
            model,
            tokenizer,
            image_profile: opts.image_profile,
            memory,
        })
    }

    /// Run a single-forward-pass decision over `question` with an optional screenshot `image`.
    pub fn decide(
        &self,
        question: &DecisionQuestion,
        image: Option<&DynamicImage>,
        capture_hidden: bool,
    ) -> Result<DecisionOutput> {
        let start = Instant::now();
        let num_options = question.options.len();
        anyhow::ensure!(
            num_options >= 1 && num_options <= self.decision_cfg.codes.len(),
            "invalid option count: {num_options}"
        );

        let use_image = image.is_some() && self.model.vision.is_some();
        let prompt = format_chat_prompt(
            question,
            &self.decision_cfg.codes,
            &PromptConfig {
                num_images: if use_image { 1 } else { 0 },
            },
        )?;

        // Preprocess image & compute vision embeddings if present
        let (vision_embeds, grid_merged_hw) =
            if let (Some(img), Some(vis)) = (image, self.model.vision.as_ref()) {
                let vc = self.model.cfg.vision_config.as_ref().unwrap();
                let prep = preprocess_image(
                    img,
                    vc.patch_size,
                    vc.temporal_patch_size,
                    vc.spatial_merge_size,
                    self.image_profile,
                    &self.model.device,
                )?;
                let feats = vis.forward(&prep.pixel_values, prep.grid_thw)?;
                let mh = prep.grid_thw.1 / vc.spatial_merge_size;
                let mw = prep.grid_thw.2 / vc.spatial_merge_size;
                (Some(feats), Some((mh, mw)))
            } else {
                (None, None)
            };

        // Tokenize prompt with character offsets
        let enc = self
            .tokenizer
            .encode(prompt.as_str(), false)
            .map_err(|e| anyhow::anyhow!("tokenizer encode failed: {e}"))?;
        let raw_ids = enc.get_ids();
        let raw_offsets = enc.get_offsets();

        // Compute state_end_char for prefix_bidir and option_char_spans for PointerReadout
        let state_end = state_end_char(&prompt, &question.state);
        let opt_spans = option_char_spans(&prompt, question, &self.decision_cfg.codes);

        // Expand <|image_pad|> into mh * mw tokens and build 3D MRoPE positions
        let image_tok = self.model.cfg.image_token_id;
        let mut expanded_ids: Vec<u32> = Vec::with_capacity(raw_ids.len() + 512);
        let mut positions_3d: Vec<[u32; 3]> = Vec::with_capacity(raw_ids.len() + 512);
        let mut expanded_state_len: Option<usize> = None;
        let mut option_last_tok: Vec<Option<usize>> = vec![None; num_options];

        let mut cur_pos = 0u32;
        for (idx, &tok) in raw_ids.iter().enumerate() {
            let (c_start, c_end) = raw_offsets[idx];
            if let Some(se) = state_end {
                if expanded_state_len.is_none() && c_end > se {
                    expanded_state_len = Some(expanded_ids.len());
                }
            }

            if tok == image_tok {
                if let Some((mh, mw)) = grid_merged_hw {
                    let base = cur_pos;
                    for h in 0..mh {
                        for w in 0..mw {
                            expanded_ids.push(image_tok);
                            positions_3d.push([base, base + h as u32, base + w as u32]);
                        }
                    }
                    cur_pos = base + (mh.max(mw) as u32);
                    continue;
                }
            }

            let new_tok_idx = expanded_ids.len();
            expanded_ids.push(tok);
            positions_3d.push([cur_pos, cur_pos, cur_pos]);
            cur_pos += 1;

            // Track last token index for each option span (for VLX-Decide PointerReadout)
            for (opt_i, &(os, oe)) in opt_spans.iter().enumerate() {
                if oe > os && c_start >= os && c_end <= oe {
                    option_last_tok[opt_i] = Some(new_tok_idx);
                }
            }
        }

        let seq_len = expanded_ids.len();
        let hidden = self.model.forward_hidden(
            &expanded_ids,
            vision_embeds.as_ref(),
            &positions_3d,
            self.decision_cfg.attention_mode,
            expanded_state_len,
        )?; // [1, L, D]

        // Last token hidden state [D] in F32
        let last_h = hidden
            .narrow(1, seq_len - 1, 1)?
            .squeeze(0)?
            .squeeze(0)?
            .to_dtype(DType::F32)?;

        // Code readout logits: [255] -> slice to [num_options]
        let readout_sub = self.model.readout.narrow(0, 0, num_options)?;
        let mut logits = last_h.unsqueeze(0)?.matmul(&readout_sub.t()?)?.squeeze(0)?;

        // Optional PointerReadout (omlab/VLX-Decide-1.0-2B)
        if let Some(ptr) = &self.model.pointer {
            let h2d = hidden.squeeze(0)?.to_dtype(DType::F32)?; // [L, D]
            let d = h2d.dim(1)?;
            let mut opt_rows: Vec<Tensor> = Vec::with_capacity(num_options);
            for opt_tok in &option_last_tok {
                if let Some(pos) = opt_tok {
                    opt_rows.push(h2d.narrow(0, *pos, 1)?);
                } else {
                    opt_rows.push(Tensor::zeros((1, d), DType::F32, &self.model.device)?);
                }
            }
            let refs: Vec<&Tensor> = opt_rows.iter().collect();
            let opt_mat = Tensor::cat(&refs, 0)?; // [K, D]
            let ptr_scores = ptr.score(&last_h, &opt_mat)?;
            logits = (logits + ptr_scores)?;
        }

        let temp = self.decision_cfg.temperature.max(1e-6) as f64;
        let scaled = (logits / temp)?;
        let logits_vec = scaled.to_device(&Device::Cpu)?.to_vec1::<f32>()?;

        // NaN / Inf guard
        for (i, &v) in logits_vec.iter().enumerate() {
            if !v.is_finite() {
                anyhow::bail!("non-finite logit detected at option {i}: {v}");
            }
        }

        // Numerically stable softmax
        let max_l = logits_vec.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = logits_vec.iter().map(|&v| (v - max_l).exp()).collect();
        let sum_e: f32 = exps.iter().sum();
        let probs: Vec<f32> = exps.iter().map(|&e| e / sum_e).collect();

        let mut best_index = 0usize;
        for i in 1..probs.len() {
            if probs[i] > probs[best_index] {
                best_index = i;
            }
        }

        let last_hidden = if capture_hidden {
            Some(last_h.to_device(&Device::Cpu)?.to_vec1::<f32>()?)
        } else {
            None
        };

        self.memory.sample();
        let latency_ms = start.elapsed().as_secs_f64() * 1000.0;

        Ok(DecisionOutput {
            best_index,
            best_key: question.options[best_index].0.clone(),
            probabilities: probs,
            logits: logits_vec,
            latency_ms,
            input_tokens: seq_len,
            last_hidden,
        })
    }
}

/// Fast content fingerprint (SHA-256 of first 4MB + file size) for checkpoint identification.
pub fn hash_file_head(path: &Path) -> Result<String> {
    use std::io::Read;
    let meta =
        std::fs::metadata(path).with_context(|| format!("failed to stat {}", path.display()))?;
    let mut f = std::fs::File::open(path)?;
    let mut buf = vec![0u8; (4 * 1024 * 1024).min(meta.len() as usize)];
    f.read_exact(&mut buf)?;
    let mut hasher = Sha256::new();
    hasher.update(meta.len().to_le_bytes());
    hasher.update(&buf);
    Ok(hex::encode(hasher.finalize()))
}
