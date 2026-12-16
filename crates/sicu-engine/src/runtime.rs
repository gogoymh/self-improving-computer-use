use crate::cache::{image_key, prefix_key, CacheStats, ScreenCache, VisionFeatures};
use crate::config::{AttentionMode, DecisionConfig, ModelConfig};
use crate::fingerprint::checkpoint_fingerprint;
use crate::image_prep::{preprocess_image, ImageProfile};
use crate::model::Qwen35DecisionModel;
use crate::safe_text::SafeTokenizer;
use anyhow::Result;
use candle_core::{DType, Device, Tensor};
use image::DynamicImage;
use sicu_core::memory::MemoryTracker;
use sicu_core::prompt::{render_chat_prompt, DecisionQuestion, PromptConfig};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceChoice {
    Cpu,
    Metal,
    Cuda,
    Auto,
}

impl DeviceChoice {
    /// Parse a device name. An unknown name is an error: silently falling back to `auto` would
    /// report results under a device nobody asked for.
    pub fn from_str_name(s: &str) -> Result<Self> {
        Ok(match s.trim().to_ascii_lowercase().as_str() {
            "cpu" => Self::Cpu,
            "metal" | "mps" => Self::Metal,
            "cuda" => Self::Cuda,
            "auto" => Self::Auto,
            _ => anyhow::bail!("unknown device '{s}' (expected auto, cpu, metal or cuda)"),
        })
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
    /// Optional last-token input of the last layer's MLP block `[hidden_size]` (F32): the feature
    /// that fine-tuning trains the decision tail on.
    pub tail_input: Option<Vec<f32>>,
}

/// How a decision runs through the backbone. All paths give the same result up to rounding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ForwardPath {
    /// Reuse what earlier questions about the same screen computed.
    Cached,
    /// One pass over the whole prompt, nothing reused; `original` runs the layers as they were before the fused scan.
    Whole { original: bool },
}

pub struct DecisionEngine {
    pub model_dir: PathBuf,
    pub model_name: String,
    fingerprint: OnceLock<String>,
    pub device_name: String,
    pub decision_cfg: DecisionConfig,
    pub model: Qwen35DecisionModel,
    pub tokenizer: SafeTokenizer,
    pub image_profile: ImageProfile,
    pub memory: MemoryTracker,
    cache: ScreenCache,
}

impl DecisionEngine {
    pub fn load(model_dir: impl AsRef<Path>, opts: EngineOptions) -> Result<Self> {
        let dir = model_dir.as_ref().to_path_buf();
        let memory = MemoryTracker::new();
        let (device, dtype, device_name) = opts.device.resolve()?;
        let model_cfg = ModelConfig::from_dir(&dir)?;
        let decision_cfg = DecisionConfig::from_dir(&dir)?;
        let tokenizer = SafeTokenizer::from_file(&dir.join("tokenizer.json"))?;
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
            fingerprint: OnceLock::new(),
            device_name: device_name.to_string(),
            decision_cfg,
            model,
            tokenizer,
            image_profile: opts.image_profile,
            memory,
            cache: ScreenCache::default(),
        })
    }

    /// Full-content fingerprint of the checkpoint. Hashing 4.4 GB takes seconds, so it is computed
    /// on first use and kept.
    pub fn checkpoint_sha256(&self) -> Result<String> {
        if let Some(f) = self.fingerprint.get() {
            return Ok(f.clone());
        }
        let f = checkpoint_fingerprint(&self.model_dir)?;
        Ok(self.fingerprint.get_or_init(|| f).clone())
    }

    pub fn cache_stats(&self) -> CacheStats {
        self.cache.stats()
    }

    pub fn clear_caches(&self) {
        self.cache.clear();
    }

    /// Decide `question` about an optional screenshot without generating any token.
    ///
    /// Vision features and the layer states of the screen are cached, so further questions about
    /// the same screen only pay for their own tokens.
    pub fn decide(
        &self,
        question: &DecisionQuestion,
        image: Option<&DynamicImage>,
        capture_hidden: bool,
    ) -> Result<DecisionOutput> {
        self.run(question, image, capture_hidden, ForwardPath::Cached)
    }

    /// The same decision in one pass without any cache.
    pub fn decide_uncached(
        &self,
        question: &DecisionQuestion,
        image: Option<&DynamicImage>,
    ) -> Result<DecisionOutput> {
        let path = ForwardPath::Whole { original: false };
        self.run(question, image, false, path)
    }

    /// The original implementation: no cache and the single-threaded scan. Only for measuring.
    pub fn decide_reference(
        &self,
        question: &DecisionQuestion,
        image: Option<&DynamicImage>,
    ) -> Result<DecisionOutput> {
        let path = ForwardPath::Whole { original: true };
        self.run(question, image, false, path)
    }

    fn vision_features(
        &self,
        image: &DynamicImage,
        use_cache: bool,
        original: bool,
    ) -> Result<Option<VisionFeatures>> {
        let (Some(vision), Some(vc)) = (&self.model.vision, &self.model.cfg.vision_config) else {
            return Ok(None);
        };
        anyhow::ensure!(
            image.width() > 0 && image.height() > 0,
            "the screenshot is empty"
        );
        let key = if use_cache {
            let key = image_key(image, self.image_profile.max_pixels());
            if let Some(hit) = self.cache.vision(&key) {
                return Ok(Some(hit));
            }
            key
        } else {
            Default::default()
        };
        let prep = preprocess_image(
            image,
            vc.patch_size,
            vc.temporal_patch_size,
            vc.spatial_merge_size,
            self.image_profile,
            &self.model.device,
        )?;
        let value = VisionFeatures {
            key,
            features: vision.forward(&prep.pixel_values, prep.grid_thw, !original)?,
            merged_grid: (
                prep.grid_thw.1 / vc.spatial_merge_size,
                prep.grid_thw.2 / vc.spatial_merge_size,
            ),
        };
        if use_cache {
            self.cache.put_vision(value.clone());
        }
        Ok(Some(value))
    }

    fn run(
        &self,
        question: &DecisionQuestion,
        image: Option<&DynamicImage>,
        capture_hidden: bool,
        path: ForwardPath,
    ) -> Result<DecisionOutput> {
        let start = Instant::now();
        let num_options = question.options.len();
        anyhow::ensure!(
            num_options >= 1 && num_options <= self.decision_cfg.codes.len(),
            "invalid option count: {num_options}"
        );

        let original_path = path == ForwardPath::Whole { original: true };
        let use_cache = path == ForwardPath::Cached;
        let vision = match image {
            Some(img) => self.vision_features(img, use_cache, original_path)?,
            None => None,
        };
        let prompt = render_chat_prompt(
            question,
            &self.decision_cfg.codes,
            &PromptConfig {
                num_images: vision.is_some() as usize,
            },
        )?;
        let encoded = self.tokenizer.encode_prompt(&prompt)?;

        // Expand <|image_pad|> into one token per merged patch and build 3D MRoPE positions.
        let image_tok = self.model.cfg.image_token_id;
        let mut ids: Vec<u32> = Vec::with_capacity(encoded.ids.len() + 512);
        let mut positions: Vec<[u32; 3]> = Vec::with_capacity(encoded.ids.len() + 512);
        let mut pos = 0u32;
        let mut added = 0usize; // extra tokens from the expansion; the image precedes all text
        for &tok in &encoded.ids {
            match &vision {
                Some(v) if tok == image_tok => {
                    let (mh, mw) = v.merged_grid;
                    for h in 0..mh {
                        for w in 0..mw {
                            ids.push(image_tok);
                            positions.push([pos, pos + h as u32, pos + w as u32]);
                        }
                    }
                    pos += mh.max(mw) as u32;
                    added += mh * mw - 1;
                }
                _ => {
                    ids.push(tok);
                    positions.push([pos; 3]);
                    pos += 1;
                }
            }
        }
        let seq_len = ids.len();
        let state_len = encoded.state_len + added;
        let features = vision.as_ref().map(|v| &v.features);
        let mode = self.decision_cfg.attention_mode;

        // `hidden` covers the tokens from `offset` to the end of the prompt.
        let (hidden, tail, offset) = if use_cache && mode == AttentionMode::PrefixBidir {
            let key = prefix_key(vision.as_ref().map(|v| &v.key), &ids[..state_len]);
            let prefix = match self.cache.prefix(&key) {
                Some(hit) => hit,
                None => {
                    let computed = Arc::new(self.model.forward_prefix(
                        &ids[..state_len],
                        features,
                        &positions[..state_len],
                    )?);
                    self.cache.put_prefix(key, computed.clone());
                    computed
                }
            };
            let (hidden, tail) = self.model.forward_suffix_tail(
                &prefix,
                &ids[state_len..],
                &positions[state_len..],
                capture_hidden,
            )?;
            (hidden, tail, state_len)
        } else {
            let (hidden, tail) = self.model.forward_hidden_tail(
                &ids,
                features,
                &positions,
                mode,
                Some(state_len),
                original_path,
                capture_hidden,
            )?;
            (hidden, tail, 0)
        };

        // Last token hidden state [D] in F32
        let last_h = hidden
            .narrow(1, seq_len - 1 - offset, 1)?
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
            for opt_tok in &encoded.option_last_token {
                if let Some(tok) = opt_tok {
                    opt_rows.push(h2d.narrow(0, tok + added - offset, 1)?);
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
        let tail_input = match tail {
            Some(t) => Some(
                t.narrow(1, seq_len - 1 - offset, 1)?
                    .flatten_all()?
                    .to_dtype(DType::F32)?
                    .to_device(&Device::Cpu)?
                    .to_vec1::<f32>()?,
            ),
            None => None,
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
            tail_input,
        })
    }
}
