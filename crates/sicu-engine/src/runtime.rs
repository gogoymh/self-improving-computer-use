use crate::cache::{image_key, prefix_key, CacheStats, ScreenCache, VisionFeatures};
use crate::config::{AttentionMode, DecisionConfig, ModelConfig};
use crate::fingerprint::checkpoint_fingerprint;
use crate::image_prep::{preprocess_image, ImageProfile};
use crate::model::{Layer23Probe, Qwen35DecisionModel};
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

    /// The device and weight dtype to run on, with a CPU fallback: see [`select_device`].
    pub fn resolve(self) -> Result<(Device, DType, &'static str)> {
        let s = self.select()?;
        Ok((s.device, s.dtype, s.name))
    }

    /// Probe this machine and pick a device for `self`. Logs the choice and why.
    pub fn select(self) -> Result<DeviceSelection> {
        static LOGGED: std::sync::Mutex<Vec<(DeviceChoice, &'static str, DType)>> =
            std::sync::Mutex::new(Vec::new());
        let probe = DeviceProbe::detect(self);
        let plan = select_device(self, &probe);
        let device = match plan.kind {
            DeviceKind::Cpu => Device::Cpu,
            #[cfg(all(feature = "metal", target_os = "macos"))]
            DeviceKind::Metal => Device::new_metal(0)?,
            #[cfg(feature = "cuda")]
            DeviceKind::Cuda => Device::new_cuda(0)?,
            #[allow(unreachable_patterns)]
            other => anyhow::bail!("{other:?} was selected but is not compiled in"),
        };
        let name = plan.kind.name();
        // Detects the Neural Accelerators once per process and logs which path runs.
        crate::accel::status_for(&device);
        if let Ok(mut seen) = LOGGED.lock() {
            if !seen.contains(&(self, name, plan.dtype)) {
                seen.push((self, name, plan.dtype));
                tracing::info!("device: {}", plan.reason);
            }
        }
        Ok(DeviceSelection {
            device,
            dtype: plan.dtype,
            name,
            reason: plan.reason,
        })
    }
}

/// What [`DeviceChoice::select`] picked.
#[derive(Debug, Clone)]
pub struct DeviceSelection {
    pub device: Device,
    pub dtype: DType,
    pub name: &'static str,
    /// One English line: the device and why, e.g. `metal unavailable (no device), falling back to cpu`.
    pub reason: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceKind {
    Cpu,
    Metal,
    Cuda,
}

impl DeviceKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Metal => "metal",
            Self::Cuda => "cuda",
        }
    }
}

/// What a backend can do on this machine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BackendStatus {
    /// The binary was built without the feature.
    NotCompiled,
    /// Compiled in, but the machine cannot run it (no GPU, an Intel Mac, a VM without GPU access).
    Unavailable(String),
    /// Runs; `bf16` when BF16 kernels work too.
    Ready { bf16: bool },
}

/// Backend status of this machine, the input of [`select_device`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceProbe {
    pub metal: BackendStatus,
    pub cuda: BackendStatus,
}

/// The pure decision of [`DeviceChoice::select`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DevicePlan {
    pub kind: DeviceKind,
    pub dtype: DType,
    pub reason: String,
}

impl DeviceProbe {
    /// Probe only what `choice` may use (an explicit `cpu` touches no GPU), once per process.
    pub fn detect(choice: DeviceChoice) -> Self {
        let wants = |k: DeviceChoice| choice == k || choice == DeviceChoice::Auto;
        Self {
            metal: if wants(DeviceChoice::Metal) {
                static METAL: OnceLock<BackendStatus> = OnceLock::new();
                METAL.get_or_init(probe_metal).clone()
            } else {
                BackendStatus::NotCompiled
            },
            cuda: if wants(DeviceChoice::Cuda) {
                static CUDA: OnceLock<BackendStatus> = OnceLock::new();
                CUDA.get_or_init(probe_cuda).clone()
            } else {
                BackendStatus::NotCompiled
            },
        }
    }
}

/// Run one tiny computation in `dtype` and read it back: a device that opens but cannot run the
/// kernels (a VM's paravirtual GPU, an OS without BF16 Metal kernels) fails here, not mid-run.
#[allow(dead_code)]
fn smoke(device: &Device, dtype: DType) -> std::result::Result<(), String> {
    let run = || -> candle_core::Result<f32> {
        let a = Tensor::arange(0f32, 64., device)?
            .reshape((8, 8))?
            .to_dtype(dtype)?;
        let y = a.matmul(&a.t()?)?.sum_all()?.to_dtype(DType::F32)?;
        y.to_scalar::<f32>()
    };
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)) {
        Ok(Ok(v)) if v.is_finite() && v > 0.0 => Ok(()),
        Ok(Ok(v)) => Err(format!("{dtype:?} smoke test returned {v}")),
        Ok(Err(e)) => Err(format!("{dtype:?} kernels failed: {e}")),
        Err(_) => Err(format!("{dtype:?} kernels panicked")),
    }
}

fn probe_metal() -> BackendStatus {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        // candle's Metal kernels target Apple GPUs; Intel Macs run on the CPU.
        if cfg!(not(target_arch = "aarch64")) {
            return BackendStatus::Unavailable("intel mac".into());
        }
        let device = match std::panic::catch_unwind(|| Device::new_metal(0)) {
            Ok(Ok(d)) => d,
            Ok(Err(e)) => return BackendStatus::Unavailable(format!("no metal device: {e}")),
            Err(_) => return BackendStatus::Unavailable("no metal device".into()),
        };
        if let Err(e) = smoke(&device, DType::F32) {
            return BackendStatus::Unavailable(e);
        }
        BackendStatus::Ready {
            bf16: smoke(&device, DType::BF16).is_ok(),
        }
    }
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    BackendStatus::NotCompiled
}

fn probe_cuda() -> BackendStatus {
    #[cfg(feature = "cuda")]
    {
        let device = match std::panic::catch_unwind(|| Device::new_cuda(0)) {
            Ok(Ok(d)) => d,
            Ok(Err(e)) => return BackendStatus::Unavailable(format!("no nvidia gpu: {e}")),
            Err(_) => return BackendStatus::Unavailable("no nvidia gpu".into()),
        };
        if let Err(e) = smoke(&device, DType::F32) {
            return BackendStatus::Unavailable(e);
        }
        BackendStatus::Ready {
            bf16: smoke(&device, DType::BF16).is_ok(),
        }
    }
    #[cfg(not(feature = "cuda"))]
    BackendStatus::NotCompiled
}

/// Pick a device from what the machine offers. A GPU runs BF16 weights when its BF16 kernels work
/// and F32 otherwise; with no usable GPU (an Intel Mac, a VM without GPU access, a build without the
/// feature, no NVIDIA GPU) training and inference run on the CPU in F32. `auto` prefers Metal, then
/// CUDA.
pub fn select_device(choice: DeviceChoice, probe: &DeviceProbe) -> DevicePlan {
    let gpu =
        |kind: DeviceKind, status: &BackendStatus| -> std::result::Result<DevicePlan, String> {
            let name = kind.name();
            match status {
                BackendStatus::Ready { bf16: true } => Ok(DevicePlan {
                    kind,
                    dtype: DType::BF16,
                    reason: format!("{name} (bf16)"),
                }),
                BackendStatus::Ready { bf16: false } => Ok(DevicePlan {
                    kind,
                    dtype: DType::F32,
                    reason: format!("{name} without bf16 support, running {name} in f32"),
                }),
                BackendStatus::Unavailable(why) => Err(format!("{name} unavailable ({why})")),
                BackendStatus::NotCompiled => Err(format!(
                    "{name} unavailable (built without the {name} feature)"
                )),
            }
        };
    let cpu = |why: String| DevicePlan {
        kind: DeviceKind::Cpu,
        dtype: DType::F32,
        reason: format!("{why}, falling back to cpu"),
    };
    match choice {
        DeviceChoice::Cpu => DevicePlan {
            kind: DeviceKind::Cpu,
            dtype: DType::F32,
            reason: "cpu (requested)".into(),
        },
        DeviceChoice::Metal => gpu(DeviceKind::Metal, &probe.metal).unwrap_or_else(cpu),
        DeviceChoice::Cuda => gpu(DeviceKind::Cuda, &probe.cuda).unwrap_or_else(cpu),
        DeviceChoice::Auto => match gpu(DeviceKind::Metal, &probe.metal) {
            Ok(plan) => plan,
            Err(metal) => match gpu(DeviceKind::Cuda, &probe.cuda) {
                Ok(plan) => plan,
                Err(cuda) => {
                    // Name only what this platform could have used.
                    let why = if cfg!(target_os = "macos") {
                        metal
                    } else {
                        cuda
                    };
                    cpu(why)
                }
            },
        },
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
    /// Hidden state at the last token of each option span, same layout as `last_hidden`.
    /// Empty when `capture_hidden` is false.
    pub option_hiddens: Vec<Vec<f32>>,
    /// Optional layer-23 activation probe (`attn_o_in`, `mlp_down_in`, `pre_norm_hidden`).
    pub layer23_probe: Option<Layer23Probe>,
    /// Optional last-token input of the last layer's MLP block `[hidden_size]` (F32): the feature
    /// that fine-tuning trains the decision tail on.
    pub tail_input: Option<Vec<f32>>,
}

/// Hidden states captured by [`DecisionEngine::capture_layer_inputs`].
pub struct LayerCapture {
    pub state_len: usize,
    pub positions: Vec<[u32; 3]>,
    /// Logits before the temperature.
    pub logits: Vec<f32>,
    /// One BF16 little-endian `[L, D]` buffer per captured layer.
    pub layers: Vec<Vec<u8>>,
}

struct Prepared {
    vision: Option<VisionFeatures>,
    option_last_token: Vec<Option<usize>>,
    ids: Vec<u32>,
    positions: Vec<[u32; 3]>,
    state_len: usize,
    added: usize,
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

    /// Vision features, token ids and positions of one prompt.
    fn prepare(
        &self,
        question: &DecisionQuestion,
        image: Option<&DynamicImage>,
        use_cache: bool,
        original: bool,
    ) -> Result<Prepared> {
        let vision = match image {
            Some(img) => self.vision_features(img, use_cache, original)?,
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
        let state_len = encoded.state_len + added;
        Ok(Prepared {
            vision,
            option_last_token: encoded.option_last_token,
            ids,
            positions,
            state_len,
            added,
        })
    }

    /// Token ids, positions and vision features of one prompt for the training path
    /// ([`crate::LoraModel`]). Nothing is cached: training prompts are seen once per epoch.
    pub fn prepare_train_input(
        &self,
        question: &DecisionQuestion,
        image: Option<&DynamicImage>,
    ) -> Result<crate::TrainInput> {
        let num_options = question.options.len();
        anyhow::ensure!(
            num_options >= 1 && num_options <= self.decision_cfg.codes.len(),
            "invalid option count: {num_options}"
        );
        let p = self.prepare(question, image, false, false)?;
        Ok(crate::TrainInput {
            ids: p.ids,
            positions: p.positions,
            state_len: p.state_len,
            vision: p.vision.map(|v| v.features),
        })
    }

    /// Capture what enters the layers in `at` for one question, with the logits of the same pass.
    pub fn capture_layer_inputs(
        &self,
        question: &DecisionQuestion,
        image: Option<&DynamicImage>,
        at: &[usize],
    ) -> Result<LayerCapture> {
        let p = self.prepare(question, image, true, false)?;
        let features = p.vision.as_ref().map(|v| &v.features);
        let (hidden, layers) =
            self.model
                .capture_layer_inputs(&p.ids, features, &p.positions, p.state_len, at)?;
        let last = hidden.narrow(1, p.ids.len() - 1, 1)?.flatten_all()?;
        let rows = self.model.readout.narrow(0, 0, question.options.len())?;
        let logits = rows
            .matmul(&last.to_dtype(DType::F32)?.unsqueeze(1)?)?
            .flatten_all()?
            .to_device(&Device::Cpu)?
            .to_vec1::<f32>()?;
        Ok(LayerCapture {
            state_len: p.state_len,
            positions: p.positions,
            logits,
            layers,
        })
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
        let Prepared {
            vision,
            option_last_token,
            ids,
            positions,
            state_len,
            added,
        } = self.prepare(question, image, use_cache, original_path)?;
        let seq_len = ids.len();
        let features = vision.as_ref().map(|v| &v.features);
        let mode = self.decision_cfg.attention_mode;

        // `hidden` covers the tokens from `offset` to the end of the prompt.
        let (hidden, offset, layer23_probe, tail) =
            if use_cache && mode == AttentionMode::PrefixBidir {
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
                let (hidden, probe, tail) = self.model.forward_suffix_probed(
                    &prefix,
                    &ids[state_len..],
                    &positions[state_len..],
                    capture_hidden,
                    capture_hidden,
                )?;
                (hidden, state_len, probe, tail)
            } else {
                let (hidden, probe, tail) = self.model.forward_hidden_probed(
                    &ids,
                    features,
                    &positions,
                    mode,
                    Some(state_len),
                    original_path,
                    capture_hidden,
                    capture_hidden,
                )?;
                (hidden, 0, probe, tail)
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
            for opt_tok in &option_last_token {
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

        let (last_hidden, option_hiddens) = if capture_hidden {
            let rows = hidden_rows(&hidden)?;
            let last = rows.last().cloned().unwrap_or_default();
            let opts = option_last_token
                .iter()
                .map(|tok| match tok {
                    Some(t) => {
                        let idx = t.saturating_add(added).saturating_sub(offset);
                        rows.get(idx).cloned().unwrap_or_default()
                    }
                    None => Vec::new(),
                })
                .collect();
            (Some(last), opts)
        } else {
            (None, Vec::new())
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
            option_hiddens,
            layer23_probe,
            tail_input,
        })
    }
}

/// `[seq, hidden]` rows of a `[1, seq, hidden]` activation.
fn hidden_rows(hidden: &Tensor) -> Result<Vec<Vec<f32>>> {
    let t = hidden
        .squeeze(0)?
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?;
    let (seq, dim) = t.dims2()?;
    let flat = t.flatten_all()?.to_vec1::<f32>()?;
    Ok((0..seq)
        .map(|i| flat[i * dim..(i + 1) * dim].to_vec())
        .collect())
}
