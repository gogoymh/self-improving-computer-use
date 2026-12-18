//! Chooses how to tune from the memory the machine has now.
//!
//! Every mode is estimated for the loaded model, the strongest one that fits under the budget is
//! tried first, and a mode that runs out of memory hands over to the next one instead of crashing:
//!
//! `lora > lora_back > tail_full > tail_lora > head > WSP edit`
//!
//! `lora` trains low-rank adapters on the attention, Gated DeltaNet and MLP projections of every
//! text layer end to end (the backbone stays loaded, layers are recomputed in the backward pass);
//! `lora_back` does the same on the last quarter of the layers. The tail modes train only the last
//! layer's MLP block, the final norm and the readout on features cached from one pass of the frozen
//! backbone, so their peak is `max(inference, training)`: the backbone is dropped before training.

use anyhow::{Context, Result};
use memmap2::Mmap;
use safetensors::SafeTensors;
use serde::{Deserialize, Serialize};
use sicu_engine::OptimizerKind;
use std::fs::File;
use std::path::Path;

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * MIB;

/// How the caller wants to tune.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Strategy {
    /// Fine-tune with the strongest mode that fits, then WSP for targeted fixes; WSP alone when
    /// no fine-tune mode fits.
    Auto,
    /// Fine-tune only.
    Finetune,
    /// WSP edits only.
    Wsp,
}

impl Strategy {
    pub fn from_str_name(s: &str) -> Result<Self> {
        Ok(match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Self::Auto,
            "finetune" | "fine-tune" | "ft" => Self::Finetune,
            "wsp" => Self::Wsp,
            _ => anyhow::bail!("unknown strategy '{s}' (expected auto, finetune or wsp)"),
        })
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Finetune => "finetune",
            Self::Wsp => "wsp",
        }
    }
}

/// A way to change the weights, strongest first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TuneMode {
    /// Low-rank adapters on every text layer (attention, Gated DeltaNet and MLP projections),
    /// trained end to end and merged into the weights.
    Lora,
    /// The same adapters on the last quarter of the text layers only.
    LoraBack,
    /// Every weight of the decision tail (last MLP block, final norm, readout), at full rank.
    #[serde(alias = "full_finetune")]
    TailFull,
    /// Low-rank adapters on the tail's MLP and readout.
    #[serde(alias = "lora_finetune")]
    TailLora,
    /// The readout only.
    #[serde(alias = "head_finetune")]
    Head,
    /// Training-free Weight-Edit IR (`wsp-edit-ir/1`) hypotheses.
    Wsp,
}

impl TuneMode {
    pub const FINETUNE: [TuneMode; 5] = [
        TuneMode::Lora,
        TuneMode::LoraBack,
        TuneMode::TailFull,
        TuneMode::TailLora,
        TuneMode::Head,
    ];

    pub const ALL: [TuneMode; 6] = [
        TuneMode::Lora,
        TuneMode::LoraBack,
        TuneMode::TailFull,
        TuneMode::TailLora,
        TuneMode::Head,
        TuneMode::Wsp,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Lora => "lora",
            Self::LoraBack => "lora_back",
            Self::TailFull => "tail_full",
            Self::TailLora => "tail_lora",
            Self::Head => "head",
            Self::Wsp => "wsp",
        }
    }

    pub fn from_str_name(s: &str) -> Result<Self> {
        let s = s.trim().to_ascii_lowercase().replace('-', "_");
        Self::ALL
            .into_iter()
            .find(|m| m.as_str() == s)
            .with_context(|| {
                format!(
                    "unknown mode '{s}' (expected {})",
                    Self::ALL.map(|m| m.as_str()).join(", ")
                )
            })
    }

    pub fn is_finetune(self) -> bool {
        self != Self::Wsp
    }

    /// Adapters on decoder layers, trained through the whole backbone.
    pub fn is_layer_lora(self) -> bool {
        matches!(self, Self::Lora | Self::LoraBack)
    }

    /// Trained on cached tail features without the backbone.
    pub fn is_tail(self) -> bool {
        matches!(self, Self::TailFull | Self::TailLora | Self::Head)
    }

    /// Decoder layers `[first, layers)` a layer-LoRA mode puts adapters on.
    pub fn lora_layers(self, layers: u64) -> (u64, u64) {
        match self {
            Self::LoraBack => (layers - (layers / 4).max(1).min(layers), layers),
            _ => (0, layers),
        }
    }
}

/// Text decoder dimensions the layer-LoRA estimate needs.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TextShape {
    pub full_attention_layers: Vec<bool>,
    pub heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    /// Query/key heads and value heads of the Gated DeltaNet layers.
    pub lin_key_heads: u64,
    pub lin_value_heads: u64,
    pub lin_key_dim: u64,
    pub lin_value_dim: u64,
    pub attn_output_gate: bool,
}

/// What the planner needs to know about a checkpoint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelFootprint {
    /// Parameters of every weight file.
    pub total_params: u64,
    /// Parameters the runtime keeps out of memory (the embedding table is read row by row).
    pub streamed_params: u64,
    pub hidden: u64,
    pub intermediate: u64,
    pub layers: u64,
    pub readout_rows: u64,
    /// A pointer readout (VLX-Decide) adds option-token scores the tail replica does not model.
    pub has_pointer: bool,
    #[serde(default)]
    pub text: TextShape,
}

impl ModelFootprint {
    /// Read sizes from the safetensors headers and `config.json`; no weights are loaded.
    pub fn from_checkpoint(dir: &Path) -> Result<Self> {
        let config: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(dir.join("config.json"))
                .with_context(|| format!("failed to read {}/config.json", dir.display()))?,
        )?;
        let tc = &config["text_config"];
        let field = |name: &str| {
            tc[name]
                .as_u64()
                .with_context(|| format!("config.json has no text_config.{name}"))
        };
        let mut fp = ModelFootprint {
            total_params: 0,
            streamed_params: 0,
            hidden: field("hidden_size")?,
            intermediate: field("intermediate_size")?,
            layers: field("num_hidden_layers")?,
            readout_rows: 0,
            has_pointer: dir.join("pointer.safetensors").is_file(),
            text: TextShape::default(),
        };
        if let Ok(mc) = sicu_engine::ModelConfig::from_dir(dir) {
            let t = &mc.text_config;
            fp.text = TextShape {
                full_attention_layers: (0..t.num_hidden_layers)
                    .map(|l| t.layer_types.get(l).is_some_and(|k| k == "full_attention"))
                    .collect(),
                heads: t.num_attention_heads as u64,
                kv_heads: t.num_key_value_heads as u64,
                head_dim: t.head_dim as u64,
                lin_key_heads: t.linear_num_key_heads as u64,
                lin_value_heads: t.linear_num_value_heads as u64,
                lin_key_dim: t.linear_key_head_dim as u64,
                lin_value_dim: t.linear_value_head_dim as u64,
                attn_output_gate: t.attn_output_gate,
            };
        }
        for file in [
            "model.safetensors",
            "readout.safetensors",
            "pointer.safetensors",
        ] {
            let path = dir.join(file);
            if !path.is_file() {
                continue;
            }
            // SAFETY: read-only map of a file this process does not modify.
            let mmap = unsafe { Mmap::map(&File::open(&path)?)? };
            let st = SafeTensors::deserialize(&mmap)
                .with_context(|| format!("failed to parse {}", path.display()))?;
            for (name, view) in st.tensors() {
                let n: u64 = view.shape().iter().map(|&d| d as u64).product();
                fp.total_params += n;
                if name.contains("embed_tokens") {
                    fp.streamed_params += n;
                }
                if file == "readout.safetensors" && name == "weight" {
                    fp.readout_rows = view.shape().first().copied().unwrap_or(0) as u64;
                }
            }
        }
        anyhow::ensure!(fp.total_params > 0, "{} has no weights", dir.display());
        Ok(fp)
    }

    /// Parameters the runtime holds in memory.
    pub fn resident_params(&self) -> u64 {
        self.total_params.saturating_sub(self.streamed_params)
    }

    /// Parameters of the trained tail: MLP (gate, up, down), its norm, the final norm, readout.
    pub fn tail_params(&self) -> u64 {
        3 * self.hidden * self.intermediate + 2 * self.hidden + self.readout_rows * self.hidden
    }

    fn is_full_attention(&self, layer: u64) -> bool {
        self.text
            .full_attention_layers
            .get(layer as usize)
            .copied()
            .unwrap_or(false)
    }

    /// `(in, out)` of every projection an adapter goes on in `layer` (all modules).
    pub fn lora_projections(&self, layer: u64) -> Vec<(u64, u64)> {
        let (h, i, t) = (self.hidden, self.intermediate, &self.text);
        let mut out = if self.is_full_attention(layer) {
            let q = t.heads * t.head_dim * if t.attn_output_gate { 2 } else { 1 };
            let kv = t.kv_heads * t.head_dim;
            vec![(h, q), (h, kv), (h, kv), (t.heads * t.head_dim, h)]
        } else {
            let qkv = 2 * t.lin_key_heads * t.lin_key_dim + t.lin_value_heads * t.lin_value_dim;
            let v = t.lin_value_heads * t.lin_value_dim;
            vec![(h, qkv), (h, v), (v, h)]
        };
        out.extend([(h, i), (h, i), (i, h)]);
        out
    }

    /// Parameters a mode trains.
    pub fn trainable_params(&self, mode: TuneMode, lora_rank: u64) -> u64 {
        match mode {
            TuneMode::Lora | TuneMode::LoraBack => {
                let (first, end) = mode.lora_layers(self.layers);
                (first..end)
                    .flat_map(|l| self.lora_projections(l))
                    .map(|(i, o)| lora_rank * (i + o))
                    .sum()
            }
            TuneMode::TailFull => self.tail_params(),
            TuneMode::TailLora => {
                3 * lora_rank * (self.hidden + self.intermediate)
                    + lora_rank * (self.hidden + self.readout_rows)
            }
            TuneMode::Head => self.readout_rows * self.hidden,
            TuneMode::Wsp => 0,
        }
    }
}

/// Sizes of one tuning run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrainShape {
    /// Bytes of one weight in the runtime (2 for BF16 on Metal/CUDA, 4 for F32 on the CPU).
    pub weight_bytes: u64,
    /// Prompt tokens of one decision, screenshot included.
    pub seq_len: u64,
    pub batch: u64,
    /// Training samples whose features are cached.
    pub samples: u64,
    pub lora_rank: u64,
    /// Tokens per chunk of the Gated DeltaNet backward pass (layer LoRA).
    pub scan_chunk: u64,
    /// Pixels of the largest raw screenshot a training example decodes (layer LoRA).
    #[serde(default)]
    pub max_image_pixels: u64,
    /// Training runs on a GPU whose allocator pools buffers (candle Metal and CUDA).
    #[serde(default)]
    pub gpu_pool: bool,
    /// Optimizer of the adapters (layer LoRA); it decides how much state is kept per parameter.
    #[serde(default)]
    pub optimizer: OptimizerKind,
}

impl Default for TrainShape {
    fn default() -> Self {
        Self {
            weight_bytes: 4,
            seq_len: 1536,
            batch: 16,
            samples: 512,
            lora_rank: 16,
            scan_chunk: 64,
            // A 4K screen; training measures the real largest screenshot of its data.
            max_image_pixels: 3840 * 2160,
            gpu_pool: false,
            optimizer: OptimizerKind::default(),
        }
    }
}

/// Memory the run may use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryBudget {
    pub total_bytes: u64,
    pub available_bytes: u64,
    /// Kept free for the OS and other programs.
    pub safety_margin_bytes: u64,
    /// GPU memory is system memory (Apple Silicon).
    pub unified: bool,
    /// Free memory of a discrete GPU, when known. The backbone lives there; training does not.
    pub gpu_available_bytes: Option<u64>,
}

impl MemoryBudget {
    /// Margin: 10% of physical memory, at least 1 GiB.
    pub fn from_system(mem: &sicu_core::SystemMemory) -> Self {
        Self {
            total_bytes: mem.total_bytes,
            available_bytes: mem.available_bytes,
            safety_margin_bytes: (mem.total_bytes / 10).max(GIB),
            unified: mem.unified,
            gpu_available_bytes: mem.gpu_available_bytes,
        }
    }

    /// A fixed budget, as if `bytes` were available (for `--memory-budget-gb` and tests).
    pub fn fixed(bytes: u64) -> Self {
        Self {
            total_bytes: bytes,
            available_bytes: bytes,
            safety_margin_bytes: 0,
            unified: true,
            gpu_available_bytes: None,
        }
    }

    pub fn usable_bytes(&self) -> u64 {
        self.available_bytes
            .saturating_sub(self.safety_margin_bytes)
    }

    fn usable_gpu_bytes(&self) -> Option<u64> {
        // Leave 5% of a discrete GPU to its driver.
        self.gpu_available_bytes.map(|b| b - b / 20)
    }
}

/// Estimated peak of one mode.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModeEstimate {
    pub mode: TuneMode,
    /// Peak of system memory.
    pub peak_bytes: u64,
    /// Peak of discrete GPU memory (0 when the backbone runs in system memory).
    pub gpu_peak_bytes: u64,
    /// Phase with the backbone loaded: feature extraction and candidate evaluation.
    pub inference_bytes: u64,
    /// Phase without it: training (or WSP probing) and the streaming write.
    pub train_bytes: u64,
    pub trainable_params: u64,
    /// Named parts of both phases, for the log.
    pub parts: Vec<(String, u64)>,
    pub fits: bool,
    /// Why the mode cannot run here regardless of memory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unsupported: Option<String>,
}

/// The decision: which modes to try, in which order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TunePlan {
    pub strategy: Strategy,
    pub budget: MemoryBudget,
    pub estimates: Vec<ModeEstimate>,
    /// Fine-tune modes to try, strongest first; the next one is used when one runs out of memory.
    pub finetune_ladder: Vec<TuneMode>,
    /// Run WSP after fine-tuning (or alone, when the ladder is empty).
    pub run_wsp: bool,
    /// The first mode that will run.
    pub chosen: TuneMode,
    pub reason: String,
}

impl TunePlan {
    pub fn estimate(&self, mode: TuneMode) -> Option<&ModeEstimate> {
        self.estimates.iter().find(|e| e.mode == mode)
    }

    /// One line per mode, for logs and `--dry-run`.
    pub fn summary(&self) -> String {
        let mut out = format!(
            "strategy={} usable={} (available {} - margin {}){}\n",
            self.strategy.as_str(),
            fmt_bytes(self.budget.usable_bytes()),
            fmt_bytes(self.budget.available_bytes),
            fmt_bytes(self.budget.safety_margin_bytes),
            self.budget
                .gpu_available_bytes
                .map(|g| format!(" gpu_available={}", fmt_bytes(g)))
                .unwrap_or_default()
        );
        for e in &self.estimates {
            let state = match (&e.unsupported, e.fits) {
                (Some(why), _) => format!("unsupported: {why}"),
                (None, true) => "fits".into(),
                (None, false) => "does not fit".into(),
            };
            let gpu = if e.gpu_peak_bytes > 0 {
                format!(" gpu_peak={}", fmt_bytes(e.gpu_peak_bytes))
            } else {
                String::new()
            };
            out += &format!(
                "  {:<9} peak={}{gpu} trainable={} -> {state}\n",
                e.mode.as_str(),
                fmt_bytes(e.peak_bytes),
                e.trainable_params
            );
        }
        out += &format!("chosen={} ({})", self.chosen.as_str(), self.reason);
        out
    }
}

pub fn fmt_bytes(b: u64) -> String {
    if b >= GIB {
        format!("{:.2} GiB", b as f64 / GIB as f64)
    } else {
        format!("{:.0} MiB", b as f64 / MIB as f64)
    }
}

const RUNTIME_BYTES: u64 = 256 * MIB;

/// Estimate the peak memory of every mode.
pub fn estimate_modes(fp: &ModelFootprint, shape: &TrainShape) -> Vec<ModeEstimate> {
    const F32: u64 = 4;
    let (h, i, r) = (fp.hidden, fp.intermediate, fp.readout_rows);

    // Inference: resident weights, one layer of F32 activations for the prompt plus attention
    // scores, and runtime overhead (tokenizer, screen caches).
    let weights = fp.resident_params() * shape.weight_bytes;
    let activations = inference_activations(fp, shape);
    let inference = weights + activations + RUNTIME_BYTES;

    // The streaming writer decodes one edited tensor to F32 and encodes it back.
    let writer = (h * i).max(r * h) * (F32 + shape.weight_bytes.max(2)) * 2;
    let features = shape.samples * h * F32;
    let tail_weights = fp.tail_params() * F32;
    let train_activations = shape.batch * (6 * h + 4 * i) * F32 * 3;

    let mut out = Vec::new();
    for mode in TuneMode::ALL {
        let trainable = fp.trainable_params(mode, shape.lora_rank);
        let unsupported = (mode.is_finetune() && fp.has_pointer).then(|| {
            "the training path does not model a pointer readout (VLX-Decide); use WSP".to_string()
        });
        if mode.is_layer_lora() {
            let parts = layer_lora_parts(fp, shape, mode, trainable, weights, activations, writer);
            let total: u64 = parts.iter().map(|(_, b)| b).sum();
            out.push(ModeEstimate {
                mode,
                // The backbone stays loaded while the adapters train: everything adds up.
                peak_bytes: total,
                gpu_peak_bytes: 0,
                inference_bytes: inference,
                train_bytes: total,
                trainable_params: trainable,
                parts,
                fits: false,
                unsupported,
            });
            continue;
        }
        let mut train: Vec<(String, u64)> = Vec::new();
        if mode.is_finetune() {
            train.push(("cached features".into(), features));
            train.push(("tail weights (F32)".into(), tail_weights));
            // Adapters are tensors of their own; full and head train weights counted above.
            let own = if mode == TuneMode::TailLora { F32 } else { 0 };
            train.push((
                "gradients + AdamW state".into(),
                trainable * (own + 3 * F32),
            ));
            train.push(("activations".into(), train_activations));
            if mode == TuneMode::TailLora {
                // Merging materializes one full MLP matrix next to the frozen one.
                train.push(("merge buffer".into(), h * i * F32));
            }
        } else {
            // WSP fits on the readout and the train traces (last hidden state, tail input).
            train.push(("readout + traces".into(), r * h * F32 + 2 * features));
        }
        train.push(("writer".into(), writer));
        let train_bytes: u64 = train.iter().map(|(_, b)| b).sum();
        let mut parts = vec![
            ("inference: backbone weights".to_string(), weights),
            ("inference: activations".into(), activations),
            ("inference: runtime".into(), RUNTIME_BYTES),
        ];
        parts.extend(train.into_iter().map(|(n, b)| (format!("train: {n}"), b)));
        out.push(ModeEstimate {
            mode,
            // Training runs after the backbone is dropped, so the phases do not add up.
            peak_bytes: inference.max(train_bytes),
            gpu_peak_bytes: 0,
            inference_bytes: inference,
            train_bytes,
            trainable_params: trainable,
            parts,
            fits: false,
            unsupported,
        });
    }
    out
}

/// Bytes the Gated DeltaNet backward pass keeps: one state per chunk plus one chunk of states.
pub fn scan_chunk_state_bytes(fp: &ModelFootprint, shape: &TrainShape) -> u64 {
    let t = &fp.text;
    let chunk = shape.scan_chunk.max(1);
    let chunks = shape.seq_len.div_ceil(chunk);
    let state = t.lin_key_dim * t.lin_value_dim * 4;
    t.lin_value_heads * (chunks + chunk + 2) * state
}

/// Parts of the layer-LoRA peak. Training keeps the backbone, the adapters with their gradients
/// and optimizer state (F32), the input of every adapted layer (gradient checkpointing), and the
/// autograd graph of the one layer being recomputed. The graph terms count the tensors the
/// training path creates per token: each adapted projection keeps its frozen output, the F32
/// adapter path and the sum; norms, softmax and the scan run in F32.
fn layer_lora_parts(
    fp: &ModelFootprint,
    shape: &TrainShape,
    mode: TuneMode,
    trainable: u64,
    weights: u64,
    activations: u64,
    writer: u64,
) -> Vec<(String, u64)> {
    const F32: u64 = 4;
    let (h, i, wb, seq) = (
        fp.hidden,
        fp.intermediate,
        shape.weight_bytes,
        shape.seq_len,
    );
    let t = &fp.text;
    let (first, end) = mode.lora_layers(fp.layers);
    // One adapted projection of width `o`: frozen output, F32 delta, scaled delta, cast, sum.
    let proj = |o: u64| (3 * wb + 2 * F32) * o;
    let norms = 2 * (4 * F32 + 2 * wb) * h;
    let mlp = 2 * proj(i) + 2 * wb * i + 2 * F32 * i + proj(h);
    let qkv = 2 * t.lin_key_heads * t.lin_key_dim + t.lin_value_heads * t.lin_value_dim;
    let v = t.lin_value_heads * t.lin_value_dim;
    // Convolution taps, SiLU, L2 norms, packing for the scan: about 16 F32 copies of `qkv`.
    let gdn = proj(qkv) + 16 * F32 * qkv + proj(v) + 6 * F32 * v + proj(h);
    let q = t.heads * t.head_dim * if t.attn_output_gate { 2 } else { 1 };
    let kv = t.kv_heads * t.head_dim;
    let attn_proj = proj(q) + 2 * proj(kv) + 8 * F32 * t.heads * t.head_dim + proj(h);
    // Scores, mask, exp, probabilities in F32 plus the two casts of the model dtype.
    let scores = t.heads * seq * seq * (4 * F32 + 2 * wb);
    let per_token = |full: bool| norms + mlp + if full { attn_proj } else { gdn };
    let full_layer = seq * per_token(true) + scores;
    let gdn_layer = seq * per_token(false);
    let any_full = (first..end).any(|l| fp.is_full_attention(l));
    let any_gdn = (first..end).any(|l| !fp.is_full_attention(l));
    let graph = [(any_full, full_layer), (any_gdn, gdn_layer)]
        .into_iter()
        .filter(|(present, _)| *present)
        .map(|(_, b)| b)
        .max()
        .unwrap_or(0);
    // Backward holds the gradients of the largest tensors next to the graph.
    let graph = graph + graph / 2;
    let saved_inputs = (end - first + 1) * seq * h * wb;
    // candle's GPU pool rounds every buffer up to a power of two and frees nothing until the
    // layer's sync, so the per-pass parts take more than their live bytes. Measured on an M5 Max
    // (d3.1-nano, 691 tokens): 2.64 GiB above the steady state against 1.26 GiB of live bytes.
    let pooled = |b: u64| {
        if shape.gpu_pool {
            b * GPU_POOL_NUM / GPU_POOL_DEN
        } else {
            b
        }
    };
    let (activations, graph, saved_inputs) =
        (pooled(activations), pooled(graph), pooled(saved_inputs));
    let mut parts = vec![
        ("backbone weights".to_string(), weights),
        ("vision + prompt activations".into(), activations),
        ("runtime".into(), RUNTIME_BYTES),
        // Parameter, summed gradient and one layer's fresh gradient, next to the optimizer state:
        // two moments for AdamW, one momentum for Muon (every LoRA factor is a matrix).
        (
            match shape.optimizer {
                OptimizerKind::AdamW => "lora adapters + gradients + AdamW (F32)",
                OptimizerKind::Muon => "lora adapters + gradients + Muon (F32)",
            }
            .into(),
            trainable * (3 + shape.optimizer.state_tensors()) * F32,
        ),
        ("checkpointed layer inputs".into(), saved_inputs),
        ("one layer's autograd graph".into(), graph),
    ];
    if any_gdn {
        parts.push((
            "scan chunk states".into(),
            pooled(scan_chunk_state_bytes(fp, shape)),
        ));
    }
    // Decoding, marking and resizing one screenshot on the CPU: measured 0.86 GiB for a
    // 2168x58079 page (126 Mpx), about 7 bytes per raw pixel; the allocator keeps it after.
    parts.push((
        "screenshot decode + marks".into(),
        SCREENSHOT_BYTES_PER_PIXEL * shape.max_image_pixels,
    ));
    parts.push(("writer".into(), writer));
    parts
}

const SCREENSHOT_BYTES_PER_PIXEL: u64 = 7;
const GPU_POOL_NUM: u64 = 21;
const GPU_POOL_DEN: u64 = 10;

fn inference_activations(fp: &ModelFootprint, shape: &TrainShape) -> u64 {
    shape.seq_len * (12 * fp.hidden + 3 * fp.intermediate) * 4
        + shape.seq_len * shape.seq_len * 4 * 8
}

/// Pick the modes to run under `budget`.
///
/// With a discrete GPU of known size, the backbone is counted against GPU memory and only the
/// training phase against system memory.
pub fn plan(
    strategy: Strategy,
    fp: &ModelFootprint,
    shape: &TrainShape,
    budget: MemoryBudget,
) -> TunePlan {
    plan_from(strategy, fp, shape, budget, None)
}

/// [`plan`], starting the fine-tune ladder at `start` (`--mode`) instead of the strongest mode.
/// Weaker modes still follow it, so running out of memory degrades instead of failing.
pub fn plan_from(
    strategy: Strategy,
    fp: &ModelFootprint,
    shape: &TrainShape,
    budget: MemoryBudget,
    start: Option<TuneMode>,
) -> TunePlan {
    let strategy = if start == Some(TuneMode::Wsp) {
        Strategy::Wsp
    } else {
        strategy
    };
    let mut estimates = estimate_modes(fp, shape);
    let gpu = budget.usable_gpu_bytes().filter(|_| !budget.unified);
    for e in &mut estimates {
        if let Some(gpu_usable) = gpu {
            if e.mode.is_layer_lora() {
                // Weights, adapters and the graph all live on the GPU.
                e.gpu_peak_bytes = e.train_bytes.saturating_sub(RUNTIME_BYTES);
                e.peak_bytes = RUNTIME_BYTES;
            } else {
                e.gpu_peak_bytes =
                    fp.resident_params() * shape.weight_bytes + inference_activations(fp, shape);
                e.peak_bytes = e.train_bytes.max(RUNTIME_BYTES);
            }
            e.fits = e.gpu_peak_bytes <= gpu_usable && e.peak_bytes <= budget.usable_bytes();
        } else {
            e.fits = e.peak_bytes <= budget.usable_bytes();
        }
        if e.unsupported.is_some() {
            e.fits = false;
        }
    }

    let fitting: Vec<TuneMode> = TuneMode::FINETUNE
        .into_iter()
        .filter(|m| start.is_none_or(|s| *m >= s))
        .filter(|m| estimates.iter().any(|e| e.mode == *m && e.fits))
        .collect();
    let wsp_fits = estimates.iter().any(|e| e.mode == TuneMode::Wsp && e.fits);

    let (finetune_ladder, run_wsp, reason) = match strategy {
        Strategy::Wsp => (vec![], true, "WSP requested".to_string()),
        Strategy::Finetune => {
            let reason = if fitting.is_empty() {
                "fine-tune requested but no fine-tune mode fits the budget".to_string()
            } else {
                format!(
                    "fine-tune requested; strongest fitting mode is {}",
                    fitting[0].as_str()
                )
            };
            (fitting.clone(), false, reason)
        }
        Strategy::Auto if fitting.is_empty() => (
            vec![],
            true,
            if let Some(why) = estimates
                .iter()
                .filter(|e| e.mode.is_finetune())
                .find_map(|e| e.unsupported.clone())
            {
                format!("fine-tune unsupported ({why}); using WSP")
            } else if wsp_fits {
                "no fine-tune mode fits; falling back to WSP".to_string()
            } else {
                "nothing fits the budget; WSP streams one tensor at a time and is the last resort"
                    .to_string()
            },
        ),
        Strategy::Auto => (
            fitting.clone(),
            true,
            format!(
                "{} fine-tune fits; WSP follows for targeted fixes",
                fitting[0].as_str()
            ),
        ),
    };
    let chosen = finetune_ladder.first().copied().unwrap_or(TuneMode::Wsp);
    TunePlan {
        strategy,
        budget,
        estimates,
        finetune_ladder,
        run_wsp,
        chosen,
        reason,
    }
}

/// Log a plan in English, one line per mode.
pub fn log_plan(plan: &TunePlan) {
    for line in plan.summary().lines() {
        tracing::info!("tune plan: {line}");
    }
    if !plan.estimates.iter().any(|e| e.fits) {
        tracing::warn!(
            "tune plan: no mode fits {} usable; the run may swap or be stopped by the OS",
            fmt_bytes(plan.budget.usable_bytes())
        );
    }
}

/// Why a fine-tune attempt stopped. Only these make the runner try the next mode.
#[derive(Debug)]
pub enum AttemptFailure {
    /// An allocation failed or the measured memory went over the budget.
    OutOfMemory(String),
    /// Training diverged (NaN/Inf loss); a smaller mode is more constrained.
    Diverged(String),
}

impl std::fmt::Display for AttemptFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::OutOfMemory(m) => write!(f, "out of memory: {m}"),
            Self::Diverged(m) => write!(f, "diverged: {m}"),
        }
    }
}

impl std::error::Error for AttemptFailure {}

/// Whether an error means "too big for this machine" (or diverged), so a weaker mode may work.
pub fn is_recoverable(err: &anyhow::Error) -> bool {
    if err.downcast_ref::<AttemptFailure>().is_some() {
        return true;
    }
    let text = format!("{err:#}").to_ascii_lowercase();
    [
        "out of memory",
        "outofmemory",
        "failed to allocate",
        "allocation failed",
        "cannot allocate",
        "memory allocation",
        "cuda_error_out_of_memory",
        "insufficient memory",
    ]
    .iter()
    .any(|needle| text.contains(needle))
}

/// Stops a run whose measured memory exceeds the budget, before the OS has to.
pub struct BudgetGuard {
    limit_bytes: u64,
    probe: Box<dyn Fn() -> u64 + Send + Sync>,
}

impl BudgetGuard {
    /// Allow the process to grow by the usable budget from its current size.
    pub fn for_process(budget: &MemoryBudget) -> Self {
        let start = sicu_core::current_rss_bytes();
        Self {
            limit_bytes: start + budget.usable_bytes(),
            probe: Box::new(sicu_core::current_rss_bytes),
        }
    }

    /// A guard with a custom memory reading (tests).
    pub fn with_probe(limit_bytes: u64, probe: impl Fn() -> u64 + Send + Sync + 'static) -> Self {
        Self {
            limit_bytes,
            probe: Box::new(probe),
        }
    }

    /// A guard that never stops anything.
    pub fn unlimited() -> Self {
        Self::with_probe(u64::MAX, || 0)
    }

    pub fn limit_bytes(&self) -> u64 {
        self.limit_bytes
    }

    pub fn check(&self, what: &str) -> Result<()> {
        let now = (self.probe)();
        if now > self.limit_bytes {
            return Err(AttemptFailure::OutOfMemory(format!(
                "{what}: process uses {} of a {} budget",
                fmt_bytes(now),
                fmt_bytes(self.limit_bytes)
            ))
            .into());
        }
        Ok(())
    }
}

/// One try of one mode.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Attempt {
    pub mode: TuneMode,
    pub ok: bool,
    pub error: Option<String>,
}

/// The mode that completed with its result (`None` when all ran out of memory), and every try.
pub type LadderOutcome<T> = (Option<(TuneMode, T)>, Vec<Attempt>);

/// Try `ladder` in order until one mode completes. A mode that runs out of memory, diverges or
/// panics hands over to the next one; any other error stops the run.
///
/// Returns `None` when every mode ran out of memory, so the caller can fall back to WSP.
pub fn run_ladder<T>(
    ladder: &[TuneMode],
    mut attempt: impl FnMut(TuneMode) -> Result<T>,
) -> Result<LadderOutcome<T>> {
    let mut log = Vec::new();
    for &mode in ladder {
        tracing::info!("tune: trying {} fine-tune", mode.as_str());
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| attempt(mode)));
        let err = match result {
            Ok(Ok(value)) => {
                log.push(Attempt {
                    mode,
                    ok: true,
                    error: None,
                });
                return Ok((Some((mode, value)), log));
            }
            Ok(Err(e)) if is_recoverable(&e) => e,
            Ok(Err(e)) => return Err(e.context(format!("{} fine-tune failed", mode.as_str()))),
            Err(panic) => {
                let msg = panic
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| panic.downcast_ref::<&str>().map(|s| s.to_string()))
                    .unwrap_or_else(|| "panic".into());
                anyhow::anyhow!(AttemptFailure::OutOfMemory(format!("panicked: {msg}")))
            }
        };
        tracing::warn!(
            "tune: {} fine-tune stopped ({err:#}); degrading to the next mode",
            mode.as_str()
        );
        log.push(Attempt {
            mode,
            ok: false,
            error: Some(format!("{err:#}")),
        });
    }
    Ok((None, log))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `vllm-sr/d3.1-nano`-like sizes: Qwen3.5-2B text with vision, 255-row readout.
    fn nano() -> ModelFootprint {
        ModelFootprint {
            total_params: 2_270_000_000,
            streamed_params: 248_320 * 2048,
            hidden: 2048,
            intermediate: 6144,
            layers: 24,
            readout_rows: 255,
            has_pointer: false,
            text: TextShape {
                full_attention_layers: (0..24).map(|l| l % 4 == 3).collect(),
                heads: 8,
                kv_heads: 2,
                head_dim: 256,
                lin_key_heads: 16,
                lin_value_heads: 16,
                lin_key_dim: 128,
                lin_value_dim: 128,
                attn_output_gate: true,
            },
        }
    }

    fn bf16() -> TrainShape {
        TrainShape {
            weight_bytes: 2,
            ..TrainShape::default()
        }
    }

    #[test]
    fn planner_estimates_are_ordered_and_plausible() {
        let est = estimate_modes(&nano(), &TrainShape::default());
        assert_eq!(est.len(), 6);
        // Inference dominates a 2B model: about 1.76 B resident F32 params = 7 GB.
        for e in est.iter().filter(|e| !e.mode.is_layer_lora()) {
            assert!(e.peak_bytes > 6 * GIB && e.peak_bytes < 9 * GIB, "{e:?}");
            assert_eq!(e.peak_bytes, e.inference_bytes.max(e.train_bytes));
        }
        // Layer LoRA keeps the backbone while training: more than inference alone.
        let peak = |m: TuneMode| est.iter().find(|e| e.mode == m).unwrap().peak_bytes;
        assert!(peak(TuneMode::Lora) > peak(TuneMode::LoraBack));
        assert!(peak(TuneMode::LoraBack) > peak(TuneMode::TailFull));
        let train = |m: TuneMode| est.iter().find(|e| e.mode == m).unwrap().train_bytes;
        assert!(train(TuneMode::TailFull) > train(TuneMode::TailLora));
        assert!(train(TuneMode::TailLora) > train(TuneMode::Head));
        assert!(train(TuneMode::Head) > train(TuneMode::Wsp));
        // Full fine-tune of the 38 M tail params: weights + grads + AdamW = 16 bytes each.
        assert!(
            train(TuneMode::TailFull) > 600 * MIB,
            "{}",
            train(TuneMode::TailFull)
        );
    }

    /// Shape where training, not inference, is the peak, so modes differ in memory.
    #[test]
    fn layer_lora_estimate_counts_the_gpu_pool_and_the_largest_screenshot() {
        let part = |shape: &TrainShape, name: &str| -> u64 {
            let e = estimate_modes(&nano(), shape)
                .into_iter()
                .find(|e| e.mode == TuneMode::Lora)
                .unwrap();
            e.parts.iter().find(|(n, _)| n == name).unwrap().1
        };
        let cpu = TrainShape {
            max_image_pixels: 0,
            ..bf16()
        };
        let gpu = TrainShape {
            gpu_pool: true,
            ..cpu
        };
        // The pool takes 2.1x the live bytes of one layer's graph; weights are not pooled.
        let graph = "one layer's autograd graph";
        assert_eq!(part(&gpu, graph), part(&cpu, graph) * 21 / 10);
        assert_eq!(
            part(&gpu, "backbone weights"),
            part(&cpu, "backbone weights")
        );
        // A 2168x58079 page (the largest Multimodal-Mind2Web train screenshot) costs ~0.85 GiB.
        let page = TrainShape {
            max_image_pixels: 2168 * 58079,
            ..cpu
        };
        let screenshot = part(&page, "screenshot decode + marks");
        assert!((800 << 20..900 << 20).contains(&screenshot), "{screenshot}");
        assert_eq!(part(&cpu, "screenshot decode + marks"), 0);
    }

    #[test]
    fn planner_counts_one_momentum_for_muon_and_two_moments_for_adamw() {
        let estimate = |optimizer, mode: TuneMode| {
            let shape = TrainShape {
                optimizer,
                ..bf16()
            };
            estimate_modes(&nano(), &shape)
                .into_iter()
                .find(|e| e.mode == mode)
                .unwrap()
        };
        for mode in [TuneMode::Lora, TuneMode::LoraBack] {
            let adamw = estimate(OptimizerKind::AdamW, mode);
            let muon = estimate(OptimizerKind::Muon, mode);
            // One F32 value per trained parameter less.
            assert_eq!(
                adamw.peak_bytes - muon.peak_bytes,
                4 * adamw.trainable_params
            );
            assert!(muon.parts.iter().any(|(n, _)| n.contains("Muon")));
        }
        // The tail modes always train with AdamW.
        assert_eq!(
            estimate(OptimizerKind::AdamW, TuneMode::TailFull),
            estimate(OptimizerKind::Muon, TuneMode::TailFull)
        );
    }

    fn training_bound() -> (ModelFootprint, TrainShape) {
        let fp = ModelFootprint {
            total_params: 250_000_000,
            streamed_params: 0,
            hidden: 4096,
            intermediate: 16384,
            layers: 1,
            readout_rows: 255,
            has_pointer: false,
            text: TextShape::default(),
        };
        let shape = TrainShape {
            weight_bytes: 2,
            seq_len: 64,
            batch: 16,
            samples: 512,
            lora_rank: 16,
            scan_chunk: 64,
            max_image_pixels: 0,
            gpu_pool: false,
            optimizer: OptimizerKind::AdamW,
        };
        (fp, shape)
    }

    #[test]
    fn planner_picks_the_strongest_mode_that_fits_each_budget() {
        let (fp, shape) = training_bound();
        let est = estimate_modes(&fp, &shape);
        let p = |m: TuneMode| est.iter().find(|e| e.mode == m).unwrap().peak_bytes;
        let (full, lora, head, wsp) = (
            p(TuneMode::TailFull),
            p(TuneMode::TailLora),
            p(TuneMode::Head),
            p(TuneMode::Wsp),
        );
        assert!(full > lora && lora > head && head > wsp, "{est:?}");

        for budget in [full + 1, full - 1, lora - 1, head - 1, wsp - 1] {
            let ladder: Vec<TuneMode> = TuneMode::FINETUNE
                .into_iter()
                .filter(|m| p(*m) <= budget)
                .collect();
            let plan = plan(Strategy::Auto, &fp, &shape, MemoryBudget::fixed(budget));
            assert_eq!(
                plan.chosen,
                ladder.first().copied().unwrap_or(TuneMode::Wsp),
                "budget {budget}: {}",
                plan.summary()
            );
            assert_eq!(plan.finetune_ladder, ladder, "budget {budget}");
            assert!(plan.run_wsp, "auto always ends with WSP");
        }
        // The tail modes keep their order below the layer modes.
        let tail = plan(Strategy::Auto, &fp, &shape, MemoryBudget::fixed(full - 1));
        assert!(!tail.finetune_ladder.contains(&TuneMode::TailFull));
        assert!(tail
            .finetune_ladder
            .ends_with(&[TuneMode::TailLora, TuneMode::Head]));
    }

    /// d3.1-nano with BF16 weights in 8 GiB: multi-layer LoRA first, then the back layers, then the
    /// tail modes, then WSP; each mode that runs out of memory hands over to the next one.
    #[test]
    fn planner_degrades_lora_to_back_layers_tail_and_wsp_in_8_gib() {
        let budget = MemoryBudget::fixed(8 * GIB);
        let p = plan(Strategy::Auto, &nano(), &bf16(), budget);
        assert_eq!(p.chosen, TuneMode::Lora, "{}", p.summary());
        assert_eq!(
            p.finetune_ladder,
            TuneMode::FINETUNE.to_vec(),
            "{}",
            p.summary()
        );
        assert!(p.run_wsp);
        let lora = p.estimate(TuneMode::Lora).unwrap();
        assert!(
            lora.peak_bytes > 5 * GIB && lora.peak_bytes < 8 * GIB,
            "{}",
            p.summary()
        );
        assert!(lora.trainable_params > 10_000_000 && lora.trainable_params < 20_000_000);

        // Every mode runs out of memory in turn: the order is the ladder, then WSP.
        let mut tried = Vec::new();
        let (done, log) = run_ladder::<()>(&p.finetune_ladder, |mode| {
            tried.push(mode);
            BudgetGuard::with_probe(8 * GIB, || 9 * GIB).check(mode.as_str())?;
            unreachable!()
        })
        .unwrap();
        assert!(done.is_none(), "every mode failed, so WSP runs alone");
        assert_eq!(
            tried,
            [
                TuneMode::Lora,
                TuneMode::LoraBack,
                TuneMode::TailFull,
                TuneMode::TailLora,
                TuneMode::Head
            ]
        );
        assert!(log.iter().all(|a| !a.ok));

        // A budget between the two LoRA modes starts at the back layers.
        let back = p.estimate(TuneMode::LoraBack).unwrap().peak_bytes;
        let tight = plan(
            Strategy::Auto,
            &nano(),
            &bf16(),
            MemoryBudget::fixed((back + lora.peak_bytes) / 2),
        );
        assert_eq!(tight.chosen, TuneMode::LoraBack, "{}", tight.summary());
        // The same machine on the CPU (F32 weights) cannot hold LoRA: the tail is next.
        let cpu = plan(Strategy::Auto, &nano(), &TrainShape::default(), budget);
        assert_eq!(cpu.chosen, TuneMode::TailFull, "{}", cpu.summary());
    }

    #[test]
    fn planner_mode_names_and_pinned_start() {
        for m in TuneMode::ALL {
            assert_eq!(TuneMode::from_str_name(m.as_str()).unwrap(), m);
            let json = serde_json::to_string(&m).unwrap();
            assert_eq!(json, format!("\"{}\"", m.as_str()));
        }
        // Reports written before the rename still parse.
        for (old, new) in [
            ("full_finetune", TuneMode::TailFull),
            ("lora_finetune", TuneMode::TailLora),
            ("head_finetune", TuneMode::Head),
        ] {
            let m: TuneMode = serde_json::from_str(&format!("\"{old}\"")).unwrap();
            assert_eq!(m, new);
        }
        assert!(TuneMode::from_str_name("full").is_err());
        let rich = MemoryBudget::fixed(64 * GIB);
        let p = plan_from(
            Strategy::Finetune,
            &nano(),
            &bf16(),
            rich,
            Some(TuneMode::TailLora),
        );
        assert_eq!(p.finetune_ladder, [TuneMode::TailLora, TuneMode::Head]);
        let p = plan_from(
            Strategy::Finetune,
            &nano(),
            &bf16(),
            rich,
            Some(TuneMode::Lora),
        );
        assert_eq!(p.chosen, TuneMode::Lora);
        assert!(!p.run_wsp);
        let p = plan_from(Strategy::Auto, &nano(), &bf16(), rich, Some(TuneMode::Wsp));
        assert_eq!((p.chosen, p.run_wsp), (TuneMode::Wsp, true));
        // LoRA on the back quarter: d3.1-nano layers 18..24.
        assert_eq!(TuneMode::LoraBack.lora_layers(24), (18, 24));
        assert_eq!(TuneMode::LoraBack.lora_layers(4), (3, 4));
    }

    #[test]
    fn planner_respects_the_strategy() {
        let (fp, shape) = training_bound();
        let rich = MemoryBudget::fixed(64 * GIB);
        let wsp = plan(Strategy::Wsp, &fp, &shape, rich);
        assert_eq!(
            (wsp.chosen, wsp.finetune_ladder.len(), wsp.run_wsp),
            (TuneMode::Wsp, 0, true)
        );
        let ft = plan(Strategy::Finetune, &fp, &shape, rich);
        assert_eq!(ft.chosen, TuneMode::Lora);
        assert!(!ft.run_wsp);
        let starved = plan(Strategy::Finetune, &fp, &shape, MemoryBudget::fixed(MIB));
        assert!(starved.finetune_ladder.is_empty(), "{}", starved.summary());
        assert!(starved.reason.contains("no fine-tune mode fits"));
    }

    #[test]
    fn planner_keeps_a_safety_margin() {
        let (fp, shape) = training_bound();
        let top = peak_of(&fp, &shape, TuneMode::Lora);
        let mut budget = MemoryBudget::fixed(top + GIB / 2);
        assert_eq!(
            plan(Strategy::Auto, &fp, &shape, budget).chosen,
            TuneMode::Lora
        );
        budget.safety_margin_bytes = GIB;
        assert_ne!(
            plan(Strategy::Auto, &fp, &shape, budget).chosen,
            TuneMode::Lora
        );
        let sys = sicu_core::SystemMemory {
            total_bytes: 32 * GIB,
            available_bytes: 20 * GIB,
            unified: true,
            gpu_available_bytes: None,
            gpu_total_bytes: None,
        };
        let b = MemoryBudget::from_system(&sys);
        assert_eq!(b.safety_margin_bytes, 32 * GIB / 10);
        assert_eq!(b.usable_bytes(), 20 * GIB - 32 * GIB / 10);
    }

    fn peak_of(fp: &ModelFootprint, shape: &TrainShape, mode: TuneMode) -> u64 {
        estimate_modes(fp, shape)
            .into_iter()
            .find(|e| e.mode == mode)
            .unwrap()
            .peak_bytes
    }

    #[test]
    fn planner_counts_the_backbone_against_a_discrete_gpu() {
        let shape = TrainShape {
            weight_bytes: 2,
            ..TrainShape::default()
        };
        // 64 GB of RAM but a 3 GB GPU: the 3.5 GB BF16 backbone does not fit.
        let budget = MemoryBudget {
            total_bytes: 64 * GIB,
            available_bytes: 60 * GIB,
            safety_margin_bytes: 2 * GIB,
            unified: false,
            gpu_available_bytes: Some(3 * GIB),
        };
        let p = plan(Strategy::Auto, &nano(), &shape, budget);
        assert!(p.estimates.iter().all(|e| !e.fits), "{}", p.summary());
        assert_eq!(p.chosen, TuneMode::Wsp);
        let roomy = MemoryBudget {
            gpu_available_bytes: Some(16 * GIB),
            ..budget
        };
        let p = plan(Strategy::Auto, &nano(), &shape, roomy);
        assert_eq!(p.chosen, TuneMode::Lora, "{}", p.summary());
        // Layer LoRA keeps the backbone and the graph on the GPU.
        let lora = p.estimate(TuneMode::Lora).unwrap();
        assert!(lora.gpu_peak_bytes > p.estimate(TuneMode::TailFull).unwrap().gpu_peak_bytes);
        assert!(p.estimate(TuneMode::TailFull).unwrap().gpu_peak_bytes > 3 * GIB);
    }

    #[test]
    fn planner_never_fine_tunes_a_pointer_model() {
        let fp = ModelFootprint {
            has_pointer: true,
            ..nano()
        };
        let p = plan(
            Strategy::Auto,
            &fp,
            &TrainShape::default(),
            MemoryBudget::fixed(512 * GIB),
        );
        assert_eq!(p.chosen, TuneMode::Wsp);
        assert!(p
            .estimate(TuneMode::TailFull)
            .unwrap()
            .unsupported
            .is_some());
        assert!(p.reason.contains("unsupported"), "{}", p.reason);
    }

    #[test]
    fn planner_degrades_to_the_next_mode_on_out_of_memory() {
        let ladder = [TuneMode::TailFull, TuneMode::TailLora, TuneMode::Head];
        let mut tried = Vec::new();
        let (done, log) = run_ladder(&ladder, |mode| {
            tried.push(mode);
            match mode {
                TuneMode::TailFull => anyhow::bail!("Metal error: failed to allocate buffer"),
                TuneMode::TailLora => {
                    BudgetGuard::with_probe(100, || 200).check("lora step 3")?;
                    unreachable!()
                }
                _ => Ok(42),
            }
        })
        .unwrap();
        assert_eq!(done.map(|d| d.0), Some(TuneMode::Head));
        assert_eq!(tried, ladder);
        assert_eq!(log.len(), 3);
        assert!(!log[0].ok && !log[1].ok && log[2].ok);
        assert!(
            log[1].error.as_deref().unwrap().contains("budget"),
            "{log:?}"
        );
    }

    #[test]
    fn planner_degrades_on_panic_and_returns_none_when_all_fail() {
        let ladder = [TuneMode::TailLora, TuneMode::Head];
        let (done, log) = run_ladder::<()>(&ladder, |mode| match mode {
            TuneMode::TailLora => panic!("capacity overflow"),
            _ => Err(AttemptFailure::Diverged("loss is NaN".into()).into()),
        })
        .unwrap();
        assert!(done.is_none());
        assert_eq!(log.len(), 2);
    }

    #[test]
    fn planner_does_not_hide_real_errors() {
        let err = run_ladder::<()>(&[TuneMode::TailFull, TuneMode::Head], |_| {
            anyhow::bail!("readout.safetensors has no tensor 'weight'")
        })
        .unwrap_err();
        assert!(format!("{err:#}").contains("no tensor"));
    }

    #[test]
    fn planner_reads_a_checkpoint_footprint() {
        let dir = tempfile::tempdir().unwrap();
        sicu_testkit::write_checkpoint(dir.path(), 3).unwrap();
        let fp = ModelFootprint::from_checkpoint(dir.path()).unwrap();
        assert_eq!(fp.hidden, sicu_testkit::HIDDEN as u64);
        assert_eq!(fp.readout_rows, 255);
        assert!(fp.streamed_params > 0 && fp.total_params > fp.streamed_params);
        assert!(!fp.has_pointer);
        let p = plan(
            Strategy::Auto,
            &fp,
            &TrainShape::default(),
            MemoryBudget::fixed(8 * GIB),
        );
        assert_eq!(p.chosen, TuneMode::Lora, "{}", p.summary());
        // The testkit model: 4 layers, layers 1 and 3 full attention.
        assert_eq!(fp.text.full_attention_layers, [false, true, false, true]);
        assert_eq!(fp.text.lin_value_heads, 2);
    }
}
