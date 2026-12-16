//! Writes a complete but tiny checkpoint: same file layout, tensor names, layer mix and control
//! tokens as `vllm-sr/d3.1-nano`, with random weights of a few kilobytes.

use anyhow::Result;
use half::bf16;
use safetensors::tensor::{Dtype, TensorView};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::Path;

pub const HIDDEN: usize = 32;
const LAYERS: usize = 4;
const BASE_REPO: &str = "vllm-sr/d3.1-nano";

/// The control tokens of the real tokenizer, with its `special` flag.
pub const CONTROL_TOKENS: &[(&str, bool)] = &[
    ("<|endoftext|>", true),
    ("<|im_start|>", true),
    ("<|im_end|>", true),
    ("<|object_ref_start|>", true),
    ("<|object_ref_end|>", true),
    ("<|box_start|>", true),
    ("<|box_end|>", true),
    ("<|quad_start|>", true),
    ("<|quad_end|>", true),
    ("<|vision_start|>", true),
    ("<|vision_end|>", true),
    ("<|vision_pad|>", true),
    ("<|image_pad|>", true),
    ("<|video_pad|>", true),
    ("<tool_call>", false),
    ("</tool_call>", false),
    ("<|fim_prefix|>", false),
    ("<|fim_middle|>", false),
    ("<|fim_suffix|>", false),
    ("<|fim_pad|>", false),
    ("<|repo_name|>", false),
    ("<|file_sep|>", false),
    ("<tool_response>", false),
    ("</tool_response>", false),
    ("<think>", false),
    ("</think>", false),
];

/// Deterministic values in `[-scale, scale]`.
pub struct Noise(u64);

impl Noise {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    pub fn next(&mut self, scale: f32) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 23) as f32 - 1.0) * scale
    }

    pub fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next(scale)).collect()
    }
}

/// The byte-to-character table of byte-level BPE.
fn byte_chars() -> Vec<char> {
    let printable = |b: u32| matches!(b, 33..=126 | 161..=172 | 174..=255);
    let mut extra = 0;
    (0..256u32)
        .map(|b| {
            let c = if printable(b) {
                b
            } else {
                extra += 1;
                255 + extra
            };
            char::from_u32(c).expect("valid code point")
        })
        .collect()
}

/// `tokenizer.json` with the real normalizer, splitting rule and control tokens, and a few merges
/// that cross the boundary between the state and the question, as the real vocabulary does.
pub fn tokenizer_json() -> String {
    let chars = byte_chars();
    let mut vocab = serde_json::Map::new();
    for (i, c) in chars.iter().enumerate() {
        vocab.insert(c.to_string(), json!(i));
    }
    let newline = chars[b'\n' as usize];
    let merges = [
        (newline.to_string(), newline.to_string()),
        (".".into(), newline.to_string()),
        (format!(".{newline}"), newline.to_string()),
        (":".into(), newline.to_string()),
        ("<".into(), "|".into()),
        ("|".into(), ">".into()),
    ];
    for (a, b) in &merges {
        let id = vocab.len();
        vocab.insert(format!("{a}{b}"), json!(id));
    }
    let first_control = vocab.len();
    let added: Vec<Value> = CONTROL_TOKENS
        .iter()
        .enumerate()
        .map(|(i, (content, special))| {
            json!({"id": first_control + i, "content": content, "single_word": false,
                   "lstrip": false, "rstrip": false, "normalized": false, "special": special})
        })
        .collect();
    let byte_level = json!({"type": "ByteLevel", "add_prefix_space": false,
                            "trim_offsets": false, "use_regex": false});
    json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": added,
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "behavior": "Isolated", "invert": false, "pattern": {"Regex":
                r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"}},
            byte_level.clone()]},
        "post_processor": byte_level.clone(), "decoder": byte_level,
        "model": {"type": "BPE", "dropout": null, "unk_token": null,
                  "continuing_subword_prefix": "", "end_of_word_suffix": "", "fuse_unk": false,
                  "byte_fallback": false, "ignore_merges": false, "vocab": vocab,
                  "merges": merges.iter().map(|(a, b)| json!([a, b])).collect::<Vec<_>>()},
    })
    .to_string()
}

/// Id of a control token in [`tokenizer_json`].
pub fn control_id(name: &str) -> u32 {
    let i = CONTROL_TOKENS
        .iter()
        .position(|(c, _)| *c == name)
        .expect("known control token");
    (256 + 6 + i) as u32
}

pub fn codes() -> Vec<String> {
    let letters: Vec<char> = ('A'..='Z').collect();
    let single = letters.iter().map(|c| c.to_string());
    let double = letters
        .iter()
        .flat_map(|a| letters.iter().map(move |b| format!("{a}{b}")));
    single.chain(double).take(255).collect()
}

pub type Tensors = BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>;

pub fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

pub fn bf16_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&v| bf16::from_f32(v).to_bits().to_le_bytes())
        .collect()
}

pub fn write_safetensors(path: &Path, tensors: &Tensors) -> Result<()> {
    let views = tensors
        .iter()
        .map(|(name, (dtype, shape, data))| {
            Ok((name.clone(), TensorView::new(*dtype, shape.clone(), data)?))
        })
        .collect::<Result<Vec<_>>>()?;
    let meta = [("format".to_string(), "pt".to_string())].into();
    std::fs::write(path, safetensors::serialize(views, Some(meta))?)?;
    Ok(())
}

/// Write the tiny checkpoint into `dir`.
pub fn write_checkpoint(dir: &Path, seed: u64) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let vocab = 256 + 6 + CONTROL_TOKENS.len();
    let (inter, heads, kv, head_dim) = (48, 2, 1, 16);
    let (lin_heads, lin_dim, kernel) = (2, 8, 4);
    let (vis_hidden, vis_inter, vis_pos) = (16, 32, 16);
    let layer_types: Vec<&str> = (0..LAYERS)
        .map(|i| {
            if i % 2 == 1 {
                "full_attention"
            } else {
                "linear_attention"
            }
        })
        .collect();

    let mut noise = Noise::new(seed);
    let mut t = Tensors::new();
    let mut add = |name: String, shape: &[usize], scale: f32| {
        let values = noise.vec(shape.iter().product(), scale);
        t.insert(name, (Dtype::BF16, shape.to_vec(), bf16_bytes(&values)));
    };
    let lm = "language_model";
    add(format!("{lm}.embed_tokens.weight"), &[vocab, HIDDEN], 1.0);
    add(format!("{lm}.norm.weight"), &[HIDDEN], 0.1);
    for (i, kind) in layer_types.iter().enumerate() {
        let l = format!("{lm}.layers.{i}");
        add(format!("{l}.input_layernorm.weight"), &[HIDDEN], 0.1);
        add(
            format!("{l}.post_attention_layernorm.weight"),
            &[HIDDEN],
            0.1,
        );
        add(format!("{l}.mlp.gate_proj.weight"), &[inter, HIDDEN], 0.3);
        add(format!("{l}.mlp.up_proj.weight"), &[inter, HIDDEN], 0.3);
        add(format!("{l}.mlp.down_proj.weight"), &[HIDDEN, inter], 0.3);
        if *kind == "linear_attention" {
            let a = format!("{l}.linear_attn");
            let z = lin_heads * lin_dim;
            add(format!("{a}.in_proj_qkv.weight"), &[3 * z, HIDDEN], 0.5);
            add(format!("{a}.in_proj_z.weight"), &[z, HIDDEN], 0.5);
            add(format!("{a}.in_proj_a.weight"), &[lin_heads, HIDDEN], 0.3);
            add(format!("{a}.in_proj_b.weight"), &[lin_heads, HIDDEN], 0.3);
            add(format!("{a}.conv1d.weight"), &[3 * z, 1, kernel], 0.6);
            add(format!("{a}.A_log"), &[lin_heads], 1.0);
            add(format!("{a}.dt_bias"), &[lin_heads], 1.0);
            add(format!("{a}.norm.weight"), &[lin_dim], 1.0);
            add(format!("{a}.out_proj.weight"), &[HIDDEN, z], 0.5);
        } else {
            let a = format!("{l}.self_attn");
            let q = heads * head_dim;
            add(format!("{a}.q_proj.weight"), &[2 * q, HIDDEN], 0.3);
            add(format!("{a}.k_proj.weight"), &[kv * head_dim, HIDDEN], 0.3);
            add(format!("{a}.v_proj.weight"), &[kv * head_dim, HIDDEN], 0.3);
            add(format!("{a}.o_proj.weight"), &[HIDDEN, q], 0.3);
            add(format!("{a}.q_norm.weight"), &[head_dim], 0.1);
            add(format!("{a}.k_norm.weight"), &[head_dim], 0.1);
        }
    }
    let v = "visual";
    let merged = 4 * vis_hidden;
    add(
        format!("{v}.patch_embed.proj.weight"),
        &[vis_hidden, 3, 2, 16, 16],
        0.1,
    );
    add(format!("{v}.patch_embed.proj.bias"), &[vis_hidden], 0.1);
    add(format!("{v}.pos_embed.weight"), &[vis_pos, vis_hidden], 0.1);
    let mut pair = |name: &str, out: usize, inp: usize| {
        add(format!("{v}.{name}.weight"), &[out, inp], 0.3);
        add(format!("{v}.{name}.bias"), &[out], 0.1);
    };
    pair("blocks.0.attn.qkv", 3 * vis_hidden, vis_hidden);
    pair("blocks.0.attn.proj", vis_hidden, vis_hidden);
    pair("blocks.0.mlp.linear_fc1", vis_inter, vis_hidden);
    pair("blocks.0.mlp.linear_fc2", vis_hidden, vis_inter);
    pair("merger.linear_fc1", merged, merged);
    pair("merger.linear_fc2", HIDDEN, merged);
    for norm in ["blocks.0.norm1", "blocks.0.norm2", "merger.norm"] {
        add(format!("{v}.{norm}.weight"), &[vis_hidden], 1.0);
        add(format!("{v}.{norm}.bias"), &[vis_hidden], 0.1);
    }
    write_safetensors(&dir.join("model.safetensors"), &t)?;

    let readout = Noise::new(seed + 1).vec(255 * HIDDEN, 0.5);
    let readout: Tensors = [(
        "weight".to_string(),
        (Dtype::F32, vec![255, HIDDEN], f32_bytes(&readout)),
    )]
    .into();
    write_safetensors(&dir.join("readout.safetensors"), &readout)?;

    let write = |name: &str, value: Value| {
        std::fs::write(dir.join(name), serde_json::to_string_pretty(&value)?)?;
        anyhow::Ok(())
    };
    write(
        "config.json",
        json!({
            "model_type": "qwen3_5",
            "image_token_id": control_id("<|image_pad|>"),
            "vision_start_token_id": control_id("<|vision_start|>"),
            "vision_end_token_id": control_id("<|vision_end|>"),
            "text_config": {
                "hidden_size": HIDDEN, "intermediate_size": inter, "num_hidden_layers": LAYERS,
                "num_attention_heads": heads, "num_key_value_heads": kv, "head_dim": head_dim,
                "vocab_size": vocab, "layer_types": layer_types,
                "linear_conv_kernel_dim": kernel, "linear_key_head_dim": lin_dim,
                "linear_value_head_dim": lin_dim, "linear_num_key_heads": lin_heads,
                "linear_num_value_heads": lin_heads,
                "rope_parameters": {"rope_theta": 10000.0, "partial_rotary_factor": 0.25,
                                    "mrope_interleaved": true, "mrope_section": [1, 1, 0]},
            },
            "vision_config": {
                "depth": 1, "hidden_size": vis_hidden, "intermediate_size": vis_inter,
                "num_heads": 2, "out_hidden_size": HIDDEN, "num_position_embeddings": vis_pos,
            },
        }),
    )?;
    let codes = codes();
    write(
        "decision_config.json",
        json!({
            "format_version": 1, "format_id": "d3-code-readout-v1", "prompt": "d3",
            "token_ids": (0..codes.len()).collect::<Vec<_>>(), "codes": codes,
            "temperature": 1.0, "attention_mode": "prefix_bidir", "pooling": "last",
        }),
    )?;
    write(
        "MODEL_MANIFEST.json",
        json!({
            "schema": "d3-package-manifest/1", "model_name": "d3.1-nano", "repo_id": BASE_REPO,
            "identity": {"files_sha256": {}}, "files_sha256": {}, "files_bytes": {},
        }),
    )?;
    std::fs::write(dir.join("tokenizer.json"), tokenizer_json())?;
    Ok(())
}
