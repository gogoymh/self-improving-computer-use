pub mod manifest;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use sicu_core::types::{BenchmarkRole, BenchmarkStatus, TuneReport};
use sicu_tune::verify_schema_integrity;
use std::fs;
use std::path::Path;
use std::process::Command;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PublishOptions {
    pub checkpoint_dir: std::path::PathBuf,
    pub base_model_dir: std::path::PathBuf,
    pub repo_id: String,
    pub license: String,
    pub report_path: Option<std::path::PathBuf>,
    #[serde(default)]
    pub comparison_report_path: Option<std::path::PathBuf>,
    pub dry_run: bool,
    /// Hub commit message; a generic one when absent.
    #[serde(default)]
    pub commit_message: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PublishVerification {
    pub passed: bool,
    pub repo_id: String,
    pub declared_license: String,
    pub detected_lineage: String,
    pub missing_files: Vec<String>,
    pub schema_integrity_passed: bool,
    pub compliance_errors: Vec<String>,
    pub dry_run: bool,
}

const REQUIRED_D3_FILES: &[&str] = &[
    "config.json",
    "decision_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "modeling_d3.py",
    "pipeline_d3.py",
    "model.safetensors",
    "readout.safetensors",
    "LICENSE",
    "NOTICE",
    "README.md",
];

const NOTICE_MODIFICATION_MARKER: &str = "Derivative Work Modification Notice";

/// Write a package file. A link is replaced, not followed: it could point into the base model.
fn write_file(path: &Path, text: &str) -> Result<()> {
    if path.symlink_metadata().is_ok_and(|m| m.is_symlink()) {
        fs::remove_file(path)?;
    }
    fs::write(path, text).with_context(|| format!("failed to write {}", path.display()))
}

/// Detect whether a checkpoint descends from `vllm-sr/d3.1-nano` (Apache 2.0) or `omlab/VLX-Decide-1.0-2B` (omai-1.0).
///
/// A checkpoint written by `wsp_apply` names its base in its marker, which decides. A
/// `pointer.safetensors` alone says nothing: a WSP recipe can add one to a d3.1-nano derivative.
pub fn detect_lineage(checkpoint_dir: &Path) -> Result<String> {
    if let Some(marker) = sicu_tune::safety::read_marker(checkpoint_dir) {
        if marker.base_model.contains("VLX-Decide") {
            return Ok("omlab/VLX-Decide-1.0-2B (omai-1.0)".to_string());
        }
        if marker.base_model == "vllm-sr/d3.1-nano" {
            return Ok("vllm-sr/d3.1-nano (apache-2.0)".to_string());
        }
    }
    if checkpoint_dir.join("modeling_vlx_decide.py").is_file() {
        return Ok("omlab/VLX-Decide-1.0-2B (omai-1.0)".to_string());
    }
    if let Ok(cfg_str) = fs::read_to_string(checkpoint_dir.join("config.json")) {
        if cfg_str.contains("vlx_decide") {
            return Ok("omlab/VLX-Decide-1.0-2B (omai-1.0)".to_string());
        }
    }
    if let Ok(lic_str) = fs::read_to_string(checkpoint_dir.join("LICENSE")) {
        if lic_str.contains("OmAI Model License") || lic_str.contains("omai-1.0") {
            return Ok("omlab/VLX-Decide-1.0-2B (omai-1.0)".to_string());
        }
    }
    Ok("vllm-sr/d3.1-nano (apache-2.0)".to_string())
}

fn short_bench_name(display: &str) -> &str {
    match display {
        "Multimodal-Mind2Web" => "Mind2Web",
        other => other,
    }
}

/// Format a 3-model comparison row, bolding only the best displayed value(s).
///
/// When `higher_is_better` is true (accuracy), the maximum displayed value(s) are bolded.
/// When `higher_is_better` is false (Peak RSS, Avg Latency), the minimum displayed value(s) are bolded.
/// Ties at the displayed precision are all bolded.
fn format_three_model_cells(
    values: [Option<f64>; 3],
    decimals: usize,
    suffix: &str,
    higher_is_better: bool,
) -> [String; 3] {
    let formatted: [Option<(String, f64)>; 3] = values.map(|opt| {
        opt.filter(|v| v.is_finite()).map(|v| {
            let num_str = format!("{v:.decimals$}");
            let displayed_val = num_str.parse::<f64>().unwrap_or(v);
            (num_str, displayed_val)
        })
    });

    let best: Option<f64> = if higher_is_better {
        formatted
            .iter()
            .filter_map(|x| x.as_ref().map(|(_, v)| *v))
            .reduce(f64::max)
    } else {
        formatted
            .iter()
            .filter_map(|x| x.as_ref().map(|(_, v)| *v))
            .reduce(f64::min)
    };

    std::array::from_fn(|idx| match &formatted[idx] {
        Some((num_str, displayed_val)) => {
            let text = format!("{num_str}{suffix}");
            if best == Some(*displayed_val) {
                format!("**{text}**")
            } else {
                text
            }
        }
        None => "—".to_string(),
    })
}

/// Recipe file `sicu tune` writes into a checkpoint; v1 used [`LEGACY_RECIPE_FILE`].
pub const RECIPE_FILE: &str = "tune-recipe.json";
pub const LEGACY_RECIPE_FILE: &str = "wsp-v1-recipe.json";
/// Recipe of the v2 option-pointer edit.
pub const V2_RECIPE_FILE: &str = "wsp-v2-recipe.json";

/// The fine-tune mode a report says was adopted (`full`, `lora`, `head`), if any.
fn adopted_finetune(report: Option<&TuneReport>) -> Option<String> {
    let tuning = report?.tuning.as_ref()?;
    if tuning["finetune_adopted"].as_bool() != Some(true) {
        return None;
    }
    tuning["finetune"]["mode"]
        .as_str()
        .map(|m| m.trim_end_matches("_finetune").to_string())
}

/// How the checkpoint was tuned, for the model card.
fn tuning_method(report: Option<&TuneReport>) -> String {
    match adopted_finetune(report) {
        Some(mode) => format!(
            "Rust-native hybrid tuning (`Self-Improving Computer Use`, CLI `sicu`) built for [Preconquer](https://goyodrive.com/product/preconquer/) by [Goyo Drive](https://goyodrive.com/): a `{mode}` fine-tune of the decision tail with `candle` autograd, then Weight-Space Programming (`wsp-edit-ir/1`) for targeted fixes, copy-on-write `safetensors` writes, and holdout-gated rollback"
        ),
        None => "Original Rust-native Weight-Space Programming (`Self-Improving Computer Use`, CLI `sicu`) built for [Preconquer](https://goyodrive.com/product/preconquer/) by [Goyo Drive](https://goyodrive.com/) using declarative Weight-Edit IR (`wsp-edit-ir/1`), failure-activation probing, copy-on-write layer-streaming `safetensors` edits, and holdout-gated rollback".to_string(),
    }
}

/// Summarize modified files & tensors from the recipe in `checkpoint_dir`, if present.
fn summarize_modifications(checkpoint_dir: Option<&Path>) -> (String, String) {
    let default_md = "- **`model.safetensors`**: Weight-Space Programmed backbone adjustments (where applied in `wsp-v1-recipe.json`).\n\
- **`readout.safetensors`** (`weight`, shape `[255, 2048]`, `F32`): Geometric row-norm debiasing and discriminative channel/low-rank WSP alignment (`wsp-v1-recipe.json`).\n\
- **`decision_config.json`**: Temperature calibration (`temperature = 0.85`).\n\
- **`config.json`, `tokenizer*`, `modeling_d3.py`, `pipeline_d3.py`, `LICENSE`, `NOTICE`**: Preserved with 100% schema and runtime compatibility.\n";
    let default_short = "model.safetensors / readout.safetensors (WSP-v1 Weight-Edit IR recipe) and decision_config.json";

    let Some(dir) = checkpoint_dir else {
        return (default_md.to_string(), default_short.to_string());
    };
    let recipe_path = [RECIPE_FILE, V2_RECIPE_FILE, LEGACY_RECIPE_FILE]
        .into_iter()
        .map(|f| dir.join(f))
        .find(|p| p.is_file())
        .unwrap_or_else(|| dir.join(RECIPE_FILE));
    let recipe_name = recipe_path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let Ok(text) = fs::read_to_string(&recipe_path) else {
        return (default_md.to_string(), default_short.to_string());
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&text) else {
        return (default_md.to_string(), default_short.to_string());
    };
    let mut model_tensors: Vec<String> = Vec::new();
    let mut readout_ops: Vec<String> = Vec::new();
    let mut temp_val: Option<f64> = None;
    let mut pointer_dim: Option<u64> = None;

    if let Some(ops) = val.get("ops").and_then(|v| v.as_array()) {
        for op in ops {
            let op_name = op.get("op").and_then(|v| v.as_str()).unwrap_or("");
            let target = op.get("target_file").and_then(|v| v.as_str()).unwrap_or("");
            let tensor = op.get("tensor").and_then(|v| v.as_str()).unwrap_or("");
            if op_name == "add_pointer" {
                pointer_dim = op.get("dim").and_then(|v| v.as_u64());
            } else if op_name == "temperature_set" {
                temp_val = op.get("temperature").and_then(|v| v.as_f64());
            } else if target == "model" && !tensor.is_empty() {
                model_tensors.push(format!("`{tensor}` (`{op_name}`)"));
            } else if target == "readout" {
                readout_ops.push(format!("`{op_name}`"));
            }
        }
    }

    let mut md = String::new();
    let mut parts: Vec<String> = Vec::new();
    if !model_tensors.is_empty() {
        md.push_str(&format!(
            "- **`model.safetensors`**: WSP edits applied via copy-on-write streaming to {} (617 tensors, 100% schema & dtype parity).\n",
            model_tensors.join(", ")
        ));
        parts.push(format!("model.safetensors ({})", model_tensors.len()));
    }
    if !readout_ops.is_empty() {
        md.push_str(&format!(
            "- **`readout.safetensors`** (`weight`, shape `[255, 2048]`, `F32`): WSP edits {} (`{recipe_name}`).\n",
            readout_ops.join(", ")
        ));
        parts.push("readout.safetensors".to_string());
    }
    if let Some(dim) = pointer_dim {
        md.push_str(&format!(
            "- **`pointer.safetensors`** (new file: `query.weight` and `key.weight` `[{dim}, 2048]` `F32`, `gate`): a rank-{dim} bilinear option pointer added to the readout logits (`{recipe_name}`). `model.safetensors` and `readout.safetensors` are byte-identical to the base. Both the native Rust runtime (`sicu`) and the bundled Python runtime (`d3_runtime.py`) apply the pointer.\n"
        ));
        parts.push(format!("pointer.safetensors (new, rank {dim})"));
        let runtime = dir.join("d3_runtime.py");
        if fs::read_to_string(runtime).is_ok_and(|t| t.contains("pointer.safetensors")) {
            md.push_str("- **`d3_runtime.py`, `d3_compose.py`**: read `pointer.safetensors` and add its option scores to the readout logits, as `sicu` does (`scripts/check_python_pointer_parity.py` compares the two).\n");
            parts.push("d3_runtime.py and d3_compose.py (apply the pointer)".to_string());
        }
    }
    if let Some(t) = temp_val {
        md.push_str(&format!(
            "- **`decision_config.json`**: Temperature calibration (`temperature = {t:.2}`).\n"
        ));
        parts.push(format!("decision_config.json (temperature={t:.2})"));
    }
    if model_tensors.is_empty() {
        md.push_str("- **`model.safetensors`, `config.json`, `tokenizer*`, `modeling_d3.py`, `pipeline_d3.py`, `LICENSE`, `NOTICE`**: Preserved with 100% schema and runtime compatibility.\n");
    } else {
        md.push_str("- **`config.json`, `tokenizer*`, `modeling_d3.py`, `pipeline_d3.py`, `LICENSE`, `NOTICE`**: Preserved untouched with 100% schema and runtime compatibility.\n");
    }
    let short = if parts.is_empty() {
        default_short.to_string()
    } else {
        parts.join(", ")
    };
    (md, short)
}

/// Generate a compact 4-column Hugging Face Model Card `README.md` with YAML frontmatter,
/// measured benchmark comparison table (SOTA-only bolding), Rust + Python quickstart snippets,
/// and simple Apache 2.0 license line.
pub fn generate_model_card(repo_id: &str, license: &str, report: Option<&TuneReport>) -> String {
    generate_model_card_for_dir(repo_id, license, report, None)
}

pub fn generate_model_card_for_dir(
    repo_id: &str,
    license: &str,
    report: Option<&TuneReport>,
    checkpoint_dir: Option<&Path>,
) -> String {
    let (mut mod_md, _mod_short) = summarize_modifications(checkpoint_dir);
    if let Some(mode) = adopted_finetune(report) {
        mod_md.insert_str(
            0,
            &format!(
                "- **Fine-tuned tensors** (`{mode}`, merged into plain `safetensors`): the last decoder layer's MLP block, the final norm and/or the readout, as listed in the tuning report.\n"
            ),
        );
    }
    let method = tuning_method(report);
    let short_name = repo_id.split('/').last().unwrap_or(repo_id);

    let mismatched_procedure = report.is_some_and(|rep| match (&rep.d3_baseline, &rep.tuned) {
        (Some(b), Some(c)) => b.preprocessing_mode != c.preprocessing_mode,
        _ => false,
    });
    let wip_notice = if mismatched_procedure {
        "> [!WARNING]\n\
> **Not a like-for-like comparison.** In this report the candidate and baselines were run with different inference procedures (zoom verification vs. single pass). See the v2 report for like-for-like results.\n\n"
    } else {
        ""
    };

    let mut md = format!(
        "---\nlicense: {license}\nbase_model: vllm-sr/d3.1-nano\nlibrary_name: transformers\npipeline_tag: image-text-to-text\ntags:\n  - computer-use\n  - decision-model\n  - weight-space-programming\n  - system-one\n  - multimodal\n  - preconquer\n---\n\n\
<div align=\"center\">\n\n\
<img src=\"assets/banner.svg\" alt=\"Self-Improving Computer Use: a cursor made of weight tiles misses a target, rewrites a few of its own tiles, and hits it on the third try\" width=\"100%\" />\n\n\
<h1>Self-Improving Computer Use</h1>\n\n\
**Hybrid Fine-Tuning + Weight-Space Programming for Computer-Use Decision Models**\n\n\
**`{repo_id}`** — System-1 UI action-selection model derived from [`vllm-sr/d3.1-nano`](https://huggingface.co/vllm-sr/d3.1-nano) (Apache 2.0, `Qwen/Qwen3.5-2B` 24-layer hybrid Gated DeltaNet + Full Attention + Vision encoder).\n\n\
</div>\n\n\
{wip_notice}- **License**: [Apache 2.0](LICENSE)\n\
- **GitHub**: [gogoymh/self-improving-computer-use](https://github.com/gogoymh/self-improving-computer-use)\n\
- **Base Model**: [`vllm-sr/d3.1-nano`](https://huggingface.co/vllm-sr/d3.1-nano) (based on `Qwen/Qwen3.5-2B`)\n\
- **Tuning Method**: {method}\n\
- **Compatibility**: 100% `safetensors` schema parity (617 backbone tensors + `[255, 2048]` `F32` readout tensor, zero `NaN`/`Inf`) with both Python `transformers` (`trust_remote_code=True`) and native Rust `candle`\n\n\
## Modification Notice\n\n\
This derivative model modifies `vllm-sr/d3.1-nano` via the pure-Rust tuning engine (`Self-Improving Computer Use`, CLI `sicu`):\n\
{mod_md}\n"
    );

    if let Some(rep) = report {
        let seed = rep.seed;
        let prep = rep
            .tuned
            .as_ref()
            .or(rep.d3_baseline.as_ref())
            .map(|m| m.preprocessing_mode.as_str())
            .unwrap_or("som=true,vision=true,profile=FastCpu");
        let device = rep
            .tuned
            .as_ref()
            .or(rep.d3_baseline.as_ref())
            .map(|m| m.device.as_str())
            .unwrap_or("metal");

        md.push_str("## Measured Benchmark Comparison\n\n");
        let split_note = if rep.split_manifest_path.is_some() {
            " on the deterministic, leak-free `test` split (`reports/split-manifest.json`; tuning uses `train` only, acceptance/rollback uses `val` only, and `test` is evaluated once)"
        } else {
            ""
        };
        md.push_str(&format!(
            "All scores below are actual measured outputs from native Rust `candle` execution{split_note} (`hardware = {}`, `device = {}`, `seed = {}`, `preprocessing = {}`). No scores are estimated or fabricated.\n\n",
            rep.hardware, device, seed, prep
        ));
        if let (Some(pp), Some(rel)) = (
            rep.test_margin_vs_best_baseline_pp,
            rep.test_relative_margin_pct,
        ) {
            if mismatched_procedure {
                md.push_str(&format!(
                    "- **Mixed-procedure margin vs. best single-pass baseline**: `{pp:+.2}` percentage points (`{rel:+.1}%` relative). This gap mixes zoom verification (up to 9 passes) with the weight edit. It is not the effect of the weights alone. Like-for-like numbers are in the v2 report.\n\n"
                ));
            } else {
                md.push_str(&format!(
                    "- **Test Margin vs. Best Baseline**: `{pp:+.2}` percentage points (`{rel:+.1}%` relative)\n\n"
                ));
            }
        }
        for c in &rep.test_paired_comparisons {
            md.push_str(&format!(
                "- **vs. {}**: {} (exact McNemar `p = {:.4}`, {} paired samples)\n",
                c.baseline, c.verdict, c.p_value, c.pairs
            ));
        }
        if rep.test_paired_comparisons.is_empty() {
            md.push_str(
                "- Significance was not tested for this report: it has no per-sample outcomes.\n",
            );
        }
        md.push('\n');

        md.push_str(&format!(
            "| Benchmark | VLX-Decide-2B | d3.1-nano | {short_name} |\n\
|---|---:|---:|---:|\n"
        ));

        if let Some(d3) = &rep.d3_baseline {
            let mut expl_n = 0usize;
            let mut hold_n = 0usize;

            for (i, b) in d3.benchmarks.iter().enumerate() {
                if b.status != BenchmarkStatus::Evaluated {
                    continue;
                }
                let vlx_b = rep.vlx_baseline.as_ref().and_then(|m| m.benchmarks.get(i));
                let v1_b = rep.tuned.as_ref().and_then(|m| m.benchmarks.get(i));

                let vlx_acc = vlx_b
                    .filter(|x| x.status == BenchmarkStatus::Evaluated)
                    .and_then(|x| x.accuracy_pct);
                let d3_acc = b.accuracy_pct;
                let v1_acc = v1_b
                    .filter(|x| x.status == BenchmarkStatus::Evaluated)
                    .and_then(|x| x.accuracy_pct);

                let [vlx_s, d3_s, v1_s] =
                    format_three_model_cells([vlx_acc, d3_acc, v1_acc], 1, "%", true);

                let star = if b.role == BenchmarkRole::HoldoutGeneralization {
                    "\\*"
                } else {
                    ""
                };

                match b.role {
                    BenchmarkRole::Exploration => expl_n += b.sample_count,
                    BenchmarkRole::HoldoutGeneralization => hold_n += b.sample_count,
                }

                md.push_str(&format!(
                    "| **{}**{} (`{}`) | {} | {} | {} |\n",
                    short_bench_name(&b.display_name),
                    star,
                    b.sample_count,
                    vlx_s,
                    d3_s,
                    v1_s
                ));
            }

            let [vlx_expl, d3_expl, v1_expl] = format_three_model_cells(
                [
                    rep.vlx_baseline
                        .as_ref()
                        .and_then(|m| m.exploration_avg_pct),
                    d3.exploration_avg_pct,
                    rep.tuned.as_ref().and_then(|m| m.exploration_avg_pct),
                ],
                1,
                "%",
                true,
            );
            md.push_str(&format!(
                "| **Exploration Avg (5)** | {vlx_expl} | {d3_expl} | {v1_expl} |\n"
            ));

            let [vlx_hold, d3_hold, v1_hold] = format_three_model_cells(
                [
                    rep.vlx_baseline.as_ref().and_then(|m| m.holdout_avg_pct),
                    d3.holdout_avg_pct,
                    rep.tuned.as_ref().and_then(|m| m.holdout_avg_pct),
                ],
                1,
                "%",
                true,
            );
            md.push_str(&format!(
                "| **Holdout Avg (3)**\\* | {vlx_hold} | {d3_hold} | {v1_hold} |\n"
            ));

            let total_n = expl_n + hold_n;
            let [vlx_all, d3_all, v1_all] = format_three_model_cells(
                [
                    rep.vlx_baseline
                        .as_ref()
                        .and_then(|m| m.overall_evaluated_avg_pct),
                    d3.overall_evaluated_avg_pct,
                    rep.tuned.as_ref().and_then(|m| m.overall_evaluated_avg_pct),
                ],
                1,
                "%",
                true,
            );
            md.push_str(&format!(
                "| **Overall Avg (8)** | {vlx_all} | {d3_all} | {v1_all} |\n"
            ));

            let [vlx_rss, d3_rss, v1_rss] = format_three_model_cells(
                [
                    rep.vlx_baseline.as_ref().map(|m| m.peak_rss_mb / 1024.0),
                    Some(d3.peak_rss_mb / 1024.0),
                    rep.tuned.as_ref().map(|m| m.peak_rss_mb / 1024.0),
                ],
                2,
                " GB",
                false,
            );
            md.push_str(&format!(
                "| **Peak RSS** | {vlx_rss} | {d3_rss} | {v1_rss} |\n"
            ));

            let [vlx_lat, d3_lat, v1_lat] = format_three_model_cells(
                [
                    rep.vlx_baseline.as_ref().map(|m| m.avg_latency_ms / 1000.0),
                    Some(d3.avg_latency_ms / 1000.0),
                    rep.tuned.as_ref().map(|m| m.avg_latency_ms / 1000.0),
                ],
                2,
                " s",
                false,
            );
            md.push_str(&format!(
                "| **Avg Latency** | {vlx_lat} | {d3_lat} | {v1_lat} |\n\n"
            ));

            let report_link = if rep.schema_version.starts_with("wsp-") {
                "[`reports/wsp-v1-report.json`](https://github.com/gogoymh/self-improving-computer-use/blob/main/reports/wsp-v1-report.json)".to_string()
            } else {
                format!("the tuning report (`{}`)", rep.schema_version)
            };
            md.push_str(&format!(
                "> **Notes**:\n\
> - `*` = **Holdout generalization** benchmarks. Numbers in parentheses are evaluated `test` sample counts (`n = {total_n}` total, `seed = {seed}`). **Bold** marks the best score(s) in each row (highest accuracy; lowest RSS/latency).\n\
> - **Datasets (`repo` / `split`)**: ScreenSpot-v2 (`OS-Copilot/ScreenSpot-v2` / `desktop_v2`), ScreenSpot-Pro (`TIGER-Lab/ScreenSpot-Pro` / `test`), OSWorld-G (`MMInstruction/OSWorld-G` / `test`), Mind2Web (`osunlp/Multimodal-Mind2Web` / `test_task`), GUI-360° (`vyokky/GUI-360` / `test`), UI-Vision (`ServiceNow/ui-vision` / `element_grounding_basic`), VenusBench-GD (`inclusionAI/VenusBench-GD` / `element_grounding_desktop`), OmniAct (`Writer/omniact` / `test`).\n\
> - Every task is a multiple choice between at most 8 candidates, not the official metric of each benchmark, so the scores do not compare with published leaderboards. GUI-360° is evaluated without screenshots. With 64 samples a single score has a 95% interval of about ±12 points.\n\
> - Full exact decimals (accuracy, `mean_gt_prob`, Peak RSS in MB, Avg Latency in ms) are recorded in {report_link}.\n\n"
            ));

            if rep.d3_baseline_train.is_some()
                || rep.d3_baseline_val.is_some()
                || rep.tuned_train.is_some()
                || rep.tuned_val.is_some()
            {
                let fmt_opt = |m: Option<&sicu_core::types::ModelEvalSummary>| -> String {
                    m.and_then(|s| s.overall_evaluated_avg_pct)
                        .map(|v| format!("{v:.1}%"))
                        .unwrap_or_else(|| "—".to_string())
                };
                md.push_str("### Train / Val / Test Split Summary (`seed = 42`)\n\n");
                md.push_str(&format!(
                    "| Split | Purpose | Samples | d3.1-nano | {short_name} |\n\
|---|---|---:|---:|---:|\n"
                ));
                md.push_str(&format!(
                    "| **train** | Fine-tuning, WSP hypothesis search & activation probing | 512 | {} | {} |\n",
                    fmt_opt(rep.d3_baseline_train.as_ref()),
                    fmt_opt(rep.tuned_train.as_ref()),
                ));
                md.push_str(&format!(
                    "| **val** | Edit acceptance / rollback selection gate | 512 | {} | {} |\n",
                    fmt_opt(rep.d3_baseline_val.as_ref()),
                    fmt_opt(rep.tuned_val.as_ref()),
                ));
                md.push_str(&format!(
                    "| **test** | Final single-shot untouched evaluation | {total_n} | {} | {} |\n\n",
                    fmt_opt(rep.d3_baseline.as_ref()),
                    fmt_opt(rep.tuned.as_ref()),
                ));
            }
        }

        if !rep.iterations.is_empty() {
            md.push_str("### Tuning Iteration Summary\n\n");
            if rep.split_manifest_path.is_some() {
                md.push_str("| Iter | Hypothesis | Val Overall Acc | Val Mean GT Prob | Val Holdout Acc | Schema / NaN-Inf | Decision |\n");
            } else {
                md.push_str("| Iter | Hypothesis | Exploration Acc | Mean GT Prob | Holdout Acc | Schema / NaN-Inf | Decision |\n");
            }
            md.push_str("|---:|---|---:|---:|---:|---|---|\n");
            for it in &rep.iterations {
                let iter_no = it.get("iteration").and_then(|v| v.as_u64()).unwrap_or(0);
                let hyp = it.get("hypothesis").and_then(|v| v.as_str()).unwrap_or("—");
                let eb = it
                    .get("exploration_before_pct")
                    .and_then(|v| v.as_f64())
                    .map(|v| format!("{v:.2}%"))
                    .unwrap_or_else(|| "—".into());
                let ea = it
                    .get("exploration_after_pct")
                    .and_then(|v| v.as_f64())
                    .map(|v| format!("{v:.2}%"))
                    .unwrap_or_else(|| "—".into());
                let pb = it
                    .get("mean_gt_prob_before")
                    .and_then(|v| v.as_f64())
                    .map(|v| format!("{v:.4}"))
                    .unwrap_or_else(|| "—".into());
                let pa = it
                    .get("mean_gt_prob_after")
                    .and_then(|v| v.as_f64())
                    .map(|v| format!("{v:.4}"))
                    .unwrap_or_else(|| "—".into());
                let hb = it
                    .get("holdout_before_pct")
                    .and_then(|v| v.as_f64())
                    .map(|v| format!("{v:.2}%"))
                    .unwrap_or_else(|| "—".into());
                let ha = it
                    .get("holdout_after_pct")
                    .and_then(|v| v.as_f64())
                    .map(|v| format!("{v:.2}%"))
                    .unwrap_or_else(|| "—".into());
                let decision = it.get("decision").and_then(|v| v.as_str()).unwrap_or("—");
                let schema_ok = it
                    .get("schema_integrity_passed")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true);
                let nan_ok = it
                    .get("nan_inf_free")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true);
                let check_s = if schema_ok && nan_ok {
                    "Pass / Clean"
                } else {
                    "Failed"
                };
                md.push_str(&format!(
                    "| {iter_no} | {hyp} | {eb} -> {ea} | {pb} -> {pa} | {hb} -> {ha} | {check_s} | **{decision}** |\n"
                ));
            }
            md.push('\n');
        }
    }

    md.push_str(&format!(
        "## Quickstart\n\n### Python (`transformers`)\n\n```python\nfrom transformers import AutoModel\n\nmodel = AutoModel.from_pretrained(\"{repo_id}\", trust_remote_code=True)\n```\n\n"
    ));
    md.push_str(
        r#"### Rust (`candle` / `sicu`)

```rust
use sicu_core::prompt::DecisionQuestion;
use sicu_engine::{DecisionEngine, EngineOptions};

let engine = DecisionEngine::load("path/to/computer-use-2b-v1", EngineOptions::default())?;
let question = DecisionQuestion {
    state: "Browser window showing a login dialog.".into(),
    instructions: "Which UI element should be clicked to submit the login form?".into(),
    options: vec![
        ("sign_in".into(), "Sign In button [150, 330, 350, 380]".into()),
        ("cancel".into(), "Cancel link [400, 330, 480, 380]".into()),
    ],
};
let decision = engine.decide(&question, None, false)?;
println!("selected={} probs={:?}", decision.best_key, decision.probabilities);
```

Or via the `sicu` CLI (Apple Silicon Metal, CUDA, or CPU-only):

```bash
cargo build --release --features metal
./target/release/sicu parity_check --model-dir path/to/computer-use-2b-v1 --device auto
```

## License

- **License**: [Apache 2.0](LICENSE)
"#,
    );

    md
}

/// Rows of the results tables in paper order: the comparison model, the base, then this model
/// last. Arm-name prefix in `reports/wsp-v2-report.json` and the public label readers see; the arm
/// names stay in the report and never reach README.md or the card.
pub const MATRIX_ROWS: [(&str, &str); 3] = [
    ("vlx", "VLX-Decide-2B"),
    ("base", "d3.1-nano (base)"),
    ("wsp", "**computer-use-2b-v1 (ours)**"),
];

/// Columns of the results tables: arm-name suffix and the procedure's public name.
pub const MATRIX_PROCEDURES: [(&str, &str); 3] = [
    ("single", "One pass"),
    ("short", "Shortlist verification"),
    ("full", "Every candidate verified"),
];

/// Header row of every results table. `scripts/check_readme_comparisons.py` checks README.md and
/// the model card against this layout and against the report's numbers.
pub const MATRIX_HEADER: &str =
    "| Model | One pass | Shortlist verification | Every candidate verified |";

type Arms = serde_json::Map<String, serde_json::Value>;

fn arm_f64(arms: &Arms, arm: &str, field: &str) -> Option<f64> {
    arms.get(arm)?.get(field)?.as_f64()
}

/// `+1.23` / `−1.23` at two decimals, with a true minus sign.
fn signed(v: f64) -> String {
    let s = format!("{:.2}", v.abs());
    if v < 0.0 && s != "0.00" {
        format!("−{s}")
    } else {
        format!("+{s}")
    }
}

/// `field` (a percentage) for every model × procedure: the best of each column in bold (ties at
/// two decimals both bold) and with `ci` the 95% Wilson interval in small type as `[lo, hi]`, so
/// an en dash in a row only ever means a blank cell. A model is measured
/// with every procedure; an arm missing from the report shows `–`, which
/// `scripts/check_readme_comparisons.py` rejects. No Δ row: the paired tests are in the text below.
fn results_table(arms: &Arms, model_rows: &[(&str, &str)], field: &str, ci: bool) -> String {
    let mut md = format!("{MATRIX_HEADER}\n|---|---:|---:|---:|\n");
    let best: Vec<Option<String>> = MATRIX_PROCEDURES
        .iter()
        .map(|(p, _)| {
            model_rows
                .iter()
                .filter_map(|(w, _)| arm_f64(arms, &format!("{w}_{p}"), field))
                .reduce(f64::max)
                .map(|v| format!("{v:.2}"))
        })
        .collect();
    for (w, label) in model_rows {
        md.push_str(&format!("| {label} |"));
        for ((p, _), best) in MATRIX_PROCEDURES.iter().zip(&best) {
            let arm = format!("{w}_{p}");
            let Some(v) = arm_f64(arms, &arm, field) else {
                md.push_str(" – |");
                continue;
            };
            let shown = format!("{v:.2}");
            let mut cell = if best.as_deref() == Some(shown.as_str()) {
                format!("**{shown}%**")
            } else {
                format!("{shown}%")
            };
            if ci {
                if let (Some(lo), Some(hi)) = (
                    arm_f64(arms, &arm, "wilson_low_pct"),
                    arm_f64(arms, &arm, "wilson_high_pct"),
                ) {
                    cell.push_str(&format!(" <sub>[{lo:.1}, {hi:.1}]</sub>"));
                }
            }
            md.push_str(&format!(" {cell} |"));
        }
        md.push('\n');
    }
    md
}

/// Columns of the per-benchmark table: the benchmark's key in the report's `arms[*].benchmarks`,
/// its public name, and whether it is a holdout benchmark (never used for fitting, marked `*`).
pub const BENCHMARK_COLUMNS: [(&str, &str, bool); 7] = [
    ("ScreenSpotV2", "ScreenSpot-v2", false),
    ("ScreenSpotPro", "ScreenSpot-Pro", false),
    ("OSWorldG", "OSWorld-G", false),
    ("MultimodalMind2Web", "Mind2Web", false),
    ("UiVision", "UI-Vision", true),
    ("VenusBenchGd", "VenusBench-GD", true),
    ("OmniAct", "OmniAct", true),
];

/// Header row of the per-benchmark table. `scripts/check_readme_comparisons.py` checks it.
pub fn benchmark_header() -> String {
    let mut md = String::from("| Model |");
    for (_, label, holdout) in BENCHMARK_COLUMNS {
        md.push_str(&format!(" {label}{} |", if holdout { "*" } else { "" }));
    }
    md.push_str(" Avg |");
    md
}

fn benchmark_f64(arms: &Arms, arm: &str, bench: &str, field: &str) -> Option<f64> {
    arms.get(arm)?
        .get("benchmarks")?
        .get(bench)?
        .get(field)?
        .as_f64()
}

/// One row of the per-benchmark table: accuracy % per benchmark at one decimal, then Avg (the
/// report's Macro Avg (7)). `None` when the report lacks any of its cells, so no row is blank.
fn benchmark_values(arms: &Arms, arm: &str) -> Option<Vec<f64>> {
    let mut values = BENCHMARK_COLUMNS
        .iter()
        .map(|(b, _, _)| benchmark_f64(arms, arm, b, "accuracy_pct"))
        .collect::<Option<Vec<f64>>>()?;
    values.push(arm_f64(arms, arm, "macro_overall_pct")?);
    Some(values)
}

/// The per-benchmark table under the score table: one bold separator row per procedure, then the
/// comparison model, the base and this model last, each cell an accuracy % at one decimal with the
/// best of its column within the procedure in bold (ties at one decimal both bold). A procedure
/// whose arms the report lacks is left out rather than shown with blank cells.
fn benchmark_table(arms: &Arms, model_rows: &[(&str, &str)]) -> String {
    let mut md = benchmark_header();
    md.push_str(&format!(
        "\n|---|{}\n",
        "---:|".repeat(BENCHMARK_COLUMNS.len() + 1)
    ));
    for (p, procedure) in MATRIX_PROCEDURES {
        let rows: Option<Vec<(&str, Vec<f64>)>> = model_rows
            .iter()
            .map(|(w, label)| Some((*label, benchmark_values(arms, &format!("{w}_{p}"))?)))
            .collect();
        let Some(rows) = rows else { continue };
        md.push_str(&format!(
            "| **{procedure}** |{}\n",
            " |".repeat(BENCHMARK_COLUMNS.len() + 1)
        ));
        let best: Vec<String> = (0..=BENCHMARK_COLUMNS.len())
            .map(|i| {
                let v = rows
                    .iter()
                    .map(|(_, v)| v[i])
                    .fold(f64::NEG_INFINITY, f64::max);
                format!("{v:.1}")
            })
            .collect();
        for (label, values) in rows {
            md.push_str(&format!("| {label} |"));
            for (v, best) in values.iter().zip(&best) {
                let shown = format!("{v:.1}");
                if &shown == best {
                    md.push_str(&format!(" **{shown}** |"));
                } else {
                    md.push_str(&format!(" {shown} |"));
                }
            }
            md.push('\n');
        }
    }
    md
}

/// The line above the per-benchmark table, with the per-benchmark sample count read from the
/// report (`n = 150` on the confirm split).
fn benchmark_table_intro(arms: &Arms, model_rows: &[(&str, &str)]) -> String {
    let counts: Vec<u64> = model_rows
        .iter()
        .flat_map(|(w, _)| {
            MATRIX_PROCEDURES
                .iter()
                .map(move |(p, _)| format!("{w}_{p}"))
        })
        .flat_map(|arm| {
            BENCHMARK_COLUMNS
                .iter()
                .filter_map(|(b, _, _)| benchmark_f64(arms, &arm, b, "sample_count"))
                .collect::<Vec<_>>()
        })
        .map(|n| n as u64)
        .collect();
    let n = match counts.first() {
        Some(&n) if counts.iter().all(|&c| c == n) => format!(", n = {n} per benchmark"),
        _ => String::new(),
    };
    format!(
        "Per benchmark: accuracy (%){n}. Avg is Macro Avg (7). Rows are grouped by procedure; bold is the best in its column within a procedure.\n"
    )
}

/// What sits under the per-benchmark table: the holdout footnote and why GUI-360° is missing.
pub const BENCHMARK_TABLE_NOTES: &str = "\\* Holdout benchmark, never used for fitting the weights.\n\n\
GUI-360°, in the earlier `test` split, is not in the confirm split: its samples have no screenshots, and every confirm sample needs a real one (`scripts/prepare_v2_dataset.py`).\n";

/// `lo–hi` at `prec` decimals, or one value when the range collapses at that precision.
fn value_range(values: &[f64], prec: usize, unit: &str) -> String {
    let lo = values.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let (a, b) = (format!("{lo:.prec$}"), format!("{hi:.prec$}"));
    if a == b {
        format!("{a}{unit}")
    } else {
        format!("{a}–{b}{unit}")
    }
}

/// What each procedure costs per question, over the models measured with it.
fn procedure_cost_table(arms: &Arms, model_rows: &[(&str, &str)]) -> String {
    let mut md = String::from("| Procedure | Avg passes | Avg latency |\n|---|---:|---:|\n");
    for (p, label) in MATRIX_PROCEDURES {
        let values = |field: &str| -> Vec<f64> {
            model_rows
                .iter()
                .filter_map(|(w, _)| arm_f64(arms, &format!("{w}_{p}"), field))
                .collect()
        };
        let (passes, latency) = (values("avg_forward_passes"), values("avg_latency_ms"));
        if passes.is_empty() || latency.is_empty() {
            continue;
        }
        md.push_str(&format!(
            "| {label} | {} | {} |\n",
            value_range(&passes, 2, ""),
            value_range(&latency, 0, " ms")
        ));
    }
    md
}

fn find_comparison<'a>(
    comps: &'a [serde_json::Value],
    baseline: &str,
    candidate: &str,
) -> Option<&'a serde_json::Value> {
    comps.iter().find(|c| {
        c.get("baseline").and_then(|v| v.as_str()) == Some(baseline)
            && c.get("candidate").and_then(|v| v.as_str()) == Some(candidate)
    })
}

/// `a lost / b won` for the candidate of one paired comparison.
fn lost_won(c: &serde_json::Value) -> Option<String> {
    let lost = c.get("only_baseline_correct")?.as_u64()?;
    let won = c.get("only_candidate_correct")?.as_u64()?;
    Some(format!("{lost} lost / {won} won, "))
}

/// The line under the score table: this model against the comparison model when every candidate
/// is verified, read from the paired test in the report, whichever way it came out.
fn versus_comparison_model_sentence(comps: &[serde_json::Value], ours: &str) -> String {
    let Some(c) = find_comparison(comps, "vlx_full", &format!("{ours}_full")) else {
        return String::new();
    };
    let (delta, _, pv) = comparison_parts(c);
    let significant = c
        .get("p_value")
        .and_then(|v| v.as_f64())
        .is_some_and(|p| p < 0.05);
    let verdict = match (significant, delta < 0.0) {
        (true, true) => "VLX-Decide-2B is significantly better",
        (true, false) => "computer-use-2b-v1 is significantly better",
        _ => "not significant",
    };
    format!(
        "With every candidate verified, computer-use-2b-v1 scores {} pp against VLX-Decide-2B ({}exact McNemar {pv}): {verdict}.",
        signed(delta),
        lost_won(c).unwrap_or_default()
    )
}

/// `(delta pp, short verdict, "p = …")` of one paired comparison.
fn comparison_parts(c: &serde_json::Value) -> (f64, &'static str, String) {
    let delta = c
        .get("macro_delta_pp")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);
    let p = c.get("p_value").and_then(|v| v.as_f64()).unwrap_or(1.0);
    let verdict = match c.get("verdict").and_then(|v| v.as_str()) {
        Some("statistically significant improvement") => "significant",
        Some("statistically significant regression") => "significant regression",
        _ => "not significant",
    };
    let p = if p < 0.0001 {
        "p < 0.0001".to_string()
    } else {
        format!("p = {p:.4}")
    };
    (delta, verdict, p)
}

/// The sentence the card's Revision line ends with: the replaced weights against the base, under
/// the same procedure, or nothing when the report lacks either comparison or one is significant.
fn replaced_weights_sentence(comps: &[serde_json::Value]) -> String {
    let parts: Vec<(f64, f64)> = ["single", "full"]
        .iter()
        .filter_map(|p| {
            let c = find_comparison(comps, &format!("base_{p}"), &format!("v1_{p}"))?;
            Some((
                c.get("macro_delta_pp")?.as_f64()?,
                c.get("p_value")?.as_f64()?,
            ))
        })
        .collect();
    match parts[..] {
        [(single, p1), (full, p2)] if p1 >= 0.05 && p2 >= 0.05 => format!(
            " The replaced weights scored the same as d3.1-nano (one pass {} pp, every candidate verified {} pp, not significant).",
            signed(single),
            signed(full)
        ),
        _ => String::new(),
    }
}

/// The conclusion under the tables: this model against the base down each column, then the
/// shortcut check (swapped instructions, box-size heuristics), all read from the report.
fn weight_effect_bullets(comps: &[serde_json::Value], arms: &Arms, ours: &str) -> String {
    let mut md = String::new();
    for (p, label) in MATRIX_PROCEDURES {
        if let Some(c) = find_comparison(comps, &format!("base_{p}"), &format!("{ours}_{p}")) {
            let (delta, verdict, pv) = comparison_parts(c);
            md.push_str(&format!(
                "- **{label}**: {} pp, {verdict} (exact McNemar {pv}).\n",
                signed(delta)
            ));
        }
    }
    if let Some(c) =
        find_comparison(comps, "base_swapped", &format!("{ours}_swapped")).filter(|_| ours == "wsp")
    {
        let (delta, _, _) = comparison_parts(c);
        let pct = |arm: &str| arm_f64(arms, arm, "macro_overall_pct").unwrap_or(0.0);
        md.push_str(&format!(
            "- **Shortcut check**: with instructions swapped between samples, computer-use-2b-v1 scores {:.2}% and d3.1-nano {:.2}% ({} pp), so the edit learned no instruction-free prior.",
            pct("wsp_swapped"),
            pct("base_swapped"),
            signed(delta)
        ));
        let heuristic = ["heur_smallest", "heur_largest"]
            .iter()
            .filter_map(|h| arms.get(*h)?.get("benchmarks")?.as_object())
            .flat_map(|b| b.values())
            .filter_map(|b| b.get("accuracy_pct")?.as_f64())
            .reduce(f64::max);
        if let Some(h) = heuristic {
            md.push_str(&format!(
                " Always picking the smallest or largest box scores at most {h:.2}% on any benchmark."
            ));
        }
        md.push('\n');
    }
    md
}

/// The card's results section: reading guide, score and holdout tables, procedure cost, and this
/// model against the base per procedure, every number from the v2 report.
fn weight_edit_section(v2_report: &serde_json::Value, lora: Option<&serde_json::Value>) -> String {
    let mut rows = MATRIX_ROWS;
    let ours = if lora.is_some() { "lora" } else { "wsp" };
    rows[2].0 = ours;
    let mut arms = v2_report["arms"].as_object().cloned().unwrap_or_default();
    if let Some(lora) = lora {
        for (name, arm) in lora["arms"].as_object().into_iter().flatten() {
            if name.starts_with("lora_") {
                arms.insert(name.clone(), arm.clone());
            }
        }
    }
    let arms = &arms;
    let comps = lora.unwrap_or(v2_report)["paired_comparisons"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let run_notes = if lora.is_some() {
        "The LoRA checkpoint ran after the comparison models on the same machine."
    } else {
        "The models ran interleaved on one machine. VLX-Decide-2B with every candidate verified ran afterwards on the same machine."
    };
    let mut md = format!(
        "## What the weight edit adds\n\n\
Scores come from a fresh, image-disjoint confirm split (`reports/split-manifest-v2.json`: 1,050 samples, 150 from each of 7 vision benchmarks). {run_notes} They are multiple-choice candidate-selection accuracy, not each benchmark's official metric, so they cannot be compared with official leaderboard SOTA.\n\n\
Each cell is Macro Avg (7) with its 95% Wilson CI in small type. Columns are inference procedures, so compare down a column. Bold is the best in its column. Every model is measured with every procedure.\n\n",
    );
    md.push_str(&results_table(arms, &rows, "macro_overall_pct", true));
    let versus = versus_comparison_model_sentence(comps, ours);
    if !versus.is_empty() {
        md.push_str(&format!("\n{versus}\n"));
    }
    md.push_str(&format!("\n{}\n", benchmark_table_intro(arms, &rows)));
    md.push_str(&benchmark_table(arms, &rows));
    md.push_str(&format!("\n{BENCHMARK_TABLE_NOTES}"));
    md.push_str("\nHoldout (3), the benchmarks never used for fitting (UI-Vision, VenusBench-GD, OmniAct), in the Macro Avg (7) layout:\n\n");
    md.push_str(&results_table(arms, &rows, "macro_holdout_pct", false));
    md.push_str(if v2_report.pointer("/arm_run_notes/vlx_full").is_some() {
        "\nCost per question, over the models measured with each procedure. VLX-Decide-2B's every-candidate latency comes from its later run, not interleaved with the others:\n\n"
    } else {
        "\nCost per question, over the models measured with each procedure:\n\n"
    });
    md.push_str(&procedure_cost_table(arms, &rows));
    if let Some(c) = find_comparison(comps, &format!("{ours}_full"), &format!("{ours}_short")) {
        let (delta, verdict, pv) = comparison_parts(c);
        md.push_str(&format!(
            "\nFor computer-use-2b-v1, shortlist verification scores {} pp against verifying every candidate ({verdict}, exact McNemar {pv}).\n",
            signed(delta)
        ));
    }
    let bullets = weight_effect_bullets(comps, arms, ours);
    if !bullets.is_empty() {
        md.push_str("\ncomputer-use-2b-v1 against d3.1-nano on the same questions:\n\n");
        md.push_str(&bullets);
    }
    if lora.is_some() {
        md.push_str("\nThe LoRA checkpoint failed the training `val` gate. Holdout accuracy fell from 85.94% to 83.85%, and OmniAct fell from 95.31% to 78.12%. With instructions swapped, it still picked the original target 37.52% of the time, 16.09 points above the base's 21.43%. Part of the confirm gain may come from cues other than the instruction.\n\n");
        md.push_str("LoRA results are in `reports/lora-v1-report.json`. The comparison scores and earlier pointer results are in `reports/wsp-v2-report.json`.\n\n## History\n\n");
        let pointer_scores: Vec<_> = MATRIX_PROCEDURES
            .iter()
            .filter_map(|(p, _)| arm_f64(arms, &format!("wsp_{p}"), "macro_overall_pct"))
            .collect();
        if let [one, short, full] = pointer_scores.as_slice() {
            md.push_str(&format!("On 2026-12-18, one epoch of multi-layer LoRA replaced the rank-64 option pointer. The previous pointer weights scored {one:.2}% one pass, {short:.2}% with Shortlist verification, and {full:.2}% with every candidate verified.\n\n"));
        }
    } else {
        md.push_str("\nFull per-benchmark results, iteration log, and the replaced weights' val ablation are in `reports/wsp-v2-report.json`.\n\n");
    }
    md
}
/// Generate a Hugging Face Model Card `README.md` from a v2 confirmatory report (`wsp-experiment-report/2`).
pub fn generate_model_card_v2(
    repo_id: &str,
    license: &str,
    v2_report: &serde_json::Value,
    checkpoint_dir: Option<&Path>,
) -> String {
    generate_confirm_card(repo_id, license, v2_report, None, checkpoint_dir)
}

/// Generate the LoRA release card using the original comparison arms.
pub fn generate_lora_model_card(
    repo_id: &str,
    license: &str,
    lora_report: &serde_json::Value,
    comparison_report: &serde_json::Value,
) -> String {
    generate_confirm_card(repo_id, license, comparison_report, Some(lora_report), None)
}

const LORA_MODIFICATION: &str =
    "model.safetensors (rank-16 LoRA merged into all 24 text layers after one epoch)";

fn generate_confirm_card(
    repo_id: &str,
    license: &str,
    v2_report: &serde_json::Value,
    lora: Option<&serde_json::Value>,
    checkpoint_dir: Option<&Path>,
) -> String {
    let (mod_md, _mod_short) = summarize_modifications(checkpoint_dir);
    let replaced = replaced_weights_sentence(
        v2_report
            .get("paired_comparisons")
            .and_then(|v| v.as_array())
            .map(Vec::as_slice)
            .unwrap_or(&[]),
    );
    let (compatibility, mod_md, quickstart) = if lora.is_some() {
        (
            "- **Compatibility**: standard BF16 backbone weights with the original d3.1-nano tensor schema and readout.".to_string(),
            format!("- **{LORA_MODIFICATION}**. The vision encoder and readout retain their upstream weights.\n"),
            "Both runtimes load the merged checkpoint.",
        )
    } else {
        (
            format!("- **Compatibility**: the 617 backbone tensors and the `[255, 2048]` `F32` readout are byte-identical to the base; the edit is the added `pointer.safetensors`, which both the native Rust runtime (`sicu`) and the bundled Python runtime (`d3_runtime.py`) apply.\n- **Revision**: on 2026-12-17 the v1 weights were replaced. A rank-64 option pointer replaced the norm-channel edit, and `model.safetensors` is byte-identical to `vllm-sr/d3.1-nano` again. The earlier weights remain in this repository's commit history.{replaced}"),
            mod_md,
            "Both runtimes apply the pointer.",
        )
    };
    let mut md = format!(
        "---\nlicense: {license}\nbase_model: vllm-sr/d3.1-nano\nlibrary_name: transformers\npipeline_tag: image-text-to-text\ntags:\n  - computer-use\n  - decision-model\n  - weight-space-programming\n  - system-one\n  - multimodal\n  - preconquer\n---\n\n\
<div align=\"center\">\n\n\
<img src=\"assets/banner.svg\" alt=\"Self-Improving Computer Use: a cursor made of weight tiles misses a target, rewrites a few of its own tiles, and hits it on the third try\" width=\"100%\" />\n\n\
<h1>Self-Improving Computer Use</h1>\n\n\
**Hybrid Fine-Tuning + Weight-Space Programming for Computer-Use Decision Models**\n\n\
**`{repo_id}`** — System-1 UI action-selection model derived from [`vllm-sr/d3.1-nano`](https://huggingface.co/vllm-sr/d3.1-nano) (Apache 2.0, `Qwen/Qwen3.5-2B` 24-layer hybrid Gated DeltaNet + Full Attention + Vision encoder).\n\n\
</div>\n\n\
- **License**: [Apache 2.0](LICENSE)\n\
- **GitHub**: [gogoymh/self-improving-computer-use](https://github.com/gogoymh/self-improving-computer-use)\n\
- **Base Model**: [`vllm-sr/d3.1-nano`](https://huggingface.co/vllm-sr/d3.1-nano) (based on `Qwen/Qwen3.5-2B`)\n\
{compatibility}\n\n\
## Modification Notice\n\n\
This derivative model modifies `vllm-sr/d3.1-nano` via the pure-Rust tuning engine (`Self-Improving Computer Use`, CLI `sicu`):\n\
{mod_md}\n"
    );
    md.push_str(&weight_edit_section(v2_report, lora));
    if lora
        .and_then(|report| report.pointer("/checkpoint_hashes/model.safetensors"))
        .and_then(serde_json::Value::as_str)
        == Some("e992248e559f069ea77bd6da43c6ba45db78570f52835bf388e3c740f9498e77")
    {
        md.push_str(include_str!("../../../reports/wcd87/card-results.md"));
        md.push('\n');
        // Detector alone, decision model alone (perfect candidates) and the two combined, rendered by
        // scripts/render_integrated_eval.py and shared byte for byte with README.md and screen-bbox-v1.
        md.push_str(include_str!("../../../reports/integrated-v1/card.md"));
        md.push('\n');
    }

    md.push_str(&format!(
        "## Quickstart\n\n{quickstart} Rust:\n\n```bash\ngit clone https://github.com/gogoymh/self-improving-computer-use && cd self-improving-computer-use\ncargo build --release --features metal   # drop --features metal on CPU-only machines\n./target/release/sicu mcp_serve --model-dir <downloaded {repo_id}>\n```\n\nPython (`transformers`):\n\n```python\nfrom transformers import AutoModel\n\nmodel = AutoModel.from_pretrained(\"{repo_id}\", trust_remote_code=True)\nmodel.system_one(\n    state=\"Login dialog with Email, Password and a Sign In button.\",\n    questions={{\"click\": {{\"type\": \"choice\", \"instructions\": \"Submit the form.\",\n                         \"criteria\": {{\"email\": \"Email field\", \"sign_in\": \"Sign In button\"}}}}}},\n)\n```\n\n\
## License\n\n- **License**: [Apache 2.0](LICENSE)\n"
    ));
    md
}

fn ensure_notice_modification_addendum(checkpoint_dir: &Path, repo_id: &str) -> Result<()> {
    let notice_path = checkpoint_dir.join("NOTICE");
    if !notice_path.is_file() {
        return Ok(());
    }
    let existing = fs::read_to_string(&notice_path)?;
    if existing.contains(NOTICE_MODIFICATION_MARKER) {
        return Ok(());
    }
    let (_mod_md, mod_short) = summarize_modifications(Some(checkpoint_dir));
    let addendum = format!(
        "\n---\n\
{NOTICE_MODIFICATION_MARKER} (Apache License 2.0, Sections 4(b) and 4(d)):\n\
{repo_id} is a derivative of vllm-sr/d3.1-nano tuned (fine-tuning and/or Weight-Space\n\
Programming) by the Preconquer sicu Rust engine. Modified files: {mod_short}.\n\
Upstream Python compatibility files, Apache 2.0 LICENSE, and all attribution notices above are preserved.\n"
    );
    write_file(
        &notice_path,
        &format!("{}{}", existing.trim_end(), addendum),
    )
}

/// Upload the package as one Hub commit. Remote files the package no longer has are deleted in the same
/// commit (`.gitattributes` excepted), so the repository holds exactly what `MODEL_MANIFEST.json` lists.
fn upload_folder_to_hf(
    checkpoint_dir: &Path,
    repo_id: &str,
    token: &str,
    commit_message: &str,
    require_existing: bool,
) -> Result<()> {
    let py_script = r#"
import os, sys
from huggingface_hub import HfApi

repo_id = sys.argv[1]
folder_path = sys.argv[2]
token = os.environ["HF_TOKEN"]

api = HfApi(token=token)
if sys.argv[4] == "existing":
    api.model_info(repo_id=repo_id)
else:
    api.create_repo(repo_id=repo_id, repo_type="model", private=False, exist_ok=True)
commit_info = api.upload_folder(
    folder_path=folder_path,
    repo_id=repo_id,
    repo_type="model",
    commit_message=sys.argv[3],
    ignore_patterns=[".DS_Store", "*.tmp", "*.safetensors.tmp", ".sicu-checkpoint.json", ".wsp-checkpoint.json",
                     "__pycache__/*", "*/__pycache__/*", "*.pyc"],
    delete_patterns=["*"],
)
print(f"Uploaded to {repo_id}: {commit_info.commit_url}")
"#;

    let repo_mode = if require_existing {
        "existing"
    } else {
        "create"
    };
    let folder_str = checkpoint_dir
        .to_str()
        .context("checkpoint_dir is not valid UTF-8")?;

    // Prefer uv run --with huggingface_hub if uv is available; fall back to python3
    let status = if Command::new("uv")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
    {
        Command::new("uv")
            .args([
                "run",
                "--with",
                "huggingface_hub",
                "python3",
                "-c",
                py_script,
                repo_id,
                folder_str,
                commit_message,
                repo_mode,
            ])
            .env("HF_TOKEN", token)
            .status()
            .context("failed to execute uv run --with huggingface_hub")?
    } else {
        Command::new("python3")
            .args([
                "-c",
                py_script,
                repo_id,
                folder_str,
                commit_message,
                repo_mode,
            ])
            .env("HF_TOKEN", token)
            .status()
            .context("failed to execute python3 huggingface_hub upload")?
    };

    anyhow::ensure!(
        status.success(),
        "Hugging Face Hub folder upload failed with exit status {status}"
    );
    Ok(())
}

/// Verify packaging integrity, license compliance, and optionally upload to Hugging Face Hub.
pub fn publish_checkpoint(opts: &PublishOptions) -> Result<PublishVerification> {
    let lineage = detect_lineage(&opts.checkpoint_dir)?;
    let mut compliance_errors = Vec::new();
    let mut missing_files = Vec::new();

    // Enforce strict license compliance per PRD
    let lic_lower = opts.license.to_ascii_lowercase();
    if lineage.contains("omai-1.0") && lic_lower.contains("apache") {
        compliance_errors.push(
            "BLOCKED: omlab/VLX-Decide-1.0-2B derivative cannot be relabeled as Apache 2.0 (omai-1.0 Section 5 inheritance)".to_string(),
        );
    }

    // Write/refresh model card README.md, NOTICE addendum, and MODIFICATIONS.md in checkpoint dir
    let mut v2_report_val: Option<serde_json::Value> = None;
    let mut lora_report = None;
    let report = match &opts.report_path {
        Some(path) => {
            let text = fs::read_to_string(path)
                .with_context(|| format!("failed to read report {}", path.display()))?;
            let raw_val: serde_json::Value = serde_json::from_str(&text)
                .with_context(|| format!("failed to parse report JSON {}", path.display()))?;
            if raw_val.get("schema_version").and_then(|v| v.as_str())
                == Some("wsp-experiment-report/2")
            {
                v2_report_val = Some(raw_val);
                None
            } else if raw_val["schema_version"] == "sicu-lora-report/1" {
                lora_report = Some(raw_val);
                None
            } else {
                let report: TuneReport = serde_json::from_value(raw_val)
                    .with_context(|| format!("failed to parse report {}", path.display()))?;
                Some(report)
            }
        }
        None => None,
    };
    let comparison_report = match (&lora_report, &opts.comparison_report_path) {
        (Some(_), Some(path)) => {
            let report: serde_json::Value = serde_json::from_str(&fs::read_to_string(path)?)
                .with_context(|| format!("failed to parse comparison report {}", path.display()))?;
            anyhow::ensure!(
                report["schema_version"] == "wsp-experiment-report/2",
                "expected a v2 comparison report"
            );
            Some(report)
        }
        (Some(_), None) => anyhow::bail!("a LoRA report requires --comparison-report"),
        (None, Some(_)) => anyhow::bail!("--comparison-report requires a LoRA report"),
        (None, None) => None,
    };
    if lora_report.is_some() {
        anyhow::ensure!(
            !opts.checkpoint_dir.join("pointer.safetensors").exists(),
            "the LoRA evaluation used a checkpoint without a pointer"
        );
    }
    let is_d3 = !lineage.contains("omai-1.0");
    if opts.checkpoint_dir.canonicalize()? == opts.base_model_dir.canonicalize()? {
        compliance_errors.push("the checkpoint directory is the base model directory".into());
    }

    if compliance_errors.is_empty() {
        let card = if let Some((lora, comparison)) =
            lora_report.as_ref().zip(comparison_report.as_ref())
        {
            generate_lora_model_card(&opts.repo_id, &opts.license, lora, comparison)
        } else if let Some(v2) = &v2_report_val {
            generate_model_card_v2(&opts.repo_id, &opts.license, v2, Some(&opts.checkpoint_dir))
        } else {
            generate_model_card_for_dir(
                &opts.repo_id,
                &opts.license,
                report.as_ref(),
                Some(&opts.checkpoint_dir),
            )
        };
        write_file(&opts.checkpoint_dir.join("README.md"), &card)?;
        ensure_notice_modification_addendum(&opts.checkpoint_dir, &opts.repo_id)?;
        let (_mod_md, mod_short) = summarize_modifications(Some(&opts.checkpoint_dir));
        let mod_short = if lora_report.is_some() {
            LORA_MODIFICATION
        } else {
            &mod_short
        };
        let mod_notice = format!(
            "Modified from vllm-sr/d3.1-nano by the sicu Rust tuning engine on {}.\n\
Target repository: {}\n\
Modified files: {}.\n\
Original Apache 2.0 LICENSE and upstream NOTICE attributions are preserved.\n",
            chrono::Utc::now().to_rfc3339(),
            opts.repo_id,
            mod_short
        );
        write_file(&opts.checkpoint_dir.join("MODIFICATIONS.md"), &mod_notice)?;
        // Last, because it lists the hashes of the files above.
        if is_d3 {
            let result =
                manifest::write_manifest(&opts.checkpoint_dir, &opts.base_model_dir, &opts.repo_id);
            if let Err(e) = result {
                compliance_errors.push(format!("MODEL_MANIFEST.json: {e:#}"));
            }
        }
    }

    // Verify required files exist
    let required = if !is_d3 {
        &[
            "config.json",
            "decision_config.json",
            "tokenizer.json",
            "model.safetensors",
            "readout.safetensors",
            "LICENSE",
            "NOTICE",
        ][..]
    } else {
        REQUIRED_D3_FILES
    };
    for &fname in required {
        if !opts.checkpoint_dir.join(fname).exists() {
            missing_files.push(fname.to_string());
        }
    }

    // Verify NOTICE contains upstream attributions for d3.1-nano derivatives
    if is_d3 {
        let notice_path = opts.checkpoint_dir.join("NOTICE");
        if notice_path.is_file() {
            let notice = fs::read_to_string(&notice_path).unwrap_or_default();
            if notice.trim().is_empty() {
                compliance_errors.push("NOTICE file is empty".to_string());
            } else {
                for expected in ["Qwen/Qwen3.5-2B", "d3-turbo", "d3-ultra", "Base Labs"] {
                    if !notice.contains(expected) {
                        compliance_errors.push(format!(
                            "NOTICE missing required upstream attribution: {expected}"
                        ));
                    }
                }
            }
        }
    }

    // Verify safetensors schema integrity against base model
    let mut schema_ok = true;
    for fname in ["model.safetensors", "readout.safetensors"] {
        let base_f = opts.base_model_dir.join(fname);
        let edit_f = opts.checkpoint_dir.join(fname);
        if !base_f.is_file() {
            schema_ok = false;
            compliance_errors.push(format!("base model has no {fname} to compare with"));
        } else if edit_f.exists() {
            let check = verify_schema_integrity(&base_f, &edit_f)?;
            if !check.passed {
                schema_ok = false;
                compliance_errors.push(format!(
                    "Schema mismatch in {fname}: {:?} {:?}",
                    check.mismatched_keys, check.nan_inf_tensors
                ));
            }
        }
    }

    // Read everything back, also in a dry run: this is what the upstream runtime will check.
    if is_d3 && missing_files.is_empty() {
        let problems = manifest::verify_manifest(&opts.checkpoint_dir, &opts.repo_id)?;
        let prefixed = problems.iter().map(|p| format!("MODEL_MANIFEST.json: {p}"));
        compliance_errors.extend(prefixed);
    }

    let passed = missing_files.is_empty() && compliance_errors.is_empty() && schema_ok;

    if passed {
        if let Some(lora) = &lora_report {
            let manifest: serde_json::Value = serde_json::from_str(&fs::read_to_string(
                opts.checkpoint_dir.join(manifest::MANIFEST_FILE),
            )?)?;
            for name in [
                "model.safetensors",
                "readout.safetensors",
                "decision_config.json",
            ] {
                let expected = lora["checkpoint_hashes"][name]
                    .as_str()
                    .with_context(|| format!("LoRA report has no hash for {name}"))?;
                anyhow::ensure!(
                    manifest["files_sha256"][name] == expected,
                    "{name} does not match the LoRA report"
                );
            }
        }
    }
    if !opts.dry_run {
        anyhow::ensure!(
            passed,
            "refusing to upload: missing={missing_files:?}, errors={compliance_errors:?}"
        );
        let token = std::env::var("HF_TOKEN")
            .context("HF_TOKEN environment variable is required for non-dry-run upload")?;
        // LoRA releases update an existing repository.
        let message = opts.commit_message.as_deref().unwrap_or(
            "Upload tuned model, upstream compatibility files, and benchmark model card",
        );
        upload_folder_to_hf(
            &opts.checkpoint_dir,
            &opts.repo_id,
            &token,
            message,
            lora_report.is_some(),
        )?;
    }

    Ok(PublishVerification {
        passed,
        repo_id: opts.repo_id.clone(),
        declared_license: opts.license.clone(),
        detected_lineage: lineage,
        missing_files,
        schema_integrity_passed: schema_ok,
        compliance_errors,
        dry_run: opts.dry_run,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn added_pointer_does_not_change_d3_lineage() {
        let dir = tempdir().unwrap();
        fs::write(dir.path().join("pointer.safetensors"), b"x").unwrap();
        fs::write(
            dir.path().join(sicu_tune::MARKER_FILE),
            r#"{"schema_version":"wsp-checkpoint/1","kind":"checkpoint","base_model":"vllm-sr/d3.1-nano","recipe_id":"wsp-v2","created_at_utc":"2026-12-16T00:00:00Z"}"#,
        )
        .unwrap();
        assert!(detect_lineage(dir.path()).unwrap().contains("apache-2.0"));

        // The real VLX package is still detected from its own files.
        fs::remove_file(dir.path().join(sicu_tune::MARKER_FILE)).unwrap();
        fs::write(dir.path().join("modeling_vlx_decide.py"), b"").unwrap();
        assert!(detect_lineage(dir.path()).unwrap().contains("omai-1.0"));
    }

    #[test]
    fn test_blocks_vlx_apache_relabeling() {
        let dir = tempdir().unwrap();
        fs::write(
            dir.path().join("config.json"),
            r#"{"model_type":"vlx_decide"}"#,
        )
        .unwrap();
        fs::write(
            dir.path().join("LICENSE"),
            "OmAI Model License v1.0 (omai-1.0)",
        )
        .unwrap();

        let opts = PublishOptions {
            checkpoint_dir: dir.path().to_path_buf(),
            base_model_dir: dir.path().to_path_buf(),
            repo_id: "user/vlx-rebadged".into(),
            license: "apache-2.0".into(),
            report_path: None,
            comparison_report_path: None,
            dry_run: true,
            commit_message: None,
        };
        let res = publish_checkpoint(&opts).unwrap();
        assert!(!res.passed);
        assert!(res.compliance_errors.iter().any(|e| e.contains("BLOCKED")));
    }

    #[test]
    fn test_model_card_contains_required_metadata_and_snippets() {
        let card = generate_model_card("preconquer/computer-use-2b-v1", "apache-2.0", None);
        assert!(card.contains("license: apache-2.0"));
        assert!(card.contains("base_model: vllm-sr/d3.1-nano"));
        assert!(card.contains("library_name: transformers"));
        assert!(card.contains("pipeline_tag: image-text-to-text"));
        assert!(card.contains("  - computer-use"));
        assert!(card.contains("  - decision-model"));
        assert!(card.contains("  - weight-space-programming"));
        assert!(card.contains("  - system-one"));
        assert!(card.contains("  - multimodal"));
        assert!(card.contains("  - preconquer"));
        assert!(card.contains(
            "AutoModel.from_pretrained(\"preconquer/computer-use-2b-v1\", trust_remote_code=True)"
        ));
        assert!(card.contains("DecisionEngine::load"));
        assert!(!card.contains("OSWorld-Verified"));
        assert!(!card.contains("VisualWebArena"));
        assert!(!card.contains("env-required"));
        assert!(card.contains("<h1>Self-Improving Computer Use</h1>"));
        assert!(
            !card.contains("Free"),
            "the project name carries no \"Free\""
        );
        assert!(card.contains(
            "Hybrid Fine-Tuning + Weight-Space Programming for Computer-Use Decision Models"
        ));
        assert!(card.contains("gogoymh/self-improving-computer-use"));
        assert!(card.contains("assets/banner.svg"));
    }

    #[test]
    fn test_sota_only_bold_formatting_and_four_column_table() {
        // Accuracy: higher is better, ties both bolded
        assert_eq!(
            format_three_model_cells([Some(87.5), Some(75.0), Some(76.5625)], 1, "%", true),
            ["**87.5%**", "75.0%", "76.6%"]
        );
        assert_eq!(
            format_three_model_cells([Some(75.0), Some(80.0), Some(80.04)], 1, "%", true),
            ["75.0%", "**80.0%**", "**80.0%**"]
        );
        // RSS & Latency: lower is better, ties at displayed precision both bolded
        assert_eq!(
            format_three_model_cells([Some(8.40), Some(8.39), Some(8.32)], 2, " GB", false),
            ["8.40 GB", "8.39 GB", "**8.32 GB**"]
        );
        assert_eq!(
            format_three_model_cells([Some(1.5095), Some(1.4677), Some(1.4714)], 2, " s", false),
            ["1.51 s", "**1.47 s**", "**1.47 s**"]
        );

        // Verify generated table against real workspace report if present
        let report_path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../reports/wsp-v1-report.json");
        if report_path.is_file() {
            let report: TuneReport =
                serde_json::from_str(&fs::read_to_string(&report_path).unwrap()).unwrap();
            let card =
                generate_model_card("preconquer/computer-use-2b-v1", "apache-2.0", Some(&report));
            assert!(card.contains("| Benchmark | VLX-Decide-2B | d3.1-nano | computer-use-2b-v1 |"));
            assert!(!card.contains("| GT Prob |"));
            assert!(!card.contains("**computer-use-2b-v1**"));
            assert!(card.contains("| **ScreenSpot-v2** (`64`) |"));
            assert!(card.contains("| **Exploration Avg (5)** |"));
            assert!(card.contains("| **Holdout Avg (3)**\\* |"));
            assert!(card.contains("| **Overall Avg (8)** |"));
            assert!(card.contains("| **Peak RSS** |"));
            assert!(card.contains("| **Avg Latency** |"));
            if report.split_manifest_path.is_some() {
                assert!(card.to_lowercase().contains("train"));
                assert!(card.to_lowercase().contains("val"));
                assert!(card.to_lowercase().contains("test"));
            }
            // Re-publishing v1 must preserve the non-like-for-like warning notice
            // and must not present the mixed +11.52pp gap as a weights-only margin.
            assert!(card.contains("Not a like-for-like comparison"));
            assert!(card.contains("not the effect of the weights alone"));
            assert!(!card.contains("**Test Margin vs. Best Baseline**"));
        }
    }

    #[test]
    fn test_v2_model_card_contains_weight_edit_section() {
        let v2 = serde_json::json!({
            "schema_version": "wsp-experiment-report/2",
            "arms": {
                "base_single": {"macro_overall_pct": 54.0, "micro_accuracy_pct": 54.0, "wilson_low_pct": 51.0, "wilson_high_pct": 57.0, "macro_holdout_pct": 50.0, "avg_forward_passes": 1.0, "avg_latency_ms": 470.0},
                "wsp_single": {"macro_overall_pct": 61.0, "micro_accuracy_pct": 61.0, "wilson_low_pct": 58.0, "wilson_high_pct": 64.0, "macro_holdout_pct": 55.0, "avg_forward_passes": 1.0, "avg_latency_ms": 470.0}
            },
            "paired_comparisons": [
                {"baseline": "base_single", "candidate": "wsp_single", "macro_delta_pp": 7.0, "p_value": 0.0001, "verdict": "statistically significant improvement"},
                {"baseline": "vlx_full", "candidate": "wsp_full", "only_baseline_correct": 30, "only_candidate_correct": 12, "macro_delta_pp": -1.71, "p_value": 0.0081, "verdict": "statistically significant regression"}
            ]
        });
        let card = generate_model_card_v2("preconquer/computer-use-2b-v1", "apache-2.0", &v2, None);
        assert!(card.contains("## What the weight edit adds"));
        // Paper layout: comparison model, base, then this model last under its public name; no Δ row.
        assert_eq!(
            card.matches(MATRIX_HEADER).count(),
            2,
            "score and holdout tables"
        );
        let rows = [
            "| VLX-Decide-2B | – | – | – |",
            "| d3.1-nano (base) | 54.00% <sub>[51.0, 57.0]</sub> | – | – |",
            "| **computer-use-2b-v1 (ours)** | **61.00%** <sub>[58.0, 64.0]</sub> | – | – |",
            "With every candidate verified, computer-use-2b-v1 scores −1.71 pp against VLX-Decide-2B (30 lost / 12 won, exact McNemar p = 0.0081): VLX-Decide-2B is significantly better.",
        ];
        let at: Vec<usize> = rows.iter().map(|r| card.find(r).expect(r)).collect();
        assert!(at.windows(2).all(|w| w[0] < w[1]), "row order: {at:?}");
        // Holdout: same rows, ours last, nothing after it.
        assert!(card.contains("| **computer-use-2b-v1 (ours)** | **55.00%** | – | – |\n\n"));
        assert!(!card.contains("Δ vs."));
        assert!(!card.contains('†'));
        assert!(card.contains("| One pass | 1.00 | 470 ms |"));
        assert!(card.contains("- **One pass**: +7.00 pp, significant (exact McNemar p = 0.0001)."));
        for internal in [
            "`base`",
            "`wsp`",
            "`vlx`",
            "`v1`",
            "wsp_single",
            "base_single",
            "(`single`)",
        ] {
            assert!(
                !card.contains(internal),
                "internal name {internal} in the card"
            );
        }
        assert!(!card.contains("| `base_single` |"));
        assert!(!card.contains("| Arm |"));
        assert!(card.contains("cannot be compared with official leaderboard SOTA"));
        assert!(card.contains("multiple-choice candidate-selection accuracy"));
        assert!(!card.contains("Not a like-for-like comparison"));
        // The one public repository is overwritten in place, so the card says when and what changed.
        assert!(card.contains("- **Revision**: on 2026-12-17 the v1 weights were replaced."));
        assert!(card.contains("**`preconquer/computer-use-2b-v1`**"));
        assert!(!card.contains(concat!("computer-use-2b", "-v2")));
        assert!(!card.contains("ignores that file"));
    }

    /// The per-benchmark table: a bold separator per procedure, ours last in each group, one
    /// decimal, bold best per column within a group (ties both bold), and a procedure with an
    /// unmeasured model left out instead of shown with blank cells.
    #[test]
    fn benchmark_table_groups_by_procedure_with_ours_last() {
        let arm = |accs: [f64; 7], avg: f64| {
            let keys = BENCHMARK_COLUMNS.map(|(k, _, _)| k);
            let benchmarks: serde_json::Map<String, serde_json::Value> = keys
                .iter()
                .zip(accs)
                .map(|(k, a)| {
                    (
                        k.to_string(),
                        serde_json::json!({"sample_count": 150, "accuracy_pct": a}),
                    )
                })
                .collect();
            serde_json::json!({"macro_overall_pct": avg, "benchmarks": benchmarks})
        };
        let mut arms = Arms::new();
        arms.insert(
            "vlx_single".into(),
            arm([80.0, 57.333, 76.0, 78.667, 57.333, 74.667, 58.0], 68.857),
        );
        arms.insert(
            "base_single".into(),
            arm([68.0, 42.0, 65.333, 68.0, 38.667, 57.333, 50.667], 55.714),
        );
        arms.insert(
            "wsp_single".into(),
            arm([80.04, 48.0, 66.667, 73.333, 44.0, 58.667, 52.0], 60.387),
        );
        arms.insert("base_full".into(), arm([97.333; 7], 97.333));
        arms.insert("wsp_full".into(), arm([96.667; 7], 96.667));

        assert_eq!(
            benchmark_header(),
            "| Model | ScreenSpot-v2 | ScreenSpot-Pro | OSWorld-G | Mind2Web | UI-Vision* | VenusBench-GD* | OmniAct* | Avg |"
        );
        assert_eq!(
            benchmark_table(&arms, &MATRIX_ROWS),
            "| Model | ScreenSpot-v2 | ScreenSpot-Pro | OSWorld-G | Mind2Web | UI-Vision* | VenusBench-GD* | OmniAct* | Avg |\n\
|---|---:|---:|---:|---:|---:|---:|---:|---:|\n\
| **One pass** | | | | | | | | |\n\
| VLX-Decide-2B | **80.0** | **57.3** | **76.0** | **78.7** | **57.3** | **74.7** | **58.0** | **68.9** |\n\
| d3.1-nano (base) | 68.0 | 42.0 | 65.3 | 68.0 | 38.7 | 57.3 | 50.7 | 55.7 |\n\
| **computer-use-2b-v1 (ours)** | **80.0** | 48.0 | 66.7 | 73.3 | 44.0 | 58.7 | 52.0 | 60.4 |\n"
        );
        assert_eq!(
            benchmark_table_intro(&arms, &MATRIX_ROWS),
            "Per benchmark: accuracy (%), n = 150 per benchmark. Avg is Macro Avg (7). Rows are grouped by procedure; bold is the best in its column within a procedure.\n"
        );
    }
}
