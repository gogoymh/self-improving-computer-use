mod accel_bench;
mod dump;
mod mcp_measure;
mod perf_bench;
mod screen_bbox;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use sicu_bench::{
    build_zoom_verify_question, evaluate_all_benchmarks, evaluate_all_splits,
    evaluate_heuristic_sample, evaluate_single_sample, load_benchmark_split, parse_benchmark_list,
    preflight, swap_benchmark_instructions, BoxHeuristic, CandidateLocalization, EvalConfig,
    GroundingMode, PredictionRecord,
};
use sicu_core::prompt::DecisionQuestion;
use sicu_core::types::{
    AccuracyGateSummary, BenchmarkId, DatasetSplit, TuneReport, TUNE_REPORT_SCHEMA,
};
use sicu_engine::{
    DecisionEngine, DeviceChoice, EngineOptions, ImageProfile, MuonConfig, OptimizerConfig,
    OptimizerKind,
};
use sicu_publish::{publish_checkpoint, PublishOptions};
use sicu_tune::{
    apply_recipe_cow, inspect_safetensors, plan_for, AgentBackend, FinetuneConfig, Strategy,
    TuneConfig, TuneMode, TuneRunner, WeightEditRecipe,
};
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

#[derive(Parser)]
#[command(
    name = "sicu",
    about = "Self-Improving Computer Use: hybrid fine-tuning + Weight-Space Programming engine & 8-benchmark harness for computer-use decision models"
)]
struct Cli {
    /// Upper limit for CPU threads (default: all cores)
    #[arg(long, global = true)]
    threads: Option<usize>,
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Train and run the native screenshot region detector.
    #[command(name = "screen_bbox", alias = "screen-bbox")]
    ScreenBbox(screen_bbox::ScreenBboxCommand),

    /// Evaluate a model checkpoint on the 8 public Computer-Use benchmarks
    #[command(name = "bench_eval", alias = "bench-eval")]
    BenchEval {
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long, default_value = "data/benchmarks")]
        data_root: PathBuf,
        #[arg(long, default_value = "model")]
        label: String,
        #[arg(long, default_value = "auto")]
        device: String,
        #[arg(long, default_value = "fast-cpu")]
        image_profile: String,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long)]
        max_samples: Option<usize>,
        #[arg(long, default_value_t = true)]
        use_som: bool,
        #[arg(long, default_value_t = true)]
        use_vision: bool,
        /// Evaluate from text alone
        #[arg(long, conflicts_with = "use_vision")]
        no_vision: bool,
        /// Leave samples without a screenshot out of the score instead of failing
        #[arg(long)]
        allow_missing_images: bool,
        /// Comma-separated benchmark names (default: all 8)
        #[arg(long)]
        benchmarks: Option<String>,
        /// Which split to evaluate: `all` (reports train/val/test separately), `train`, `val`, or `test`
        #[arg(long, default_value = "all")]
        eval_split: String,
        /// Grounding mode: `standard`, `zoom-fusion`, `zoom-verify`, or `zoom-shortlist`
        #[arg(long, default_value = "standard")]
        grounding_mode: String,
        /// Weight for native-res zoom logits in zoom modes [0..1]
        #[arg(long, default_value_t = 0.75)]
        zoom_weight: f32,
        /// Top-k Stage-1 candidates to verify in `zoom-shortlist` mode
        #[arg(long, default_value_t = 3)]
        zoom_shortlist_k: usize,
        /// Early-exit Stage-1 top-1 probability threshold in zoom modes
        #[arg(long, default_value_t = 0.90)]
        zoom_early_exit: f32,
        /// `zoom-shortlist`: stop verifying once no unverified candidate could win with this verify
        /// margin (yes minus no logit); `inf` verifies exactly `--zoom-shortlist-k` candidates
        #[arg(long, default_value_t = f32::INFINITY)]
        zoom_verify_cap: f32,
        #[arg(long)]
        output: Option<PathBuf>,
    },

    /// Tune a checkpoint: fine-tune with the strongest mode that fits in memory, then WSP; every
    /// candidate is gated on val and rolled back unless it helps
    #[command(name = "tune", alias = "tune_run")]
    Tune {
        #[arg(long)]
        base_model_dir: PathBuf,
        /// auto: strongest fitting fine-tune (lora > lora_back > tail_full > tail_lora > head),
        /// then WSP; WSP alone when no fine-tune fits. finetune: fine-tune only. wsp: WSP only
        #[arg(long, default_value = "auto", value_parser = ["auto", "finetune", "wsp"])]
        strategy: String,
        /// Start the fine-tune ladder at this mode: lora (adapters on every text layer),
        /// lora_back (last quarter of the layers), tail_full, tail_lora, head, or wsp. Weaker
        /// modes still follow when it runs out of memory
        #[arg(long)]
        mode: Option<String>,
        /// Print the chosen mode and the memory estimate of every mode, then stop (no data, no training)
        #[arg(long, alias = "plan")]
        dry_run: bool,
        /// Plan as if this many GiB were available instead of measuring free memory
        #[arg(long)]
        memory_budget_gb: Option<f64>,
        /// Plan for prompts of this many tokens (default 1536)
        #[arg(long)]
        plan_seq_len: Option<u64>,
        /// Plan for screenshots of this many pixels (default: a 4K screen)
        #[arg(long)]
        plan_max_image_pixels: Option<u64>,
        #[arg(long, default_value = "data/benchmarks")]
        data_root: PathBuf,
        #[arg(long, default_value = "artifacts/tune")]
        out_dir: PathBuf,
        #[arg(long, default_value = "reports/tune-v2-report.json")]
        report_out: PathBuf,
        #[arg(long, default_value = "recipes/tune-v2-recipe.json")]
        recipe_out: PathBuf,
        /// Identity of the produced checkpoint (recipes for it must name this as base_model)
        #[arg(long, default_value = "sicu-tune-v2")]
        edit_id: String,
        #[arg(long)]
        vlx_report: Option<PathBuf>,
        #[arg(long, default_value = "auto")]
        device: String,
        #[arg(long, default_value = "fast-cpu")]
        image_profile: String,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// WSP hypotheses to try
        #[arg(long, default_value_t = 6)]
        max_iterations: usize,
        #[arg(long)]
        max_samples: Option<usize>,
        #[arg(long, default_value_t = true)]
        use_vision: bool,
        /// Leave samples without a screenshot out of the score instead of failing
        #[arg(long)]
        allow_missing_images: bool,
        #[arg(long, default_value = "standard")]
        grounding_mode: String,
        #[arg(long, default_value_t = 0.75)]
        zoom_weight: f32,
        #[arg(long, default_value_t = 3)]
        zoom_shortlist_k: usize,
        #[arg(long, default_value_t = 0.90)]
        zoom_early_exit: f32,
        /// `zoom-shortlist`: stop verifying once no unverified candidate could win with this margin
        #[arg(long, default_value_t = f32::INFINITY)]
        zoom_verify_cap: f32,
        /// Fine-tune epochs over the train split (every epoch of layer LoRA is a val candidate)
        #[arg(long, default_value_t = 3)]
        epochs: usize,
        /// Examples per optimizer step (layer LoRA accumulates gradients over them)
        #[arg(long, default_value_t = 16)]
        batch_size: usize,
        /// Fine-tune step size (default per mode: lora 5e-5, tail_full 1e-5, tail_lora 1e-4,
        /// head 1e-3)
        #[arg(long)]
        learning_rate: Option<f64>,
        #[arg(long, default_value_t = 16)]
        lora_rank: usize,
        /// LoRA scale numerator (default: the rank, so the scale is 1)
        #[arg(long)]
        lora_alpha: Option<f32>,
        /// Layer LoRA: decoder layers `first..end` with adapters (default: the mode's range)
        #[arg(long)]
        lora_layers: Option<String>,
        /// Layer LoRA: comma-separated projections with adapters (default: all)
        #[arg(long)]
        lora_modules: Option<String>,
        /// Layer LoRA: weight of the zoom-verify yes/no loss next to the decision loss
        #[arg(long, default_value_t = 1.0)]
        verify_weight: f32,
        /// Layer LoRA: train only on samples whose role is `fit` in this split manifest
        #[arg(long)]
        split_manifest: Option<PathBuf>,
        /// Layer LoRA: train samples per benchmark (default: all)
        #[arg(long)]
        max_train_samples: Option<usize>,
        /// Layer LoRA: also write every epoch's adapters to DIR/epoch-N.json (a `tune_apply` recipe)
        #[arg(long)]
        lora_save_epochs: Option<PathBuf>,
        /// Layer LoRA: weight of the penalty when the right answer gets more likely than in the
        /// base model under another sample's instruction (0 turns it off)
        #[arg(long, default_value_t = 0.0)]
        swapped_weight: f32,
        /// Layer LoRA: keep the base model's probabilities on the swapped prompts in this file
        #[arg(long)]
        swapped_cache: Option<PathBuf>,
        /// Layer LoRA: checkpoints per epoch, evenly spaced, each judged on val
        #[arg(long, default_value_t = 1)]
        checkpoints_per_epoch: usize,
        /// Layer LoRA: stop after this many optimizer steps (trial runs)
        #[arg(long)]
        max_steps: Option<usize>,
        /// Judge these layer-LoRA recipes (comma-separated, from --lora-save-epochs) instead of
        /// training
        #[arg(long, value_delimiter = ',')]
        lora_recipes: Vec<PathBuf>,
        /// Layer LoRA: merge scales to judge for every checkpoint (comma-separated)
        #[arg(long, value_delimiter = ',', default_value = "1")]
        merge_scales: Vec<f32>,
        /// Layer LoRA: size of the final evaluation. The swapped-instruction check on val also
        /// fails when its rates would be significant on this many samples
        #[arg(long, default_value_t = 0)]
        shortcut_final_pairs: usize,
        /// Layer LoRA: keep the training state here and continue from it when the same run is
        /// started again (needs --lora-save-epochs)
        #[arg(long)]
        lora_resume: Option<PathBuf>,
        /// Layer LoRA: save the state and stop at this step (start again to continue)
        #[arg(long, requires = "lora_resume")]
        pause_at: Option<usize>,
        /// Keep val results in this directory and reuse them
        #[arg(long)]
        val_cache: Option<PathBuf>,
        /// Layer LoRA: optimizer of the adapters. muon orthogonalizes the momentum of each factor;
        /// the tail modes always use adamw
        #[arg(long, default_value = "adamw", value_parser = OptimizerKind::NAMES)]
        optimizer: String,
        /// Muon: momentum
        #[arg(long, default_value_t = MuonConfig::default().momentum)]
        muon_momentum: f64,
        /// Muon: use plain momentum instead of Nesterov's
        #[arg(long)]
        muon_no_nesterov: bool,
        /// Muon: Newton-Schulz iterations
        #[arg(long, default_value_t = MuonConfig::default().ns_steps)]
        muon_ns_steps: usize,
        /// Muon: decoupled weight decay
        #[arg(long, default_value_t = MuonConfig::default().weight_decay)]
        muon_weight_decay: f64,
        /// Skip the final single-shot test evaluation (evaluate later, e.g. with confirm_eval)
        #[arg(long)]
        no_test: bool,
        /// Comma-separated benchmark names to tune and select on (default: all 8)
        #[arg(long)]
        benchmarks: Option<String>,
    },

    /// Apply a declarative Weight-Edit IR recipe via copy-on-write streaming
    #[command(name = "tune_apply", aliases = ["tune-apply", "wsp_apply", "wsp-apply"])]
    TuneApply {
        #[arg(long)]
        base_model_dir: PathBuf,
        #[arg(long)]
        recipe: PathBuf,
        #[arg(long)]
        out_dir: PathBuf,
    },

    /// Inspect tensor statistics of a safetensors file via zero-copy mmap
    #[command(name = "wsp_inspect", alias = "wsp-inspect")]
    WspInspect {
        #[arg(long)]
        path: PathBuf,
        #[arg(long)]
        filter: Option<String>,
    },

    /// Score the MCP decision path (cu_decide) single pass against zoom verification, per sample,
    /// for gate calibration (val) and the report (confirm)
    #[command(name = "mcp_measure", alias = "mcp-measure")]
    McpMeasure {
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long, default_value = "data/benchmarks_v2")]
        data_root: PathBuf,
        #[arg(
            long,
            default_value = "screenspot-v2,screenspot-pro,osworld-g,multimodal-mind2web,ui-vision,venusbench-gd,omniact"
        )]
        benchmarks: String,
        /// val or confirm
        #[arg(long, default_value = "val")]
        split: String,
        #[arg(long, default_value = "auto")]
        device: String,
        #[arg(long, default_value = "fast-cpu")]
        image_profile: String,
        #[arg(long)]
        max_samples: Option<usize>,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long)]
        out: PathBuf,
    },

    /// A click point from a screenshot and an instruction, without candidate boxes (cu_locate);
    /// with --samples, the point-in-box score over a sample file
    #[command(name = "locate")]
    Locate {
        #[arg(long)]
        model_dir: Option<PathBuf>,
        /// Word matching instead of a model
        #[arg(long, conflicts_with = "model_dir")]
        demo: bool,
        #[arg(long)]
        image: Option<PathBuf>,
        #[arg(long)]
        instruction: Option<String>,
        /// JSON lines with sample_id, instruction, image_path (relative to the file) and target_bbox
        #[arg(long)]
        samples: Option<PathBuf>,
        #[arg(long)]
        out: Option<PathBuf>,
        /// off, shortlist or full
        #[arg(long, default_value = "shortlist")]
        verify: String,
        #[arg(long, default_value = "auto")]
        device: String,
        #[arg(long, default_value = "fast-cpu")]
        image_profile: String,
    },

    /// Serve decisions and computer-use tasks to an MCP client over stdio
    #[command(name = "mcp_serve", alias = "mcp-serve")]
    McpServe {
        #[command(flatten)]
        args: sicu_mcp::ServeArgs,
    },

    /// Probe benchmarks and save hidden-state traces + optional rotated & zoom-crop traces
    #[command(name = "wsp_probe", alias = "wsp-probe")]
    WspProbe {
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long, default_value = "data/benchmarks")]
        data_root: PathBuf,
        #[arg(long, default_value = "auto")]
        device: String,
        #[arg(long, default_value = "fast-cpu")]
        image_profile: String,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long)]
        benchmarks: Option<String>,
        #[arg(long, default_value = "train")]
        eval_split: String,
        #[arg(long)]
        allow_missing_images: bool,
        /// Number of cyclic option-order rotations per sample (1 = original only)
        #[arg(long, default_value_t = 1)]
        rotations: usize,
        /// Also capture balanced yes/no zoom-crop traces for each sample
        #[arg(long, default_value_t = false)]
        capture_zoom_crops: bool,
        #[arg(long)]
        output: PathBuf,
    },

    /// Save hidden states of the train or val samples to fit a weight edit on
    #[command(name = "dump_activations", alias = "dump-activations")]
    DumpActivations(dump::DumpArgs),

    /// Run interleaved confirmatory evaluation and write per-sample predictions JSONL
    #[command(name = "confirm_eval", alias = "confirm-eval")]
    ConfirmEval {
        #[arg(long)]
        base_model_dir: Option<PathBuf>,
        #[arg(long)]
        v1_model_dir: Option<PathBuf>,
        #[arg(long)]
        wsp_model_dir: Option<PathBuf>,
        #[arg(long)]
        vlx_model_dir: Option<PathBuf>,
        /// Layer-LoRA checkpoint (arms `lora_*`)
        #[arg(long)]
        lora_model_dir: Option<PathBuf>,
        /// Model groups: heur, base, v1, public, wsp, vlx, lora.
        /// Both historical v1 and public use --v1-model-dir; public runs all three procedures.
        #[arg(long, default_value = "heur,base,v1,wsp,vlx")]
        models: String,
        /// Run only the arms ending in these procedures: single, short, full, swapped (default: all)
        #[arg(long)]
        procedures: Option<String>,
        #[arg(long, default_value = "data/benchmarks_v2")]
        data_root: PathBuf,
        #[arg(long)]
        benchmarks: String,
        #[arg(long, default_value = "confirm")]
        eval_split: String,
        #[arg(long, default_value = "auto")]
        device: String,
        #[arg(long, default_value = "fast-cpu")]
        image_profile: String,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Shortlist arms: weight of the verify margin in the fusion (chosen on val)
        #[arg(long, default_value_t = 0.7)]
        zoom_weight: f32,
        /// Shortlist arms: most candidates verified, in Stage-1 order (chosen on val)
        #[arg(long, default_value_t = 8)]
        zoom_shortlist_k: usize,
        /// Shortlist arms: Stage-1 top-1 probability that skips verification (above 1 = never)
        #[arg(long, default_value_t = 1.01)]
        zoom_early_exit: f32,
        /// Shortlist stop bound on the verify margin (see `bench_eval --zoom-verify-cap`)
        #[arg(long, default_value_t = 0.75)]
        zoom_verify_cap: f32,
        /// Full arms: fusion weight, as v1 was published
        #[arg(long, default_value_t = 0.75)]
        full_zoom_weight: f32,
        /// Full arms: early exit; the default above 1 verifies every candidate of every sample
        #[arg(long, default_value_t = 1.01)]
        full_early_exit: f32,
        /// Samples per interleaved chunk (rotates models per chunk for fair latency)
        #[arg(long, default_value_t = 64)]
        chunk_size: usize,
        #[arg(long, default_value = "reports/wsp-v2-predictions.jsonl")]
        predictions_out: PathBuf,
    },

    /// Fit a sparse train-only Weight-Edit IR recipe from saved `wsp_probe` train traces
    #[command(name = "wsp_fit", alias = "wsp-fit")]
    WspFit {
        #[arg(long)]
        probe_json: PathBuf,
        #[arg(long)]
        base_model_dir: PathBuf,
        #[arg(long)]
        recipe_out: PathBuf,
        #[arg(long, default_value_t = 40.0)]
        lambda: f64,
        #[arg(long, default_value_t = 512)]
        top_k: usize,
        #[arg(long, default_value_t = 0.15)]
        clip: f32,
        #[arg(long, default_value_t = 0.85)]
        temperature: f32,
    },

    /// Fit a v2 low-rank multi-layer Weight-Edit IR recipe from `wsp_probe` traces (MC + zoom crops)
    #[command(name = "wsp_fit_v2", alias = "wsp-fit-v2")]
    WspFitV2 {
        #[arg(long)]
        probe_json: PathBuf,
        #[arg(long)]
        base_model_dir: PathBuf,
        #[arg(long)]
        recipe_out: PathBuf,
        /// Edit mode: `readout`, `mlp23`, `attn23`, `joint`, or `joint_all`
        #[arg(long, default_value = "joint")]
        mode: String,
        #[arg(long, default_value = "wsp-v2")]
        recipe_id: String,
        #[arg(long, default_value_t = 0.5)]
        lambda_readout: f64,
        #[arg(long, default_value_t = 1.0)]
        lambda_mlp: f64,
        #[arg(long, default_value_t = 1.0)]
        lambda_attn: f64,
        #[arg(long, default_value_t = 0.5)]
        alpha_zoom: f64,
        /// Weight of the uniform loss on swapped-instruction traces (0 disables it)
        #[arg(long, default_value_t = 0.35)]
        alpha_swap: f64,
        #[arg(long, default_value_t = 1.0)]
        scale_readout: f32,
        #[arg(long, default_value_t = 1.0)]
        scale_mlp: f32,
        #[arg(long, default_value_t = 1.0)]
        scale_attn: f32,
        #[arg(long, default_value_t = 1.0)]
        visual_merger_scale: f32,
        #[arg(long, default_value_t = false)]
        row_normalize: bool,
        #[arg(long, default_value_t = 150)]
        steps: usize,
        #[arg(long, default_value_t = 0.01)]
        lr: f64,
        /// Optional val probe JSON to immediately print offline simulated val accuracy
        #[arg(long)]
        val_probe_json: Option<PathBuf>,
        /// Comma-separated readout scales to preview on val after one fit. The written recipe still uses `scale_readout`.
        #[arg(long)]
        scale_sweep: Option<String>,
    },

    /// Verify packaging, license compliance, schema integrity, and upload to Hugging Face Hub
    #[command(name = "model_publish", alias = "model-publish")]
    ModelPublish {
        #[arg(long)]
        checkpoint_dir: PathBuf,
        #[arg(long)]
        base_model_dir: PathBuf,
        #[arg(long)]
        repo_id: String,
        #[arg(long, default_value = "apache-2.0")]
        license: String,
        #[arg(long)]
        report: Option<PathBuf>,
        /// Original v2 report supplying the comparison arms for a LoRA release.
        #[arg(long)]
        comparison_report: Option<PathBuf>,
        #[arg(long, default_value_t = false)]
        dry_run: bool,
        /// Hub commit message of the upload.
        #[arg(long)]
        commit_message: Option<String>,
    },

    /// Run a single forward pass to check numerical parity against PyTorch reference logits
    #[command(name = "parity_check", alias = "parity-check")]
    ParityCheck {
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long, default_value = "auto")]
        device: String,
        #[arg(long)]
        image: Option<PathBuf>,
        /// JSON `{"state", "instructions", "options": [[key, description], ...]}` to decide instead of the
        /// built-in login-form question.
        #[arg(long)]
        question: Option<PathBuf>,
    },

    /// Measure speed and memory against the original implementation on a synthetic screenshot
    #[command(name = "perf_bench", alias = "perf-bench")]
    PerfBench(perf_bench::PerfBenchArgs),

    /// Measure the M5 Neural Accelerator path against the standard Metal path
    /// (writes reports/m5-neural-accel-bench.json)
    #[command(name = "neural_accel_bench", alias = "neural-accel-bench")]
    NeuralAccelBench(accel_bench::AccelBenchArgs),
}

/// Arms written for every confirmatory sample. Resume treats a sample as done only when all are present;
/// a sample missing some arms (an arm added later, or a run stopped mid-chunk) runs only those arms.
#[cfg(test)]
const CONFIRM_ARMS: &[&str] = &[
    "heur_smallest",
    "heur_largest",
    "base_single",
    "base_short",
    "base_full",
    "base_swapped",
    "v1_single",
    "v1_full",
    "public_single",
    "public_short",
    "public_full",
    "wsp_single",
    "wsp_short",
    "wsp_full",
    "wsp_swapped",
    "vlx_single",
    "vlx_short",
    "vlx_full",
    "lora_single",
    "lora_short",
    "lora_full",
    "lora_swapped",
];

/// Inference procedure of one confirmatory model arm.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ConfirmProc {
    Single,
    Short,
    Full,
    /// Single pass with another sample's instruction (prior / shortcut probe).
    Swapped,
}

/// Model arms in run order. Every model is measured with every
/// procedure it is compared on; a model is loaded for a chunk only when one of its arms is missing.
const CONFIRM_MODEL_ARMS: &[(&str, &[(&str, ConfirmProc)])] = &[
    (
        "base",
        &[
            ("base_single", ConfirmProc::Single),
            ("base_short", ConfirmProc::Short),
            ("base_full", ConfirmProc::Full),
            ("base_swapped", ConfirmProc::Swapped),
        ],
    ),
    (
        "v1",
        &[
            ("v1_single", ConfirmProc::Single),
            ("v1_full", ConfirmProc::Full),
        ],
    ),
    (
        "public",
        &[
            ("public_single", ConfirmProc::Single),
            ("public_short", ConfirmProc::Short),
            ("public_full", ConfirmProc::Full),
        ],
    ),
    (
        "wsp",
        &[
            ("wsp_single", ConfirmProc::Single),
            ("wsp_short", ConfirmProc::Short),
            ("wsp_full", ConfirmProc::Full),
            ("wsp_swapped", ConfirmProc::Swapped),
        ],
    ),
    (
        "vlx",
        &[
            ("vlx_single", ConfirmProc::Single),
            ("vlx_short", ConfirmProc::Short),
            ("vlx_full", ConfirmProc::Full),
        ],
    ),
    (
        "lora",
        &[
            ("lora_single", ConfirmProc::Single),
            ("lora_short", ConfirmProc::Short),
            ("lora_full", ConfirmProc::Full),
            ("lora_swapped", ConfirmProc::Swapped),
        ],
    ),
];

/// Arms of the groups named in `models` (`heur` and the models of [`CONFIRM_MODEL_ARMS`]).
fn confirm_arms_for(models: &[&str]) -> Result<Vec<&'static str>> {
    let mut arms = Vec::new();
    for m in models {
        if *m == "heur" {
            arms.extend(["heur_smallest", "heur_largest"]);
            continue;
        }
        let (_, model_arms) = CONFIRM_MODEL_ARMS
            .iter()
            .find(|(name, _)| name == m)
            .with_context(|| {
                format!("unknown --models entry '{m}' (heur, base, v1, public, wsp, vlx, lora)")
            })?;
        arms.extend(model_arms.iter().map(|(arm, _)| *arm));
    }
    Ok(arms)
}

/// Suffixes (`_single`, ...) of the procedures in a comma-separated list.
fn parse_procedures(list: &str) -> Result<Vec<String>> {
    list.split(',')
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .map(|p| match p {
            "single" | "short" | "full" | "swapped" => Ok(format!("_{p}")),
            _ => anyhow::bail!("unknown procedure '{p}' (single, short, full, swapped)"),
        })
        .collect()
}

/// Load `wsp_probe` output, either the final JSON object or the resumable JSONL journal.
fn load_probe_traces(
    path: &Path,
) -> Result<(
    Vec<sicu_bench::SampleTrace>,
    Vec<sicu_bench::SampleTrace>,
    Vec<sicu_bench::SampleTrace>,
)> {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
    if ext == "jsonl" {
        let f = File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
        let reader = BufReader::with_capacity(1 << 20, f);
        let mut mc = Vec::new();
        let mut zoom = Vec::new();
        let mut swapped = Vec::new();
        for (i, line) in reader.lines().enumerate() {
            let line = line.with_context(|| format!("{}: line {}", path.display(), i + 1))?;
            if line.is_empty() {
                continue;
            }
            let v: serde_json::Value = serde_json::from_str(&line)
                .with_context(|| format!("{}: line {} is not json", path.display(), i + 1))?;
            let kind = v.get("kind").and_then(|k| k.as_str()).unwrap_or("");
            let tr: sicu_bench::SampleTrace =
                serde_json::from_value(v.get("trace").cloned().unwrap_or(serde_json::Value::Null))
                    .with_context(|| format!("{}: line {} has no trace", path.display(), i + 1))?;
            match kind {
                "mc" => mc.push(tr),
                "zoom" => zoom.push(tr),
                "swapped" => swapped.push(tr),
                _ => {}
            }
        }
        return Ok((mc, zoom, swapped));
    }
    let f = File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    let val: serde_json::Value =
        serde_json::from_reader(BufReader::with_capacity(4 * 1024 * 1024, f))?;
    let mc = serde_json::from_value(
        val.get("traces")
            .cloned()
            .unwrap_or(serde_json::Value::Array(vec![])),
    )?;
    let zoom = serde_json::from_value(
        val.get("zoom_traces")
            .cloned()
            .unwrap_or(serde_json::Value::Array(vec![])),
    )?;
    let swapped = serde_json::from_value(
        val.get("swapped_traces")
            .cloned()
            .unwrap_or(serde_json::Value::Array(vec![])),
    )?;
    Ok((mc, zoom, swapped))
}

/// Arms already recorded per sample, keyed by (benchmark, sample_id).
type ConfirmDone =
    std::collections::HashMap<(BenchmarkId, String), std::collections::HashSet<String>>;

/// Read the arms already in `path` and open it for appending the (sample, arm) pairs still to run.
/// Lines are kept in their order; the file is rewritten only to drop an unreadable tail or a repeated
/// (sample, arm), so adding an arm leaves every recorded prediction byte-identical.
fn open_confirm_predictions(path: &Path, arms: &[&str]) -> Result<(ConfirmDone, File)> {
    use std::io::{BufRead, Write};

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    let mut done: ConfirmDone = ConfirmDone::new();
    let mut kept: Vec<String> = Vec::new();
    let mut dropped = 0usize;
    if path.is_file() {
        let f = File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
        for (i, line) in BufReader::new(f).lines().enumerate() {
            let line = match line {
                Ok(l) => l,
                Err(e) => {
                    eprintln!(
                        "[confirm_eval] resume stopped at unreadable line {}: {e}",
                        i + 1
                    );
                    dropped += 1;
                    break;
                }
            };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let rec: PredictionRecord = match serde_json::from_str(trimmed) {
                Ok(r) => r,
                Err(e) => {
                    eprintln!(
                        "[confirm_eval] resume dropped unparsable line {}: {e}",
                        i + 1
                    );
                    dropped += 1;
                    break;
                }
            };
            if done
                .entry((rec.benchmark, rec.sample_id))
                .or_default()
                .insert(rec.arm)
            {
                kept.push(trimmed.to_string());
            } else {
                dropped += 1;
            }
        }
    }

    if dropped > 0 {
        let tmp = path.with_extension("jsonl.partial");
        {
            let mut out = File::create(&tmp)
                .with_context(|| format!("failed to create {}", tmp.display()))?;
            for line in &kept {
                writeln!(out, "{line}")?;
            }
            out.sync_all()?;
        }
        fs::rename(&tmp, path)?;
    }
    let file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?;
    let complete = done
        .values()
        .filter(|done_arms| arms.iter().all(|a| done_arms.contains(*a)))
        .count();
    eprintln!(
        "[confirm_eval] resume: {} samples already have all {} arms, {} predictions kept, {} dropped in {}",
        complete,
        arms.len(),
        kept.len(),
        dropped,
        path.display()
    );
    Ok((done, file))
}

/// True when `arm` still has to run for this sample.
fn confirm_missing(done: &ConfirmDone, sample: &sicu_core::types::EvalSample, arm: &str) -> bool {
    done.get(&(sample.benchmark, sample.sample_id.clone()))
        .is_none_or(|arms| !arms.contains(arm))
}

fn main() -> Result<()> {
    // Logs go to stderr: stdout carries JSON results and the MCP protocol.
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();
    if let Some(n) = cli.threads {
        sicu_engine::threads::set_thread_cap(n)?;
    }
    match cli.command {
        Commands::ScreenBbox(args) => screen_bbox::run(args)?,
        Commands::McpMeasure {
            model_dir,
            data_root,
            benchmarks,
            split,
            device,
            image_profile,
            max_samples,
            seed,
            out,
        } => {
            mcp_measure::mcp_measure(
                &model_dir,
                &data_root,
                &benchmarks,
                &split,
                &device,
                &image_profile,
                max_samples,
                seed,
                &out,
            )?;
        }
        Commands::Locate {
            model_dir,
            demo,
            image,
            instruction,
            samples,
            out,
            verify,
            device,
            image_profile,
        } => {
            mcp_measure::locate_cmd(
                model_dir.as_deref(),
                demo,
                &device,
                &image_profile,
                &verify,
                image.as_deref(),
                instruction.as_deref(),
                samples.as_deref(),
                out.as_deref(),
            )?;
        }
        Commands::BenchEval {
            model_dir,
            data_root,
            label,
            device,
            image_profile,
            seed,
            max_samples,
            use_som,
            use_vision,
            no_vision,
            allow_missing_images,
            benchmarks,
            eval_split,
            grounding_mode,
            zoom_weight,
            zoom_shortlist_k,
            zoom_early_exit,
            zoom_verify_cap,
            output,
        } => {
            // Check names, options and data before spending time on the model.
            let bench_list = match &benchmarks {
                Some(spec) => parse_benchmark_list(spec)?,
                None => BenchmarkId::ALL.to_vec(),
            };
            let use_vision = use_vision && !no_vision;
            let eval_cfg = EvalConfig {
                seed,
                max_samples_per_benchmark: max_samples,
                use_som_overlay: use_som,
                use_vision,
                capture_traces: false,
                eval_split: if eval_split.eq_ignore_ascii_case("all") {
                    None
                } else {
                    Some(DatasetSplit::from_str_name(&eval_split).with_context(|| {
                        format!("invalid --eval-split: {eval_split} (expected all|train|val|test|confirm)")
                    })?)
                },
                grounding_mode: GroundingMode::from_str_name(&grounding_mode)?,
                zoom_weight,
                zoom_shortlist_k,
                zoom_early_exit,
                zoom_verify_cap,
                allow_missing_images,
                swap_instructions: false,
            };
            preflight(&data_root, &bench_list, &eval_cfg)?;
            let opts = EngineOptions {
                device: DeviceChoice::from_str_name(&device)?,
                image_profile: ImageProfile::from_str_name(&image_profile)?,
                load_vision: use_vision,
            };
            let engine = DecisionEngine::load(&model_dir, opts)?;
            let json = if eval_cfg.eval_split.is_none() {
                let report =
                    evaluate_all_splits(&engine, &data_root, &bench_list, &eval_cfg, &label)?;
                serde_json::to_string_pretty(&report)?
            } else {
                let (summary, _) =
                    evaluate_all_benchmarks(&engine, &data_root, &bench_list, &eval_cfg, &label)?;
                serde_json::to_string_pretty(&summary)?
            };
            if let Some(out) = output {
                if let Some(parent) = out.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(&out, &json)?;
                println!("Saved benchmark summary to {}", out.display());
            } else {
                println!("{json}");
            }
        }

        Commands::Tune {
            base_model_dir,
            strategy,
            dry_run,
            memory_budget_gb,
            plan_seq_len,
            plan_max_image_pixels,
            data_root,
            out_dir,
            report_out,
            recipe_out,
            edit_id,
            vlx_report,
            device,
            image_profile,
            seed,
            max_iterations,
            max_samples,
            use_vision,
            allow_missing_images,
            grounding_mode,
            zoom_weight,
            zoom_shortlist_k,
            zoom_early_exit,
            zoom_verify_cap,
            mode,
            epochs,
            batch_size,
            learning_rate,
            lora_rank,
            lora_alpha,
            lora_layers,
            lora_modules,
            verify_weight,
            split_manifest,
            max_train_samples,
            lora_save_epochs,
            swapped_weight,
            swapped_cache,
            checkpoints_per_epoch,
            max_steps,
            lora_recipes,
            merge_scales,
            shortcut_final_pairs,
            lora_resume,
            pause_at,
            val_cache,
            optimizer,
            muon_momentum,
            muon_no_nesterov,
            muon_ns_steps,
            muon_weight_decay,
            no_test,
            benchmarks,
        } => {
            let layers = lora_layers
                .as_deref()
                .map(|spec| -> Result<(usize, usize)> {
                    let (a, b) = spec
                        .split_once("..")
                        .context("--lora-layers takes first..end, e.g. 12..24")?;
                    Ok((a.trim().parse()?, b.trim().parse()?))
                })
                .transpose()?;
            let mut layer = sicu_tune::lora::LayerLoraSettings {
                layers,
                verify_weight,
                split_manifest,
                max_samples_per_benchmark: max_train_samples,
                save_epochs_dir: lora_save_epochs,
                swapped_weight,
                swapped_cache,
                checkpoints_per_epoch,
                max_steps,
                resume_dir: lora_resume,
                pause_at,
                optimizer: match OptimizerKind::from_str_name(&optimizer)? {
                    OptimizerKind::Muon => OptimizerConfig::Muon(MuonConfig {
                        momentum: muon_momentum,
                        nesterov: !muon_no_nesterov,
                        ns_steps: muon_ns_steps,
                        weight_decay: muon_weight_decay,
                        ..MuonConfig::default()
                    }),
                    kind => kind.config(),
                },
                ..Default::default()
            };
            if let Some(m) = lora_modules {
                layer.modules = m.split(',').map(|s| s.trim().to_string()).collect();
            }
            // Before the baseline evaluation, not after it.
            layer.optimizer.validate()?;
            let cfg = TuneConfig {
                strategy: Strategy::from_str_name(&strategy)?,
                seed,
                max_iterations,
                max_samples_per_benchmark: max_samples,
                device: DeviceChoice::from_str_name(&device)?,
                image_profile: ImageProfile::from_str_name(&image_profile)?,
                use_som_overlay: true,
                use_vision,
                agent_backend: AgentBackend::BuiltinWeightLoop,
                holdout_tolerance_pct: 0.0,
                grounding_mode: GroundingMode::from_str_name(&grounding_mode)?,
                zoom_weight,
                zoom_shortlist_k,
                zoom_early_exit,
                zoom_verify_cap,
                finetune_mode: mode.as_deref().map(TuneMode::from_str_name).transpose()?,
                plan_seq_len,
                plan_max_image_pixels,
                allow_missing_images,
                finetune: FinetuneConfig {
                    epochs,
                    batch_size,
                    learning_rate,
                    lora_rank,
                    lora_alpha: lora_alpha.unwrap_or(lora_rank as f32),
                    seed,
                    layer,
                },
                memory_budget_bytes: memory_budget_gb
                    .map(|gb| (gb.max(0.0) * 1024.0 * 1024.0 * 1024.0) as u64),
                edit_id,
                evaluate_test: !no_test,
                benchmarks: match &benchmarks {
                    Some(spec) => parse_benchmark_list(spec)?,
                    None => BenchmarkId::ALL.to_vec(),
                },
                lora_recipes,
                merge_scales,
                shortcut_final_pairs,
                val_cache_dir: val_cache,
            };
            if dry_run {
                let plan = plan_for(&base_model_dir, &cfg)?;
                eprintln!("{}", plan.summary());
                println!("{}", serde_json::to_string_pretty(&plan)?);
                return Ok(());
            }
            let (dev, _, _) = cfg.device.resolve()?;
            let accel = sicu_engine::accel::status_for(&dev);
            eprintln!("compute path: {} ({})", accel.path(), accel.reason);
            drop(dev);
            let run = TuneRunner::run(&base_model_dir, &data_root, &out_dir, &cfg)?;

            for path in [&recipe_out, &report_out] {
                if let Some(p) = path.parent() {
                    fs::create_dir_all(p)?;
                }
            }
            let recipe_json = serde_json::to_string_pretty(&run.final_recipe)?;
            fs::write(&recipe_out, &recipe_json)?;
            fs::write(out_dir.join(sicu_publish::RECIPE_FILE), &recipe_json)?;

            let vlx_summary = if let Some(vp) = vlx_report {
                let text = fs::read_to_string(&vp)
                    .with_context(|| format!("failed to read {}", vp.display()))?;
                Some(serde_json::from_str(&text)?)
            } else {
                None
            };

            let gate = |m: &sicu_core::types::ModelEvalSummary| AccuracyGateSummary {
                exploration_avg_acc: m.exploration_avg_pct.unwrap_or(0.0),
                holdout_avg_acc: m.holdout_avg_pct.unwrap_or(0.0),
                overall_avg_acc: m.overall_evaluated_avg_pct.unwrap_or(0.0),
            };
            let final_summary = run.final_summary.clone();
            let baseline_summary = run.baseline_summary.clone();
            let total_samples: Option<usize> = final_summary
                .as_ref()
                .map(|f| f.benchmarks.iter().map(|b| b.sample_count).sum());

            let vlx_overall = vlx_summary
                .as_ref()
                .and_then(|v: &sicu_core::types::ModelEvalSummary| v.overall_evaluated_avg_pct);
            let d3_overall = baseline_summary
                .as_ref()
                .and_then(|b| b.overall_evaluated_avg_pct);
            let best_base = match (vlx_overall, d3_overall) {
                (Some(a), Some(b)) => Some(a.max(b)),
                (a, b) => a.or(b),
            };
            let (margin_pp, rel_margin_pct) = match (
                final_summary
                    .as_ref()
                    .and_then(|f| f.overall_evaluated_avg_pct),
                best_base,
            ) {
                (Some(v), Some(bb)) if bb > 1e-6 => {
                    let pp = v - bb;
                    (Some(pp), Some((pp / bb) * 100.0))
                }
                _ => (None, None),
            };

            let test_paired_comparisons = match &final_summary {
                Some(f) => [vlx_summary.as_ref(), baseline_summary.as_ref()]
                    .into_iter()
                    .flatten()
                    .filter_map(|m| m.compare_with(f))
                    .collect::<Vec<_>>(),
                None => Vec::new(),
            };
            for c in &test_paired_comparisons {
                println!(
                    "test vs {}: {} (McNemar p={:.4}, n={})",
                    c.baseline, c.verdict, c.p_value, c.pairs
                );
            }

            let updated_tensors: Vec<String> = run
                .finetune
                .as_ref()
                .map(|f| {
                    f.updates
                        .iter()
                        .flat_map(|(file, t)| t.keys().map(move |n| format!("{file}:{n}")))
                        .collect()
                })
                .unwrap_or_default();
            let tuning = serde_json::json!({
                "strategy": cfg.strategy,
                "plan": run.plan,
                "finetune_attempts": run.attempts,
                "finetune": run.finetune,
                "finetune_adopted": run.finetune_adopted,
                "finetune_config": cfg.finetune,
                "finetune_tensors": updated_tensors,
                "layer_lora": run.layer_lora,
                "layer_lora_epoch": run.layer_lora_epoch,
                "layer_lora_candidate": run.layer_lora_candidate,
                "lora_recipes": cfg.lora_recipes,
                "merge_scales": cfg.merge_scales,
            });
            let report = TuneReport {
                schema_version: TUNE_REPORT_SCHEMA.to_string(),
                generated_at_utc: chrono::Utc::now().to_rfc3339(),
                hardware: format!("{} ({})", std::env::consts::OS, std::env::consts::ARCH),
                rustc_version: sicu_core::RUSTC_VERSION.to_string(),
                seed,
                total_samples,
                baseline: baseline_summary.as_ref().map(gate),
                best: final_summary.as_ref().map(gate),
                vlx_baseline: vlx_summary,
                d3_baseline: baseline_summary,
                tuned: final_summary,
                d3_baseline_train: run.baseline_train_summary,
                d3_baseline_val: Some(run.baseline_val_summary),
                tuned_train: run.final_train_summary,
                tuned_val: Some(run.final_val_summary),
                split_manifest_path: cfg
                    .finetune
                    .layer
                    .split_manifest
                    .as_ref()
                    .map(|p| p.display().to_string()),
                test_margin_vs_best_baseline_pp: margin_pp,
                test_relative_margin_pct: rel_margin_pct,
                test_paired_comparisons,
                recipe_path: Some(recipe_out.display().to_string()),
                tuning: Some(tuning),
                iterations: run
                    .iterations
                    .iter()
                    .map(|it| serde_json::to_value(it).unwrap_or_default())
                    .collect(),
                schema_integrity_passed: run.final_check.mismatched_keys.is_empty(),
                nan_inf_check_passed: run.final_check.nan_inf_tensors.is_empty(),
            };
            fs::write(&report_out, serde_json::to_string_pretty(&report)?)?;
            println!(
                "Tuning complete ({}; fine-tune adopted: {}). Checkpoint: {}, Report: {}, Recipe: {}",
                run.plan.reason,
                run.finetune_adopted,
                run.final_checkpoint_dir.display(),
                report_out.display(),
                recipe_out.display()
            );
        }

        Commands::TuneApply {
            base_model_dir,
            recipe,
            out_dir,
        } => {
            let rec: WeightEditRecipe = serde_json::from_str(
                &fs::read_to_string(&recipe)
                    .with_context(|| format!("failed to read {}", recipe.display()))?,
            )?;
            let check = apply_recipe_cow(&base_model_dir, &out_dir, &rec)?;
            println!("{}", serde_json::to_string_pretty(&check)?);
            anyhow::ensure!(check.passed, "schema integrity check failed");
        }

        Commands::WspInspect { path, filter } => {
            let stats = inspect_safetensors(&path, filter.as_deref())?;
            println!("{}", serde_json::to_string_pretty(&stats)?);
        }

        Commands::McpServe { args } => sicu_mcp::run_stdio(args)?,

        Commands::WspProbe {
            model_dir,
            data_root,
            device,
            image_profile,
            seed,
            benchmarks,
            eval_split,
            allow_missing_images,
            rotations,
            capture_zoom_crops,
            output,
        } => {
            let bench_list = match &benchmarks {
                Some(spec) => parse_benchmark_list(spec)?,
                None => BenchmarkId::ALL.to_vec(),
            };
            let split = DatasetSplit::from_str_name(&eval_split).with_context(|| {
                format!("invalid --eval-split: {eval_split} (expected train|val|test|confirm)")
            })?;
            let opts = EngineOptions {
                device: DeviceChoice::from_str_name(&device)?,
                image_profile: ImageProfile::from_str_name(&image_profile)?,
                load_vision: true,
            };
            let eval_cfg = EvalConfig {
                seed,
                max_samples_per_benchmark: None,
                use_som_overlay: true,
                use_vision: true,
                capture_traces: true,
                eval_split: Some(split),
                grounding_mode: GroundingMode::Standard,
                zoom_weight: 0.75,
                zoom_shortlist_k: 3,
                zoom_early_exit: 0.90,
                zoom_verify_cap: f32::INFINITY,
                allow_missing_images,
                swap_instructions: false,
            };
            preflight(&data_root, &bench_list, &eval_cfg)?;
            let engine = DecisionEngine::load(&model_dir, opts)?;

            let mut traces = Vec::new();
            let mut zoom_traces = Vec::new();
            let mut swapped_traces = Vec::new();
            let rots = rotations.max(1);
            if let Some(parent) = output.parent() {
                fs::create_dir_all(parent)?;
            }
            let journal_path = output.with_extension("jsonl");
            let mut done_ids: std::collections::HashSet<String> = std::collections::HashSet::new();
            if journal_path.is_file() {
                let text = fs::read_to_string(&journal_path)?;
                for line in text.lines() {
                    if line.is_empty() {
                        continue;
                    }
                    let v: serde_json::Value = serde_json::from_str(line)?;
                    let kind = v.get("kind").and_then(|k| k.as_str()).unwrap_or("");
                    let tr: sicu_bench::SampleTrace = serde_json::from_value(v["trace"].clone())?;
                    match kind {
                        "mc" => traces.push(tr),
                        "zoom" => zoom_traces.push(tr),
                        "swapped" => {
                            if let Some(id) = v.get("sample_id").and_then(|s| s.as_str()) {
                                done_ids.insert(id.to_string());
                            }
                            swapped_traces.push(tr);
                        }
                        _ => {}
                    }
                }
                eprintln!(
                    "[probe] resume: {} samples already in {}",
                    done_ids.len(),
                    journal_path.display()
                );
            }
            use std::io::Write;
            let journal_file = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&journal_path)?;
            let mut journal = std::io::BufWriter::new(journal_file);
            let mut write_trace =
                |kind: &str, sample_id: &str, tr: &sicu_bench::SampleTrace| -> Result<()> {
                    let line = serde_json::json!({
                        "kind": kind,
                        "sample_id": sample_id,
                        "trace": tr,
                    });
                    serde_json::to_writer(&mut journal, &line)?;
                    journal.write_all(b"\n")?;
                    if kind == "swapped" {
                        journal.flush()?;
                    }
                    Ok(())
                };

            for &id in &bench_list {
                let ds = load_benchmark_split(&data_root, id, seed, Some(split), None)?;
                let swapped_samples = swap_benchmark_instructions(&ds.samples);
                eprintln!(
                    "[probe] {} ({} samples, rots={}, zoom_crops={})",
                    id.slug(),
                    ds.samples.len(),
                    rots,
                    capture_zoom_crops
                );
                for (si, sample) in ds.samples.iter().enumerate() {
                    if si > 0 && si % 25 == 0 {
                        eprintln!("[probe] {} {}/{}", id.slug(), si, ds.samples.len());
                    }
                    if done_ids.contains(&sample.sample_id) {
                        continue;
                    }
                    let k = sample.candidates.len();
                    if k < 2 {
                        continue;
                    }
                    // Capture base and optional cyclic option-order rotations
                    for rot_i in 0..rots.min(k) {
                        let shift = if rot_i == 0 {
                            0
                        } else {
                            (rot_i * (k / rots.min(k)).max(1)) % k
                        };
                        let mut s_rot = sample.clone();
                        if shift > 0 {
                            s_rot.candidates.rotate_left(shift);
                            s_rot.ground_truth_index = (sample.ground_truth_index + k - shift) % k;
                        }
                        let outcome =
                            evaluate_single_sample(&engine, &s_rot, &ds.base_dir, &eval_cfg)?;
                        let tr = sicu_bench::SampleTrace {
                            sample_id: if shift == 0 {
                                sample.sample_id.clone()
                            } else {
                                format!("{}__rot{}", sample.sample_id, shift)
                            },
                            benchmark: id,
                            ground_truth_index: s_rot.ground_truth_index,
                            predicted_index: outcome.output.best_index,
                            num_options: k,
                            probabilities: outcome.output.probabilities,
                            logits: outcome.output.logits,
                            last_hidden: outcome.output.last_hidden,
                            layer23_probe: outcome.output.layer23_probe,
                            tail_input: outcome.output.tail_input,
                        };
                        write_trace("mc", &sample.sample_id, &tr)?;
                        traces.push(tr);
                    }
                    // Optional balanced yes/no zoom-crop traces (1 positive GT crop + 1 negative crop)
                    if capture_zoom_crops {
                        if let Some(rel) = &sample.image_path {
                            let img_p = ds.base_dir.join(rel);
                            if img_p.is_file() {
                                if let Ok(raw) = image::ImageReader::open(&img_p)
                                    .and_then(|r| r.with_guessed_format())
                                    .map_err(anyhow::Error::from)
                                    .and_then(|r| r.decode().map_err(anyhow::Error::from))
                                {
                                    let gt = sample.ground_truth_index;
                                    // Find one visual negative candidate
                                    let neg = (0..k)
                                        .filter(|&i| {
                                            i != gt
                                                && !(sample.candidates[i].bbox.width() < 1e-4
                                                    && sample.candidates[i].bbox.height() < 1e-4)
                                        })
                                        .nth(si % (k - 1).max(1));
                                    for (cand_idx, is_pos) in
                                        std::iter::once((gt, true)).chain(neg.map(|n| (n, false)))
                                    {
                                        let cand = &sample.candidates[cand_idx];
                                        if cand.bbox.width() < 1e-4 && cand.bbox.height() < 1e-4 {
                                            continue;
                                        }
                                        let crop = sicu_core::som::render_single_candidate_crop(
                                            &raw, cand.bbox,
                                        );
                                        let v_q = build_zoom_verify_question(sample, cand_idx);
                                        let v_out = engine.decide(&v_q, Some(&crop), true)?;
                                        let tr = sicu_bench::SampleTrace {
                                            sample_id: format!(
                                                "{}__zoom_{}",
                                                sample.sample_id,
                                                if is_pos { "pos" } else { "neg" }
                                            ),
                                            benchmark: id,
                                            ground_truth_index: if is_pos { 0 } else { 1 },
                                            predicted_index: v_out.best_index,
                                            num_options: 2,
                                            probabilities: v_out.probabilities,
                                            logits: v_out.logits,
                                            last_hidden: v_out.last_hidden,
                                            layer23_probe: v_out.layer23_probe,
                                            tail_input: v_out.tail_input,
                                        };
                                        write_trace("zoom", &sample.sample_id, &tr)?;
                                        zoom_traces.push(tr);
                                    }
                                }
                            }
                        }
                    }
                    let sw = &swapped_samples[si];
                    let sw_out = evaluate_single_sample(&engine, sw, &ds.base_dir, &eval_cfg)?;
                    let tr = sicu_bench::SampleTrace {
                        sample_id: format!("{}__swapped", sample.sample_id),
                        benchmark: id,
                        ground_truth_index: sw.ground_truth_index,
                        predicted_index: sw_out.output.best_index,
                        num_options: k,
                        probabilities: sw_out.output.probabilities,
                        logits: sw_out.output.logits,
                        last_hidden: sw_out.output.last_hidden,
                        layer23_probe: sw_out.output.layer23_probe,
                        tail_input: sw_out.output.tail_input,
                    };
                    write_trace("swapped", &sample.sample_id, &tr)?;
                    swapped_traces.push(tr);
                }
            }

            drop(write_trace);
            journal.flush()?;
            let (readout_w, _rows, cols) = sicu_tune::load_readout_f32(&model_dir)?;
            let probe_summary = sicu_tune::analyze_exploration_probe(&traces, &readout_w, cols);
            let payload = serde_json::json!({
                "probe": probe_summary,
                "traces": traces,
                "zoom_traces": zoom_traces,
                "swapped_traces": swapped_traces,
            });
            let out_f = fs::File::create(&output)?;
            let mut bw = std::io::BufWriter::with_capacity(4 * 1024 * 1024, out_f);
            serde_json::to_writer(&mut bw, &payload)?;
            std::io::Write::flush(&mut bw)?;
            println!("{}", serde_json::to_string_pretty(&probe_summary)?);
        }

        Commands::DumpActivations(args) => dump::run(args)?,

        Commands::ConfirmEval {
            base_model_dir,
            v1_model_dir,
            wsp_model_dir,
            vlx_model_dir,
            lora_model_dir,
            models,
            procedures,
            data_root,
            benchmarks,
            eval_split,
            device,
            image_profile,
            seed,
            zoom_weight,
            zoom_shortlist_k,
            zoom_early_exit,
            zoom_verify_cap,
            full_zoom_weight,
            full_early_exit,
            chunk_size,
            predictions_out,
        } => {
            use std::io::{BufWriter, Write};
            let bench_list = parse_benchmark_list(&benchmarks)?;
            let split = DatasetSplit::from_str_name(&eval_split).with_context(|| {
                format!("invalid --eval-split: {eval_split} (expected train|val|test|confirm)")
            })?;
            let groups: Vec<&str> = models
                .split(',')
                .map(str::trim)
                .filter(|m| !m.is_empty())
                .collect();
            let mut confirm_arms = confirm_arms_for(&groups)?;
            if let Some(list) = &procedures {
                let wanted = parse_procedures(list)?;
                confirm_arms.retain(|arm| wanted.iter().any(|p| arm.ends_with(p)));
            }
            let model_dirs: Vec<(&str, &PathBuf)> = groups
                .iter()
                .filter(|m| **m != "heur")
                .map(|m| {
                    let dir = match *m {
                        "base" => base_model_dir.as_ref(),
                        "v1" | "public" => v1_model_dir.as_ref(),
                        "wsp" => wsp_model_dir.as_ref(),
                        "vlx" => vlx_model_dir.as_ref(),
                        _ => lora_model_dir.as_ref(),
                    };
                    dir.map(|d| (*m, d)).with_context(|| {
                        let flag = if *m == "public" { "v1" } else { m };
                        format!("--models {m} needs --{flag}-model-dir")
                    })
                })
                .collect::<Result<_>>()?;
            let dev_choice = DeviceChoice::from_str_name(&device)?;
            let img_prof = ImageProfile::from_str_name(&image_profile)?;
            let eng_opts = EngineOptions {
                device: dev_choice,
                image_profile: img_prof,
                load_vision: true,
            };

            let single_cfg = EvalConfig {
                seed,
                max_samples_per_benchmark: None,
                use_som_overlay: true,
                use_vision: true,
                capture_traces: false,
                eval_split: Some(split),
                grounding_mode: GroundingMode::Standard,
                zoom_weight,
                zoom_shortlist_k,
                zoom_early_exit,
                zoom_verify_cap,
                allow_missing_images: false,
                swap_instructions: false,
            };
            let short_cfg = EvalConfig {
                grounding_mode: GroundingMode::ZoomShortlist,
                ..single_cfg.clone()
            };
            let full_cfg = EvalConfig {
                grounding_mode: GroundingMode::ZoomVerify,
                zoom_weight: full_zoom_weight,
                zoom_early_exit: full_early_exit,
                zoom_verify_cap: f32::INFINITY,
                ..single_cfg.clone()
            };
            eprintln!(
                "[confirm_eval] short: zoom_w={zoom_weight} k={zoom_shortlist_k} early_exit={zoom_early_exit} cap={zoom_verify_cap}; full: zoom_w={full_zoom_weight} early_exit={full_early_exit}"
            );

            preflight(&data_root, &bench_list, &single_cfg)?;

            // Load all datasets and flatten into (dataset_idx, sample, swapped_sample)
            let mut datasets = Vec::with_capacity(bench_list.len());
            let mut items = Vec::new();
            for &id in &bench_list {
                let ds = load_benchmark_split(&data_root, id, seed, Some(split), None)?;
                let swapped = swap_benchmark_instructions(&ds.samples);
                let ds_idx = datasets.len();
                for (s, sw) in ds.samples.iter().cloned().zip(swapped) {
                    items.push((ds_idx, s, sw));
                }
                datasets.push(ds);
            }
            eprintln!(
                "[confirm_eval] Loaded {} samples across {} benchmarks. {} arms interleaved (chunk_size={}).",
                items.len(),
                datasets.len(),
                confirm_arms.len(),
                chunk_size
            );

            let (done, out_file) = open_confirm_predictions(&predictions_out, &confirm_arms)?;
            let before = items.len();
            items.retain(|(_, sample, _)| {
                confirm_arms
                    .iter()
                    .any(|arm| confirm_missing(&done, sample, arm))
            });
            for arm in &confirm_arms {
                let missing = items
                    .iter()
                    .filter(|(_, s, _)| confirm_missing(&done, s, arm))
                    .count();
                if missing > 0 {
                    eprintln!("[confirm_eval] {arm}: {missing} samples to run");
                }
            }
            eprintln!(
                "[confirm_eval] {} of {} samples still miss an arm.",
                items.len(),
                before
            );
            if items.is_empty() {
                println!(
                    "Confirmatory evaluation already complete at {}",
                    predictions_out.display()
                );
                return Ok(());
            }
            let mut writer = BufWriter::new(out_file);

            // 1. Heuristics (0 forward passes, instant)
            for (_, sample, _) in &items {
                for (arm, mode) in [
                    ("heur_smallest", BoxHeuristic::Smallest),
                    ("heur_largest", BoxHeuristic::Largest),
                ] {
                    if !confirm_arms.contains(&arm) || !confirm_missing(&done, sample, arm) {
                        continue;
                    }
                    let rec = PredictionRecord {
                        benchmark: sample.benchmark,
                        sample_id: sample.sample_id.clone(),
                        arm: arm.to_string(),
                        correct: evaluate_heuristic_sample(sample, mode),
                        forward_passes: 0,
                        latency_ms: 0.0,
                        localization: None,
                    };
                    writeln!(writer, "{}", serde_json::to_string(&rec)?)?;
                }
            }
            writer.flush()?;

            // 2. Interleave model batches over the same sample chunks to reduce timing drift.
            let step = chunk_size.max(1);
            let total_chunks = items.len().div_ceil(step);
            for (ci, chunk) in items.chunks(step).enumerate() {
                eprintln!(
                    "[confirm_eval] Chunk {}/{} ({} samples)",
                    ci + 1,
                    total_chunks,
                    chunk.len()
                );
                for (model, arms) in CONFIRM_MODEL_ARMS {
                    let Some((_, model_dir)) = model_dirs.iter().find(|(m, _)| m == model) else {
                        continue;
                    };
                    let needed = chunk.iter().any(|(_, s, _)| {
                        arms.iter().any(|(arm, _)| {
                            confirm_arms.contains(arm) && confirm_missing(&done, s, arm)
                        })
                    });
                    if !needed {
                        continue;
                    }
                    eprintln!(
                        "[confirm_eval] loading {model} from {}",
                        model_dir.display()
                    );
                    let eng = DecisionEngine::load(model_dir, eng_opts.clone())?;
                    for (ds_idx, sample, swapped) in chunk {
                        let base_dir = &datasets[*ds_idx].base_dir;
                        for (arm, proc) in arms.iter() {
                            if !confirm_arms.contains(arm) || !confirm_missing(&done, sample, arm) {
                                continue;
                            }
                            let (s, cfg) = match proc {
                                ConfirmProc::Single => (sample, &single_cfg),
                                ConfirmProc::Short => (sample, &short_cfg),
                                ConfirmProc::Full => (sample, &full_cfg),
                                ConfirmProc::Swapped => (swapped, &single_cfg),
                            };
                            eng.clear_caches();
                            let out = evaluate_single_sample(&eng, s, base_dir, cfg)?;
                            let rec = PredictionRecord {
                                benchmark: sample.benchmark,
                                sample_id: sample.sample_id.clone(),
                                arm: arm.to_string(),
                                correct: out.is_correct,
                                forward_passes: out.forward_passes,
                                latency_ms: out.output.latency_ms,
                                localization: CandidateLocalization::from_prediction(
                                    sample,
                                    out.output.best_index,
                                ),
                            };
                            writeln!(writer, "{}", serde_json::to_string(&rec)?)?;
                        }
                    }
                    drop(eng);
                }
                writer.flush()?;
            }
            println!(
                "Confirmatory evaluation complete! Wrote predictions to {}",
                predictions_out.display()
            );
        }

        Commands::WspFit {
            probe_json,
            base_model_dir,
            recipe_out,
            lambda,
            top_k,
            clip,
            temperature,
        } => {
            let f = fs::File::open(&probe_json)
                .with_context(|| format!("failed to open {}", probe_json.display()))?;
            let val: serde_json::Value =
                serde_json::from_reader(std::io::BufReader::with_capacity(4 * 1024 * 1024, f))?;
            let traces: Vec<sicu_bench::SampleTrace> = serde_json::from_value(
                val.get("traces")
                    .cloned()
                    .context("probe json missing 'traces' array")?,
            )?;
            let (readout_w, _rows, cols) = sicu_tune::load_readout_f32(&base_model_dir)?;
            let raw_scales = sicu_tune::fit_l2_diagonal_channel_scales(
                &traces, &readout_w, cols, lambda, 50, 0.05,
            );
            let sparse = sicu_tune::sparsify_channel_scales(&raw_scales, top_k, clip);
            let shift: Vec<f32> = sparse.iter().map(|&g| g - 1.0).collect();
            let recipe = WeightEditRecipe::new(
                "wsp-v1",
                "vllm-sr/d3.1-nano",
                format!(
                    "Train-only sparse backbone final RMSNorm channel scalpel (top_k={top_k}, lambda={lambda:.1}, clip={clip:.2}) + temperature calibration ({temperature:.2})"
                ),
                AgentBackend::BuiltinWeightLoop.as_str(),
                vec![
                    sicu_tune::WeightEditOp::VectorAffine {
                        target_file: sicu_tune::TargetFile::Model,
                        tensor: "language_model.norm.weight".to_string(),
                        scale: sparse,
                        shift,
                    },
                    sicu_tune::WeightEditOp::TemperatureSet { temperature },
                ],
            );
            if let Some(p) = recipe_out.parent() {
                fs::create_dir_all(p)?;
            }
            fs::write(&recipe_out, serde_json::to_string_pretty(&recipe)?)?;
            println!(
                "Wrote train-fitted WSP recipe ({} traces) to {}",
                traces.len(),
                recipe_out.display()
            );
        }

        Commands::WspFitV2 {
            probe_json,
            base_model_dir,
            recipe_out,
            mode,
            recipe_id,
            lambda_readout,
            lambda_mlp,
            lambda_attn,
            alpha_zoom,
            alpha_swap,
            scale_readout,
            scale_mlp,
            scale_attn,
            visual_merger_scale,
            row_normalize,
            steps,
            lr,
            val_probe_json,
            scale_sweep,
        } => {
            let (mc_traces, zoom_traces, swapped_traces) = load_probe_traces(&probe_json)?;
            let (raw_readout, rows, cols) = sicu_tune::load_readout_f32(&base_model_dir)?;
            let norm_w = sicu_tune::load_norm_weight_f32(&base_model_dir)?;
            let readout_w = if row_normalize {
                sicu_tune::apply_row_normalize_preview(&raw_readout, rows, cols, 0, 8, 1.0, 0.5)
            } else {
                raw_readout
            };

            let mut ops = Vec::new();
            if (visual_merger_scale - 1.0).abs() > 1e-4 {
                ops.push(sicu_tune::WeightEditOp::Scale {
                    target_file: sicu_tune::TargetFile::Model,
                    tensor: "visual.merger.linear_fc2.weight".to_string(),
                    factor: visual_merger_scale,
                });
                ops.push(sicu_tune::WeightEditOp::Scale {
                    target_file: sicu_tune::TargetFile::Model,
                    tensor: "visual.merger.linear_fc2.bias".to_string(),
                    factor: visual_merger_scale,
                });
            }
            if row_normalize {
                ops.push(sicu_tune::WeightEditOp::RowNormalize {
                    target_file: sicu_tune::TargetFile::Readout,
                    tensor: "weight".to_string(),
                    row_start: 0,
                    row_end: 8,
                    norm_alpha: 1.0,
                    center_alpha: 0.5,
                });
            }

            let m = mode.to_ascii_lowercase();
            let mut readout_v: Option<Vec<f32>> = None;
            let mut mlp_uv_saved: Option<(Vec<f32>, Vec<f32>)> = None;
            let mut attn_uv_saved: Option<(Vec<f32>, Vec<f32>)> = None;
            if m == "readout" || m == "joint" || m == "joint_all" {
                let (u, v) = sicu_tune::fit_readout_margin_delta(
                    &mc_traces,
                    &zoom_traces,
                    &swapped_traces,
                    &readout_w,
                    rows,
                    cols,
                    8,
                    lambda_readout,
                    // Yes/no crops share readout rows 0 and 1 with options A and B.
                    // Keep that loss on the layer-23 edit, not on the shared readout.
                    0.0,
                    alpha_swap,
                    steps,
                    lr,
                );
                readout_v = Some(v.clone());
                ops.push(sicu_tune::WeightEditOp::LowRankDelta {
                    target_file: sicu_tune::TargetFile::Readout,
                    tensor: "weight".to_string(),
                    rank: 8,
                    scale: scale_readout,
                    u,
                    v,
                });
            }
            if m == "mlp23" || m == "joint" || m == "joint_all" {
                let (u, v) = sicu_tune::fit_layer23_lowrank_delta(
                    &mc_traces,
                    &zoom_traces,
                    &readout_w,
                    &norm_w,
                    cols,
                    8,
                    true,
                    lambda_mlp,
                    alpha_zoom,
                    steps,
                    lr,
                );
                if !v.is_empty() {
                    mlp_uv_saved = Some((u.clone(), v.clone()));
                    ops.push(sicu_tune::WeightEditOp::LowRankDelta {
                        target_file: sicu_tune::TargetFile::Model,
                        tensor: "language_model.layers.23.mlp.down_proj.weight".to_string(),
                        rank: 8,
                        scale: scale_mlp,
                        u,
                        v,
                    });
                }
            }
            if m == "attn23" || m == "joint_all" {
                let (u, v) = sicu_tune::fit_layer23_lowrank_delta(
                    &mc_traces,
                    &zoom_traces,
                    &readout_w,
                    &norm_w,
                    cols,
                    8,
                    false,
                    lambda_attn,
                    alpha_zoom,
                    steps,
                    lr,
                );
                if !v.is_empty() {
                    attn_uv_saved = Some((u.clone(), v.clone()));
                    ops.push(sicu_tune::WeightEditOp::LowRankDelta {
                        target_file: sicu_tune::TargetFile::Model,
                        tensor: "language_model.layers.23.self_attn.o_proj.weight".to_string(),
                        rank: 8,
                        scale: scale_attn,
                        u,
                        v,
                    });
                }
            }

            if let Some(vp) = val_probe_json {
                let (v_mc, v_z, v_sw) = load_probe_traces(&vp)?;
                let mut scales = vec![1.0f32];
                if let Some(spec) = &scale_sweep {
                    let parsed: Vec<f32> = spec
                        .split(',')
                        .filter_map(|s| s.trim().parse::<f32>().ok())
                        .collect();
                    if !parsed.is_empty() {
                        scales = parsed;
                    }
                }
                // Sweep each fitted piece on its own. The written recipe keeps the CLI scales.
                let mut points: Vec<(f32, f32, f32, &str)> = Vec::new();
                if readout_v.is_some() {
                    for sc in &scales {
                        points.push((*sc, scale_mlp, scale_attn, "readout"));
                    }
                }
                if mlp_uv_saved.is_some() {
                    for sc in &scales {
                        points.push((scale_readout, *sc, scale_attn, "mlp"));
                    }
                }
                if attn_uv_saved.is_some() {
                    for sc in &scales {
                        points.push((scale_readout, scale_mlp, *sc, "attn"));
                    }
                }
                if points.is_empty() {
                    points.push((scale_readout, scale_mlp, scale_attn, "none"));
                }
                for (sc_ro, sc_mlp, sc_attn, which) in points {
                    let mut readout_eff = readout_w.clone();
                    if let Some(v) = &readout_v {
                        for c in 0..8 {
                            for j in 0..cols {
                                readout_eff[c * cols + j] += sc_ro * v[j * 8 + c];
                            }
                        }
                    }
                    let preview = sicu_tune::preview_v2_on_traces(
                        &v_mc,
                        &v_z,
                        &readout_eff,
                        &norm_w,
                        cols,
                        mlp_uv_saved
                            .as_ref()
                            .map(|(u, v)| (u.as_slice(), v.as_slice(), 8usize, sc_mlp)),
                        attn_uv_saved
                            .as_ref()
                            .map(|(u, v)| (u.as_slice(), v.as_slice(), 8usize, sc_attn)),
                    );
                    println!(
                        "VAL_PREVIEW sweep={which} scale_readout={sc_ro} scale_mlp={sc_mlp} scale_attn={sc_attn}: {}",
                        serde_json::to_string(&preview)?
                    );
                    if !v_sw.is_empty() {
                        let swapped_preview = sicu_tune::preview_v2_on_traces(
                            &v_sw,
                            &[],
                            &readout_eff,
                            &norm_w,
                            cols,
                            mlp_uv_saved
                                .as_ref()
                                .map(|(u, v)| (u.as_slice(), v.as_slice(), 8usize, sc_mlp)),
                            attn_uv_saved
                                .as_ref()
                                .map(|(u, v)| (u.as_slice(), v.as_slice(), 8usize, sc_attn)),
                        );
                        println!(
                            "VAL_PREVIEW_SWAPPED sweep={which} scale_readout={sc_ro} scale_mlp={sc_mlp} scale_attn={sc_attn}: {}",
                            serde_json::to_string(&swapped_preview)?
                        );
                    }
                }
            }

            let desc = format!(
                "WSP v2 ({mode}): fitted on {} MC + {} zoom + {} swapped fit traces (lam_r={lambda_readout}, lam_m={lambda_mlp}, lam_a={lambda_attn}, alpha_z={alpha_zoom}, alpha_s={alpha_swap}, vm={visual_merger_scale}, rnorm={row_normalize})",
                mc_traces.len(),
                zoom_traces.len(),
                swapped_traces.len()
            );
            let recipe = WeightEditRecipe::new(
                recipe_id,
                "vllm-sr/d3.1-nano",
                desc,
                "antigravity-wsp-v2",
                ops,
            );
            if let Some(parent) = recipe_out.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::write(&recipe_out, serde_json::to_string(&recipe)?)?;
            println!(
                "Wrote v2 recipe ({} ops) to {}",
                recipe.ops.len(),
                recipe_out.display()
            );
        }

        Commands::ModelPublish {
            checkpoint_dir,
            base_model_dir,
            repo_id,
            license,
            report,
            comparison_report,
            dry_run,
            commit_message,
        } => {
            let res = publish_checkpoint(&PublishOptions {
                checkpoint_dir,
                base_model_dir,
                repo_id,
                license,
                report_path: report,
                comparison_report_path: comparison_report,
                dry_run,
                commit_message,
            })?;
            println!("{}", serde_json::to_string_pretty(&res)?);
            anyhow::ensure!(res.passed, "model_publish verification failed");
        }

        Commands::ParityCheck {
            model_dir,
            device,
            image,
            question,
        } => {
            let opts = EngineOptions {
                device: DeviceChoice::from_str_name(&device)?,
                image_profile: ImageProfile::FastCpu,
                load_vision: image.is_some(),
            };
            let engine = DecisionEngine::load(&model_dir, opts)?;
            let img = match image {
                Some(p) => Some(
                    image::ImageReader::open(&p)?
                        .with_guessed_format()?
                        .decode()?,
                ),
                None => None,
            };
            let q = match question {
                Some(path) => serde_json::from_str::<DecisionQuestion>(
                    &std::fs::read_to_string(&path)
                        .with_context(|| format!("failed to read {}", path.display()))?,
                )
                .with_context(|| format!("failed to parse {}", path.display()))?,
                None => DecisionQuestion {
                state: "Browser window showing a login dialog with Email, Password, and Sign In button.".into(),
                instructions: "Which UI element should be clicked to submit the login form?".into(),
                options: vec![
                    ("email".into(), "Email text field [100, 200, 400, 240]".into()),
                    ("password".into(), "Password text field [100, 260, 400, 300]".into()),
                    ("sign_in".into(), "Sign In button [150, 330, 350, 380]".into()),
                    ("cancel".into(), "Cancel link [400, 330, 480, 380]".into()),
                ],
                },
            };
            let out = engine.decide(&q, img.as_ref(), false)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "model": engine.model_name,
                    "device": engine.device_name,
                    "best_index": out.best_index,
                    "best_key": out.best_key,
                    "probabilities": out.probabilities,
                    "logits": out.logits,
                    "input_tokens": out.input_tokens,
                    "latency_ms": out.latency_ms,
                    "peak_rss_mb": engine.memory.peak_mb(),
                }))?
            );
        }

        Commands::PerfBench(args) => perf_bench::run(args)?,
        Commands::NeuralAccelBench(args) => accel_bench::run(args)?,
    }

    Ok(())
}

#[cfg(test)]
mod confirm_tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn every_confirm_arm_has_one_runner() {
        let mut planned: Vec<&str> = vec!["heur_smallest", "heur_largest"];
        for (_, arms) in CONFIRM_MODEL_ARMS {
            planned.extend(arms.iter().map(|(arm, _)| *arm));
        }
        let mut want: Vec<&str> = CONFIRM_ARMS.to_vec();
        planned.sort_unstable();
        want.sort_unstable();
        assert_eq!(planned, want);
    }

    #[test]
    fn models_select_their_arms_and_reject_unknown_groups() {
        assert_eq!(
            confirm_arms_for(&["lora"]).unwrap(),
            ["lora_single", "lora_short", "lora_full", "lora_swapped"]
        );
        let all =
            confirm_arms_for(&["heur", "base", "v1", "public", "wsp", "vlx", "lora"]).unwrap();
        assert_eq!(all.len(), CONFIRM_ARMS.len());
        assert!(confirm_arms_for(&["v2"]).is_err());
    }

    #[test]
    fn every_table_model_runs_every_table_procedure() {
        // README rows: VLX-Decide-2B, d3.1-nano (base), computer-use-2b-v1 (ours); no blank cell.
        for model in ["vlx", "base", "wsp"] {
            let arms = CONFIRM_MODEL_ARMS
                .iter()
                .find(|(m, _)| *m == model)
                .map(|(_, a)| *a)
                .unwrap();
            for proc in [ConfirmProc::Single, ConfirmProc::Short, ConfirmProc::Full] {
                assert!(
                    arms.iter().any(|(_, p)| *p == proc),
                    "{model} misses {proc:?}"
                );
            }
        }
    }

    #[test]
    fn resume_keeps_recorded_arms_and_runs_only_the_new_one() {
        let dir = std::env::temp_dir().join(format!("sicu-confirm-resume-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("preds.jsonl");
        let mut body = String::new();
        for arm in CONFIRM_ARMS.iter().filter(|a| **a != "vlx_full") {
            body.push_str(&format!(
                "{{\"benchmark\":\"ScreenSpotV2\",\"sample_id\":\"s1\",\"arm\":\"{arm}\",\"correct\":true,\"forward_passes\":1,\"latency_ms\":1.5}}\n"
            ));
        }
        fs::write(&path, &body).unwrap();

        let (done, mut file) = open_confirm_predictions(&path, CONFIRM_ARMS).unwrap();
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            body,
            "recorded lines must stay byte-identical"
        );
        let arms = &done[&(BenchmarkId::ScreenSpotV2, "s1".to_string())];
        assert_eq!(arms.len(), CONFIRM_ARMS.len() - 1);
        assert!(!arms.contains("vlx_full"));

        writeln!(file, "{{\"benchmark\":\"ScreenSpotV2\",\"sample_id\":\"s1\",\"arm\":\"vlx_full\",\"correct\":false,\"forward_passes\":9,\"latency_ms\":2.0}}").unwrap();
        drop(file);
        let (done, _) = open_confirm_predictions(&path, CONFIRM_ARMS).unwrap();
        assert!(CONFIRM_ARMS
            .iter()
            .all(|a| done[&(BenchmarkId::ScreenSpotV2, "s1".to_string())].contains(*a)));
        fs::remove_dir_all(&dir).ok();
    }
}
