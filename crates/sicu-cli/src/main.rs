mod perf_bench;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use sicu_bench::{
    evaluate_all_benchmarks, evaluate_all_splits, parse_benchmark_list, preflight, EvalConfig,
    GroundingMode,
};
use sicu_core::prompt::DecisionQuestion;
use sicu_core::types::{
    AccuracyGateSummary, BenchmarkId, DatasetSplit, TuneReport, TUNE_REPORT_SCHEMA,
};
use sicu_engine::{DecisionEngine, DeviceChoice, EngineOptions, ImageProfile};
use sicu_publish::{publish_checkpoint, PublishOptions};
use sicu_tune::{
    apply_recipe_cow, inspect_safetensors, plan_for, AgentBackend, FinetuneConfig, Strategy,
    TuneConfig, TuneRunner, WeightEditRecipe,
};
use std::fs;
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "sicu",
    about = "Free Self-Improving Computer Use: hybrid fine-tuning + Weight-Space Programming engine & 8-benchmark harness for computer-use decision models"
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
        /// Grounding mode: `standard`, `zoom-fusion`, or `zoom-verify`
        #[arg(long, default_value = "standard")]
        grounding_mode: String,
        /// Weight for native-res zoom grid logits in `zoom-fusion` mode [0..1]
        #[arg(long, default_value_t = 0.60)]
        zoom_weight: f32,
        #[arg(long)]
        output: Option<PathBuf>,
    },

    /// Tune a checkpoint: fine-tune with the strongest mode that fits in memory, then WSP; every
    /// candidate is gated on val and rolled back unless it helps
    #[command(name = "tune", alias = "tune_run")]
    Tune {
        #[arg(long)]
        base_model_dir: PathBuf,
        /// auto: strongest fitting fine-tune (full > LoRA > head), then WSP; WSP alone when no
        /// fine-tune fits. finetune: fine-tune only. wsp: WSP only
        #[arg(long, default_value = "auto", value_parser = ["auto", "finetune", "wsp"])]
        strategy: String,
        /// Print the chosen mode and the memory estimate of every mode, then stop (no data, no training)
        #[arg(long, alias = "plan")]
        dry_run: bool,
        /// Plan as if this many GiB were available instead of measuring free memory
        #[arg(long)]
        memory_budget_gb: Option<f64>,
        #[arg(long, default_value = "data/benchmarks")]
        data_root: PathBuf,
        #[arg(long, default_value = "artifacts/v2")]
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
        #[arg(long, default_value_t = 0.60)]
        zoom_weight: f32,
        /// Fine-tune epochs over the train split
        #[arg(long, default_value_t = 3)]
        epochs: usize,
        #[arg(long, default_value_t = 16)]
        batch_size: usize,
        /// Fine-tune step size (default per mode: full 1e-5, LoRA 1e-4, head 1e-3)
        #[arg(long)]
        learning_rate: Option<f64>,
        #[arg(long, default_value_t = 16)]
        lora_rank: usize,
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

    /// Serve decisions and computer-use tasks to an MCP client over stdio
    #[command(name = "mcp_serve", alias = "mcp-serve")]
    McpServe {
        #[command(flatten)]
        args: sicu_mcp::ServeArgs,
    },

    /// Probe Exploration 5 benchmarks only and save hidden-state traces + diagnostics for WSP root-cause analysis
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
        output: PathBuf,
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
        #[arg(long, default_value_t = false)]
        dry_run: bool,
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
    },

    /// Measure speed and memory against the original implementation on a synthetic screenshot
    #[command(name = "perf_bench", alias = "perf-bench")]
    PerfBench(perf_bench::PerfBenchArgs),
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
                        format!("invalid --eval-split: {eval_split} (expected all|train|val|test)")
                    })?)
                },
                grounding_mode: GroundingMode::from_str_name(&grounding_mode)?,
                zoom_weight,
                allow_missing_images,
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
            epochs,
            batch_size,
            learning_rate,
            lora_rank,
            benchmarks,
        } => {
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
                allow_missing_images,
                finetune: FinetuneConfig {
                    epochs,
                    batch_size,
                    learning_rate,
                    lora_rank,
                    lora_alpha: lora_rank as f32,
                    seed,
                },
                memory_budget_bytes: memory_budget_gb
                    .map(|gb| (gb.max(0.0) * 1024.0 * 1024.0 * 1024.0) as u64),
                edit_id,
                evaluate_test: true,
                benchmarks: match &benchmarks {
                    Some(spec) => parse_benchmark_list(spec)?,
                    None => BenchmarkId::ALL.to_vec(),
                },
            };
            if dry_run {
                let plan = plan_for(&base_model_dir, &cfg)?;
                eprintln!("{}", plan.summary());
                println!("{}", serde_json::to_string_pretty(&plan)?);
                return Ok(());
            }
            let run = TuneRunner::run(&base_model_dir, &data_root, &out_dir, &cfg)?;
            let final_summary = run
                .final_summary
                .clone()
                .context("the run did not evaluate test")?;
            let baseline_summary = run
                .baseline_summary
                .clone()
                .context("the run did not evaluate the baseline on test")?;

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
            let total_samples: usize = final_summary
                .benchmarks
                .iter()
                .map(|b| b.sample_count)
                .sum();

            let vlx_overall = vlx_summary
                .as_ref()
                .and_then(|v: &sicu_core::types::ModelEvalSummary| v.overall_evaluated_avg_pct);
            let d3_overall = baseline_summary.overall_evaluated_avg_pct;
            let best_base = match (vlx_overall, d3_overall) {
                (Some(a), Some(b)) => Some(a.max(b)),
                (a, b) => a.or(b),
            };
            let (margin_pp, rel_margin_pct) =
                match (final_summary.overall_evaluated_avg_pct, best_base) {
                    (Some(v), Some(bb)) if bb > 1e-6 => {
                        let pp = v - bb;
                        (Some(pp), Some((pp / bb) * 100.0))
                    }
                    _ => (None, None),
                };

            let test_paired_comparisons = [vlx_summary.as_ref(), Some(&baseline_summary)]
                .into_iter()
                .flatten()
                .filter_map(|m| m.compare_with(&final_summary))
                .collect::<Vec<_>>();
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
            });
            let report = TuneReport {
                schema_version: TUNE_REPORT_SCHEMA.to_string(),
                generated_at_utc: chrono::Utc::now().to_rfc3339(),
                hardware: format!("{} ({})", std::env::consts::OS, std::env::consts::ARCH),
                rustc_version: sicu_core::RUSTC_VERSION.to_string(),
                seed,
                total_samples: Some(total_samples),
                baseline: Some(gate(&baseline_summary)),
                best: Some(gate(&final_summary)),
                vlx_baseline: vlx_summary,
                d3_baseline: Some(baseline_summary),
                tuned: Some(final_summary),
                d3_baseline_train: Some(run.baseline_train_summary),
                d3_baseline_val: Some(run.baseline_val_summary),
                tuned_train: run.final_train_summary,
                tuned_val: Some(run.final_val_summary),
                split_manifest_path: Some("reports/split-manifest.json".to_string()),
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
            output,
        } => {
            let opts = EngineOptions {
                device: DeviceChoice::from_str_name(&device)?,
                image_profile: ImageProfile::from_str_name(&image_profile)?,
                load_vision: true,
            };
            let engine = DecisionEngine::load(&model_dir, opts)?;
            let eval_cfg = EvalConfig {
                seed,
                max_samples_per_benchmark: None,
                use_som_overlay: true,
                use_vision: true,
                capture_traces: true,
                eval_split: Some(DatasetSplit::Train),
                grounding_mode: GroundingMode::Standard,
                zoom_weight: 0.60,
                allow_missing_images: false,
            };
            preflight(&data_root, &BenchmarkId::ALL, &eval_cfg)?;
            let (summary, traces) = evaluate_all_benchmarks(
                &engine,
                &data_root,
                &BenchmarkId::ALL,
                &eval_cfg,
                "vllm-sr/d3.1-nano (train-probe)",
            )?;
            let (readout_w, _rows, cols) = sicu_tune::load_readout_f32(&model_dir)?;
            let probe_summary = sicu_tune::analyze_exploration_probe(&traces, &readout_w, cols);
            if let Some(parent) = output.parent() {
                fs::create_dir_all(parent)?;
            }
            let payload = serde_json::json!({
                "summary": summary,
                "probe": probe_summary,
                "traces": traces,
            });
            fs::write(&output, serde_json::to_string_pretty(&payload)?)?;
            println!("{}", serde_json::to_string_pretty(&probe_summary)?);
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
            let val: serde_json::Value = serde_json::from_str(
                &fs::read_to_string(&probe_json)
                    .with_context(|| format!("failed to read {}", probe_json.display()))?,
            )?;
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

        Commands::ModelPublish {
            checkpoint_dir,
            base_model_dir,
            repo_id,
            license,
            report,
            dry_run,
        } => {
            let res = publish_checkpoint(&PublishOptions {
                checkpoint_dir,
                base_model_dir,
                repo_id,
                license,
                report_path: report,
                dry_run,
            })?;
            println!("{}", serde_json::to_string_pretty(&res)?);
            anyhow::ensure!(res.passed, "model_publish verification failed");
        }

        Commands::ParityCheck {
            model_dir,
            device,
            image,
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
            let q = DecisionQuestion {
                state: "Browser window showing a login dialog with Email, Password, and Sign In button.".into(),
                instructions: "Which UI element should be clicked to submit the login form?".into(),
                options: vec![
                    ("email".into(), "Email text field [100, 200, 400, 240]".into()),
                    ("password".into(), "Password text field [100, 260, 400, 300]".into()),
                    ("sign_in".into(), "Sign In button [150, 330, 350, 380]".into()),
                    ("cancel".into(), "Cancel link [400, 330, 480, 380]".into()),
                ],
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
    }

    Ok(())
}
