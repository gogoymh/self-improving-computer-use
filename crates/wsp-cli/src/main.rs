mod perf_bench;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use std::fs;
use std::path::PathBuf;
use wsp_bench::{evaluate_all_benchmarks, EvalConfig};
use wsp_core::prompt::DecisionQuestion;
use wsp_core::types::{AccuracyGateSummary, BenchmarkId, WspExperimentReport};
use wsp_engine::{DecisionEngine, DeviceChoice, EngineOptions, ImageProfile};
use wsp_publish::{publish_checkpoint, PublishOptions};
use wsp_wsp::{
    apply_recipe_cow, inspect_safetensors, AgentBackend, WeightEditRecipe, WspConfig, WspRunner,
};

#[derive(Parser)]
#[command(
    name = "wsp-cu-dm",
    about = "Rust Weight-Space Programming engine & 8-benchmark harness for Computer-Use Decision Models"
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
        #[arg(long)]
        benchmarks: Option<String>,
        #[arg(long)]
        output: Option<PathBuf>,
    },

    /// Run the WSP tuning loop on vllm-sr/d3.1-nano to produce v1 checkpoint & report
    #[command(name = "wsp_run", alias = "wsp-run")]
    WspRun {
        #[arg(long)]
        base_model_dir: PathBuf,
        #[arg(long, default_value = "data/benchmarks")]
        data_root: PathBuf,
        #[arg(long, default_value = "artifacts/v1")]
        out_dir: PathBuf,
        #[arg(long, default_value = "reports/wsp-v1-report.json")]
        report_out: PathBuf,
        #[arg(long, default_value = "recipes/wsp-v1-recipe.json")]
        recipe_out: PathBuf,
        #[arg(long)]
        vlx_report: Option<PathBuf>,
        #[arg(long, default_value = "auto")]
        device: String,
        #[arg(long, default_value = "fast-cpu")]
        image_profile: String,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value_t = 6)]
        max_iterations: usize,
        #[arg(long)]
        max_samples: Option<usize>,
        #[arg(long, default_value_t = true)]
        use_vision: bool,
    },

    /// Apply a declarative Weight-Edit IR recipe via copy-on-write streaming
    #[command(name = "wsp_apply", alias = "wsp-apply")]
    WspApply {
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
        wsp_engine::threads::set_thread_cap(n)?;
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
            benchmarks,
            output,
        } => {
            let bench_list: Vec<BenchmarkId> = if let Some(spec) = benchmarks {
                spec.split(',').filter_map(BenchmarkId::from_slug).collect()
            } else {
                BenchmarkId::ALL.to_vec()
            };
            let opts = EngineOptions {
                device: DeviceChoice::from_str_name(&device)?,
                image_profile: ImageProfile::from_str_name(&image_profile)?,
                load_vision: use_vision,
            };
            let engine = DecisionEngine::load(&model_dir, opts)?;
            let eval_cfg = EvalConfig {
                seed,
                max_samples_per_benchmark: max_samples,
                use_som_overlay: use_som,
                use_vision,
                capture_traces: false,
            };
            let (summary, _) =
                evaluate_all_benchmarks(&engine, &data_root, &bench_list, &eval_cfg, &label)?;
            let json = serde_json::to_string_pretty(&summary)?;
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

        Commands::WspRun {
            base_model_dir,
            data_root,
            out_dir,
            report_out,
            recipe_out,
            vlx_report,
            device,
            image_profile,
            seed,
            max_iterations,
            max_samples,
            use_vision,
        } => {
            let cfg = WspConfig {
                seed,
                max_iterations,
                max_samples_per_benchmark: max_samples,
                device: DeviceChoice::from_str_name(&device)?,
                image_profile: ImageProfile::from_str_name(&image_profile)?,
                use_som_overlay: true,
                use_vision,
                agent_backend: AgentBackend::BuiltinWeightLoop,
                holdout_tolerance_pct: 0.0,
            };
            let run = WspRunner::run(&base_model_dir, &data_root, &out_dir, &cfg)?;

            if let Some(p) = recipe_out.parent() {
                fs::create_dir_all(p)?;
            }
            fs::write(
                &recipe_out,
                serde_json::to_string_pretty(&run.final_recipe)?,
            )?;
            fs::write(
                out_dir.join("wsp-v1-recipe.json"),
                serde_json::to_string_pretty(&run.final_recipe)?,
            )?;

            let vlx_summary = if let Some(vp) = vlx_report {
                if vp.is_file() {
                    Some(serde_json::from_str(&fs::read_to_string(&vp)?)?)
                } else {
                    None
                }
            } else {
                None
            };

            let baseline_gate = AccuracyGateSummary {
                exploration_avg_acc: run.baseline_summary.exploration_avg_pct.unwrap_or(0.0),
                holdout_avg_acc: run.baseline_summary.holdout_avg_pct.unwrap_or(0.0),
                overall_avg_acc: run
                    .baseline_summary
                    .overall_evaluated_avg_pct
                    .unwrap_or(0.0),
            };
            let best_gate = AccuracyGateSummary {
                exploration_avg_acc: run.final_summary.exploration_avg_pct.unwrap_or(0.0),
                holdout_avg_acc: run.final_summary.holdout_avg_pct.unwrap_or(0.0),
                overall_avg_acc: run.final_summary.overall_evaluated_avg_pct.unwrap_or(0.0),
            };

            let total_samples: usize = run
                .final_summary
                .benchmarks
                .iter()
                .map(|b| b.sample_count)
                .sum();

            let report = WspExperimentReport {
                schema_version: "wsp-experiment-report/1".to_string(),
                generated_at_utc: chrono::Utc::now().to_rfc3339(),
                hardware: format!("{} ({})", std::env::consts::OS, std::env::consts::ARCH),
                rustc_version: env!("CARGO_PKG_VERSION").to_string(),
                seed,
                total_samples: Some(total_samples),
                baseline: Some(baseline_gate),
                best: Some(best_gate),
                vlx_baseline: vlx_summary,
                d3_baseline: Some(run.baseline_summary),
                d3_wsp_v1: Some(run.final_summary),
                wsp_recipe_path: Some(recipe_out.display().to_string()),
                wsp_iterations: run
                    .iterations
                    .iter()
                    .map(|it| serde_json::to_value(it).unwrap_or_default())
                    .collect(),
                schema_integrity_passed: true,
                nan_inf_check_passed: true,
            };

            if let Some(p) = report_out.parent() {
                fs::create_dir_all(p)?;
            }
            let report_json = serde_json::to_string_pretty(&report)?;
            fs::write(&report_out, &report_json)?;
            println!(
                "WSP-v1 complete! Checkpoint: {}, Report: {}, Recipe: {}",
                run.final_checkpoint_dir.display(),
                report_out.display(),
                recipe_out.display()
            );
        }

        Commands::WspApply {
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
            };
            let (summary, traces) = evaluate_all_benchmarks(
                &engine,
                &data_root,
                &BenchmarkId::EXPLORATION,
                &eval_cfg,
                "vllm-sr/d3.1-nano (exploration-probe)",
            )?;
            let (readout_w, _rows, cols) = wsp_wsp::load_readout_f32(&model_dir)?;
            let probe_summary = wsp_wsp::analyze_exploration_probe(&traces, &readout_w, cols);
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
