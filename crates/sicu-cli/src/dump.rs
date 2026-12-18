//! `dump_activations`: hidden states of the tuning samples, the input for fitting a weight edit.
//!
//! Every record is one prompt the benchmark harness really asks: the single-pass question, the
//! first question of the zoom modes, the yes/no question about one candidate, and the single-pass
//! question with another sample's instruction. Only `train` and `val` can be dumped.

use anyhow::{Context, Result};
use clap::Args;
use serde::Serialize;
use sicu_bench::{
    acceptable_options, build_zoom_verify_question, is_visual, load_benchmark_split,
    parse_benchmark_list, prepare_global_input, prepare_sample_input, rotate_candidates,
    swap_benchmark_instructions,
};
use sicu_core::prompt::DecisionQuestion;
use sicu_core::som::render_single_candidate_crop;
use sicu_core::types::{DatasetSplit, EvalSample};
use sicu_engine::{DecisionEngine, DeviceChoice, EngineOptions, ImageProfile};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;

#[derive(Args)]
pub struct DumpArgs {
    #[arg(long)]
    model_dir: PathBuf,
    #[arg(long, default_value = "data/benchmarks_v2")]
    data_root: PathBuf,
    #[arg(long)]
    benchmarks: String,
    /// `train` or `val`
    #[arg(long)]
    eval_split: String,
    #[arg(long, default_value = "auto")]
    device: String,
    #[arg(long, default_value = "fast-cpu")]
    image_profile: String,
    /// Layers whose input is kept
    #[arg(long, value_delimiter = ',', default_value = "19")]
    layers: Vec<usize>,
    /// Option orders per sample for the single-pass question
    #[arg(long, default_value_t = 1)]
    rotations: usize,
    /// Wrong candidates per sample for the yes/no question, hardest first
    #[arg(long, default_value_t = 2)]
    negatives: usize,
    /// Dump only the single-pass and swapped-instruction questions, with each option's hidden state.
    #[arg(long, default_value_t = false)]
    tokens_only: bool,
    /// With `--tokens-only`: dump the prompts of the zoom modes instead, the first full-screen
    /// question and the yes/no question about the ground truth and the hardest wrong candidates.
    #[arg(long, default_value_t = false)]
    zoom_prompts: bool,
    /// Limit the number of samples per benchmark in a token capture.
    #[arg(long, requires = "tokens_only")]
    max_samples: Option<usize>,
    /// Writes `<out>.jsonl` and `<out>.layer<N>.bf16`
    #[arg(long)]
    out: PathBuf,
}

#[derive(Serialize)]
struct Record<'a> {
    kind: &'a str,
    benchmark: sicu_core::types::BenchmarkId,
    sample_id: &'a str,
    /// Candidate the yes/no question is about.
    candidate: Option<usize>,
    /// Options that count as correct.
    correct: Vec<usize>,
    num_options: usize,
    seq_len: usize,
    state_len: usize,
    /// First row in the layer files.
    row: usize,
    positions: Vec<[u32; 3]>,
    logits: Vec<f32>,
}

struct Dump {
    engine: DecisionEngine,
    layers: Vec<usize>,
    index: BufWriter<File>,
    data: Vec<BufWriter<File>>,
    rows: usize,
}

impl Dump {
    fn add(
        &mut self,
        kind: &str,
        sample: &EvalSample,
        candidate: Option<usize>,
        correct: Vec<usize>,
        question: &DecisionQuestion,
        image: Option<&image::DynamicImage>,
    ) -> Result<Vec<f32>> {
        let cap = self
            .engine
            .capture_layer_inputs(question, image, &self.layers)?;
        let record = Record {
            kind,
            benchmark: sample.benchmark,
            sample_id: &sample.sample_id,
            candidate,
            correct,
            num_options: question.options.len(),
            seq_len: cap.positions.len(),
            state_len: cap.state_len,
            row: self.rows,
            positions: cap.positions,
            logits: cap.logits,
        };
        self.rows += record.seq_len;
        serde_json::to_writer(&mut self.index, &record)?;
        self.index.write_all(b"\n")?;
        for (file, bytes) in self.data.iter_mut().zip(&cap.layers) {
            file.write_all(bytes)?;
        }
        Ok(record.logits)
    }
}

pub fn run(args: DumpArgs) -> Result<()> {
    if args.tokens_only {
        return run_tokens(args);
    }
    let split = DatasetSplit::from_str_name(&args.eval_split)
        .filter(|s| matches!(s, DatasetSplit::Train | DatasetSplit::Val))
        .context("activations can only be dumped for train or val")?;
    let engine = DecisionEngine::load(
        &args.model_dir,
        EngineOptions {
            device: DeviceChoice::from_str_name(&args.device)?,
            image_profile: ImageProfile::from_str_name(&args.image_profile)?,
            load_vision: true,
        },
    )?;
    if let Some(parent) = args.out.parent() {
        fs::create_dir_all(parent)?;
    }
    let file = |suffix: String| -> Result<BufWriter<File>> {
        let path = PathBuf::from(format!("{}{suffix}", args.out.display()));
        let f = File::create(&path).with_context(|| format!("cannot write {}", path.display()))?;
        Ok(BufWriter::with_capacity(1 << 20, f))
    };
    let mut dump = Dump {
        index: file(".jsonl".into())?,
        data: args
            .layers
            .iter()
            .map(|l| file(format!(".layer{l}.bf16")))
            .collect::<Result<_>>()?,
        layers: args.layers.clone(),
        engine,
        rows: 0,
    };

    for id in parse_benchmark_list(&args.benchmarks)? {
        let ds = load_benchmark_split(&args.data_root, id, 42, Some(split), None)?;
        let swapped = swap_benchmark_instructions(&ds.samples);
        eprintln!(
            "[dump] {} {}: {} samples",
            id.slug(),
            args.eval_split,
            ds.samples.len()
        );
        for (i, (sample, swapped)) in ds.samples.iter().zip(&swapped).enumerate() {
            let codes = dump.engine.decision_cfg.codes.clone();
            dump.engine.clear_caches();
            let k = sample.candidates.len();

            let mut base_logits = Vec::new();
            for r in 0..args.rotations.clamp(1, k) {
                // Spread the shifts over samples so each option position is seen equally often.
                let shift = if r == 0 {
                    0
                } else {
                    (r * k / args.rotations + i) % k
                };
                let rotated = rotate_candidates(sample, shift);
                let (q, img) = prepare_sample_input(&rotated, &ds.base_dir, &codes, true, true)?;
                let ok = acceptable_options(&rotated);
                let logits = dump.add("single", &rotated, None, ok, &q, img.as_ref())?;
                if r == 0 {
                    base_logits = logits;
                }
            }
            let (q, img) = prepare_sample_input(swapped, &ds.base_dir, &codes, true, true)?;
            dump.add(
                "swapped",
                swapped,
                None,
                acceptable_options(swapped),
                &q,
                img.as_ref(),
            )?;

            let (q, img, raw) = prepare_global_input(sample, &ds.base_dir, &codes)?;
            let ok = acceptable_options(sample);
            dump.add("global", sample, None, ok.clone(), &q, img.as_ref())?;

            let Some(raw) = raw else { continue };
            let mut wrong: Vec<usize> = (0..k)
                .filter(|c| !ok.contains(c) && is_visual(&sample.candidates[*c]))
                .collect();
            wrong.sort_by(|&a, &b| base_logits[b].total_cmp(&base_logits[a]));
            wrong.truncate(args.negatives);
            let gt = Some(sample.ground_truth_index).filter(|&g| is_visual(&sample.candidates[g]));
            for c in gt.into_iter().chain(wrong) {
                let crop = render_single_candidate_crop(&raw, sample.candidates[c].bbox);
                let q = build_zoom_verify_question(sample, c);
                let answer = if ok.contains(&c) { 0 } else { 1 };
                dump.add("zoom", sample, Some(c), vec![answer], &q, Some(&crop))?;
            }
        }
    }
    dump.index.flush()?;
    for f in &mut dump.data {
        f.flush()?;
    }
    println!("wrote {} token rows to {}", dump.rows, args.out.display());
    Ok(())
}

#[derive(Serialize)]
struct TokenRecord<'a> {
    kind: &'a str,
    benchmark: sicu_core::types::BenchmarkId,
    sample_id: &'a str,
    /// Candidate the yes/no question is about.
    #[serde(skip_serializing_if = "Option::is_none")]
    candidate: Option<usize>,
    correct: Vec<usize>,
    num_options: usize,
    logits: Vec<f32>,
    last_hidden: Vec<f32>,
    option_hiddens: Vec<Vec<f32>>,
}

/// One cached forward per question. Option hidden states are what a pointer can read.
fn run_tokens(args: DumpArgs) -> Result<()> {
    let split = DatasetSplit::from_str_name(&args.eval_split)
        .filter(|s| matches!(s, DatasetSplit::Train | DatasetSplit::Val))
        .context("activations can only be dumped for train or val")?;
    let engine = DecisionEngine::load(
        &args.model_dir,
        EngineOptions {
            device: DeviceChoice::from_str_name(&args.device)?,
            image_profile: ImageProfile::from_str_name(&args.image_profile)?,
            load_vision: true,
        },
    )?;
    if let Some(parent) = args.out.parent() {
        fs::create_dir_all(parent)?;
    }
    let path = PathBuf::from(format!("{}.jsonl", args.out.display()));
    let file = File::create(&path).with_context(|| format!("cannot write {}", path.display()))?;
    let mut index = BufWriter::new(file);
    let mut n = 0usize;
    for id in parse_benchmark_list(&args.benchmarks)? {
        let ds = load_benchmark_split(&args.data_root, id, 42, Some(split), None)?;
        let swapped = swap_benchmark_instructions(&ds.samples);
        eprintln!(
            "[dump-tokens] {} {}: {} samples",
            id.slug(),
            args.eval_split,
            ds.samples.len()
        );
        for (sample, swapped_sample) in ds
            .samples
            .iter()
            .zip(&swapped)
            .take(args.max_samples.unwrap_or(usize::MAX))
        {
            n += sicu_engine::with_autorelease_pool(|| -> Result<usize> {
                let codes = engine.decision_cfg.codes.clone();
                engine.clear_caches();
                if args.zoom_prompts {
                    return dump_zoom_prompts(
                        &engine,
                        sample,
                        &ds.base_dir,
                        &codes,
                        args.negatives,
                        &mut index,
                    );
                }
                for (kind, item) in [("single", sample), ("swapped", swapped_sample)] {
                    let (q, img) = prepare_sample_input(item, &ds.base_dir, &codes, true, true)?;
                    let img =
                        img.with_context(|| format!("missing image for {}", item.sample_id))?;
                    let out = engine.decide(&q, Some(&img), true)?;
                    let record = TokenRecord {
                        kind,
                        benchmark: sample.benchmark,
                        sample_id: &sample.sample_id,
                        candidate: None,
                        correct: acceptable_options(item),
                        num_options: q.options.len(),
                        logits: out.logits,
                        last_hidden: out.last_hidden.unwrap_or_default(),
                        option_hiddens: out.option_hiddens,
                    };
                    serde_json::to_writer(&mut index, &record)?;
                    index.write_all(b"\n")?;
                }
                Ok(2)
            })?;
        }
    }
    index.flush()?;
    println!("wrote {n} questions to {}", path.display());
    Ok(())
}

/// The full-screen question of the zoom modes, then the yes/no question about the ground truth and
/// the `negatives` wrong candidates the full-screen question ranks highest. Returns the records written.
fn dump_zoom_prompts(
    engine: &DecisionEngine,
    sample: &EvalSample,
    base_dir: &std::path::Path,
    codes: &[String],
    negatives: usize,
    index: &mut BufWriter<File>,
) -> Result<usize> {
    let mut write = |kind: &str,
                     candidate: Option<usize>,
                     correct: Vec<usize>,
                     out: sicu_engine::DecisionOutput|
     -> Result<()> {
        let record = TokenRecord {
            kind,
            benchmark: sample.benchmark,
            sample_id: &sample.sample_id,
            candidate,
            correct,
            num_options: out.logits.len(),
            logits: out.logits,
            last_hidden: out.last_hidden.unwrap_or_default(),
            option_hiddens: out.option_hiddens,
        };
        serde_json::to_writer(&mut *index, &record)?;
        index.write_all(b"\n")?;
        Ok(())
    };
    let (q, img, raw) = prepare_global_input(sample, base_dir, codes)?;
    let ok = acceptable_options(sample);
    let img = img.with_context(|| format!("missing image for {}", sample.sample_id))?;
    let global = engine.decide(&q, Some(&img), true)?;
    let logits = global.logits.clone();
    write("global", None, ok.clone(), global)?;
    let Some(raw) = raw else { return Ok(1) };
    let mut wrong: Vec<usize> = (0..sample.candidates.len())
        .filter(|c| !ok.contains(c) && is_visual(&sample.candidates[*c]))
        .collect();
    wrong.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    wrong.truncate(negatives);
    let gt = Some(sample.ground_truth_index).filter(|&g| is_visual(&sample.candidates[g]));
    let mut n = 1;
    for c in gt.into_iter().chain(wrong) {
        let crop = render_single_candidate_crop(&raw, sample.candidates[c].bbox);
        let q = build_zoom_verify_question(sample, c);
        let answer = if ok.contains(&c) { 0 } else { 1 };
        write(
            "zoom",
            Some(c),
            vec![answer],
            engine.decide(&q, Some(&crop), true)?,
        )?;
        n += 1;
    }
    Ok(n)
}
