pub mod guards;
pub mod harness;
pub mod loader;

pub use guards::{parse_benchmark_list, preflight};
pub use harness::{
    acceptable_options, build_zoom_verify_question, evaluate_all_benchmarks, evaluate_all_splits,
    evaluate_benchmark, evaluate_heuristic_sample, evaluate_single_sample, global_state, is_visual,
    load_screenshot, prepare_global_input, prepare_sample_input, procedure_string,
    rotate_candidates, swap_benchmark_instructions, verify_state, BoxHeuristic,
    CandidateLocalization, EvalConfig, GroundingMode, PredictionRecord, SampleEvalOutcome,
    SampleTrace,
};
pub use loader::{
    load_benchmark_dataset, load_benchmark_split, partition_samples_deterministic, split_sort_key,
    verify_split_manifest, BenchmarkDataset, BenchmarkManifest, BenchmarkSplitEntry, SplitCounts,
    SplitIdMap, SplitManifest,
};
