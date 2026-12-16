pub mod inspect;
pub mod ir;
pub mod probe;
pub mod runner;
pub mod safety;
pub mod writer;

pub use inspect::{inspect_safetensors, TensorStats};
pub use ir::{TargetFile, WeightEditOp, WeightEditRecipe};
pub use probe::{
    analyze_exploration_probe, apply_row_normalize_preview, build_scalpel_channel_scales,
    compute_channel_margin_snr, fit_l2_diagonal_channel_scales, fit_layer23_lowrank_delta,
    fit_readout_margin_delta, load_norm_weight_f32, load_readout_f32, orthonormal_basis_from_rows,
    preview_v2_on_traces, truncated_svd, ExplorationProbeSummary,
};
pub use runner::{
    sparsify_channel_scales, AgentBackend, WspConfig, WspIterationLog, WspRunOutput, WspRunner,
};
pub use safety::{identify_checkpoint, remove_owned_dir, MARKER_FILE};
pub use writer::{
    apply_recipe_cow, validate_recipe, verify_no_nan_inf, verify_schema_integrity,
    SchemaCheckResult, TensorDeltaStat,
};
