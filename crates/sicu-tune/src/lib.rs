//! Self-improvement of the decision model: a memory planner that picks fine-tuning or WSP, the
//! fine-tune path, the WSP path, and the safety rails both share (copy-on-write writer, NaN/Inf
//! and schema guard, holdout gate).

pub mod finetune;
pub mod gate;
pub mod inspect;
pub mod ir;
pub mod lora;
pub mod planner;
pub mod probe;
pub mod runner;
pub mod safety;
pub mod writer;
pub mod wsp;

pub use finetune::{
    default_learning_rate, finetune_tail, replica_logits, FinetuneConfig, FinetuneOutput, TailSpec,
    TrainExample,
};
pub use gate::{holdout_gate, shortcut_check, GateScores, GateVerdict, ShortcutCheck};
pub use inspect::{inspect_safetensors, TensorStats};
pub use ir::{TargetFile, WeightEditOp, WeightEditRecipe};
pub use planner::{
    plan, run_ladder, BudgetGuard, MemoryBudget, ModelFootprint, Strategy, TrainShape, TuneMode,
    TunePlan,
};
pub use probe::{
    analyze_exploration_probe, apply_row_normalize_preview, build_scalpel_channel_scales,
    compute_channel_margin_snr, fit_l2_diagonal_channel_scales, fit_layer23_lowrank_delta,
    fit_readout_margin_delta, load_norm_weight_f32, load_readout_f32, orthonormal_basis_from_rows,
    preview_v2_on_traces, truncated_svd, ExplorationProbeSummary,
};
pub use runner::{plan_for, AgentBackend, TuneConfig, TuneIterationLog, TuneRunOutput, TuneRunner};
pub use safety::{identify_checkpoint, remove_owned_dir, MARKER_FILE};
pub use writer::{
    apply_edit_cow, apply_recipe_cow, validate_recipe, verify_no_nan_inf, verify_schema_integrity,
    CheckpointEdit, SchemaCheckResult, TensorDeltaStat, TensorUpdates,
};
pub use wsp::{build_wsp_hypotheses, sparsify_channel_scales};
