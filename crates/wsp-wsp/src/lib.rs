pub mod inspect;
pub mod ir;
pub mod runner;
pub mod writer;

pub use inspect::{inspect_safetensors, TensorStats};
pub use ir::{TargetFile, WeightEditOp, WeightEditRecipe};
pub use runner::{AgentBackend, WspConfig, WspIterationLog, WspRunOutput, WspRunner};
pub use writer::{apply_recipe_cow, verify_no_nan_inf, verify_schema_integrity, SchemaCheckResult};
