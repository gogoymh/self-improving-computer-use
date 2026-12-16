pub mod coords;
pub mod memory;
pub mod prompt;
pub mod som;
pub mod stats;
pub mod types;

pub use coords::{DpiScale, NormalizedBBox, PixelBBox, Point2D};
pub use memory::{current_rss_bytes, peak_rss_bytes, MemoryTracker};
pub use prompt::{
    format_chat_prompt, format_user_prompt, render_chat_prompt, DecisionQuestion, PromptConfig,
    PromptPart, RenderedPrompt, SYSTEM_PROMPT,
};
pub use som::{render_som_overlay, zoom_crop_region, SomCandidate, SomConfig};
pub use types::{
    BenchmarkId, BenchmarkResult, BenchmarkRole, BenchmarkStatus, CandidateBox, EvalSample,
    FailureCase, ModelEvalSummary, WspExperimentReport,
};

/// `rustc --version` of the compiler that built this binary.
pub const RUSTC_VERSION: &str = env!("WSP_RUSTC_VERSION");
