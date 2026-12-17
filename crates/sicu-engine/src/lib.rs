pub mod cache;
pub mod config;
pub mod fingerprint;
pub mod gdn;
pub mod image_prep;
pub mod model;
pub mod runtime;
pub mod safe_text;
pub mod scan;
#[cfg(all(feature = "metal", target_os = "macos"))]
pub mod scan_metal;
pub mod tensor_file;
pub mod threads;
pub mod verify;
pub mod vision;

pub use cache::CacheStats;
pub use config::{AttentionMode, DecisionConfig, ModelConfig, TextConfig, VisionConfig};
pub use fingerprint::{checkpoint_fingerprint, sha256_file};
pub use image_prep::{preprocess_image, ImageProfile, PreparedImage};
pub use model::train::{
    AdamWConfig, LoraConfig, LoraFactor, LoraGrads, LoraModel, LossOutput, TrainInput, LORA_MODULES,
};
pub use model::Layer23Probe;
pub use runtime::{
    select_device, BackendStatus, DecisionEngine, DecisionOutput, DeviceChoice, DeviceKind,
    DevicePlan, DeviceProbe, DeviceSelection, EngineOptions, LayerCapture,
};
pub use safe_text::SafeTokenizer;
pub use verify::{verify_decide, Scorer, Verified, VerifyMode, VerifyRequest, VerifySettings};
