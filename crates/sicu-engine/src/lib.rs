pub mod accel;
pub mod bbox_augmentation;
pub mod bbox_train;
pub mod cache;
pub mod config;
pub mod dense_bbox;
pub mod fingerprint;
pub mod gdn;
pub mod gdn_chunked;
pub mod image_prep;
pub mod model;
pub mod runtime;
pub mod safe_text;
pub mod scan;
#[cfg(all(feature = "metal", target_os = "macos"))]
pub mod scan_metal;
pub mod screen_bbox;
pub mod tensor_file;
pub mod threads;
pub mod verify;
pub mod vision;

pub use cache::CacheStats;
pub use config::{AttentionMode, DecisionConfig, ModelConfig, TextConfig, VisionConfig};
pub use fingerprint::{checkpoint_fingerprint, fingerprint_from_hashes, sha256_file};
pub use image_prep::{preprocess_image, ImageProfile, PreparedImage};
pub use model::muon::MuonConfig;
pub use model::optim::{Optimizer, OptimizerConfig, OptimizerKind};
pub use model::train::{
    AdamWConfig, LoraConfig, LoraFactor, LoraGrads, LoraModel, LossOutput, Objective, TrainInput,
    LORA_MODULES,
};
pub use model::Layer23Probe;
pub use runtime::{
    select_device, BackendStatus, DecisionEngine, DecisionOutput, DeviceChoice, DeviceKind,
    DevicePlan, DeviceProbe, DeviceSelection, EngineOptions, LayerCapture,
};
pub use safe_text::SafeTokenizer;
pub use verify::{verify_decide, Scorer, Verified, VerifyMode, VerifyRequest, VerifySettings};

/// Run `f` inside an Objective-C autorelease pool on Metal (a plain call elsewhere).
///
/// candle's Metal backend creates autoreleased command buffers and encoders. A long loop on one
/// thread that never returns to an event loop never drains them, so the process footprint grows
/// with every forward pass (about 3 MB per training example on d3.1-nano) although neither the
/// heap nor candle's buffer pool grows. Wrap each unit of GPU work of such a loop in this.
pub fn with_autorelease_pool<T>(f: impl FnOnce() -> T) -> T {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        objc2::rc::autoreleasepool(|_| f())
    }
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    {
        f()
    }
}
pub mod yolox;
