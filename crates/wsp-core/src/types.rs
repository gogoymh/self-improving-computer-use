use crate::coords::NormalizedBBox;
use serde::{Deserialize, Serialize};
use std::fmt;

/// The 10 official public Computer-Use benchmarks defined in the PRD.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BenchmarkId {
    // WSP Exploration (5)
    ScreenSpotV2,
    ScreenSpotPro,
    OSWorldG,
    MultimodalMind2Web,
    Gui360,
    // Holdout Generalization & E2E (5)
    UiVision,
    VenusBenchGd,
    OmniAct,
    OSWorldVerified,
    VisualWebArena,
}

impl BenchmarkId {
    pub const ALL: [BenchmarkId; 10] = [
        BenchmarkId::ScreenSpotV2,
        BenchmarkId::ScreenSpotPro,
        BenchmarkId::OSWorldG,
        BenchmarkId::MultimodalMind2Web,
        BenchmarkId::Gui360,
        BenchmarkId::UiVision,
        BenchmarkId::VenusBenchGd,
        BenchmarkId::OmniAct,
        BenchmarkId::OSWorldVerified,
        BenchmarkId::VisualWebArena,
    ];

    pub const EXPLORATION: [BenchmarkId; 5] = [
        BenchmarkId::ScreenSpotV2,
        BenchmarkId::ScreenSpotPro,
        BenchmarkId::OSWorldG,
        BenchmarkId::MultimodalMind2Web,
        BenchmarkId::Gui360,
    ];

    pub const HOLDOUT: [BenchmarkId; 5] = [
        BenchmarkId::UiVision,
        BenchmarkId::VenusBenchGd,
        BenchmarkId::OmniAct,
        BenchmarkId::OSWorldVerified,
        BenchmarkId::VisualWebArena,
    ];

    pub fn role(self) -> BenchmarkRole {
        match self {
            BenchmarkId::ScreenSpotV2
            | BenchmarkId::ScreenSpotPro
            | BenchmarkId::OSWorldG
            | BenchmarkId::MultimodalMind2Web
            | BenchmarkId::Gui360 => BenchmarkRole::Exploration,
            BenchmarkId::UiVision | BenchmarkId::VenusBenchGd | BenchmarkId::OmniAct => {
                BenchmarkRole::HoldoutGeneralization
            }
            BenchmarkId::OSWorldVerified | BenchmarkId::VisualWebArena => {
                BenchmarkRole::FinalReleaseE2E
            }
        }
    }

    pub fn slug(self) -> &'static str {
        match self {
            BenchmarkId::ScreenSpotV2 => "screenspot-v2",
            BenchmarkId::ScreenSpotPro => "screenspot-pro",
            BenchmarkId::OSWorldG => "osworld-g",
            BenchmarkId::MultimodalMind2Web => "multimodal-mind2web",
            BenchmarkId::Gui360 => "gui-360",
            BenchmarkId::UiVision => "ui-vision",
            BenchmarkId::VenusBenchGd => "venusbench-gd",
            BenchmarkId::OmniAct => "omniact",
            BenchmarkId::OSWorldVerified => "osworld-verified",
            BenchmarkId::VisualWebArena => "visualwebarena",
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            BenchmarkId::ScreenSpotV2 => "ScreenSpot-v2",
            BenchmarkId::ScreenSpotPro => "ScreenSpot-Pro",
            BenchmarkId::OSWorldG => "OSWorld-G",
            BenchmarkId::MultimodalMind2Web => "Multimodal-Mind2Web",
            BenchmarkId::Gui360 => "GUI-360°",
            BenchmarkId::UiVision => "UI-Vision",
            BenchmarkId::VenusBenchGd => "VenusBench-GD",
            BenchmarkId::OmniAct => "OmniAct",
            BenchmarkId::OSWorldVerified => "OSWorld-Verified",
            BenchmarkId::VisualWebArena => "VisualWebArena",
        }
    }

    pub fn from_slug(s: &str) -> Option<Self> {
        let lower = s.trim().to_ascii_lowercase();
        Self::ALL
            .iter()
            .copied()
            .find(|b| b.slug() == lower || b.display_name().to_ascii_lowercase() == lower)
    }
}

impl fmt::Display for BenchmarkId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.display_name())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BenchmarkRole {
    Exploration,
    HoldoutGeneralization,
    FinalReleaseE2E,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BenchmarkStatus {
    Evaluated,
    OfflineStepEvaluated,
    EnvRequired,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidateBox {
    pub id: String,
    pub label: String,
    pub bbox: NormalizedBBox,
}

/// Standardized evaluation sample loaded from a public benchmark dataset.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalSample {
    pub sample_id: String,
    pub benchmark: BenchmarkId,
    pub instruction: String,
    pub state_context: String,
    /// Relative or absolute path to screenshot image (optional for text/DOM-only steps).
    pub image_path: Option<String>,
    /// Ground-truth target bounding box (None if refusal / target absent, e.g. OSWorld-G).
    pub target_bbox: Option<NormalizedBBox>,
    /// Candidate UI elements or action choices (SoM / DOM / grid candidates).
    pub candidates: Vec<CandidateBox>,
    /// Ground-truth candidate index in `candidates`.
    pub ground_truth_index: usize,
    /// Optional metadata (platform, app, split, refusal flag).
    #[serde(default)]
    pub metadata: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FailureCase {
    pub sample_id: String,
    pub instruction: String,
    pub predicted_index: usize,
    pub ground_truth_index: usize,
    pub top1_prob: f32,
    pub gt_prob: f32,
    pub margin: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkResult {
    pub benchmark: BenchmarkId,
    pub display_name: String,
    pub role: BenchmarkRole,
    pub status: BenchmarkStatus,
    pub dataset_repo: String,
    pub split: String,
    pub seed: u64,
    pub sample_count: usize,
    pub correct_count: usize,
    /// Accuracy in percentage `[0.0, 100.0]`, or `None` if `EnvRequired`.
    pub accuracy_pct: Option<f64>,
    /// Mean probability assigned to the ground-truth option (calibration metric).
    pub mean_gt_prob: Option<f64>,
    pub avg_latency_ms: f64,
    pub peak_rss_mb: f64,
    pub note: String,
    pub failure_samples: Vec<FailureCase>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelEvalSummary {
    pub model_name: String,
    pub model_path: String,
    pub checkpoint_sha256: String,
    pub device: String,
    pub preprocessing_mode: String,
    pub seed: u64,
    pub timestamp_utc: String,
    pub exploration_avg_pct: Option<f64>,
    pub holdout_avg_pct: Option<f64>,
    pub overall_evaluated_avg_pct: Option<f64>,
    pub peak_rss_mb: f64,
    pub avg_latency_ms: f64,
    pub benchmarks: Vec<BenchmarkResult>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AccuracyGateSummary {
    pub exploration_avg_acc: f64,
    pub holdout_avg_acc: f64,
    pub overall_avg_acc: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WspExperimentReport {
    pub schema_version: String,
    pub generated_at_utc: String,
    pub hardware: String,
    pub rustc_version: String,
    pub seed: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline: Option<AccuracyGateSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best: Option<AccuracyGateSummary>,
    pub vlx_baseline: Option<ModelEvalSummary>,
    pub d3_baseline: Option<ModelEvalSummary>,
    pub d3_wsp_v1: Option<ModelEvalSummary>,
    pub wsp_recipe_path: Option<String>,
    pub wsp_iterations: Vec<serde_json::Value>,
    pub schema_integrity_passed: bool,
    pub nan_inf_check_passed: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_benchmark_slug_roundtrip_and_roles() {
        for b in BenchmarkId::ALL {
            assert_eq!(BenchmarkId::from_slug(b.slug()), Some(b));
            assert_eq!(BenchmarkId::from_slug(b.display_name()), Some(b));
        }
        assert_eq!(BenchmarkId::ScreenSpotV2.role(), BenchmarkRole::Exploration);
        assert_eq!(
            BenchmarkId::UiVision.role(),
            BenchmarkRole::HoldoutGeneralization
        );
        assert_eq!(
            BenchmarkId::OSWorldVerified.role(),
            BenchmarkRole::FinalReleaseE2E
        );
    }
}
