use crate::coords::NormalizedBBox;
use crate::stats::{compare_paired, PairedComparison, ResultStats};
use serde::{Deserialize, Serialize};
use std::fmt;

/// The 8 official public Computer-Use benchmarks defined in the PRD.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BenchmarkId {
    // WSP Exploration (5)
    ScreenSpotV2,
    ScreenSpotPro,
    OSWorldG,
    MultimodalMind2Web,
    Gui360,
    // Holdout Generalization (3)
    UiVision,
    VenusBenchGd,
    OmniAct,
}

impl BenchmarkId {
    pub const ALL: [BenchmarkId; 8] = [
        BenchmarkId::ScreenSpotV2,
        BenchmarkId::ScreenSpotPro,
        BenchmarkId::OSWorldG,
        BenchmarkId::MultimodalMind2Web,
        BenchmarkId::Gui360,
        BenchmarkId::UiVision,
        BenchmarkId::VenusBenchGd,
        BenchmarkId::OmniAct,
    ];

    pub const EXPLORATION: [BenchmarkId; 5] = [
        BenchmarkId::ScreenSpotV2,
        BenchmarkId::ScreenSpotPro,
        BenchmarkId::OSWorldG,
        BenchmarkId::MultimodalMind2Web,
        BenchmarkId::Gui360,
    ];

    pub const HOLDOUT: [BenchmarkId; 3] = [
        BenchmarkId::UiVision,
        BenchmarkId::VenusBenchGd,
        BenchmarkId::OmniAct,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DatasetSplit {
    Train,
    Val,
    Test,
    Confirm,
}

impl DatasetSplit {
    pub const ALL: [DatasetSplit; 3] = [DatasetSplit::Train, DatasetSplit::Val, DatasetSplit::Test];

    pub fn as_str(self) -> &'static str {
        match self {
            DatasetSplit::Train => "train",
            DatasetSplit::Val => "val",
            DatasetSplit::Test => "test",
            DatasetSplit::Confirm => "confirm",
        }
    }

    pub fn from_str_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "train" => Some(Self::Train),
            "val" | "valid" | "validation" => Some(Self::Val),
            "test" => Some(Self::Test),
            "confirm" | "confirmatory" => Some(Self::Confirm),
            _ => None,
        }
    }
}

impl fmt::Display for DatasetSplit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BenchmarkRole {
    Exploration,
    HoldoutGeneralization,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BenchmarkStatus {
    Evaluated,
    OfflineStepEvaluated,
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
    /// Deterministic leak-free split partition (`train`, `val`, or `test`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dataset_split: Option<DatasetSplit>,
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
    /// Accuracy in percentage `[0.0, 100.0]`, or `None` if no samples were evaluated.
    pub accuracy_pct: Option<f64>,
    /// Mean probability assigned to the ground-truth option (calibration metric).
    pub mean_gt_prob: Option<f64>,
    pub avg_latency_ms: f64,
    pub peak_rss_mb: f64,
    pub note: String,
    pub failure_samples: Vec<FailureCase>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dataset_split: Option<DatasetSplit>,
    /// Absent in reports written before intervals were recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stats: Option<ResultStats>,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dataset_split: Option<DatasetSplit>,
    pub exploration_avg_pct: Option<f64>,
    pub holdout_avg_pct: Option<f64>,
    pub overall_evaluated_avg_pct: Option<f64>,
    pub peak_rss_mb: f64,
    pub avg_latency_ms: f64,
    pub benchmarks: Vec<BenchmarkResult>,
}

impl ModelEvalSummary {
    /// Paired comparison with `self` as the baseline; `None` when no per-sample outcomes overlap.
    pub fn compare_with(&self, candidate: &ModelEvalSummary) -> Option<PairedComparison> {
        fn outcomes(
            m: &ModelEvalSummary,
        ) -> impl Iterator<Item = (&str, &crate::stats::SampleOutcome)> {
            m.benchmarks.iter().flat_map(|b| {
                let stats = b.stats.iter().flat_map(|s| &s.outcomes);
                stats.map(move |o| (b.benchmark.slug(), o))
            })
        }
        compare_paired(
            &self.model_name,
            &candidate.model_name,
            outcomes(self),
            outcomes(candidate),
        )
    }

    /// Strict paired comparison that refuses to compare summaries with different
    /// `preprocessing_mode` values (preventing inference-procedure gains from being attributed
    /// to weight edits).
    pub fn compare_with_strict(
        &self,
        candidate: &ModelEvalSummary,
    ) -> anyhow::Result<PairedComparison> {
        anyhow::ensure!(
            self.preprocessing_mode == candidate.preprocessing_mode,
            "refusing to compare summaries with different preprocessing_mode: baseline='{}' vs candidate='{}'",
            self.preprocessing_mode,
            candidate.preprocessing_mode
        );
        self.compare_with(candidate).ok_or_else(|| {
            anyhow::anyhow!(
                "no overlapping per-sample outcomes between '{}' and '{}'",
                self.model_name,
                candidate.model_name
            )
        })
    }
}

/// Separate train / val / test evaluation report produced by `bench_eval --eval-split all`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SplitEvalReport {
    pub schema_version: String,
    pub model_name: String,
    pub seed: u64,
    pub train: ModelEvalSummary,
    pub val: ModelEvalSummary,
    pub test: ModelEvalSummary,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AccuracyGateSummary {
    pub exploration_avg_acc: f64,
    pub holdout_avg_acc: f64,
    pub overall_avg_acc: f64,
}

/// Schema of reports written by `sicu tune`.
pub const TUNE_REPORT_SCHEMA: &str = "sicu-tune-report/1";

/// Result of one tuning run. Also reads the v1 report (`wsp-experiment-report/1`), whose
/// field names the aliases keep.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TuneReport {
    pub schema_version: String,
    pub generated_at_utc: String,
    pub hardware: String,
    pub rustc_version: String,
    pub seed: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_samples: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline: Option<AccuracyGateSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best: Option<AccuracyGateSummary>,
    pub vlx_baseline: Option<ModelEvalSummary>,
    pub d3_baseline: Option<ModelEvalSummary>,
    /// The tuned checkpoint on `test`.
    #[serde(alias = "d3_wsp_v1")]
    pub tuned: Option<ModelEvalSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub d3_baseline_train: Option<ModelEvalSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub d3_baseline_val: Option<ModelEvalSummary>,
    #[serde(
        default,
        alias = "d3_wsp_v1_train",
        skip_serializing_if = "Option::is_none"
    )]
    pub tuned_train: Option<ModelEvalSummary>,
    #[serde(
        default,
        alias = "d3_wsp_v1_val",
        skip_serializing_if = "Option::is_none"
    )]
    pub tuned_val: Option<ModelEvalSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub split_manifest_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub test_margin_vs_best_baseline_pp: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub test_relative_margin_pct: Option<f64>,
    /// Paired tests of the final checkpoint against each baseline on the same test samples.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub test_paired_comparisons: Vec<PairedComparison>,
    #[serde(alias = "wsp_recipe_path")]
    pub recipe_path: Option<String>,
    /// Memory plan, fine-tune attempts and the fine-tune result (absent in the v1 report).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tuning: Option<serde_json::Value>,
    #[serde(alias = "wsp_iterations")]
    pub iterations: Vec<serde_json::Value>,
    pub schema_integrity_passed: bool,
    pub nan_inf_check_passed: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_benchmark_slug_roundtrip_and_roles() {
        assert_eq!(BenchmarkId::ALL.len(), 8);
        assert_eq!(BenchmarkId::EXPLORATION.len(), 5);
        assert_eq!(BenchmarkId::HOLDOUT.len(), 3);
        for b in BenchmarkId::ALL {
            assert_eq!(BenchmarkId::from_slug(b.slug()), Some(b));
            assert_eq!(BenchmarkId::from_slug(b.display_name()), Some(b));
        }
        assert_eq!(BenchmarkId::ScreenSpotV2.role(), BenchmarkRole::Exploration);
        assert_eq!(
            BenchmarkId::UiVision.role(),
            BenchmarkRole::HoldoutGeneralization
        );
    }
}
