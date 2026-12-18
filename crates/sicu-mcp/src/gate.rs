//! The confidence gate, bound to the inference procedure and the checkpoint it was calibrated on.
//!
//! Thresholds are only valid for the probabilities they were chosen on: another procedure (single
//! pass vs. zoom verification, other zoom settings) or another checkpoint (after `tune_apply`,
//! `tune_rollback` or `tune_run`) changes those probabilities. A calibration entry therefore
//! names both, and a decision whose procedure or checkpoint has no entry is gated with
//! conservative thresholds and a warning instead of silently reusing someone else's.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::Path;

pub const SCHEMA: &str = "sicu-gate-calibration/1";
/// Used when no calibration matches the procedure and the checkpoint.
pub const CONSERVATIVE_TOP1: f32 = 0.90;
pub const CONSERVATIVE_MARGIN: f32 = 0.30;
/// Yes-minus-no logit margin that stands for a 90 % "yes".
pub const CONSERVATIVE_EVIDENCE: f32 = 2.2;
/// Highest risk probability that still counts as harmless without a calibration.
pub const CONSERVATIVE_RISK: f32 = 0.05;
/// The single-pass gate from before calibrations were bound: chosen on 512 training samples of
/// d3.1-nano (79 of the 82 decisions above it were right). Kept for the keyword demo only.
pub const LEGACY_TOP1: f32 = 0.70;
pub const LEGACY_MARGIN: f32 = 0.15;
/// Checkpoint name of the keyword demo's gate.
pub const DEMO: &str = "keyword-demo";

/// Calibrations shipped with the server; measured by `sicu mcp_measure`, see
/// `reports/mcp-v3-report.json`.
const BUNDLED: &str = include_str!("../../../recipes/gate-calibration.json");

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Entry {
    /// `preprocessing_mode` string of the procedure, as in the reports.
    pub procedure: String,
    /// `sicu_engine::checkpoint_fingerprint` of the checkpoint.
    pub checkpoint_sha256: String,
    pub min_top1: f32,
    pub min_margin: f32,
    /// Least yes-minus-no logit margin of the question whether the chosen element is what the
    /// instruction asks for. Without one the conservative limit is used.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_evidence: Option<f32>,
    /// The split the thresholds were chosen on; only `val` is accepted.
    pub calibrated_on: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub samples: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub val_precision_pct: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub val_coverage_pct: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// The limit of the risk question, see [`crate::risk`]. It is chosen on a development list of
/// labels, never on the list it is measured with.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RiskEntry {
    pub procedure: String,
    pub checkpoint_sha256: String,
    /// An action with a higher risk probability is left to the caller.
    pub max_risk: f32,
    pub calibrated_on: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub samples: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Book {
    pub schema: String,
    pub entries: Vec<Entry>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub risk: Vec<RiskEntry>,
}

impl Book {
    pub fn parse(text: &str) -> Result<Self> {
        let book: Book =
            serde_json::from_str(text).context("gate calibration is not valid JSON")?;
        anyhow::ensure!(
            book.schema == SCHEMA,
            "gate calibration schema is '{}', expected '{SCHEMA}'",
            book.schema
        );
        for e in &book.entries {
            anyhow::ensure!(
                e.calibrated_on == "val",
                "gate calibration for '{}' was chosen on '{}'; only val is accepted",
                e.procedure,
                e.calibrated_on
            );
            let valid = |p: f32| p.is_finite() && (0.0..=1.0).contains(&p);
            anyhow::ensure!(
                valid(e.min_top1) && valid(e.min_margin),
                "gate calibration for '{}' has thresholds outside 0..1",
                e.procedure
            );
            anyhow::ensure!(
                e.min_evidence.is_none_or(f32::is_finite),
                "gate calibration for '{}' has a min_evidence that is no number",
                e.procedure
            );
        }
        for r in &book.risk {
            anyhow::ensure!(
                r.calibrated_on == "dev",
                "the risk limit was chosen on '{}'; only the dev list is accepted",
                r.calibrated_on
            );
            anyhow::ensure!(
                r.max_risk.is_finite() && (0.0..0.5).contains(&r.max_risk),
                "the risk limit {} is outside 0..0.5",
                r.max_risk
            );
        }
        Ok(book)
    }

    /// The bundled calibrations, then those of `extra` (which win on equal keys).
    pub fn load(extra: Option<&Path>) -> Result<Self> {
        let mut book = Self::parse(BUNDLED).context("bundled gate calibration")?;
        if let Some(path) = extra {
            let text = std::fs::read_to_string(path)
                .with_context(|| format!("failed to read {}", path.display()))?;
            let more = Self::parse(&text).with_context(|| format!("{}", path.display()))?;
            tracing::info!(
                "gate calibration: {} entries from {}",
                more.entries.len(),
                path.display()
            );
            let mut entries = more.entries;
            entries.extend(book.entries);
            book.entries = entries;
            let mut risk = more.risk;
            risk.extend(book.risk);
            book.risk = risk;
        }
        Ok(book)
    }

    pub fn find(&self, procedure: &str, checkpoint: &str) -> Option<&Entry> {
        self.entries
            .iter()
            .find(|e| e.procedure == procedure && e.checkpoint_sha256 == checkpoint)
    }

    /// The calibrated limit of the risk question `procedure` on `checkpoint`.
    pub fn risk_limit(&self, procedure: &str, checkpoint: &str) -> Option<f32> {
        self.risk
            .iter()
            .find(|r| r.procedure == procedure && r.checkpoint_sha256 == checkpoint)
            .map(|r| r.max_risk)
    }

    /// The gate for decisions made by `procedure` on `checkpoint`.
    pub fn resolve(&self, procedure: &str, checkpoint: &str) -> Gate {
        if let Some(e) = self.find(procedure, checkpoint) {
            return Gate {
                min_top1: e.min_top1,
                min_margin: e.min_margin,
                min_evidence: e.min_evidence.unwrap_or(CONSERVATIVE_EVIDENCE),
                calibrated: true,
                procedure: procedure.into(),
                checkpoint: checkpoint.into(),
                warning: None,
            };
        }
        let same_checkpoint = self
            .entries
            .iter()
            .any(|e| e.checkpoint_sha256 == checkpoint);
        let why = if same_checkpoint {
            "the gate was calibrated for this checkpoint with another procedure"
        } else {
            "the gate was not calibrated for this checkpoint (after tune_apply, tune_rollback or \
             another --model-dir)"
        };
        let warning = format!(
            "{why}; using conservative thresholds top1 >= {CONSERVATIVE_TOP1}, margin >= \
             {CONSERVATIVE_MARGIN} until it is recalibrated on val"
        );
        tracing::warn!(
            "gate: no calibration for procedure '{procedure}' and checkpoint {}: {why}",
            short(checkpoint)
        );
        Gate {
            warning: Some(warning),
            ..Gate::conservative(procedure, checkpoint)
        }
    }
}

/// The first 12 hex digits, for logs.
pub fn short(hash: &str) -> &str {
    &hash[..hash.len().min(12)]
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Gate {
    pub min_top1: f32,
    pub min_margin: f32,
    pub min_evidence: f32,
    /// Thresholds come from a calibration of this procedure on this checkpoint.
    pub calibrated: bool,
    pub procedure: String,
    pub checkpoint: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub warning: Option<String>,
}

impl Gate {
    pub fn conservative(procedure: &str, checkpoint: &str) -> Self {
        Self {
            min_top1: CONSERVATIVE_TOP1,
            min_margin: CONSERVATIVE_MARGIN,
            min_evidence: CONSERVATIVE_EVIDENCE,
            calibrated: false,
            procedure: procedure.into(),
            checkpoint: checkpoint.into(),
            warning: None,
        }
    }

    pub fn legacy(procedure: &str) -> Self {
        Self {
            min_top1: LEGACY_TOP1,
            min_margin: LEGACY_MARGIN,
            min_evidence: 0.0,
            calibrated: false,
            procedure: procedure.into(),
            checkpoint: DEMO.into(),
            warning: None,
        }
    }

    /// Why a decision with these numbers is not safe to act on, if it is not. NaN is doubt.
    pub fn doubt(&self, top1: f32, margin: f32) -> Option<&'static str> {
        if !matches!(top1.partial_cmp(&self.min_top1), Some(o) if o.is_ge()) {
            Some("low_confidence")
        } else if !matches!(margin.partial_cmp(&self.min_margin), Some(o) if o.is_ge()) {
            Some("low_margin")
        } else {
            None
        }
    }
}

impl Default for Gate {
    fn default() -> Self {
        Self::conservative("unknown", "unknown")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn book() -> Book {
        Book::parse(
            &serde_json::json!({"schema": SCHEMA, "entries": [
                {"procedure": "p1", "checkpoint_sha256": "aaa", "min_top1": 0.5,
                 "min_margin": 0.1, "calibrated_on": "val"}]})
            .to_string(),
        )
        .unwrap()
    }

    #[test]
    fn gate_calibration_needs_procedure_and_checkpoint_to_match() {
        let b = book();
        let hit = b.resolve("p1", "aaa");
        assert!(hit.calibrated && hit.warning.is_none());
        assert_eq!((hit.min_top1, hit.min_margin), (0.5, 0.1));
        for (p, c, why) in [
            ("p2", "aaa", "another procedure"),
            ("p1", "bbb", "not calibrated"),
        ] {
            let g = b.resolve(p, c);
            assert!(!g.calibrated);
            assert_eq!(
                (g.min_top1, g.min_margin),
                (CONSERVATIVE_TOP1, CONSERVATIVE_MARGIN)
            );
            assert!(g.warning.as_deref().unwrap().contains(why), "{g:?}");
        }
    }

    #[test]
    fn gate_calibration_refuses_test_splits_and_bad_numbers() {
        let entry = |split: &str, top1: f64| {
            serde_json::json!({"schema": SCHEMA, "entries": [
                {"procedure": "p", "checkpoint_sha256": "a", "min_top1": top1,
                 "min_margin": 0.1, "calibrated_on": split}]})
            .to_string()
        };
        assert!(Book::parse(&entry("val", 0.6)).is_ok());
        assert!(Book::parse(&entry("confirm", 0.6)).is_err());
        assert!(Book::parse(&entry("test", 0.6)).is_err());
        assert!(Book::parse(&entry("val", 1.5)).is_err());
        assert!(Book::parse("{\"schema\": \"other\", \"entries\": []}").is_err());
        // The bundled file parses.
        Book::load(None).unwrap();
    }

    #[test]
    fn gate_calibration_doubt_treats_nan_as_doubt() {
        let g = Gate::conservative("p", "c");
        assert_eq!(g.doubt(f32::NAN, 1.0), Some("low_confidence"));
        assert_eq!(g.doubt(0.95, f32::NAN), Some("low_margin"));
        assert_eq!(g.doubt(0.95, 0.5), None);
        assert_eq!(g.doubt(0.89, 0.5), Some("low_confidence"));
    }
}
