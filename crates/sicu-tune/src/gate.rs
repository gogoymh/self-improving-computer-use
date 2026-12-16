//! The acceptance rule every candidate passes, fine-tuned or WSP-edited.
//!
//! A candidate is adopted only when its validation score beats the baseline and the best so far
//! (or ties the best with a higher ground-truth probability), and its holdout score does not
//! fall below the baseline's. Anything else is rolled back.

use serde::{Deserialize, Serialize};

/// Scores of one model on the validation split.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GateScores {
    pub overall_pct: f64,
    /// `None` when no holdout benchmark was evaluated.
    pub holdout_pct: Option<f64>,
    pub mean_gt_prob: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GateVerdict {
    Adopt,
    /// Validation did not improve.
    NoGain,
    /// Holdout fell below the baseline.
    HoldoutRegressed,
}

impl GateVerdict {
    pub fn adopted(self) -> bool {
        self == Self::Adopt
    }

    pub fn decision(self) -> &'static str {
        if self.adopted() {
            "adopted"
        } else {
            "rolled_back"
        }
    }
}

/// Decide whether `candidate` replaces `best`.
///
/// `adopted_any` says whether `best` is a candidate (a tie with it may then win on probability)
/// or still the baseline.
pub fn holdout_gate(
    baseline: &GateScores,
    best: &GateScores,
    candidate: &GateScores,
    adopted_any: bool,
    holdout_tolerance_pct: f64,
) -> GateVerdict {
    let beats_baseline = candidate.overall_pct > baseline.overall_pct + 1e-6;
    let improved = beats_baseline
        && (candidate.overall_pct > best.overall_pct + 1e-6
            || (adopted_any
                && (candidate.overall_pct - best.overall_pct).abs() <= 1e-6
                && candidate.mean_gt_prob > best.mean_gt_prob + 1e-4));
    let holdout_ok = match (baseline.holdout_pct, candidate.holdout_pct) {
        (Some(base), Some(cand)) => cand + holdout_tolerance_pct >= base - 1e-6,
        // A holdout measured for the baseline but not here cannot be confirmed.
        (Some(_), None) => false,
        (None, _) => true,
    };
    match (improved, holdout_ok) {
        (true, true) => GateVerdict::Adopt,
        (false, _) => GateVerdict::NoGain,
        (true, false) => GateVerdict::HoldoutRegressed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(overall: f64, holdout: Option<f64>, prob: f64) -> GateScores {
        GateScores {
            overall_pct: overall,
            holdout_pct: holdout,
            mean_gt_prob: prob,
        }
    }

    #[test]
    fn gate_adopts_only_real_gains_that_keep_the_holdout() {
        let base = s(50.0, Some(40.0), 0.3);
        assert_eq!(
            holdout_gate(&base, &base, &s(55.0, Some(40.0), 0.3), false, 0.0),
            GateVerdict::Adopt
        );
        assert_eq!(
            holdout_gate(&base, &base, &s(50.0, Some(45.0), 0.9), false, 0.0),
            GateVerdict::NoGain
        );
        assert_eq!(
            holdout_gate(&base, &base, &s(60.0, Some(39.0), 0.5), false, 0.0),
            GateVerdict::HoldoutRegressed
        );
        assert_eq!(
            holdout_gate(&base, &base, &s(60.0, Some(39.0), 0.5), false, 2.0),
            GateVerdict::Adopt
        );
        assert_eq!(
            holdout_gate(&base, &base, &s(60.0, None, 0.5), false, 0.0),
            GateVerdict::HoldoutRegressed
        );
        // A tie with an adopted candidate wins only on probability.
        let best = s(55.0, Some(40.0), 0.4);
        assert_eq!(
            holdout_gate(&base, &best, &s(55.0, Some(40.0), 0.5), true, 0.0),
            GateVerdict::Adopt
        );
        assert_eq!(
            holdout_gate(&base, &best, &s(55.0, Some(40.0), 0.4), true, 0.0),
            GateVerdict::NoGain
        );
    }
}
