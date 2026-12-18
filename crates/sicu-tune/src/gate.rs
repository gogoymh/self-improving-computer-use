//! The acceptance rule every candidate passes, fine-tuned or WSP-edited.
//!
//! A candidate is adopted only when its validation score beats the baseline and the best so far
//! (or ties the best with a higher ground-truth probability), and its holdout score does not
//! fall below the baseline's. Anything else is rolled back.

use serde::{Deserialize, Serialize};
use sicu_core::stats::{mcnemar_exact_p, PairedComparison, ALPHA};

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
    /// It answers more often than the baseline when the instruction belongs to another sample.
    ShortcutLearned,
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

/// Accuracy with swapped instructions, candidate against baseline on the same samples.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ShortcutCheck {
    pub baseline_pct: f64,
    pub candidate_pct: f64,
    pub only_baseline_correct: usize,
    pub only_candidate_correct: usize,
    /// Exact McNemar p-value on these samples.
    pub p_value: f64,
    /// The p-value the same rates would give on `projected_pairs` samples.
    pub projected_p_value: f64,
    pub projected_pairs: usize,
    pub passed: bool,
}

/// The swapped-instruction check: fails when the candidate is significantly better than the
/// baseline without the right instruction. A small split hides effects that the larger final one
/// shows, so the check also fails when the same rates would be significant on `final_pairs`
/// samples (at least the samples measured here).
pub fn shortcut_check(
    baseline_pct: f64,
    candidate_pct: f64,
    paired: &PairedComparison,
    final_pairs: usize,
) -> ShortcutCheck {
    let (only_b, only_c) = (paired.only_baseline_correct, paired.only_candidate_correct);
    let projected_pairs = final_pairs.max(paired.pairs);
    let factor = projected_pairs as f64 / paired.pairs.max(1) as f64;
    let project = |n: usize| (n as f64 * factor).round() as usize;
    let projected_p_value = mcnemar_exact_p(project(only_b), project(only_c));
    let significant = paired.p_value < ALPHA || projected_p_value < ALPHA;
    ShortcutCheck {
        baseline_pct,
        candidate_pct,
        only_baseline_correct: only_b,
        only_candidate_correct: only_c,
        p_value: paired.p_value,
        projected_p_value,
        projected_pairs,
        passed: !(significant && only_c > only_b),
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
    fn shortcut_check_fails_on_a_gain_that_is_or_would_become_significant() {
        let paired = |only_b: usize, only_c: usize, p: f64| PairedComparison {
            baseline: "b".into(),
            candidate: "c".into(),
            pairs: 100,
            only_baseline_correct: only_b,
            only_candidate_correct: only_c,
            p_value: p,
            significant_improvement: false,
            verdict: String::new(),
        };
        // Exact two-sided binomial tails: 0 of 6 = 2/64, 2 of 10 = 112/1024, 0 of 5 = 2/32.
        assert!(!shortcut_check(20.0, 26.0, &paired(0, 6, 0.03125), 0).passed);
        assert!(shortcut_check(20.0, 26.0, &paired(2, 8, 0.109375), 0).passed);
        let grown = shortcut_check(20.0, 26.0, &paired(2, 8, 0.109375), 200);
        assert!(!grown.passed && grown.projected_pairs == 200);
        // 4 of 20: 2 * (1 + 20 + 190 + 1140 + 4845) / 2^20.
        assert!((grown.projected_p_value - 0.011_818).abs() < 1e-5);
        // Falling without the instruction is fine.
        assert!(shortcut_check(26.0, 20.0, &paired(6, 0, 0.03125), 400).passed);
        assert!(shortcut_check(20.0, 20.0, &paired(0, 0, 1.0), 400).passed);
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
