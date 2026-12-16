//! Uncertainty of benchmark scores: Wilson intervals and the exact paired McNemar test.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Significance level for calling one checkpoint better than another.
pub const ALPHA: f64 = 0.05;

/// 95% Wilson score interval of `correct / total` in percent, or `None` without samples.
pub fn wilson_95_pct(correct: usize, total: usize) -> Option<(f64, f64)> {
    if total == 0 || correct > total {
        return None;
    }
    let z = 1.959_963_984_540_054_f64;
    let n = total as f64;
    let p = correct as f64 / n;
    let z2 = z * z;
    let center = p + z2 / (2.0 * n);
    let spread = z * (p * (1.0 - p) / n + z2 / (4.0 * n * n)).sqrt();
    let scale = 100.0 / (1.0 + z2 / n);
    Some((
        ((center - spread) * scale).max(0.0),
        ((center + spread) * scale).min(100.0),
    ))
}

/// Exact two-sided McNemar p-value from the two discordant counts.
pub fn mcnemar_exact_p(only_a: usize, only_b: usize) -> f64 {
    let n = only_a + only_b;
    if n == 0 {
        return 1.0;
    }
    // Sum of binomial(n, 1/2) terms up to the smaller count, in log space.
    let ln_half_n = n as f64 * 0.5f64.ln();
    let mut ln_choose = 0.0f64;
    let mut tail = 0.0f64;
    for k in 0..=only_a.min(only_b) {
        if k > 0 {
            ln_choose += ((n - k + 1) as f64).ln() - (k as f64).ln();
        }
        tail += (ln_choose + ln_half_n).exp();
    }
    (2.0 * tail).min(1.0)
}

/// Whether one sample was answered correctly.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SampleOutcome {
    pub sample_id: String,
    pub correct: bool,
}

/// How a benchmark result was counted, with its uncertainty.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ResultStats {
    pub wilson_low_pct: Option<f64>,
    pub wilson_high_pct: Option<f64>,
    /// Samples that name a screenshot which does not exist. They are never part of the score.
    pub missing_image_count: usize,
    /// Samples the dataset ships without any screenshot; they were answered from text alone.
    pub text_only_count: usize,
    pub outcomes: Vec<SampleOutcome>,
}

/// Paired comparison of two checkpoints on the same samples.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairedComparison {
    pub baseline: String,
    pub candidate: String,
    pub pairs: usize,
    pub only_baseline_correct: usize,
    pub only_candidate_correct: usize,
    pub p_value: f64,
    /// `true` only when the candidate wins more pairs and `p_value` is below 0.05.
    pub significant_improvement: bool,
    pub verdict: String,
}

/// Compare two checkpoints by `(benchmark, sample)`. Returns `None` when no sample has an outcome
/// in both, because then nothing can be said about significance.
pub fn compare_paired<'a>(
    baseline_name: &str,
    candidate_name: &str,
    baseline: impl Iterator<Item = (&'a str, &'a SampleOutcome)>,
    candidate: impl Iterator<Item = (&'a str, &'a SampleOutcome)>,
) -> Option<PairedComparison> {
    let base: HashMap<(&str, &str), bool> = baseline
        .map(|(bench, o)| ((bench, o.sample_id.as_str()), o.correct))
        .collect();
    let (mut pairs, mut only_base, mut only_cand) = (0, 0, 0);
    for (bench, o) in candidate {
        let Some(&b) = base.get(&(bench, o.sample_id.as_str())) else {
            continue;
        };
        pairs += 1;
        only_base += usize::from(b && !o.correct);
        only_cand += usize::from(!b && o.correct);
    }
    if pairs == 0 {
        return None;
    }
    let p_value = mcnemar_exact_p(only_base, only_cand);
    let significant = p_value < ALPHA && only_cand > only_base;
    let verdict = if significant {
        "statistically significant improvement"
    } else if p_value < ALPHA {
        "statistically significant regression"
    } else {
        "no statistically significant difference"
    };
    Some(PairedComparison {
        baseline: baseline_name.to_string(),
        candidate: candidate_name.to_string(),
        pairs,
        only_baseline_correct: only_base,
        only_candidate_correct: only_cand,
        p_value,
        significant_improvement: significant,
        verdict: verdict.to_string(),
    })
}
