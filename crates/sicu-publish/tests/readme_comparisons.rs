//! README and model cards compare arms only within one inference procedure
//! (MEMORY.md rule 6) and lay results out as a weights × procedure matrix. The rules live in
//! `scripts/check_readme_comparisons.py`; these tests run it so `cargo test` fails on a
//! mixed-procedure pair, a row per arm, or a matrix cell that differs from the report.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn run_check(files: &[&Path]) -> Output {
    let root = root();
    Command::new("python3")
        .arg(root.join("scripts/check_readme_comparisons.py"))
        .args(files)
        .current_dir(&root)
        .output()
        .expect("python3 must be on PATH to run scripts/check_readme_comparisons.py")
}

fn text(out: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    )
}

#[test]
fn readmes_compare_arms_within_one_procedure() {
    let out = run_check(&[]);
    assert!(out.status.success(), "{}", text(&out));
}

#[test]
fn mixed_procedure_pair_fails_and_same_weights_pair_passes() {
    let dir = tempfile::tempdir().unwrap();
    let bad = dir.path().join("bad.md");
    fs::write(&bad, "- `wsp_short` against `v1_full` is -3.05 pp\n").unwrap();
    let out = run_check(&[&bad]);
    assert!(!out.status.success(), "mixed pair passed: {}", text(&out));
    assert!(text(&out).contains("`wsp_short` (short) compared with `v1_full` (full)"));

    let ok = dir.path().join("ok.md");
    fs::write(
        &ok,
        "- **`wsp_short` vs `base_short`**: -1.24 pp\n- **`wsp_short` vs `wsp_full`**: -3.62 pp\n",
    )
    .unwrap();
    let out = run_check(&[&ok]);
    assert!(out.status.success(), "{}", text(&out));
    assert!(text(&out).contains("2 arm pair(s)"));
}

#[test]
fn matrix_layout_is_enforced() {
    let root = root();
    let dir = tempfile::tempdir().unwrap();
    let readme = fs::read_to_string(root.join("README.md")).unwrap();
    assert_eq!(
        readme.matches(sicu_publish::MATRIX_HEADER).count(),
        2,
        "README.md keeps the score and holdout matrices"
    );

    // The old layout, one row per arm, fails.
    let old = dir.path().join("old.md");
    fs::write(
        &old,
        "### What the weight edit adds\n\n| Arm | Macro |\n|---|---:|\n| `wsp_single` | 58.9% |\n",
    )
    .unwrap();
    let out = run_check(&[&old]);
    assert!(
        !out.status.success(),
        "row-per-arm table passed: {}",
        text(&out)
    );
    assert!(text(&out).contains("one row per arm"));
    assert!(text(&out).contains("found 0"));

    // A matrix cell that drifts from reports/wsp-v2-report.json fails.
    let card = fs::read_to_string(root.join("artifacts/v1/README.md")).unwrap();
    let edited = card.replacen(
        "| `wsp` (this model) | 58.86%",
        "| `wsp` (this model) | 59.86%",
        1,
    );
    assert_ne!(
        edited, card,
        "the card's wsp_single cell moved; update this test"
    );
    let bad = dir.path().join("bad.md");
    fs::write(&bad, edited).unwrap();
    let out = run_check(&[&bad]);
    assert!(!out.status.success(), "drifted cell passed: {}", text(&out));
    assert!(text(&out).contains("`wsp_single` macro_overall_pct cell is"));

    // Dropping a weights row fails.
    let short = card.replacen("| `vlx` (VLX-Decide-2B, external) |", "| `other` |", 1);
    let bad = dir.path().join("rows.md");
    fs::write(&bad, short).unwrap();
    let out = run_check(&[&bad]);
    assert!(
        !out.status.success(),
        "missing vlx row passed: {}",
        text(&out)
    );
    assert!(text(&out).contains("must start with `| `vlx` (VLX-Decide-2B, external) |`"));
}

/// The committed v1 card is what `generate_model_card_v2` writes from the
/// committed v2 report (`wsp-experiment-report/2`), so a fix to one cannot drift from the other.
/// Regenerate with `SICU_BLESS_CARD=1 cargo test -p sicu-publish --test readme_comparisons`.
#[test]
fn v1_card_matches_generator() {
    let root = root();
    let report: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(root.join("reports/wsp-v2-report.json")).unwrap())
            .unwrap();
    let dir = root.join("artifacts/v1");
    let card = sicu_publish::generate_model_card_v2(
        "preconquer/computer-use-2b-v1",
        "apache-2.0",
        &report,
        Some(&dir),
    );
    let path = dir.join("README.md");
    if std::env::var_os("SICU_BLESS_CARD").is_some() {
        fs::write(&path, &card).unwrap();
    }
    assert_eq!(
        fs::read_to_string(&path).unwrap(),
        card,
        "artifacts/v1/README.md differs from generate_model_card_v2; regenerate with SICU_BLESS_CARD=1"
    );
}
