//! README and model cards show results as paper-style tables: columns are inference procedures
//! (MEMORY.md rule 6), rows are the comparison model, the base, then this model last under its public
//! name, with no Δ row. The rules live in `scripts/check_readme_comparisons.py`; these tests run it so
//! `cargo test` fails on an internal arm name, a wrong row order, a blank (`–`) model × procedure
//! cell, or a cell that differs from the report.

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
fn readmes_match_the_report() {
    let out = run_check(&[]);
    assert!(out.status.success(), "{}", text(&out));
}

#[test]
fn internal_arm_names_fail() {
    let dir = tempfile::tempdir().unwrap();
    let bad = dir.path().join("bad.md");
    fs::write(
        &bad,
        "- `wsp_short` vs `base_short` is -1.24 pp\n\n| `wsp` (this model) | 58.86% |\n",
    )
    .unwrap();
    let out = run_check(&[&bad]);
    assert!(
        !out.status.success(),
        "internal names passed: {}",
        text(&out)
    );
    assert!(text(&out).contains("internal arm name(s) base_short, wsp_short"));
    assert!(text(&out).contains("row labelled with an internal weights name"));

    let ok = dir.path().join("ok.md");
    fs::write(
        &ok,
        "- **One pass**: computer-use-2b-v1 vs. d3.1-nano +3.14 pp\n",
    )
    .unwrap();
    let out = run_check(&[&ok]);
    assert!(out.status.success(), "{}", text(&out));
}

#[test]
fn matrix_layout_is_enforced() {
    let root = root();
    let dir = tempfile::tempdir().unwrap();
    let readme = fs::read_to_string(root.join("README.md")).unwrap();
    assert_eq!(
        readme.matches(sicu_publish::MATRIX_HEADER).count(),
        2,
        "README.md keeps the score and holdout tables"
    );
    let card = fs::read_to_string(root.join("artifacts/v1/README.md")).unwrap();
    let check = |name: &str, edited: String| -> String {
        assert_ne!(edited, card, "{name}: the card moved; update this test");
        let bad = dir.path().join(format!("{name}.md"));
        fs::write(&bad, edited).unwrap();
        let out = run_check(&[&bad]);
        assert!(!out.status.success(), "{name} passed: {}", text(&out));
        text(&out)
    };

    // The WCD-59 weights × procedure header is gone.
    let old = check(
        "old",
        card.replace(
            sicu_publish::MATRIX_HEADER,
            "| Weights | One pass (`single`) | Shortlist verification (`short`) | Every candidate verified (`full`) |",
        ),
    );
    assert!(old.contains("found 0"));

    // A cell that drifts from reports/wsp-v2-report.json fails.
    let drift = check(
        "drift",
        card.replacen(
            "| **computer-use-2b-v1 (ours)** | **72.19%**",
            "| **computer-use-2b-v1 (ours)** | **73.19%**",
            1,
        ),
    );
    assert!(drift.contains("`**computer-use-2b-v1 (ours)**` single macro_overall_pct cell is"));

    // Ours must be the last model row: moving it above the base fails.
    let ours_row = card
        .lines()
        .find(|l| l.starts_with("| **computer-use-2b-v1 (ours)** |"))
        .unwrap();
    let base_row = card
        .lines()
        .find(|l| l.starts_with("| d3.1-nano (base) |"))
        .unwrap();
    let swapped = card.replacen(
        &format!("{base_row}\n{ours_row}"),
        &format!("{ours_row}\n{base_row}"),
        1,
    );
    let order = check("order", swapped);
    assert!(order.contains("row 2 must start with `| d3.1-nano (base) |`"));
    assert!(order.contains("d3.1-nano (base) → **computer-use-2b-v1 (ours)**)"));

    // No Δ row under a table: a fourth row fails.
    let delta = check(
        "delta",
        card.replacen(
            &format!("{ours_row}\n"),
            &format!("{ours_row}\n| Δ vs. d3.1-nano | +3.14† | −1.24 | +0.48 |\n"),
            1,
        ),
    );
    assert!(delta.contains("a results table has exactly 3 rows"));

    // Every model is measured with every procedure: a blank cell fails (WCD-61).
    let vlx_row = card
        .lines()
        .find(|l| l.starts_with("| VLX-Decide-2B |"))
        .unwrap();
    let mut cells: Vec<&str> = vlx_row.trim_matches('|').split('|').collect();
    let last = cells.len() - 1;
    cells[last] = " – ";
    let blank = check(
        "blank",
        card.replacen(vlx_row, &format!("|{}|", cells.join("|")), 1),
    );
    assert!(blank.contains("`VLX-Decide-2B` full cell is blank"));
}

/// The per-benchmark table under the score table (WCD-62): cells equal the report at one decimal,
/// each procedure group lists VLX-Decide-2B, the base, then ours, and no cell is blank.
#[test]
fn benchmark_table_is_enforced() {
    let root = root();
    let dir = tempfile::tempdir().unwrap();
    let header = sicu_publish::benchmark_header();
    for f in ["README.md", "artifacts/v1/README.md"] {
        let text = fs::read_to_string(root.join(f)).unwrap();
        assert_eq!(
            text.matches(&header).count(),
            1,
            "{f} keeps one per-benchmark table"
        );
        assert!(text.contains("n = 150 per benchmark"), "{f} states n");
        assert!(text.contains("GUI-360°, in the earlier `test` split, is not in the confirm split"));
    }
    let card = fs::read_to_string(root.join("artifacts/v1/README.md")).unwrap();
    let check = |name: &str, edited: String| -> String {
        assert_ne!(edited, card, "{name}: the card moved; update this test");
        let bad = dir.path().join(format!("{name}.md"));
        fs::write(&bad, edited).unwrap();
        let out = run_check(&[&bad]);
        assert!(!out.status.success(), "{name} passed: {}", text(&out));
        text(&out)
    };
    // Rows of the One pass group, the first after the per-benchmark header.
    let lines: Vec<&str> = card.lines().collect();
    let at = lines.iter().position(|l| *l == header).unwrap();
    assert_eq!(lines[at + 2], "| **One pass** | | | | | | | | |");
    let (vlx, base, ours) = (lines[at + 3], lines[at + 4], lines[at + 5]);
    assert!(
        ours.starts_with("| **computer-use-2b-v1 (ours)** |"),
        "{ours}"
    );
    let first_score = ours.split('|').nth(2).unwrap().trim();

    // A cell that drifts from reports/wsp-v2-report.json fails.
    let drift = check(
        "bench-drift",
        card.replacen(
            ours,
            &ours.replacen(&format!("| {first_score} |"), "| 0.0 |", 1),
            1,
        ),
    );
    assert!(
        drift.contains(&format!(
            "One pass ScreenSpot-v2 cell is '0.0', report says '{first_score}'"
        )),
        "{drift}"
    );

    // Ours last: swapping it above the base fails.
    let order = check(
        "bench-order",
        card.replacen(&format!("{base}\n{ours}"), &format!("{ours}\n{base}"), 1),
    );
    assert!(
        order.contains("per-benchmark row in One pass must start with `| d3.1-nano (base) |`"),
        "{order}"
    );

    // A blank cell fails.
    let blank = check(
        "bench-blank",
        card.replacen(
            vlx,
            &vlx.replacen(
                &format!("| {} |", vlx.split('|').nth(2).unwrap().trim()),
                "| – |",
                1,
            ),
            1,
        ),
    );
    assert!(
        blank.contains("per-benchmark row has a blank cell"),
        "{blank}"
    );

    // Every group needs its bold separator row.
    let group = check(
        "bench-group",
        card.replacen("| **Shortlist verification** | | | | | | | | |\n", "", 1),
    );
    assert!(
        group.contains("separator row must be `| **Shortlist verification** |`"),
        "{group}"
    );

    // The GUI-360° line stays under the table.
    let gui = check(
        "bench-gui360",
        card.replacen("GUI-360°, in the earlier `test` split", "GUI-360° was", 1),
    );
    assert!(
        gui.contains("GUI-360° is not in the confirm split"),
        "{gui}"
    );
}

/// The committed report holds an arm for every model × procedure cell of the tables.
#[test]
fn report_has_every_table_arm() {
    let comparison: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(root().join("reports/wsp-v2-report.json")).unwrap(),
    )
    .unwrap();
    let lora: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(root().join("reports/lora-v1-report.json")).unwrap(),
    )
    .unwrap();
    for (w, label) in sicu_publish::MATRIX_ROWS {
        let (report, w) = if w == "wsp" {
            (&lora, "lora")
        } else {
            (&comparison, w)
        };
        for (p, procedure) in sicu_publish::MATRIX_PROCEDURES {
            let arm = &report["arms"][format!("{w}_{p}")];
            assert_eq!(
                arm["sample_count"].as_u64(),
                Some(1050),
                "{label} / {procedure} is not measured on all 1,050 confirm samples"
            );
        }
    }
}

/// Regenerate the committed LoRA release card with SICU_BLESS_CARD=1.
#[test]
fn v1_card_matches_generator() {
    let root = root();
    let read_report = |name: &str| {
        serde_json::from_str(&fs::read_to_string(root.join("reports").join(name)).unwrap()).unwrap()
    };
    let card = sicu_publish::generate_lora_model_card(
        "preconquer/computer-use-2b-v1",
        "apache-2.0",
        &read_report("lora-v1-report.json"),
        &read_report("wsp-v2-report.json"),
    );
    let path = root.join("artifacts/v1/README.md");
    if std::env::var_os("SICU_BLESS_CARD").is_some() {
        fs::write(&path, &card).unwrap();
    }
    assert_eq!(fs::read_to_string(&path).unwrap(), card);
}
