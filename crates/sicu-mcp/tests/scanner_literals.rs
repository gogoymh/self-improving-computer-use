//! Keeps credential-shaped literals out of tracked files.
//!
//! GitHub push protection (GH013) rejected a push on 2026-12-21 because a fake
//! GitLab token sat in `security_hardening.rs` as one unbroken literal. Fixtures
//! must be assembled (`concat!`, `format!`, string joins) so no provider prefix
//! is followed by a token body in the source. This test reads every tracked text
//! file and names the path and line of each literal a secret scanner would flag.
//! The prefix families follow the masking rules in `crates/sicu-mcp/src/trace.rs`.

use regex::bytes::Regex;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

/// Prefix plus token body, the way secret scanners read them. A literal only
/// counts when the prefix starts a word that is not part of a longer name, path
/// or domain slug (`www-shop-sk-…`), and a generic body must hold a digit or an
/// upper-case letter so snake_case identifiers (`hf_hub_download`) pass.
fn patterns() -> &'static [(Regex, bool)] {
    static PATTERNS: OnceLock<Vec<(Regex, bool)>> = OnceLock::new();
    PATTERNS.get_or_init(|| {
        let lead = r"(?m)(?:^|[^A-Za-z0-9_.\-])";
        [
            (
                r"((?:sk|pk|rk)[-_]|gh[opsur]_|github_pat_|glpat-|xox[a-z]-|xapp-|hf_|npm_|pypi-|whsec_|ya29\.)[A-Za-z0-9_-]{16,}",
                true,
            ),
            (r"(AKIA|ASIA)[A-Z0-9]{16}", false),
            (r"(AIza)[A-Za-z0-9_-]{30,}", false),
            (r"(SG\.)[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{16,}", false),
        ]
        .into_iter()
        .map(|(body, generic)| (Regex::new(&format!("{lead}{body}")).unwrap(), generic))
        .collect()
    })
}

/// Every token-shaped literal in `text`, as (1-based line, redacted preview).
fn find_token_literals(text: &[u8]) -> Vec<(usize, String)> {
    let mut hits = Vec::new();
    for (re, generic) in patterns() {
        for caps in re.captures_iter(text) {
            let prefix = caps.get(1).unwrap();
            let whole = caps.get(0).unwrap();
            let body = &text[prefix.end()..whole.end()];
            if *generic
                && !body
                    .iter()
                    .any(|b| b.is_ascii_digit() || b.is_ascii_uppercase())
            {
                continue;
            }
            let line = 1 + text[..prefix.start()]
                .iter()
                .filter(|&&b| b == b'\n')
                .count();
            // Never echo the whole token: it may be a real secret.
            let shown = &text[prefix.start()..(prefix.end() + 4).min(whole.end())];
            hits.push((line, format!("{}…", String::from_utf8_lossy(shown))));
        }
    }
    hits.sort();
    hits
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .unwrap()
        .to_path_buf()
}

fn tracked_files(root: &Path) -> Vec<PathBuf> {
    let out = Command::new("git")
        .args(["ls-files", "-z"])
        .current_dir(root)
        .output()
        .expect("git ls-files must run");
    assert!(out.status.success(), "git ls-files failed: {out:?}");
    out.stdout
        .split(|&b| b == 0)
        .filter(|p| !p.is_empty())
        .map(|p| root.join(String::from_utf8_lossy(p).as_ref()))
        .collect()
}

/// `path:line: preview` for every literal in the tracked text files.
fn scan_repo(root: &Path) -> Vec<String> {
    let mut found = Vec::new();
    for path in tracked_files(root) {
        // Deleted but still tracked, or a directory (submodule): nothing to read.
        let Ok(bytes) = std::fs::read(&path) else {
            continue;
        };
        if bytes[..bytes.len().min(8192)].contains(&0) {
            continue; // binary
        }
        let rel = path
            .strip_prefix(root)
            .unwrap_or(&path)
            .display()
            .to_string();
        for (line, preview) in find_token_literals(&bytes) {
            found.push(format!("{rel}:{line}: {preview}"));
        }
    }
    found
}

#[test]
fn scanner_literals_tracked_files_hold_no_token_literals() {
    let root = repo_root();
    let started = std::time::Instant::now();
    let found = scan_repo(&root);
    eprintln!(
        "scanner_literals: scanned {} tracked files in {:?}, {} hit(s)",
        tracked_files(&root).len(),
        started.elapsed(),
        found.len()
    );
    assert!(
        found.is_empty(),
        "credential-shaped literals in tracked files (GitHub push protection rejects them; \
         assemble fixtures with concat!(\"glpat\", \"-…\") instead):\n{}",
        found.join("\n")
    );
}

/// Fixtures built at run time so this file never holds one itself.
fn planted() -> Vec<String> {
    [
        ("gl", "pat-AbCdEfGhIj0123456789"),
        ("gh", "p_0123456789abcdefghijABCDEFGHIJ"),
        ("github", "_pat_11ABCDEFG0123456789_abcdefghij"),
        ("xo", "xb-123456789012-1234567890123-AbCdEf"),
        ("sk", "-proj-AbCdEf0123456789GhIjKl"),
        ("sk", "-ant-api03-AbCdEf0123456789"),
        ("sk", "_live_51HfixtureValue0000"),
        ("hf", "_AbCdEfGhIjKlMnOpQrStUvWxYz"),
        ("np", "m_1234567890abcdefABCDEF123456"),
        ("AK", "IAIOSFODNN7EXAMPLE"),
        ("AI", "zaSyA-fixture0123456789abcdefghij"),
        ("SG", ".abcdefghijklmnop0123.qrstuvwxyzABCDEF4567"),
        ("wh", "sec_abcdefghijklmnopqrstuvwxyz123456"),
    ]
    .iter()
    .map(|(a, b)| format!("{a}{b}"))
    .collect()
}

#[test]
fn scanner_literals_flags_planted_tokens_with_line_numbers() {
    for token in planted() {
        let text = format!("fn main() {{}}\n\n    let key = \"{token}\";\n");
        let hits = find_token_literals(text.as_bytes());
        assert_eq!(hits.len(), 1, "{token} must be flagged once: {hits:?}");
        assert_eq!(hits[0].0, 3, "{token} sits on line 3");
        assert!(
            !hits[0].1.contains(&token),
            "the report must not echo the whole token"
        );
    }
}

#[test]
fn scanner_literals_reports_path_and_line_from_a_repository() {
    let dir = tempfile::tempdir().unwrap();
    let git = |args: &[&str]| {
        let st = Command::new("git")
            .args(args)
            .current_dir(dir.path())
            .output()
            .unwrap();
        assert!(st.status.success(), "git {args:?}: {st:?}");
    };
    git(&["init", "-q"]);
    std::fs::create_dir(dir.path().join("src")).unwrap();
    let token = format!("{}{}", "gl", "pat-AbCdEfGhIj0123456789");
    std::fs::write(
        dir.path().join("src/fixture.rs"),
        format!("// one\n// two\nconst T: &str = \"{token}\";\n"),
    )
    .unwrap();
    std::fs::write(dir.path().join("clean.rs"), "const T: &str = \"plain\";\n").unwrap();
    std::fs::write(dir.path().join("untracked.rs"), format!("\"{token}\"\n")).unwrap();
    git(&["add", "src/fixture.rs", "clean.rs"]);
    let found = scan_repo(dir.path());
    assert_eq!(found.len(), 1, "{found:?}");
    assert!(
        found[0].starts_with("src/fixture.rs:3: glpat-"),
        "{found:?}"
    );
}

#[test]
fn scanner_literals_passes_regex_sources_identifiers_and_assembled_fixtures() {
    for clean in [
        // The masking rule itself: a prefix followed by a character class.
        r#"r"\b(sk|pk|rk|gh[opsur]|github_pat|glpat|xox[a-z]|xapp|hf|npm|pypi|AKIA|ASIA|AIza)[-_]?[A-Za-z0-9_-]{10,}","#,
        r#"rule(r"\bSG\.[\w-]{16,}\.[\w-]{16,}", With::Text("[SECRET]")),"#,
        // An assembled fixture.
        r#"concat!("glpat", "-AbCdEfGhIj0123456789").into(),"#,
        // snake_case names and short values.
        "from huggingface_hub import hf_hub_download_with_retries",
        "passkey: pk_credential_xyz",
        // A slug that ends in a country domain.
        r#""id":"www-3linea-sk-a92d5b007cadb34b""#,
        "parking_lot_core",
    ] {
        let hits = find_token_literals(clean.as_bytes());
        assert!(hits.is_empty(), "{clean} must pass: {hits:?}");
    }
}
