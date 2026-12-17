//! `scripts/check_hf_sync.py` keeps the Hugging Face v1 card and banner in sync
//! with `artifacts/v1`. These tests serve a fake Hub from a temp folder over
//! a local static HTTP server, so they need no network and stay fast.

use std::fs;
use std::io::{BufRead, BufReader};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};

const REPO: &str = "preconquer/computer-use-2b-v1";
const CARD: &str = "---\nlicense: apache-2.0\n---\n\n<img src=\"assets/banner.svg\" alt=\"banner\" />\n\n# Card\n";

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

struct Hub {
    child: Child,
    url: String,
}

impl Drop for Hub {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Serve `{repo}/raw/main/README.md` and `api/models/{repo}` from `dir`.
fn serve(dir: &Path, remote_card: &str, siblings: &[&str]) -> Hub {
    let raw = dir.join(REPO).join("raw/main");
    fs::create_dir_all(&raw).unwrap();
    fs::write(raw.join("README.md"), remote_card).unwrap();
    let api = dir.join("api/models/preconquer");
    fs::create_dir_all(&api).unwrap();
    let list: Vec<_> = siblings
        .iter()
        .map(|f| serde_json::json!({ "rfilename": f }))
        .collect();
    fs::write(
        api.join("computer-use-2b-v1"),
        serde_json::json!({ "siblings": list }).to_string(),
    )
    .unwrap();

    let port = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let mut child = Command::new("python3")
        .args(["-u", "-m", "http.server", &port.to_string(), "--bind", "127.0.0.1"])
        .current_dir(dir)
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("python3 must be on PATH");
    let mut line = String::new();
    BufReader::new(child.stdout.take().unwrap()).read_line(&mut line).unwrap();
    assert!(line.contains("Serving HTTP"), "static server did not start: {line}");
    Hub { child, url: format!("http://127.0.0.1:{port}") }
}

fn check(endpoint: &str, card: &Path) -> Output {
    Command::new("python3")
        .arg(root().join("scripts/check_hf_sync.py"))
        .args(["--endpoint", endpoint, "--card"])
        .arg(card)
        .output()
        .unwrap()
}

fn text(out: &Output) -> String {
    format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr))
}

fn local_card(dir: &Path) -> PathBuf {
    let path = dir.join("README.md");
    fs::write(&path, CARD).unwrap();
    path
}

#[test]
fn in_sync_card_with_banner_passes() {
    let dir = tempfile::tempdir().unwrap();
    let hub = serve(&dir.path().join("hub"), CARD, &["README.md", "assets/banner.svg"]);
    let out = check(&hub.url, &local_card(dir.path()));
    assert!(out.status.success(), "{}", text(&out));
    assert!(text(&out).contains("images present: assets/banner.svg"), "{}", text(&out));
}

#[test]
fn stale_card_or_missing_banner_fails() {
    let dir = tempfile::tempdir().unwrap();
    let stale = CARD.replace("banner.svg", "banner.gif");
    let hub = serve(&dir.path().join("hub"), &stale, &["README.md", "assets/banner.gif"]);
    let out = check(&hub.url, &local_card(dir.path()));
    assert_eq!(out.status.code(), Some(1), "{}", text(&out));
    let t = text(&out);
    assert!(t.contains("README.md on preconquer/computer-use-2b-v1"), "{t}");
    assert!(t.contains("card references assets/banner.svg, which is not in"), "{t}");
}

#[test]
fn unreachable_hub_is_skipped() {
    let dir = tempfile::tempdir().unwrap();
    let port = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let out = check(&format!("http://127.0.0.1:{port}"), &local_card(dir.path()));
    assert!(out.status.success(), "{}", text(&out));
    assert!(text(&out).contains("check_hf_sync: skip"), "{}", text(&out));
}
