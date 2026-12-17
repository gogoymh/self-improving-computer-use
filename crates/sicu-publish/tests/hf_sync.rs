//! `scripts/check_hf_sync.py` keeps the Hugging Face v1 repository in sync with
//! `artifacts/v1`: the card, the banner it references, and with a manifest every
//! file's size and sha256. These tests serve a fake Hub from a temp folder over
//! a local static HTTP server, so they need no network and stay fast.

use sha2::{Digest, Sha256};
use std::fs;
use std::io::{BufRead, BufReader};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};

const REPO: &str = "preconquer/computer-use-2b-v1";
const CARD: &str =
    "---\nlicense: apache-2.0\n---\n\n<img src=\"assets/banner.svg\" alt=\"banner\" />\n\n# Card\n";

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

/// A Hub tree entry of a plain (non-LFS) file holding `data`.
fn plain(path: &str, data: &[u8]) -> serde_json::Value {
    let out = Command::new("git")
        .args(["hash-object", "--stdin"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .and_then(|mut c| {
            use std::io::Write;
            c.stdin.take().unwrap().write_all(data)?;
            c.wait_with_output()
        })
        .expect("git must be on PATH");
    let oid = String::from_utf8(out.stdout).unwrap().trim().to_string();
    serde_json::json!({ "type": "file", "path": path, "size": data.len(), "oid": oid })
}

/// A Hub tree entry of an LFS file whose content has `sha256` and `size` bytes.
fn lfs(path: &str, sha256: &str, size: usize) -> serde_json::Value {
    serde_json::json!({ "type": "file", "path": path, "size": size, "oid": "0",
                        "lfs": { "oid": sha256, "size": size } })
}

/// Serve `{repo}/raw/main/README.md` and `api/models/{repo}/tree/main` from `dir`.
fn serve(dir: &Path, remote_card: &str, tree: &[serde_json::Value]) -> Hub {
    let raw = dir.join(REPO).join("raw/main");
    fs::create_dir_all(&raw).unwrap();
    fs::write(raw.join("README.md"), remote_card).unwrap();
    let api = dir.join("api/models").join(REPO).join("tree");
    fs::create_dir_all(&api).unwrap();
    fs::write(
        api.join("main"),
        serde_json::Value::from(tree.to_vec()).to_string(),
    )
    .unwrap();

    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let mut child = Command::new("python3")
        .args([
            "-u",
            "-m",
            "http.server",
            &port.to_string(),
            "--bind",
            "127.0.0.1",
        ])
        .current_dir(dir)
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("python3 must be on PATH");
    let mut line = String::new();
    BufReader::new(child.stdout.take().unwrap())
        .read_line(&mut line)
        .unwrap();
    assert!(
        line.contains("Serving HTTP"),
        "static server did not start: {line}"
    );
    Hub {
        child,
        url: format!("http://127.0.0.1:{port}"),
    }
}

fn check(endpoint: &str, package: &Path) -> Output {
    Command::new("python3")
        .arg(root().join("scripts/check_hf_sync.py"))
        .args(["--endpoint", endpoint, "--package"])
        .arg(package)
        .output()
        .unwrap()
}

fn text(out: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    )
}

/// A package with only its card (no manifest): the card and banner checks alone.
fn card_only(dir: &Path) -> PathBuf {
    let pkg = dir.join("pkg");
    fs::create_dir_all(&pkg).unwrap();
    fs::write(pkg.join("README.md"), CARD).unwrap();
    pkg
}

#[test]
fn in_sync_card_with_banner_passes() {
    let dir = tempfile::tempdir().unwrap();
    let tree = [
        plain("README.md", CARD.as_bytes()),
        plain("assets/banner.svg", b"<svg/>"),
    ];
    let hub = serve(&dir.path().join("hub"), CARD, &tree);
    let out = check(&hub.url, &card_only(dir.path()));
    assert!(out.status.success(), "{}", text(&out));
    assert!(
        text(&out).contains("images present: assets/banner.svg"),
        "{}",
        text(&out)
    );
}

#[test]
fn stale_card_or_missing_banner_fails() {
    let dir = tempfile::tempdir().unwrap();
    let stale = CARD.replace("banner.svg", "banner.gif");
    let tree = [
        plain("README.md", stale.as_bytes()),
        plain("assets/banner.gif", b"GIF89a"),
    ];
    let hub = serve(&dir.path().join("hub"), &stale, &tree);
    let out = check(&hub.url, &card_only(dir.path()));
    assert_eq!(out.status.code(), Some(1), "{}", text(&out));
    let t = text(&out);
    assert!(
        t.contains("README.md on preconquer/computer-use-2b-v1"),
        "{t}"
    );
    assert!(
        t.contains("card references assets/banner.svg, which is not in"),
        "{t}"
    );
}

#[test]
fn hub_files_must_match_the_manifest() {
    let dir = tempfile::tempdir().unwrap();
    let pkg = card_only(dir.path());
    fs::create_dir_all(pkg.join("assets")).unwrap();
    fs::write(pkg.join("assets/banner.svg"), "<svg/>").unwrap();
    fs::write(pkg.join(".gitattributes"), "*.safetensors filter=lfs\n").unwrap();
    let weights = b"weights of the pointer edit";
    let weights_sha = hex::encode(Sha256::digest(weights));
    let mut sizes = serde_json::Map::new();
    let mut hashes = serde_json::Map::new();
    for (name, data) in [
        ("README.md", CARD.as_bytes()),
        ("assets/banner.svg", b"<svg/>".as_slice()),
        ("model.safetensors", weights.as_slice()),
    ] {
        sizes.insert(name.into(), data.len().into());
        hashes.insert(name.into(), hex::encode(Sha256::digest(data)).into());
    }
    let manifest =
        serde_json::json!({ "repo_id": REPO, "files_bytes": sizes, "files_sha256": hashes });
    let manifest = serde_json::to_string_pretty(&manifest).unwrap();
    fs::write(pkg.join("MODEL_MANIFEST.json"), &manifest).unwrap();
    let common = [
        plain("README.md", CARD.as_bytes()),
        plain("assets/banner.svg", b"<svg/>"),
        plain("MODEL_MANIFEST.json", manifest.as_bytes()),
        plain(".gitattributes", b"*.safetensors filter=lfs\n"),
    ];

    let mut tree = common.to_vec();
    tree.push(lfs("model.safetensors", &weights_sha, weights.len()));
    let hub = serve(&dir.path().join("hub"), CARD, &tree);
    let out = check(&hub.url, &pkg);
    assert!(out.status.success(), "{}", text(&out));
    assert!(
        text(&out).contains("sizes and sha256 match MODEL_MANIFEST.json"),
        "{}",
        text(&out)
    );
    drop(hub);

    // Old weights on the Hub and a file the package no longer has.
    let mut tree = common.to_vec();
    tree.push(lfs("model.safetensors", &"a".repeat(64), weights.len()));
    tree.push(plain("assets/banner.gif", b"GIF89a"));
    let hub = serve(&dir.path().join("hub2"), CARD, &tree);
    let out = check(&hub.url, &pkg);
    assert_eq!(out.status.code(), Some(1), "{}", text(&out));
    let t = text(&out);
    assert!(t.contains("model.safetensors: Hub LFS sha256"), "{t}");
    assert!(
        t.contains("assets/banner.gif: on the Hub but not in MODEL_MANIFEST.json"),
        "{t}"
    );
}

#[test]
fn unreachable_hub_is_skipped() {
    let dir = tempfile::tempdir().unwrap();
    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let out = check(&format!("http://127.0.0.1:{port}"), &card_only(dir.path()));
    assert!(out.status.success(), "{}", text(&out));
    assert!(text(&out).contains("check_hf_sync: skip"), "{}", text(&out));
}
