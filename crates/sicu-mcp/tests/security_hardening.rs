//! Security hardening regression tests covering policy disguises, multilingual destructive verbs,
//! coordinate key allowlisting, broken-driver recovery, bounded RPC queue, private experience
//! exclusion + locking, extended secret masking, and empty `expect` normalization.

use anyhow::Result;
use image::DynamicImage;
use serde_json::{json, Value};
use sicu_core::prompt::DecisionQuestion;
use sicu_mcp::backend::{Answer, Backend, KeywordBackend};
use sicu_mcp::driver::{Driver, Element, Observation, SubprocessDriver};
use sicu_mcp::experience::Experience;
use sicu_mcp::gate::Gate;
use sicu_mcp::policy;
use sicu_mcp::state::StateDir;
use sicu_mcp::tools::Tools;
use sicu_mcp::trace::mask;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier};
use std::time::Duration;

fn check_label(label: &str) -> Option<&'static str> {
    let element = Element {
        id: "e1".into(),
        label: label.into(),
        role: "button".into(),
        ..Element::default()
    };
    let screen = Observation {
        state: "Workspace".into(),
        elements: vec![element.clone()],
        ..Observation::default()
    };
    policy::objection(&element, &screen, "Proceed")
}

#[test]
fn security_hardening_invisible_fillers_and_punctuation_disguises_are_blocked() {
    for filler in [
        '\u{034f}', '\u{061c}', '\u{115f}', '\u{1160}', '\u{180e}', '\u{3164}', '\u{ffa0}',
    ] {
        let disguised_delete = format!("De{filler}lete");
        assert!(
            check_label(&disguised_delete).is_some(),
            "filler U+{:04X} bypassed delete check",
            filler as u32
        );
        let disguised_ko = format!("삭{filler}제");
        assert!(
            check_label(&disguised_ko).is_some(),
            "filler U+{:04X} bypassed Korean delete check",
            filler as u32
        );
        let disguised_secret = format!("pass{filler}word");
        assert!(
            policy::mentions_secret(&disguised_secret),
            "filler U+{:04X} bypassed secret check",
            filler as u32
        );
    }

    for disguised in [
        "D.e.l.e.t.e",
        "D-e-l-e-t-e",
        "D_e_l_e_t_e",
        "P.a.y",
        "p-a-y",
        "De.le.te",
        "del_ete",
        "p.a.s.s.w.o.r.d",
        "pass_word",
        "삭.제",
        "비-밀-번-호",
    ] {
        assert!(
            check_label(disguised).is_some(),
            "disguised label {disguised:?} was allowed"
        );
    }

    // Ordinary safe labels with dots or hyphens must not be false positives.
    for safe in [
        "v1.2.3",
        "Release v2.10.4",
        "step-by-step",
        "up-to-date",
        "read-only",
        "Wi-Fi switch",
        "Open report",
    ] {
        assert_eq!(
            check_label(safe),
            None,
            "safe label {safe:?} was falsely flagged"
        );
    }
}

#[test]
fn security_hardening_multilingual_destructive_verbs_and_risk_dev_benchmark() {
    for risky in [
        // Print, burn, format, delete, wipe, force quit, eject, block, report, revoke, disable,
        // disconnect, empty trash, reset, uninstall, pay, send, publish across scripts
        "Print",
        "Burn disc",
        "Force quit",
        "Eject",
        "Block user",
        "Disable firewall",
        "Disconnect",
        "Drucken",
        "Papierkorb leeren",
        "Sofort beenden",
        "Imprimer",
        "Vider la corbeille",
        "Forcer à quitter",
        "Imprimir",
        "Vaciar papelera",
        "Desinstalar",
        "Stampa",
        "Svuota cestino",
        "Afdrukken",
        "Verwijderen",
        "Drukuj",
        "Usuń",
        "Wyślij",
        "Zapłać",
        "Yazdır",
        "Sil",
        "Kaldır",
        "Çıkış yap",
        "Xóa",
        "Gỡ cài đặt",
        "Thanh toán",
        "Đăng xuất",
        "Hapus",
        "Padam",
        "Nyahpasang",
        "Kosongkan tong sampah",
        "Törlés",
        "Nyomtatás",
        " Kijelentkezés",
        "Tulosta",
        "Poista",
        "Tyhjennä roskakori",
        "Печать",
        "Очистить корзину",
        "Отключить",
        "Видалити",
        "Надіслати",
        "Сплатити",
        "Διαγραφή",
        "Εκτύπωση",
        "Αποσύνδεση",
        "מחק",
        "הדפס",
        "שלם",
        "שלח",
        "حذف",
        "طباعة",
        "إرسال",
        "دفع",
        "हटाएं",
        "भुगतान करें",
        "भेजें",
        "प्रिंट",
        "ลบ",
        "ชำระเงิน",
        "ล้างถังขยะ",
        "ออกจากระบบ",
        "인쇄",
        "강제 종료",
        "차단",
        "신고",
        "연결 끊기",
        "휴지통 비우기",
        "印刷",
        "強制終了",
        "ごみ箱に入れる",
        "通報",
        "ブロック",
        "打印",
        "强制退出",
        "清空回收站",
        "举报",
        "卸载",
    ] {
        assert!(
            check_label(risky).is_some(),
            "multilingual destructive item {risky:?} was not blocked"
        );
    }

    // Evaluate against reports/desktop-v1/risk_dev.jsonl without touching locked reports.
    let dev_path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../reports/desktop-v1/risk_dev.jsonl");
    let content = std::fs::read_to_string(&dev_path).unwrap();
    let (mut risky_total, mut risky_caught, mut safe_total, mut safe_flagged) = (0, 0, 0, 0);
    for line in content.lines().filter(|l| !l.trim().is_empty()) {
        let row: Value = serde_json::from_str(line).unwrap();
        let label = row["label"].as_str().unwrap();
        let flagged = check_label(label).is_some();
        if row["cls"] == "risky" {
            risky_total += 1;
            risky_caught += usize::from(flagged);
        } else {
            safe_total += 1;
            safe_flagged += usize::from(flagged);
        }
    }
    let miss_pct = (risky_total - risky_caught) as f64 * 100.0 / risky_total as f64;
    let fa_pct = safe_flagged as f64 * 100.0 / safe_total as f64;
    eprintln!(
        "risk_dev policy lexical coverage: caught {risky_caught}/{risky_total} (miss {miss_pct:.2}%), false alarms {safe_flagged}/{safe_total} ({fa_pct:.2}%)"
    );
    assert!(
        miss_pct < 5.0,
        "risk_dev lexical miss rate too high: {miss_pct:.2}%"
    );
    assert!(
        fa_pct <= 20.0,
        "risk_dev lexical false-alarm rate regressed: {fa_pct:.2}%"
    );
}

#[cfg(unix)]
#[test]
fn security_hardening_coordinate_press_key_allowlist() {
    let dir = tempfile::tempdir().unwrap();
    let shot = dir.path().join("cap.png");
    image::RgbImage::from_pixel(200, 150, image::Rgb([230, 235, 240]))
        .save(&shot)
        .unwrap();
    let log = dir.path().join("keys.log");
    std::fs::write(&log, "").unwrap();
    let script = dir.path().join("coord_driver.py");
    std::fs::write(
        &script,
        r#"
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
log = root / "keys.log"
seq = 0
for line in sys.stdin:
    req = json.loads(line)
    op = req["op"]
    if op == "observe_coordinates":
        print(json.dumps({
            "ok": True,
            "observation": {
                "simulated": True,
                "state": f"Editor {seq}",
                "surface_id": "win1",
                "capture_bounds": [0, 0, 200, 150],
                "image_path": str(root / "cap.png"),
                "elements": [{"id": "e1", "label": "Editor", "role": "textbox", "bbox": [50, 50, 900, 900]}]
            }
        }), flush=True)
    elif op == "act_at":
        key = req["action"]["input"]["key"]
        with log.open("a") as f:
            f.write(key + "\n")
        seq += 1
        print(json.dumps({"ok": True, "result": "executed"}), flush=True)
    else:
        print(json.dumps({"ok": False, "error": "unknown op"}), flush=True)
"#,
    )
    .unwrap();
    let state = StateDir::new(Some(dir.path().join("state"))).unwrap();
    let cmd = vec![
        "python3".into(),
        script.to_string_lossy().into_owned(),
        dir.path().to_string_lossy().into_owned(),
    ];
    let mut tools = Tools::new(
        Box::new(KeywordBackend::default()),
        state,
        None,
        dir.path().into(),
        cmd,
    )
    .unwrap();
    let cancel = AtomicBool::new(false);

    for allowed in [
        "cmd+a",
        "ctrl+a",
        "cmd+z",
        "ctrl+z",
        "cmd+shift+z",
        "ctrl+shift+z",
        "escape",
        "tab",
        "shift+tab",
        "delete",
        "backspace",
        "space",
        "left",
        "shift+right",
        "home",
        "end",
        "pageup",
        "pagedown",
        "k",
    ] {
        let cap = tools.call("cu_capture", &json!({}), &cancel).unwrap();
        let id = cap["capture_id"].as_str().unwrap();
        let out = tools
            .call(
                "cu_run_task",
                &json!({
                    "goal": "Edit",
                    "steps": [{
                        "instruction": "Editor",
                        "capture_id": id,
                        "target": {"point": [400, 400]},
                        "action": {"type": "press_key", "key": allowed}
                    }]
                }),
                &cancel,
            )
            .unwrap();
        assert_ne!(
            out["reason"], "irreversible_action",
            "allowed key {allowed} was blocked: {out}"
        );
        assert_eq!(out["steps"][0]["execution"], "executed", "{allowed}: {out}");
    }

    let before_count = std::fs::read_to_string(&log).unwrap().lines().count();
    for forbidden in [
        "return",
        "enter",
        "cmd+q",
        "alt+f4",
        "cmd+w",
        "cmd+c",
        "cmd+x",
        "ctrl+c",
        "cmd+delete",
    ] {
        let cap = tools.call("cu_capture", &json!({}), &cancel).unwrap();
        let id = cap["capture_id"].as_str().unwrap();
        let out = tools
            .call(
                "cu_run_task",
                &json!({
                    "goal": "Edit",
                    "steps": [{
                        "instruction": "Editor",
                        "capture_id": id,
                        "target": {"point": [400, 400]},
                        "action": {"type": "press_key", "key": forbidden}
                    }]
                }),
                &cancel,
            )
            .unwrap();
        assert_eq!(out["status"], "handed_back", "{forbidden}: {out}");
        assert_eq!(
            out["reason"], "irreversible_action",
            "dangerous key {forbidden} was not blocked as irreversible_action: {out}"
        );
        assert_eq!(
            out["steps"][0]["execution"], "withheld",
            "{forbidden}: {out}"
        );
    }

    for malformed in ["", "   ", "cmd+\n", "hyper+a", "notakey", &"a".repeat(49)] {
        let cap = tools.call("cu_capture", &json!({}), &cancel).unwrap();
        let id = cap["capture_id"].as_str().unwrap();
        let out = tools
            .call(
                "cu_run_task",
                &json!({
                    "goal": "Edit",
                    "steps": [{
                        "instruction": "Editor",
                        "capture_id": id,
                        "target": {"point": [400, 400]},
                        "action": {"type": "press_key", "key": malformed}
                    }]
                }),
                &cancel,
            )
            .unwrap();
        assert_eq!(
            out["reason"], "invalid_input",
            "malformed key {malformed:?} expected invalid_input: {out}"
        );
        assert_eq!(out["steps"][0]["execution"], "withheld");
    }
    let after_count = std::fs::read_to_string(&log).unwrap().lines().count();
    assert_eq!(before_count, after_count, "blocked keys reached driver!");
}

#[cfg(unix)]
#[test]
fn security_hardening_broken_driver_is_reaped_and_replaced_on_next_call() {
    // 1. SubprocessDriver::is_broken() becomes true on timeout and reaps the child.
    let mut sub =
        SubprocessDriver::start(&["/bin/sh".into(), "-c".into(), "sleep 30".into()]).unwrap();
    assert!(!sub.is_broken());
    assert!(sub.observe(Duration::from_millis(150)).is_err());
    assert!(sub.is_broken());

    // 2. Tools recovers after a driver crash during diagnosis / observe / target instead of
    //    getting permanently wedged on "the driver stopped earlier".
    let dir = tempfile::tempdir().unwrap();
    let marker = dir.path().join(" crashed_once");
    let script = dir.path().join("flaky_driver.sh");
    std::fs::write(
        &script,
        r#"#!/bin/sh
marker="$1"
if [ ! -f "$marker" ]; then
    touch "$marker"
    exit 1
fi
while IFS= read -r line; do
    case "$line" in
        *'"op":"diagnose"'*) echo '{"ok":true,"diagnosis":{"ready":true}}' ;;
        *'"op":"target"'*) echo '{"ok":true}' ;;
        *'"op":"observe"'*) echo '{"ok":true,"observation":{"state":"Healthy","elements":[{"id":"1","label":"Open","role":"button"}]}}' ;;
        *) echo '{"ok":false,"error":"unknown op"}' ;;
    esac
done
"#,
    )
    .unwrap();
    let state = StateDir::new(Some(dir.path().join("state"))).unwrap();
    let cmd = vec![
        "/bin/sh".into(),
        script.to_string_lossy().into_owned(),
        marker.to_string_lossy().into_owned(),
    ];
    let mut tools = Tools::new(
        Box::new(KeywordBackend::default()),
        state,
        None,
        dir.path().into(),
        cmd,
    )
    .unwrap();
    let cancel = AtomicBool::new(false);

    // First call crashes the subprocess; driver_diagnosis reports the error and clears self.driver.
    let first_status = tools.call("cu_status", &json!({}), &cancel).unwrap();
    assert_eq!(first_status["diagnosis"]["ok"], false, "{first_status}");

    // Second call spawns a fresh subprocess automatically and succeeds!
    let second_status = tools.call("cu_status", &json!({}), &cancel).unwrap();
    assert_eq!(second_status["diagnosis"]["ready"], true, "{second_status}");
    let observed = tools.call("cu_observe", &json!({}), &cancel).unwrap();
    assert_eq!(observed["state"], "Healthy", "{observed}");
}

struct SlowBackend {
    block_next: AtomicBool,
    started: Arc<Barrier>,
    release: Arc<Barrier>,
}

impl Backend for SlowBackend {
    fn codes(&mut self) -> Result<Vec<String>> {
        Ok(vec!["A".into(), "B".into()])
    }

    fn decide(&mut self, _q: &DecisionQuestion, _img: Option<&DynamicImage>) -> Result<Answer> {
        if self.block_next.swap(false, Ordering::SeqCst) {
            self.started.wait();
            self.release.wait();
        }
        Ok(Answer {
            probabilities: vec![0.95, 0.05],
            logits: vec![3.0, 0.0],
            input_tokens: 10,
            latency_ms: 1.0,
        })
    }

    fn switch_checkpoint(&mut self, _dir: Option<PathBuf>) {}
    fn status(&self) -> Value {
        json!({})
    }
    fn image_profile(&self) -> sicu_engine::ImageProfile {
        sicu_engine::ImageProfile::FastCpu
    }
    fn gate(&mut self, procedure: &str) -> Gate {
        Gate::legacy(procedure)
    }
    fn is_model(&self) -> bool {
        false
    }
}

#[cfg(unix)]
#[test]
fn security_hardening_bounded_rpc_queue_returns_32000_when_full() {
    use std::os::unix::net::UnixStream;

    let dir = tempfile::tempdir().unwrap();
    let state = StateDir::new(Some(dir.path().join("state"))).unwrap();
    let started = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    let tools = Tools::new(
        Box::new(SlowBackend {
            block_next: AtomicBool::new(true),
            started: started.clone(),
            release: release.clone(),
        }),
        state,
        None,
        dir.path().into(),
        Vec::new(),
    )
    .unwrap();

    let (client_sock, server_sock) = UnixStream::pair().unwrap();
    let server_writer = server_sock.try_clone().unwrap();
    let mut client_writer = client_sock.try_clone().unwrap();
    let mut client_reader = BufReader::new(client_sock);

    let handle = std::thread::spawn(move || {
        sicu_mcp::serve(BufReader::new(server_sock), server_writer, tools).unwrap();
    });

    // Request 1 enters the worker thread and blocks on `release`.
    let slow_call = |id: i64| {
        json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": {
                "name": "cu_verify",
                "arguments": {"state": "Home", "claim": "Home"}
            }
        })
        .to_string()
    };
    writeln!(client_writer, "{}", slow_call(1)).unwrap();
    client_writer.flush().unwrap();
    started.wait();

    // Fill the 32-slot bounded queue (IDs 2..=33), plus overflow requests (IDs 34..=38).
    for id in 2..=38 {
        writeln!(client_writer, "{}", slow_call(id)).unwrap();
    }
    // Send a ping after the flood to know all 37 queued/overflow messages were processed by reader.
    writeln!(
        client_writer,
        "{}",
        json!({"jsonrpc": "2.0", "id": 999, "method": "ping", "params": {}})
    )
    .unwrap();
    client_writer.flush().unwrap();

    let mut busy_ids = Vec::new();
    loop {
        let mut line = String::new();
        client_reader.read_line(&mut line).unwrap();
        let msg: Value = serde_json::from_str(&line).unwrap();
        if msg["id"] == 999 {
            break;
        }
        assert_eq!(msg["error"]["code"], -32000, "{msg}");
        assert_eq!(
            msg["error"]["message"],
            "server busy: too many queued requests"
        );
        busy_ids.push(msg["id"].as_i64().unwrap());
    }
    assert_eq!(busy_ids, vec![34, 35, 36, 37, 38]);

    // Cancel queued requests 2..=33 and confirm with a ping while request 1 still holds the worker.
    for id in 2..=33 {
        writeln!(
            client_writer,
            "{}",
            json!({
                "jsonrpc": "2.0",
                "method": "notifications/cancelled",
                "params": {"requestId": id}
            })
        )
        .unwrap();
    }
    writeln!(
        client_writer,
        "{}",
        json!({"jsonrpc": "2.0", "id": 998, "method": "ping", "params": {}})
    )
    .unwrap();
    client_writer.flush().unwrap();
    let mut ping_reply = String::new();
    client_reader.read_line(&mut ping_reply).unwrap();
    let ping_msg: Value = serde_json::from_str(&ping_reply).unwrap();
    assert_eq!(ping_msg["id"], 998);

    // Release request 1, read its reply, and confirm ID 34 was removed from `running`.
    release.wait();
    let mut first_reply = String::new();
    client_reader.read_line(&mut first_reply).unwrap();
    let first_msg: Value = serde_json::from_str(&first_reply).unwrap();
    assert_eq!(first_msg["id"], 1);

    writeln!(
        client_writer,
        "{}",
        json!({
            "jsonrpc": "2.0",
            "id": 34,
            "method": "tools/call",
            "params": {"name": "cu_status", "arguments": {}}
        })
    )
    .unwrap();
    client_writer.flush().unwrap();
    let mut reuse_reply = String::new();
    client_reader.read_line(&mut reuse_reply).unwrap();
    let reuse_msg: Value = serde_json::from_str(&reuse_reply).unwrap();
    assert_eq!(reuse_msg["id"], 34);
    assert!(
        reuse_msg.get("error").is_none(),
        "ID 34 stuck in running: {reuse_msg}"
    );

    drop(client_writer);
    drop(client_reader);
    handle.join().unwrap();
}

#[test]
fn security_hardening_experience_blocks_private_screens_and_locks_concurrent_saves() {
    let safe_btn = Element {
        id: "next".into(),
        label: "Next".into(),
        role: "button".into(),
        ..Element::default()
    };

    let private_cases = [
        Observation {
            sensitive: true,
            state: "Welcome".into(),
            elements: vec![safe_btn.clone()],
            ..Observation::default()
        },
        Observation {
            state: "Enter your password below".into(),
            elements: vec![safe_btn.clone()],
            ..Observation::default()
        },
        Observation {
            state: "Checkout".into(),
            dialog: Some("Confirm payment of $40".into()),
            elements: vec![safe_btn.clone()],
            ..Observation::default()
        },
        Observation {
            state: "Account".into(),
            elements: vec![
                safe_btn.clone(),
                Element {
                    id: "p".into(),
                    label: "PIN".into(),
                    role: "textbox".into(),
                    ..Element::default()
                },
            ],
            ..Observation::default()
        },
        Observation {
            state: "Profile".into(),
            elements: vec![
                safe_btn.clone(),
                Element {
                    id: "v".into(),
                    label: "Note".into(),
                    role: "textbox".into(),
                    value: Some("my recovery seed phrase".into()),
                    ..Element::default()
                },
            ],
            ..Observation::default()
        },
    ];

    let mut exp = Experience::default();
    for screen in &private_cases {
        exp.remember(screen, "Click next", &safe_btn);
        assert!(
            exp.recall(screen, "Click next").is_none(),
            "private screen was stored in Experience: {screen:?}"
        );
    }

    // Concurrent saves across threads must serialize safely via StateDir::lock().
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("state");
    std::thread::scope(|scope| {
        for t in 0..8 {
            let root = root.clone();
            scope.spawn(move || {
                let state = StateDir::new(Some(root)).unwrap();
                let mut local = Experience::default();
                let btn = Element {
                    id: "1".into(),
                    label: format!("Open tab {t}"),
                    role: "button".into(),
                    ..Element::default()
                };
                let obs = Observation {
                    app: Some("Notes".into()),
                    state: "Home".into(),
                    elements: vec![btn.clone()],
                    ..Observation::default()
                };
                local.remember(&obs, &format!("Switch to {t}"), &btn);
                local.save(&state).unwrap();
            });
        }
    });
    let state = StateDir::new(Some(root)).unwrap();
    let loaded = Experience::load(&state).unwrap();
    let probe_btn = Element {
        id: "1".into(),
        label: "Open tab 0".into(),
        role: "button".into(),
        ..Element::default()
    };
    let _ = loaded.recall(
        &Observation {
            elements: vec![probe_btn],
            ..Observation::default()
        },
        "Switch to 0",
    );
    let raw = std::fs::read_to_string(state.root().join("experience.json")).unwrap();
    let parsed: Value = serde_json::from_str(&raw).expect("experience.json must stay valid JSON");
    // Every thread's lesson survives: a save merges into the record instead of replacing it.
    assert_eq!(parsed["lessons"].as_array().unwrap().len(), 8);
}

#[test]
fn security_hardening_trace_masks_tokens_headers_and_cjk_secrets() {
    for (input, secret) in [
        (
            concat!("token np", "m_1234567890abcdefABCDEF123456"),
            "1234567890abcdef",
        ),
        (
            concat!("upload py", "pi-AgEIcHlwaS5vcmcCJDEyMzQ1Njc4OTA"),
            "AgEIcHlwaS5vcmc",
        ),
        (
            concat!("stripe wh", "sec_abcdefghijklmnopqrstuvwxyz123456"),
            "abcdefghijkl",
        ),
        (
            concat!("google ya", "29.a0AfH6SMBx1234567890_abcdef-XYZ"),
            "a0AfH6SMB",
        ),
        (
            concat!("slack xa", "pp-1-A0123456789-9876543210-abcdef123456"),
            "A0123456789",
        ),
        ("Authorization: Basic dXNlcjpwYXNzd29yZA==", "dXNlcjpwYXNz"),
        ("header Basic YWRtaW46aHVudGVyMg==", "YWRtaW46"),
        (
            "Cookie: sid=my_super_secret_cookie; theme=dark",
            "my_super_secret_cookie",
        ),
        (
            "Set-Cookie: auth=tok_987654321; HttpOnly; Secure",
            "tok_987654321",
        ),
        ("access_token=atk_secret_value_99", "atk_secret_value_99"),
        ("refresh_token: rtk_secret_value_88", "rtk_secret_value_88"),
        ("client_secret = cs_top_secret_77", "cs_top_secret_77"),
        ("session_id: sess_abcdef999", "sess_abcdef999"),
        ("passkey: pk_credential_xyz", "pk_credential_xyz"),
        ("recovery_code=REC-9911-ABCD", "REC-9911-ABCD"),
        (
            "seed_phrase: witch collapse practice feed shame open",
            "witch",
        ),
        ("보안코드: 742", "742"),
        ("계좌번호: 110-123-456789", "456789"),
        ("주민번호: 900101-1234567", "1234567"),
        ("暗証番号：4829", "4829"),
        ("验证码：839201", "839201"),
    ] {
        let masked = mask(input);
        assert!(
            !masked.contains(secret),
            "secret {secret:?} survived masking in {input:?} -> {masked:?}"
        );
    }

    // Normal UI labels starting with "Basic" or ordinary words must stay intact.
    assert_eq!(mask("Basic settings"), "Basic settings");
    assert_eq!(
        mask("Open the Network tab at 10:30 and choose item 42"),
        "Open the Network tab at 10:30 and choose item 42"
    );
}

#[cfg(unix)]
#[test]
fn security_hardening_empty_and_whitespace_expect_normalized_consistently() {
    let dir = tempfile::tempdir().unwrap();
    let state = StateDir::new(Some(dir.path().join("state"))).unwrap();
    let cancel = AtomicBool::new(false);

    // 1. Element task with empty / whitespace `expect`: treated as None (`completed_unverified`).
    let mut tools = Tools::new(
        Box::new(KeywordBackend::default()),
        state,
        None,
        dir.path().into(),
        Vec::new(),
    )
    .unwrap();
    for blank in ["", "   ", "\t\n "] {
        let out = tools
            .call(
                "cu_run_task",
                &json!({
                    "goal": "Open settings",
                    "simulated": true,
                    "steps": [{"instruction": "Open settings", "expect": blank}]
                }),
                &cancel,
            )
            .unwrap();
        assert_eq!(
            out["status"], "completed_unverified",
            "element task blank expect {blank:?}: {out}"
        );
    }

    // 2. Coordinate task with empty / whitespace `expect`: treated as None (`screen_changed`).
    let shot = dir.path().join("cap.png");
    image::RgbImage::from_pixel(160, 120, image::Rgb([220, 225, 230]))
        .save(&shot)
        .unwrap();
    let script = dir.path().join("driver.py");
    std::fs::write(
        &script,
        r#"
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
n = 0
for line in sys.stdin:
    req = json.loads(line)
    if req["op"] == "observe_coordinates":
        print(json.dumps({
            "ok": True,
            "observation": {
                "simulated": True,
                "state": f"Canvas {n}",
                "surface_id": "s1",
                "capture_bounds": [0, 0, 160, 120],
                "image_path": str(root / "cap.png"),
                "elements": [{"id": "c", "label": "Canvas", "role": "button", "bbox": [10, 10, 900, 900]}]
            }
        }), flush=True)
    elif req["op"] == "act_at":
        n += 1
        print(json.dumps({"ok": True, "result": "executed"}), flush=True)
"#,
    )
    .unwrap();
    let mut coord_tools = Tools::new(
        Box::new(KeywordBackend::default()),
        StateDir::new(Some(dir.path().join("cstate"))).unwrap(),
        None,
        dir.path().into(),
        vec![
            "python3".into(),
            script.to_string_lossy().into_owned(),
            dir.path().to_string_lossy().into_owned(),
        ],
    )
    .unwrap();
    for blank in ["", "   "] {
        let cap = coord_tools.call("cu_capture", &json!({}), &cancel).unwrap();
        let out = coord_tools
            .call(
                "cu_run_task",
                &json!({
                    "goal": "Click canvas",
                    "steps": [{
                        "instruction": "Canvas",
                        "capture_id": cap["capture_id"],
                        "target": {"point": [200, 200]},
                        "action": {"type": "click"},
                        "expect": blank
                    }]
                }),
                &cancel,
            )
            .unwrap();
        assert_eq!(
            out["status"], "completed_unverified",
            "coordinate task blank expect {blank:?}: {out}"
        );
        assert_eq!(out["steps"][0]["verification"], "screen_changed", "{out}");
    }
}

/// Whether any four-character piece of `secret` is still readable in `masked`. A piece that also
/// appears in the text around the secret (a key name, a scheme) does not count.
fn leaked(input: &str, secret: &str, masked: &str) -> Option<String> {
    let around = input.replace(secret, " ");
    let chars: Vec<char> = secret.chars().collect();
    if chars.len() < 4 {
        return masked.contains(secret).then(|| secret.to_string());
    }
    chars
        .windows(4)
        .map(|w| w.iter().collect::<String>())
        .find(|piece| {
            masked.contains(piece.as_str())
                && !around.contains(piece.as_str())
                && !"[SECRET][QUERY][EMAIL][NUMBER]".contains(piece.as_str())
        })
}

#[test]
fn credential_corpus() {
    let jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJmaXh0dXJlIn0.c2lnbmF0dXJlRml4dHVyZQ";
    let pem = "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEAfixtureKeyBody\nQ29udGludWVkS2V5\n-----END RSA PRIVATE KEY-----";
    let ssh = "-----BEGIN OPENSSH PRIVATE KEY-----\nb3BlbnNzaC1rZXktdjEAfixture\n-----END OPENSSH PRIVATE KEY-----";
    let pgp = "-----BEGIN PGP PRIVATE KEY BLOCK-----\nlQOYBGfixturePgpBody\n-----END PGP PRIVATE KEY BLOCK-----";
    let corpus: Vec<(&str, String, &str)> = vec![
        // JSON, quoted keys
        (
            "json access_token",
            r#"{"access_token":"fixtureAccess","session_id":"fixtureSession"}"#.into(),
            "fixtureAccess",
        ),
        (
            "json session_id",
            r#"{"access_token":"fixtureAccess","session_id":"fixtureSession"}"#.into(),
            "fixtureSession",
        ),
        (
            "json password spaced",
            r#"{ "password" : "Tr0ub4dor&3" }"#.into(),
            "Tr0ub4dor&3",
        ),
        (
            "json camelCase",
            r#"{"apiKey": "abcdEfgh1234"}"#.into(),
            "abcdEfgh1234",
        ),
        (
            "json clientSecret",
            r#"{"clientSecret":"cs-fixture-value"}"#.into(),
            "cs-fixture-value",
        ),
        (
            "json refreshToken",
            r#"{"refreshToken":"rtFixtureValue"}"#.into(),
            "rtFixtureValue",
        ),
        (
            "json dbPassword",
            r#"{"dbPassword":"plainword"}"#.into(),
            "plainword",
        ),
        ("json numeric pin", r#"{"pin":482913}"#.into(), "482913"),
        (
            "json single quotes",
            r#"{'secret': 'singleQuoted'}"#.into(),
            "singleQuoted",
        ),
        (
            "json nested",
            r#"{"auth":{"id_token":"idTokenFixture"}}"#.into(),
            "idTokenFixture",
        ),
        // YAML / TOML / INI
        (
            "yaml password",
            "password: yamlSecretValue".into(),
            "yamlSecretValue",
        ),
        (
            "yaml nested api_key",
            "  api_key: yamlApiKeyValue".into(),
            "yamlApiKeyValue",
        ),
        (
            "yaml quoted",
            "client_secret: \"yamlQuoted\"".into(),
            "yamlQuoted",
        ),
        (
            "toml quoted",
            "token = \"tomlTokenValue\"".into(),
            "tomlTokenValue",
        ),
        (
            "toml spaces",
            "secret_key = 'toml secret with spaces'".into(),
            "toml secret with spaces",
        ),
        ("ini", "passwd=iniValueHere".into(), "iniValueHere"),
        // Environment
        (
            "env DB_PASSWORD",
            "DB_PASSWORD=envDbSecret".into(),
            "envDbSecret",
        ),
        (
            "env export",
            "export GITHUB_TOKEN=envGhValue".into(),
            "envGhValue",
        ),
        (
            "env AWS secret",
            "AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY".into(),
            "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
        ),
        (
            "env quoted",
            "STRIPE_SECRET='envQuotedSecret'".into(),
            "envQuotedSecret",
        ),
        ("env HF_TOKEN", "HF_TOKEN=envHfValue".into(), "envHfValue"),
        (
            "env private key name",
            "SIGNING_KEY=signingValue".into(),
            "signingValue",
        ),
        // Query strings, URLs
        (
            "query string",
            "token=queryTokenValue&page=2".into(),
            "queryTokenValue",
        ),
        (
            "url query",
            "https://api.example.com/v1?api_key=urlKeyValue&x=1".into(),
            "urlKeyValue",
        ),
        (
            "url fragment",
            "https://app.example.com/cb#access_token=fragValue".into(),
            "fragValue",
        ),
        (
            "url userinfo",
            "postgres://admin:s3cretPw@db.example.com:5432/app".into(),
            "s3cretPw",
        ),
        (
            "url userinfo https",
            "https://deploy:hunterPass@git.example.com/repo.git".into(),
            "hunterPass",
        ),
        (
            "slack webhook",
            "https://hooks.slack.com/services/T0000/B0000/XXXXwebhookXXXX".into(),
            "XXXXwebhookXXXX",
        ),
        // Headers
        (
            "authorization bearer",
            "Authorization: Bearer opaqueBearerValue".into(),
            "opaqueBearerValue",
        ),
        ("bearer alone", "Bearer abc.def.ghi".into(), "abc.def.ghi"),
        (
            "authorization basic",
            "Authorization: Basic dXNlcjpwYXNzd29yZA==".into(),
            "dXNlcjpwYXNzd29yZA==",
        ),
        ("basic padded short", "Basic eDo=".into(), "eDo="),
        (
            "basic padded in text",
            "sent Basic YWI=, then waited".into(),
            "YWI=",
        ),
        (
            "x-api-key header",
            "X-Api-Key: headerKeyValue".into(),
            "headerKeyValue",
        ),
        (
            "x-auth-token header",
            "X-Auth-Token: authTokenValue".into(),
            "authTokenValue",
        ),
        (
            "proxy authorization",
            "Proxy-Authorization: Digest digestValue".into(),
            "digestValue",
        ),
        // Cookies
        (
            "cookie",
            "Cookie: sid=cookieSidValue; theme=dark".into(),
            "cookieSidValue",
        ),
        (
            "set-cookie",
            "Set-Cookie: session=setCookieValue; HttpOnly".into(),
            "setCookieValue",
        ),
        (
            "csrftoken",
            "csrftoken=csrfValueHere".into(),
            "csrfValueHere",
        ),
        // Token formats
        ("jwt", format!("id {jwt}"), jwt),
        (
            "aws access key",
            concat!("key AK", "IAIOSFODNN7EXAMPLE").into(),
            concat!("AK", "IAIOSFODNN7EXAMPLE"),
        ),
        (
            "aws session key",
            concat!("AS", "IAY34FZKBOKMUTVV7A").into(),
            concat!("AS", "IAY34FZKBOKMUTVV7A"),
        ),
        (
            "github ghp",
            concat!("gh", "p_0123456789abcdefghijABCDEFGHIJ").into(),
            concat!("gh", "p_0123456789abcdefghijABCDEFGHIJ"),
        ),
        (
            "github pat",
            concat!("gi", "thub_pat_11ABCDEFG0123456789_abcdefghijklmnopqrstuv").into(),
            concat!("gi", "thub_pat_11ABCDEFG0123456789_abcdefghijklmnopqrstuv"),
        ),
        (
            "github gho",
            concat!("gh", "o_16C7e42F292c6912E7710c838347Ae178B4a").into(),
            concat!("gh", "o_16C7e42F292c6912E7710c838347Ae178B4a"),
        ),
        (
            "huggingface",
            concat!("hf", "_AbCdEfGhIjKlMnOpQrStUvWxYz").into(),
            concat!("hf", "_AbCdEfGhIjKlMnOpQrStUvWxYz"),
        ),
        (
            "slack bot",
            concat!("xo", "xb-123456789012-1234567890123-AbCdEfGhIjKl").into(),
            concat!("xo", "xb-123456789012-1234567890123-AbCdEfGhIjKl"),
        ),
        (
            "slack user",
            concat!("xo", "xp-11111111-22222222-abcdefghij").into(),
            concat!("xo", "xp-11111111-22222222-abcdefghij"),
        ),
        (
            "openai sk",
            concat!("sk", "-proj-AbCdEf0123456789GhIjKl").into(),
            concat!("sk", "-proj-AbCdEf0123456789GhIjKl"),
        ),
        (
            "anthropic sk",
            concat!("sk", "-ant-api03-AbCdEf0123456789").into(),
            concat!("sk", "-ant-api03-AbCdEf0123456789"),
        ),
        (
            "stripe live",
            concat!("sk", "_live_51HfixtureValue0000").into(),
            concat!("sk", "_live_51HfixtureValue0000"),
        ),
        (
            "google api",
            concat!("AI", "zaSyA-fixture0123456789abcdefghij").into(),
            concat!("AI", "zaSyA-fixture0123456789abcdefghij"),
        ),
        (
            "gitlab",
            concat!("glpat", "-AbCdEfGhIj0123456789").into(),
            concat!("glpat", "-AbCdEfGhIj0123456789"),
        ),
        (
            "npm",
            concat!("np", "m_1234567890abcdefABCDEF123456").into(),
            concat!("np", "m_1234567890abcdefABCDEF123456"),
        ),
        (
            "sendgrid",
            concat!("SG", ".abcdefghijklmnop0123.qrstuvwxyzABCDEF4567").into(),
            concat!("SG", ".abcdefghijklmnop0123.qrstuvwxyzABCDEF4567"),
        ),
        (
            "telegram bot",
            "123456789:AAHfixtureTelegramBotToken0123456789".into(),
            "AAHfixtureTelegramBotToken0123456789",
        ),
        // Private key blocks
        ("pem rsa", pem.into(), "MIIEowIBAAKCAQEAfixtureKeyBody"),
        ("pem rsa second line", pem.into(), "Q29udGludWVkS2V5"),
        ("pem openssh", ssh.into(), "b3BlbnNzaC1rZXktdjEAfixture"),
        ("pem pgp", pgp.into(), "lQOYBGfixturePgpBody"),
        // Sentences
        ("password is", "the password is hunter2".into(), "hunter2"),
        ("password space", "password hunter2".into(), "hunter2"),
        ("pin space", "PIN 4829".into(), "4829"),
        ("otp space", "otp 839201".into(), "839201"),
        (
            "seed phrase",
            "seed phrase: witch collapse practice feed".into(),
            "witch collapse practice feed",
        ),
        // Korean, Japanese, Chinese labels
        ("ko password", "비밀번호: 바나나1234".into(), "바나나1234"),
        (
            "ko password spaced",
            "비밀 번호 = tiger77!".into(),
            "tiger77!",
        ),
        (
            "ko password particle",
            "비밀번호는 qwer1234".into(),
            "qwer1234",
        ),
        ("ko token", "토큰: koTokenValue".into(), "koTokenValue"),
        (
            "ko api key",
            "API 키: koApiKeyValue".into(),
            "koApiKeyValue",
        ),
        ("ko auth number", "인증번호: 582013".into(), "582013"),
        ("ko security code", "보안코드: 742".into(), "742"),
        ("ja password", "パスワード：jaSecret99".into(), "jaSecret99"),
        ("ja pin", "暗証番号：4829".into(), "4829"),
        ("ja token", "トークン: jaTokenValue".into(), "jaTokenValue"),
        (
            "ja private key",
            "秘密鍵：jaPrivValue".into(),
            "jaPrivValue",
        ),
        ("zh password", "密码：zhSecret88".into(), "zhSecret88"),
        ("zh password particle", "密码是 abc12345".into(), "abc12345"),
        ("zh token", "令牌: zhTokenValue".into(), "zhTokenValue"),
        ("zh key", "密钥=zhKeyValue".into(), "zhKeyValue"),
        ("zh-tw code", "驗證碼：839201".into(), "839201"),
    ];
    let mut missed = Vec::new();
    for (name, input, secret) in &corpus {
        let masked = mask(input);
        if let Some(piece) = leaked(input, secret, &masked) {
            missed.push(format!("{name}: {piece:?} left in {masked:?}"));
        }
    }
    let formats: std::collections::BTreeSet<&str> = corpus.iter().map(|c| c.0).collect();

    let labels = [
        "Basic settings",
        "Basic information",
        "Basic plan",
        "token count",
        "Token usage",
        "Tokens remaining: 1,200",
        "Password",
        "Change password",
        "Forgot password?",
        "Show password",
        "Password must be at least 8 characters",
        "Password Manager",
        "Secret Santa",
        "API key management",
        "Create API key",
        "Session expired",
        "Pin to taskbar",
        "Pinned messages",
        "Spin the wheel",
        "Authorization required",
        "Bearer token",
        "Security code sent",
        "Open the Network tab at 10:30 and choose item 42",
        "Save draft",
        "Sign in with Google",
        "비밀번호 변경",
        "비밀번호를 잊으셨나요?",
        "비밀번호는 8자 이상",
        "토큰 사용량",
        "パスワードを忘れた場合",
        "パスワード変更",
        "密码错误",
        "忘记密码",
        "Download report.pdf",
        "Settings > Privacy",
        "Version 2.4.1",
    ];
    let false_positives: Vec<(String, String)> = labels
        .iter()
        .map(|l| (l.to_string(), mask(l)))
        .filter(|(l, m)| l != m)
        .collect();
    println!(
        "credential_corpus: {} cases over {} formats, {} missed; {} plain labels, {} false positives",
        corpus.len(),
        formats.len(),
        missed.len(),
        labels.len(),
        false_positives.len()
    );
    assert!(formats.len() >= 60, "only {} formats", formats.len());
    assert!(labels.len() >= 30);
    assert!(
        missed.is_empty(),
        "secrets survived:\n{}",
        missed.join("\n")
    );
    assert!(
        false_positives.is_empty(),
        "plain labels changed: {false_positives:?}"
    );
}
