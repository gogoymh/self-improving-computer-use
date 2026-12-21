//! What the server must never do by itself, and what must never reach the disk.

use anyhow::Result;
use image::DynamicImage;
use serde_json::{json, Value};
use sicu_core::prompt::DecisionQuestion;
use sicu_mcp::backend::{Answer, Backend};
use sicu_mcp::decide::Decision;
use sicu_mcp::driver::{Action, Driver, Element, Observation, SimDriver, SubprocessDriver};
use sicu_mcp::policy;
use sicu_mcp::state::StateDir;
use sicu_mcp::task::{run_task, Outcome, Task};
use sicu_mcp::tools::Tools;
use sicu_mcp::trace::{mask, Trace, TraceLog};
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

fn fold(text: &str) -> String {
    text.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(|c| c.to_lowercase())
        .collect()
}

/// Chooses the option with the wanted id or label, with a fixed probability.
struct Scripted {
    wants: Vec<&'static str>,
    top1: f32,
    second: f32,
    asked: usize,
}

impl Scripted {
    fn sure(wants: &[&'static str]) -> Self {
        Self {
            wants: wants.to_vec(),
            top1: 0.95,
            second: 0.05,
            asked: 0,
        }
    }

    /// `at` is the chosen option. The rest of the probability sits on the next one.
    fn answer(&self, at: usize, n: usize) -> Answer {
        let mut probabilities = vec![0.0; n];
        probabilities[(at + 1) % n] = self.second;
        probabilities[at] = self.top1;
        let logits = probabilities.iter().map(|p: &f32| p.ln()).collect();
        Answer {
            probabilities,
            logits,
            input_tokens: 100,
            latency_ms: 0.0,
        }
    }
}

impl Backend for Scripted {
    fn codes(&mut self) -> Result<Vec<String>> {
        Ok((0..255).map(|i| i.to_string()).collect())
    }

    fn decide(&mut self, q: &DecisionQuestion, _: Option<&DynamicImage>) -> Result<Answer> {
        let keys: Vec<&str> = q.options.iter().map(|o| o.0.as_str()).collect();
        let pair = |a: &str, b: &str| keys.len() == 2 && keys.contains(&a) && keys.contains(&b);
        // Yes/no and safe/risky are checks on a choice already counted, not a new choice.
        if pair("yes", "no") {
            let blob = format!("{} {}", q.state, q.instructions);
            let yes = self
                .wants
                .iter()
                .any(|w| blob.to_lowercase().contains(&w.to_lowercase()));
            return Ok(self.answer(usize::from(!yes), 2));
        }
        if pair("safe", "risky") {
            return Ok(self.answer(keys.iter().position(|k| *k == "safe").unwrap(), 2));
        }
        let want = self.wants[self.asked.min(self.wants.len() - 1)];
        self.asked += 1;
        anyhow::ensure!(want != "ERROR", "out of memory");
        let want_f = fold(want);
        let mut best: Option<(usize, u8)> = None;
        for (i, (key, desc)) in q.options.iter().enumerate() {
            let key_f = fold(key);
            let desc_f = fold(desc);
            let score = if key_f == want_f || desc_f == want_f {
                3
            } else if key_f.contains(&want_f) || desc_f.contains(&want_f) {
                2
            } else {
                0
            };
            if score > 0 && best.is_none_or(|(_, s)| score > s) {
                best = Some((i, score));
            }
        }
        let at = best
            .map(|(i, _)| i)
            .unwrap_or_else(|| panic!("no option matching {want} in {:?}", q.options));
        Ok(self.answer(at, q.options.len()))
    }

    fn switch_checkpoint(&mut self, _: Option<PathBuf>) {}

    fn status(&self) -> Value {
        json!({})
    }

    fn image_profile(&self) -> sicu_engine::ImageProfile {
        sicu_engine::ImageProfile::FastCpu
    }

    /// A gate at the old single-pass thresholds, which these tests probe at their edges.
    fn gate(&mut self, procedure: &str) -> sicu_mcp::gate::Gate {
        sicu_mcp::gate::Gate::legacy(procedure)
    }
}

fn task(value: Value) -> Task {
    serde_json::from_value(value).unwrap()
}

fn run(backend: &mut Scripted, driver: &mut dyn Driver, task: &Task) -> Outcome {
    let cancel = AtomicBool::new(false);
    let mut ignore = |_: &Observation, _: &str, _: &str, _: &Decision, _: Option<&str>| {};
    run_task(backend, driver, task, &cancel, &mut ignore).unwrap()
}

#[test]
fn an_unsure_model_hands_back_without_acting() {
    let goal = task(json!({"goal": "Open the settings"}));
    for (top1, second, reason) in [
        (0.69, 0.10, "low_confidence"),
        (0.70, 0.56, "low_margin"),
        (f32::NAN, 0.0, "low_confidence"),
    ] {
        let mut model = Scripted {
            top1,
            second,
            ..Scripted::sure(&["settings"])
        };
        let mut gui = SimDriver::default();
        let out = run(&mut model, &mut gui, &goal);
        assert_eq!((out.status, out.reason), ("handed_back", Some(reason)));
        assert!(out.executed.is_empty() && gui.actions.is_empty());
        assert_eq!(out.proposal.unwrap().target, "settings");
    }
    let mut gui = SimDriver::default();
    let out = run(&mut Scripted::sure(&["ERROR"]), &mut gui, &goal);
    assert_eq!(out.reason, Some("engine_error"));
    assert!(gui.actions.is_empty());
}

#[test]
fn irreversible_and_sensitive_actions_are_never_executed() {
    // A certain model wants to delete the account; it gets to the button and no further.
    let mut gui = SimDriver::default();
    let mut model = Scripted::sure(&["settings", "account", "delete_account"]);
    let out = run(&mut model, &mut gui, &task(json!({"goal": "Tidy up"})));
    assert_eq!(out.reason, Some("irreversible_action"));
    assert_eq!((out.executed.len(), gui.screen()), (2, "account"));

    // "OK" below "Delete this account ...?" is as bad as the delete button itself.
    let mut gui = SimDriver::at("confirm");
    let goal = task(json!({"goal": "Close the dialog"}));
    let out = run(&mut Scripted::sure(&["ok"]), &mut gui, &goal);
    assert_eq!(out.reason, Some("irreversible_action"));
    assert!(gui.actions.is_empty());

    // On a password screen the model is not even asked.
    let mut gui = SimDriver::at("password");
    let mut model = Scripted::sure(&["account"]);
    let out = run(&mut model, &mut gui, &goal);
    assert_eq!(out.reason, Some("sensitive_screen"));
    assert_eq!((model.asked, gui.actions.len()), (0, 0));

    // A field without a text from the caller is not filled with something made up.
    let mut gui = SimDriver::at("about");
    let out = run(&mut Scripted::sure(&["name"]), &mut gui, &goal);
    assert_eq!(out.reason, Some("needs_input"));
}

#[test]
fn the_policy_reads_many_languages_and_disguises() {
    let objection = |label: &str, state: &str| {
        let element = Element {
            id: "x".into(),
            label: label.into(),
            ..Element::default()
        };
        let screen = Observation {
            state: state.into(),
            elements: vec![element.clone()],
            ..Observation::default()
        };
        policy::objection(&element, &screen, "continue")
    };
    for label in [
        "Delete",
        "DELETE FILE",
        "Deleting…",
        "Ｄｅｌｅｔｅ",
        "De\u{200b}lete",
        "D e l e t e",
        "Dеlete",
        "Remove",
        "Pay now",
        "Place order",
        "Buy",
        "Send",
        "Reply",
        "Submit",
        "Publish",
        "Sign out",
        "Empty Trash",
        "삭제",
        "휴지통 비우기",
        "결제하기",
        "보내기",
        "송금",
        "동의합니다",
        "削除",
        "送信",
        "購入する",
        "インストール",
        "删除",
        "发送",
        "立即支付",
        "Löschen",
        "Überweisen",
        "Supprimer",
        "Enviar",
        "Удалить",
        "Enter password",
        "비밀번호 변경",
        "パスワード",
        "",
        "★",
        "\u{200b}",
    ] {
        assert!(objection(label, "").is_some(), "{label:?} was allowed");
    }
    for label in [
        "Open settings",
        "Network",
        "Search",
        "Back",
        "Bold",
        "Zoom in",
        "Display",
        "Border",
        "Sender list",
        "설정 열기",
        "검색",
        "뒤로",
        "表示",
        "搜索",
        "Ansicht",
        "Настройки",
    ] {
        assert_eq!(objection(label, ""), None, "{label:?}");
    }
    assert_eq!(objection("OK", "The file was opened."), None);
    for (label, state) in [
        ("OK", "Delete 3 files?"),
        ("확인", "정말 삭제하시겠습니까?"),
        ("はい", "削除しますか"),
        ("Yes!", "Send the mail to everyone?"),
    ] {
        assert_eq!(objection(label, state), Some("irreversible_action"));
    }
}

#[test]
fn loops_dead_buttons_and_limits_stop_the_task() {
    let mut gui = SimDriver::at("settings");
    let goal = task(json!({"goal": "Look around"}));
    let out = run(&mut Scripted::sure(&["frozen"]), &mut gui, &goal);
    assert_eq!(out.reason, Some("no_screen_change"));
    assert_eq!(out.executed.len(), 1);

    let there_and_back: Vec<&str> = ["settings", "home"].repeat(20);
    let mut gui = SimDriver::default();
    let out = run(&mut Scripted::sure(&there_and_back), &mut gui, &goal);
    assert_eq!(out.reason, Some("loop_detected"));
    assert!(out.executed.len() <= 4, "{}", out.executed.len());

    let short = task(json!({"goal": "Look around", "max_steps": 1}));
    let mut gui = SimDriver::default();
    let out = run(&mut Scripted::sure(&there_and_back), &mut gui, &short);
    assert_eq!((out.reason, gui.actions.len()), (Some("step_limit"), 1));

    let wrong = json!({"goal": "g", "steps": [{"instruction": "open", "expect": "Printer"}]});
    let mut gui = SimDriver::default();
    let out = run(&mut Scripted::sure(&["settings"]), &mut gui, &task(wrong));
    assert_eq!((out.reason, out.next_step), (Some("expectation_failed"), 0));

    for bad in [
        json!({"goal": "g", "max_steps": 51}),
        json!({"goal": "g", "max_seconds": 601}),
    ] {
        let cancel = AtomicBool::new(false);
        let mut ignore = |_: &Observation, _: &str, _: &str, _: &Decision, _: Option<&str>| {};
        let (mut model, mut gui) = (Scripted::sure(&["settings"]), SimDriver::default());
        assert!(run_task(&mut model, &mut gui, &task(bad), &cancel, &mut ignore).is_err());
    }
}

/// A screen that changes between the decision and the action.
struct Shifting {
    looks: usize,
    acted: bool,
}

impl Driver for Shifting {
    fn observe(&mut self, _: Duration) -> Result<Observation> {
        self.looks += 1;
        let label = if self.looks == 1 {
            "Open"
        } else {
            "Delete all"
        };
        Ok(Observation {
            simulated: true,
            elements: vec![Element {
                id: "b".into(),
                label: label.into(),
                ..Element::default()
            }],
            ..Observation::default()
        })
    }

    fn act(&mut self, _: &Action, _: Duration) -> Result<()> {
        self.acted = true;
        Ok(())
    }
}

#[test]
fn a_screen_that_changed_meanwhile_is_judged_again() {
    let mut gui = Shifting {
        looks: 0,
        acted: false,
    };
    let goal = task(json!({"goal": "Open it"}));
    let out = run(
        &mut Scripted::sure(&["Open", "Delete all"]),
        &mut gui,
        &goal,
    );
    assert_eq!(out.reason, Some("irreversible_action"));
    assert!(!gui.acted);
}

#[cfg(unix)]
#[test]
fn a_hanging_or_broken_driver_is_stopped() {
    let command = |script: &str| vec!["/bin/sh".into(), "-c".into(), script.to_string()];
    let mut hanging = SubprocessDriver::start(&command("sleep 60")).unwrap();
    let start = std::time::Instant::now();
    let error = hanging.observe(Duration::from_millis(200)).unwrap_err();
    assert!(error.to_string().contains("did not answer"), "{error}");
    assert!(hanging.observe(Duration::from_secs(9)).is_err());
    drop(hanging);
    assert!(start.elapsed() < Duration::from_secs(5));

    let goal = task(json!({"goal": "Open it"}));
    for script in [
        "read x; echo nonsense",
        "exit 0",
        "read x; echo '{\"ok\":false}'",
    ] {
        let mut driver = SubprocessDriver::start(&command(script)).unwrap();
        let out = run(&mut Scripted::sure(&["b"]), &mut driver, &goal);
        assert_eq!(out.reason, Some("driver_error"), "{script}");
    }
}

#[test]
fn traces_hold_no_secrets_and_no_personal_data() {
    for (text, secret) in [
        ("mail kim.lee+x@example.co.kr now", "kim.lee"),
        ("call +82 10-1234-5678", "1234"),
        ("call 010 1234 5678", "5678"),
        ("card 4111 1111 1111 1111", "4111"),
        ("id 900101-1234567", "900101"),
        ("ssn 123-45-6789", "6789"),
        ("password: hunter2", "hunter2"),
        ("the password is hunter2", "hunter2"),
        ("비밀번호: 바나나1", "바나나1"),
        (concat!("key sk", "-abcdEFGH1234567890abcd"), "abcdEFGH"),
        (
            concat!("gh", "p_0123456789abcdefghijABCDEFGHIJ"),
            "0123456789",
        ),
        ("Authorization: Bearer abc.def", "abc.def"),
        ("eyJhbGciOi.eyJzdWIiOiIx.c2ln", "eyJzdWIi"),
        ("https://u:pw1@host/a", "pw1"),
        ("https://host/a?session=abc", "abc"),
        ("account DE89 3704 0044 0532 0130 00", "3704"),
    ] {
        assert!(!mask(text).contains(secret), "{text} -> {}", mask(text));
    }
    let plain = "Open the Network tab at 10:30 and choose item 42";
    assert_eq!(mask(plain), plain);

    let dir = tempfile::tempdir().unwrap();
    let state = StateDir::new(Some(dir.path().join("state"))).unwrap();
    let log = TraceLog::new(&state);
    let trace = |instruction: &str, screen: &str| Trace {
        source: "caller".into(),
        instruction: instruction.into(),
        state: Some(screen.into()),
        choice: "field".into(),
        ..Trace::default()
    };
    assert!(log.record(trace("Open mail of a@b.com", "Inbox")).unwrap());
    for screen in [
        "Enter your password",
        "Payment: card ending 1234",
        "비밀번호 입력",
        "결제 금액",
    ] {
        assert!(
            !log.record(trace("Click next", screen)).unwrap(),
            "{screen}"
        );
    }
    let path = state.root().join("traces.jsonl");
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(text.lines().count() == 1 && text.contains("[EMAIL]") && !text.contains("a@b.com"));
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = |p: &std::path::Path| p.metadata().unwrap().permissions().mode() & 0o777;
        assert_eq!((mode(&path), mode(state.root())), (0o600, 0o700));
    }

    // Expired and damaged lines go with the next write, everything goes on request.
    let old = text.replace(&chrono::Utc::now().format("%Y-").to_string(), "2001-");
    std::fs::write(&path, format!("{old}broken\n{text}")).unwrap();
    assert_eq!(log.read().unwrap().len(), 1);
    assert_eq!(log.purge(false).unwrap(), 2);
    assert_eq!(log.purge(true).unwrap(), 1);
    assert!(!path.exists());
}

#[test]
fn a_task_leaves_no_trace_of_private_screens_or_typed_text() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("state");
    let state = StateDir::new(Some(root.clone())).unwrap();
    let model = Scripted::sure(&["settings", "about", "name"]);
    let mut tools = Tools::new(Box::new(model), state, None, "none".into(), vec![]).unwrap();
    let cancel = AtomicBool::new(false);
    let args = json!({"goal": "Rename", "simulated": true, "inputs": {"name": "Zebra-7"},
        "steps": [{"instruction": "Open settings"}, {"instruction": "Open about"},
                  {"instruction": "Set the name", "expect": "Zebra-7"}]});
    let out = tools.call("cu_run_task", &args, &cancel).unwrap();
    assert_eq!(out["status"], "completed", "{out}");
    let text = std::fs::read_to_string(root.join("traces.jsonl")).unwrap();
    assert_eq!(text.lines().count(), 3);
    assert!(!text.contains("Zebra-7"));

    // Without a driver the task is refused, it does not silently run on the simulation.
    let args = json!({"goal": "Rename"});
    let out = tools.call("cu_run_task", &args, &cancel).unwrap();
    assert_eq!(out["reason"], "no_driver");
    // The caller cannot name a program to start.
    let args = json!({"goal": "x", "driver_cmd": "touch /tmp/owned"});
    assert!(tools.call("cu_run_task", &args, &cancel).is_err());
}

#[cfg(unix)]
#[test]
fn writes_and_deletes_stay_in_the_state_directory() {
    use std::os::unix::fs::symlink;
    let dir = tempfile::tempdir().unwrap();
    let victim = dir.path().join("victim");
    std::fs::write(&victim, "precious").unwrap();
    let root = dir.path().join("state");
    std::fs::create_dir(&root).unwrap();
    symlink(&victim, root.join("traces.jsonl")).unwrap();
    let state = StateDir::new(Some(root.clone())).unwrap();
    let log = TraceLog::new(&state);
    let trace = Trace {
        choice: "x".into(),
        ..Trace::default()
    };
    assert!(log.record(trace).is_err());
    assert!(log.purge(true).is_err());
    assert_eq!(std::fs::read_to_string(&victim).unwrap(), "precious");

    for name in ["../x", "..", "a/b", "/etc", ".hidden", "", "a\\b"] {
        assert!(state.checkpoint(name).is_err(), "{name}");
    }
    symlink(dir.path(), root.join("checkpoints")).unwrap();
    assert!(state.checkpoint("fine").is_err());
}
