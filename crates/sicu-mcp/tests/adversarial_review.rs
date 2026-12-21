//! Counterexamples from the adversarial review of #99, kept so they cannot come back.

use sicu_mcp::driver::{Element, Observation};
use sicu_mcp::experience::Experience;
use sicu_mcp::state::StateDir;
use sicu_mcp::trace::mask;
use std::path::Path;
use std::process::{Command, Stdio};

#[test]
fn masks_json_credential_fields() {
    let input = r#"{"access_token":"fixtureAccess","session_id":"fixtureSession"}"#;
    let masked = mask(input);
    for secret in ["fixtureAccess", "fixtureSession"] {
        assert!(!masked.contains(secret), "{secret} survived: {masked}");
    }
    // The keys stay, so the trace still says what kind of value was there.
    assert!(masked.contains("access_token"), "{masked}");
    assert!(masked.contains("session_id"), "{masked}");
}

#[test]
fn masks_padded_basic_credentials() {
    for input in [
        "Basic eDo=",
        "Authorization: Basic eDo=",
        "auth Basic YWI=, next",
    ] {
        let masked = mask(input);
        for secret in ["eDo", "YWI"] {
            assert!(!masked.contains(secret), "{input:?} -> {masked:?}");
        }
    }
    assert_eq!(mask("Basic settings"), "Basic settings");
}

fn screen(i: usize) -> (Observation, Element) {
    let button = Element {
        id: "1".into(),
        label: format!("Open tab {i}"),
        role: "button".into(),
        ..Element::default()
    };
    let screen = Observation {
        app: Some("Notes".into()),
        state: "Home".into(),
        elements: vec![button.clone()],
        ..Observation::default()
    };
    (screen, button)
}

fn remembers(state: &StateDir, i: usize) -> bool {
    let (screen, _) = screen(i);
    Experience::load(state)
        .unwrap()
        .recall(&screen, &format!("Switch to {i}"))
        .is_some()
}

#[test]
fn saves_lessons_from_overlapping_sessions() {
    let dir = tempfile::tempdir().unwrap();
    let state = StateDir::new(Some(dir.path().join("state"))).unwrap();
    // Both sessions start from the same (empty) record.
    let mut first = Experience::load(&state).unwrap();
    let mut second = Experience::load(&state).unwrap();
    let (a, a_button) = screen(1);
    let (b, b_button) = screen(2);
    first.remember(&a, "Switch to 1", &a_button);
    second.remember(&b, "Switch to 2", &b_button);
    first.save(&state).unwrap();
    second.save(&state).unwrap();
    assert!(
        remembers(&state, 1),
        "the first session's lesson was overwritten"
    );
    assert!(remembers(&state, 2));

    // A session that forgets a step removes only that step, not what others confirmed since.
    let mut third = Experience::load(&state).unwrap();
    third.forget(&a, "Switch to 1");
    let mut fourth = Experience::load(&state).unwrap();
    let (c, c_button) = screen(3);
    fourth.remember(&c, "Switch to 3", &c_button);
    fourth.save(&state).unwrap();
    third.save(&state).unwrap();
    assert!(!remembers(&state, 1), "a forgotten step came back");
    assert!(remembers(&state, 2));
    assert!(
        remembers(&state, 3),
        "the forgetting session dropped a newer lesson"
    );
}

const CHILD_ENV: &str = "SICU_ADVERSARIAL_CHILD";

/// Run in a child process: load, remember one step, wait for the others, save.
#[test]
fn overlapping_session_child() {
    let Ok(spec) = std::env::var(CHILD_ENV) else {
        return;
    };
    let (root, index) = spec.rsplit_once('|').unwrap();
    let index: usize = index.parse().unwrap();
    let state = StateDir::new(Some(root.into())).unwrap();
    let mut memory = Experience::load(&state).unwrap();
    let (screen, button) = screen(index);
    memory.remember(&screen, &format!("Switch to {index}"), &button);
    std::fs::write(Path::new(root).join(format!("ready-{index}")), b"").unwrap();
    // Every child has loaded before any of them saves: the parent writes `go` then.
    let go = Path::new(root).join("go");
    for _ in 0..2_000 {
        if go.exists() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    memory.save(&state).unwrap();
}

#[test]
fn saves_lessons_from_concurrent_processes() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("state");
    StateDir::new(Some(root.clone())).unwrap().lock().unwrap();
    let root = root.canonicalize().unwrap();
    let exe = std::env::current_exe().unwrap();
    let count = 6;
    let children: Vec<_> = (0..count)
        .map(|i| {
            Command::new(&exe)
                .args(["--exact", "overlapping_session_child", "--test-threads=1"])
                .env(CHILD_ENV, format!("{}|{i}", root.display()))
                .stdout(Stdio::null())
                .spawn()
                .unwrap()
        })
        .collect();
    for _ in 0..2_000 {
        if (0..count).all(|i| root.join(format!("ready-{i}")).exists()) {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    std::fs::write(root.join("go"), b"").unwrap();
    for mut child in children {
        assert!(child.wait().unwrap().success());
    }
    let state = StateDir::new(Some(root)).unwrap();
    for i in 0..count {
        assert!(remembers(&state, i), "process {i} lost its lesson");
    }
}
