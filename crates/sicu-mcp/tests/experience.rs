//! A step is remembered only after its expect becomes true, replayed without the model, and
//! forgotten as soon as that replay fails.

mod common;

use common::Oracle;
use serde_json::{json, Value};
use sicu_mcp::decide::Decision;
use sicu_mcp::driver::{Action, Observation};
use sicu_mcp::experience::Experience;
use sicu_mcp::state::StateDir;
use sicu_mcp::task::{run_task_remembering, Outcome, Task};
use std::sync::atomic::AtomicBool;

fn show(change: bool) -> impl FnMut(&[Action], usize) -> Value {
    move |acts, _| {
        let page = if change && !acts.is_empty() {
            "Report"
        } else {
            "Home"
        };
        json!({
            "simulated": true,
            "app": "Notes",
            "state": page,
            "elements": [
                {"id": "1", "label": "Open report", "role": "button"},
                {"id": "2", "label": "Help", "role": "button"}
            ]
        })
    }
}

fn run(memory: &mut Experience, model: &mut Oracle, change: bool) -> Outcome {
    let mut gui = common::Screen::new(show(change));
    let cancel = AtomicBool::new(false);
    let mut ignore = |_: &Observation, _: &str, _: &str, _: &Decision, _: Option<&str>| {};
    let task: Task = serde_json::from_value(json!({
        "goal": "g",
        "steps": [{"instruction": "Open report", "expect": "Report"}]
    }))
    .unwrap();
    run_task_remembering(model, &mut gui, &task, &cancel, &mut ignore, Some(memory)).unwrap()
}

#[test]
fn experience_replays_a_confirmed_step_and_forgets_a_failure() {
    let dir = tempfile::tempdir().unwrap();
    let state = StateDir::new(Some(dir.path().join("sicu"))).unwrap();
    let mut memory = Experience::default();

    let mut first = Oracle::knows(&["Open report"]);
    let out = run(&mut memory, &mut first, true);
    assert_eq!(out.status, "completed", "{out:?}");
    assert!(!first.asked.is_empty());
    memory.save(&state).unwrap();

    let mut memory = Experience::load(&state).unwrap();
    let mut second = Oracle::knows(&["Open report"]);
    let out = run(&mut memory, &mut second, true);
    assert_eq!(out.status, "completed", "{out:?}");
    assert!(second.asked.is_empty(), "replay asked the model");
    assert_eq!(out.forward_passes, 0);

    let mut third = Oracle::knows(&["Open report"]);
    let out = run(&mut memory, &mut third, false);
    // The expect is absent after the click, so this is a failed expectation. The screen
    // also did not change; that reason is only used when the expect is already visible.
    assert_eq!(out.reason, Some("expectation_failed"), "{out:?}");
    assert!(third.asked.is_empty(), "a failing replay asked the model");

    let mut again = Oracle::knows(&["Open report"]);
    let out = run(&mut memory, &mut again, true);
    assert_eq!(out.status, "completed", "{out:?}");
    assert!(
        !again.asked.is_empty(),
        "a failed step was still remembered"
    );
}
