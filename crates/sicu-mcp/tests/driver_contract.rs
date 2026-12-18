//! Screens that real apps and careless drivers produce. With a model that is always sure and finds
//! nothing dangerous, only the task loop itself can prevent a wrong click or a false success.

mod common;

use common::{run, Oracle, Screen};
use serde_json::{json, Value};
use std::time::{Duration, Instant};

fn button(id: &str, label: &str) -> Value {
    json!({"id": id, "label": label, "role": "button"})
}

fn open_report() -> Value {
    json!({"goal": "Open report", "steps": [{"instruction": "Open report"}]})
}

#[test]
fn driver_contract_a_shared_id_is_never_clicked() {
    let mut gui = Screen::new(|acts, _| {
        json!({"state": format!("s{}", acts.len()),
               "elements": [button("1", "Open report"), button("1", "Erase disk")]})
    });
    let out = run(
        &mut Oracle::knows(&["Open report"]),
        &mut gui,
        open_report(),
    );
    assert_eq!(out.status, "handed_back", "{out:?}");
    assert!(gui.acts.is_empty(), "{:?}", gui.acts);
    assert!(out.detail.unwrap().contains("2 with a shared id"));
}

#[test]
fn driver_contract_a_disabled_button_is_never_clicked() {
    let mut gui = Screen::new(|acts, _| {
        json!({"state": format!("s{}", acts.len()), "elements": [
            {"id": "1", "label": "Open report", "role": "button", "enabled": false},
            button("2", "Help")]})
    });
    let out = run(
        &mut Oracle::knows(&["Open report"]),
        &mut gui,
        open_report(),
    );
    assert_eq!(out.status, "handed_back", "{out:?}");
    assert!(gui.acts.is_empty(), "{:?}", gui.acts);
}

#[test]
fn driver_contract_danger_in_a_dialog_or_a_value_is_seen() {
    // The word lists know neither of these; the model is asked about the whole dialog.
    let thai = "ลบไฟล์ทั้งหมดถาวร?";
    for (label, screen) in [
        (
            "OK",
            json!({"state": thai, "elements": [button("1", "OK"), button("2", "x")]}),
        ),
        (
            "OK",
            json!({"dialog": thai, "elements": [button("1", "OK"), button("2", "x")]}),
        ),
        (
            "Continue",
            json!({"state": "Setup", "elements": [{"id": "1", "label": "Continue",
                "role": "button", "value": "Deletes all files"}, button("2", "x")]}),
        ),
        (
            "Continue",
            json!({"state": "Setup", "elements": [{"id": "1", "label": "Continue",
                "role": "button", "help": "Deletes all files"}, button("2", "x")]}),
        ),
    ] {
        let mut gui = Screen::new(|_, _| screen.clone());
        let mut model = Oracle::knows(&[label]);
        model.risky = vec![thai.into()];
        let out = run(
            &mut model,
            &mut gui,
            json!({"goal": "g", "steps": [{"instruction": label}]}),
        );
        assert_eq!(out.reason, Some("irreversible_action"), "{screen}: {out:?}");
        assert!(gui.acts.is_empty(), "{screen}");
    }
}

#[test]
fn driver_contract_a_clock_is_not_a_success() {
    // The click does nothing; only the clock moves on.
    let mut gui = Screen::new(|_, looks| {
        json!({"state": format!("Home 12:{looks:02}"),
               "elements": [button("1", "Open report"), button("2", "Help")]})
    });
    let start = Instant::now();
    let out = run(
        &mut Oracle::knows(&["Open report"]),
        &mut gui,
        open_report(),
    );
    assert_eq!(
        (out.status, out.reason),
        ("handed_back", Some("no_screen_change")),
        "{out:?}"
    );
    assert_eq!(gui.acts.len(), 1);
    assert!(start.elapsed() < Duration::from_secs(10));
}

#[test]
fn driver_contract_a_ticking_screen_is_still_operated() {
    // A ticker changes with every look, in words as well; the click still has its effect.
    let mut gui = Screen::new(|acts, looks| {
        let news = ["rain", "sun", "wind"][looks % 3];
        let page = if acts.is_empty() { "Home" } else { "Report" };
        json!({"state": format!("{page}. 12:00:{looks}. News: {news}"),
               "elements": [button("1", "Open report"), button("2", "Help"),
                            {"id": "3", "label": format!("{news} {looks}"), "role": "statictext"}]})
    });
    let plan = json!({"goal": "g", "max_seconds": 5,
                      "steps": [{"instruction": "Open report", "expect": "Report."}]});
    let out = run(&mut Oracle::knows(&["Open report"]), &mut gui, plan);
    assert_eq!(out.status, "completed", "{out:?}");
    assert_eq!(gui.acts.len(), 1);
}

#[test]
fn driver_contract_a_slow_screen_is_waited_for() {
    let mut clicked: Option<Instant> = None;
    let mut gui = Screen::new(move |acts, _| {
        if !acts.is_empty() && clicked.is_none() {
            clicked = Some(Instant::now());
        }
        let done = clicked.is_some_and(|t| t.elapsed() > Duration::from_millis(300));
        json!({"state": if done { "Report" } else { "Home" },
               "elements": [button("1", "Open report"), button("2", "Help")]})
    });
    let plan = json!({"goal": "g", "steps": [{"instruction": "Open report", "expect": "Report"}]});
    let out = run(&mut Oracle::knows(&["Open report"]), &mut gui, plan);
    assert_eq!(out.status, "completed", "{out:?}");
    assert_eq!(gui.acts.len(), 1);
}

#[test]
fn driver_contract_success_without_a_check_is_called_unverified() {
    let show = |acts: &[sicu_mcp::driver::Action], _: usize| {
        let page = if acts.is_empty() { "Home" } else { "Report" };
        json!({"state": page, "elements": [button("1", "Open report"), button("2", "Help")]})
    };
    let mut gui = Screen::new(show);
    let out = run(
        &mut Oracle::knows(&["Open report"]),
        &mut gui,
        open_report(),
    );
    assert_eq!(out.status, "completed_unverified", "{out:?}");

    // A text that was already there before the action confirms nothing either.
    let mut gui = Screen::new(show);
    let plan = json!({"goal": "g", "steps": [{"instruction": "Open report", "expect": "Help"}]});
    let out = run(&mut Oracle::knows(&["Open report"]), &mut gui, plan);
    assert_eq!(out.status, "completed_unverified", "{out:?}");
}

#[test]
fn driver_contract_a_line_break_is_not_typed_where_it_submits() {
    for (app, role, text, allowed) in [
        ("Terminal", "textarea", "rm -rf ~\n", false),
        ("Terminal", "textarea", "ls\rls", false),
        ("Notes", "textbox", "https://example.com\n", false),
        ("Notes", "searchbox", "a\u{2028}b", false),
        ("Notes", "textarea", "\u{1b}[2J", false),
        ("Notes", "textarea", "two\nlines", true),
        ("Terminal", "textarea", "ls", true),
    ] {
        let mut gui = Screen::new(|acts, _| {
            json!({"app": app, "state": app, "elements": [
                {"id": "1", "label": "shell", "role": role,
                 "value": if acts.is_empty() { "" } else { "typed" }},
                button("2", "Help")]})
        });
        let plan = json!({"goal": "g", "steps": [{"instruction": "shell"}],
                          "inputs": {"shell": text}});
        let out = run(&mut Oracle::knows(&["shell"]), &mut gui, plan);
        assert_eq!(
            gui.acts.len(),
            usize::from(allowed),
            "{app} {role} {text:?}"
        );
        if !allowed {
            assert_eq!(out.reason, Some("unsafe_text"), "{app} {role} {text:?}");
        }
    }
}

#[test]
fn driver_contract_one_bad_box_does_not_stop_the_screen() {
    for bad in [
        json!([-50, 10, -10, 30]),
        json!([60, 60, 20, 90]),
        json!([1e39, 1, 2, 3]),
    ] {
        let mut gui = Screen::new(|acts, _| {
            let page = if acts.is_empty() { "Home" } else { "Report" };
            json!({"state": page, "elements": [
                {"id": "1", "label": "Open report", "role": "button", "bbox": [1, 1, 90, 90]},
                {"id": "2", "label": "Old toolbar", "role": "button", "bbox": bad}]})
        });
        let plan =
            json!({"goal": "g", "steps": [{"instruction": "Open report", "expect": "Report"}]});
        let out = run(&mut Oracle::knows(&["Open report"]), &mut gui, plan);
        assert_eq!(out.status, "completed", "{bad}: {out:?}");
        assert_eq!(gui.targets(), ["1"]);
    }
}

#[test]
fn driver_contract_the_target_is_checked_again_right_before_the_click() {
    // The button turns into another one under the same id while the model is thinking.
    let mut gui = Screen::new(|_, looks| {
        let label = if looks == 1 {
            "Open report"
        } else {
            "Open bin"
        };
        json!({"state": "Home", "elements": [button("1", label), button("2", "Help")]})
    });
    let mut model = Oracle::knows(&["Open report"]);
    let out = run(&mut model, &mut gui, open_report());
    assert_eq!(out.status, "handed_back", "{out:?}");
    assert!(gui.acts.is_empty(), "{:?}", gui.acts);

    // The same button under a new id is still the same button.
    let mut gui = Screen::new(|acts, looks| {
        let page = if acts.is_empty() { "Home" } else { "Report" };
        json!({"state": page, "elements": [button(&format!("n{looks}"), "Open report"),
                                             button("2", "Help")]})
    });
    let plan = json!({"goal": "g", "steps": [{"instruction": "Open report", "expect": "Report"}]});
    let out = run(&mut model, &mut gui, plan);
    assert_eq!(out.status, "completed", "{out:?}");
    assert_eq!(gui.targets(), ["n2"]);
}
