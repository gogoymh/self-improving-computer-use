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
    let mut gui = Screen::new(|acts, looks| {
        let ticks = if acts.is_empty() { 0 } else { looks };
        json!({"state": format!("Home 12:{ticks:02}"),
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
fn driver_contract_a_ticking_screen_requires_a_fresh_decision() {
    // The same elements on a changing surface are insufficient to reuse a live decision.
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
    assert_eq!(out.reason, Some("screen_changed"), "{out:?}");
    assert!(gui.acts.is_empty());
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

    // Replaced handles invalidate a live decision even when labels match.
    let mut gui = Screen::new(|acts, looks| {
        let page = if acts.is_empty() { "Home" } else { "Report" };
        json!({"state": page, "elements": [button(&format!("n{looks}"), "Open report"),
                                             button("2", "Help")]})
    });
    let plan = json!({"goal": "g", "steps": [{"instruction": "Open report", "expect": "Report"}]});
    let out = run(&mut model, &mut gui, plan);
    assert_eq!(out.reason, Some("screen_changed"), "{out:?}");
    assert!(gui.acts.is_empty());
}

#[test]
fn live_selection_uses_the_observed_pixels_and_rejects_a_visual_only_change() {
    let first = common::test_image([170, 180, 190]);
    let second = common::test_image([110, 180, 190]);
    let mut gui = Screen::new(|_, looks| {
        json!({"state":"Home", "surface_id":"report-window",
        "image_base64": if looks == 1 { &first } else { &second },
        "elements": [
            {"id":"a", "label":"Help", "bbox":[625,250,875,500]},
            {"id":"b", "label":"Open report", "bbox":[125,250,375,500]}
        ]})
    });
    let mut model = Oracle::knows(&["Open report"]);
    let out = run(&mut model, &mut gui, open_report());
    assert_eq!(out.reason, Some("screen_changed"), "{out:?}");
    assert!(gui.acts.is_empty());
    assert_eq!(model.asked[0].instructions, "Open report");
    assert_eq!(model.asked[0].options[1].0, "b");
    assert_eq!(model.images[0], Some((160, 100)));
    assert!(model.images.iter().all(Option::is_some));
    for (question, size) in model.asked.iter().zip(&model.images).skip(1) {
        if question.options[0].0 == "yes" {
            assert!(size.is_some_and(|dims| dims != (160, 100)), "{question:?}");
        }
    }
    assert!(model.asked.iter().any(|q| q.options[0].0 == "yes"));
}

#[cfg(unix)]
#[test]
fn live_click_keeps_its_candidate_index_box_and_redacted_pre_action_image() {
    use base64::Engine as _;
    use sicu_mcp::{state::StateDir, tools::Tools, trace::TraceLog};
    use std::sync::atomic::AtomicBool;

    let dir = tempfile::tempdir().unwrap();
    let candidates = json!([
        {"id":"a", "label":"Help", "bbox":[625,250,875,500]},
        {"id":"b", "label":"Open report", "bbox":[125,250,375,500]}
    ]);
    let before_png = common::test_image([170, 180, 190]);
    let reply = |state, image, regions| {
        json!({"ok":true,"observation":{"state":state,"image_base64":image,
               "surface_id":"report-window", "elements":candidates, "learning_regions":regions}})
        .to_string()
    };
    let plan = json!({"goal":"Open report", "steps":[{"instruction":"Open report","expect":"Report ready"}]});
    let script = r#"
        clicked=0
        while IFS= read -r line; do
            case "$line" in
                *'"op":"act"'*)
                    case "$line" in
                        *'"target":"b"'*) clicked=1; printf '%s\n' '{"ok":true}' ;;
                        *) printf '%s\n' '{"ok":false,"error":"wrong target"}' ;;
                    esac ;;
                *) if [ "$clicked" = 0 ]; then printf '%s\n' "$1"; else printf '%s\n' "$2"; fi ;;
            esac
        done
    "#;
    for (case, collect, regions, png, want_visual) in [
        (
            "off",
            false,
            json!([[125, 250, 375, 500]]),
            Some(before_png.as_str()),
            false,
        ),
        ("unknown", true, json!([]), Some(before_png.as_str()), false),
        ("missing", true, json!([[125, 250, 375, 500]]), None, false),
        (
            "corrupt",
            true,
            json!([[125, 250, 375, 500]]),
            Some("aGVsbG8="),
            false,
        ),
        (
            "eligible",
            true,
            json!([[125, 250, 375, 500]]),
            Some(before_png.as_str()),
            true,
        ),
    ] {
        let state = StateDir::new(Some(dir.path().join(case))).unwrap();
        let cmd = vec![
            "/bin/sh".into(),
            "-c".into(),
            script.into(),
            "fixture".into(),
            reply("Files", png, regions),
            reply("Report ready", None, json!([])),
        ];
        let mut tools = Tools::new(
            Box::new(Oracle::knows(&["Open report"])),
            StateDir::new(Some(state.root().to_path_buf())).unwrap(),
            None,
            dir.path().join("benchmarks"),
            cmd,
        )
        .unwrap();
        tools.set_collect_visual(collect);
        let cancel = AtomicBool::new(false);
        let args = json!({"instruction":"Open report", "candidates":candidates});
        let blocked = tools.call("cu_decide", &args, &cancel).unwrap();
        assert_eq!(blocked["reason"], "image_unavailable");
        let mut args = args;
        args["image_base64"] = json!(before_png);
        let choice = tools.call("cu_decide", &args, &cancel).unwrap();
        assert_eq!(choice["choice"]["index"], 1, "{choice}");
        assert_eq!(
            choice["choice"]["bbox"],
            json!([125.0, 250.0, 375.0, 500.0])
        );
        assert_eq!(choice["choice"]["point"], json!([250.0, 375.0]));
        let outcome = tools.call("cu_run_task", &plan, &cancel).unwrap();
        if png.is_none() || case == "corrupt" {
            assert_eq!(outcome["reason"], "image_unavailable");
            assert_eq!(outcome["executed"], json!([]));
            continue;
        }
        assert_eq!(outcome["status"], "completed", "{outcome}");
        let traces = TraceLog::new(&state).read().unwrap();
        let trace = traces.last().unwrap();
        assert_eq!(trace.visual.is_some(), want_visual, "{case}");
        let status = tools.call("tune_status", &json!({}), &cancel).unwrap();
        assert_eq!(status["pending_local_examples"], usize::from(want_visual));
        if let Some(visual) = &trace.visual {
            let index = trace.verified_click.as_ref().unwrap().option_index;
            assert_eq!(index, 1);
            assert_eq!(trace.options[index], "Open report");
            assert_eq!(visual.boxes[index], [125., 250., 375., 500.]);
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(&visual.png_base64)
                .unwrap();
            let pixels = image::load_from_memory(&bytes).unwrap().to_rgb8();
            assert_eq!(pixels.get_pixel(40, 37).0, [170, 180, 190]);
            assert_eq!(pixels.get_pixel(120, 37).0, [0, 0, 0]);
            tools
                .call("cu_trace_purge", &json!({"all":true}), &cancel)
                .unwrap();
            assert!(TraceLog::new(&state).read().unwrap().is_empty());
        }
    }
}
