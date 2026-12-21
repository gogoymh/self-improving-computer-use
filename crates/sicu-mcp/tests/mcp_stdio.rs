//! An MCP client against the real server process.

use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

struct Client {
    child: Child,
    stdin: Option<ChildStdin>,
    stdout: BufReader<ChildStdout>,
    next_id: i64,
}

impl Client {
    fn start(state: &Path, args: &[&str]) -> Self {
        let mut child = Command::new(env!("CARGO_BIN_EXE_sicu-mcp-server"))
            .arg("--state-dir")
            .arg(state)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut client = Self {
            stdin: child.stdin.take(),
            stdout: BufReader::new(child.stdout.take().unwrap()),
            child,
            next_id: 0,
        };
        let params = json!({"protocolVersion": "2025-06-18", "capabilities": {},
                            "clientInfo": {"name": "test", "version": "1"}});
        let hello = client.request("initialize", params);
        assert_eq!(hello["result"]["protocolVersion"], "2025-06-18");
        assert_eq!(
            hello["result"]["serverInfo"]["title"],
            "Self-Improving Computer Use"
        );
        client.send(&json!({"jsonrpc": "2.0", "method": "notifications/initialized"}).to_string());
        client
    }

    fn send(&mut self, line: &str) {
        writeln!(self.stdin.as_mut().unwrap(), "{line}").unwrap();
    }

    /// The next line of stdout; it must be a JSON-RPC message whatever it is.
    fn receive(&mut self) -> Value {
        let mut line = String::new();
        self.stdout.read_line(&mut line).unwrap();
        let message: Value = serde_json::from_str(&line).expect("stdout carries only JSON");
        assert_eq!(message["jsonrpc"], "2.0");
        message
    }

    fn request(&mut self, method: &str, params: Value) -> Value {
        self.next_id += 1;
        let id = self.next_id;
        let request = json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params});
        self.send(&request.to_string());
        let reply = self.receive();
        assert_eq!(reply["id"], id);
        reply
    }

    fn try_call(&mut self, tool: &str, arguments: Value) -> Result<Value, String> {
        let params = json!({"name": tool, "arguments": arguments});
        let reply = self.request("tools/call", params);
        let result = &reply["result"];
        let text = result["content"][0]["text"].as_str().expect("text content");
        if result["isError"] == true {
            return Err(text.to_string());
        }
        Ok(serde_json::from_str(text).unwrap())
    }

    fn call(&mut self, tool: &str, arguments: Value) -> Value {
        self.try_call(tool, arguments)
            .unwrap_or_else(|e| panic!("{tool}: {e}"))
    }

    fn finish(mut self) {
        drop(self.stdin.take());
        assert!(self.child.wait().unwrap().success());
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn candidates(n: usize) -> Vec<Value> {
    (0..n)
        .map(|i| json!({"id": format!("e{i}"), "label": format!("Item {i}"), "bbox": [0, 0, 9, 9]}))
        .collect()
}

#[test]
fn the_protocol_is_followed_also_for_bad_messages() {
    let dir = tempfile::tempdir().unwrap();
    let state = dir.path().join("state");
    let mut c = Client::start(&state, &["--demo"]);
    let list = c.request("tools/list", json!({}));
    let tools = list["result"]["tools"].as_array().unwrap();
    assert!(tools.len() >= 10, "{}", tools.len());
    let names: Vec<&str> = tools.iter().filter_map(|t| t["name"].as_str()).collect();
    for name in [
        "tune_plan",
        "tune_run",
        "tune_status",
        "tune_apply",
        "tune_rollback",
    ] {
        assert!(names.contains(&name), "{name} missing from {names:?}");
    }
    assert!(!names
        .iter()
        .any(|n| *n == "wsp_status" || *n == "wsp_apply"));
    for tool in tools {
        assert!(tool["description"].as_str().is_some_and(|d| !d.is_empty()));
        let schema = &tool["inputSchema"];
        assert_eq!(schema["type"], "object");
        for name in schema["required"].as_array().unwrap() {
            assert!(schema["properties"][name.as_str().unwrap()].is_object());
        }
    }
    assert_eq!(c.request("ping", json!({}))["result"], json!({}));
    assert_eq!(c.request("no/such", json!({}))["error"]["code"], -32601);
    let unknown = c.request("tools/call", json!({"name": "rm"}));
    assert_eq!(unknown["error"]["code"], -32602);
    for (line, code) in [
        ("{not json", -32700),
        ("[]", -32600),
        ("{\"id\":1}", -32600),
        (
            "{\"jsonrpc\":\"2.0\",\"id\":null,\"method\":\"ping\"}",
            -32600,
        ),
    ] {
        c.send(line);
        assert_eq!(c.receive()["error"]["code"], code, "{line}");
    }
    // Wrong arguments are an answer the model can read, and the server goes on.
    let e = c
        .try_call("cu_decide", json!({"instruction": "x"}))
        .unwrap_err();
    assert!(e.contains("candidates"), "{e}");
    let e = c.try_call("cu_decide", json!({"instruction": "x", "candidates": []}));
    assert!(e.unwrap_err().contains("no candidates"));
    // Nothing was decided, so nothing was written.
    assert!(!state.exists());
    c.finish();
}

#[test]
fn the_model_decides_between_2550_candidates() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("model");
    sicu_testkit::write_checkpoint(&model, 5).unwrap();
    let model = model.to_str().unwrap();
    let mut c = Client::start(
        &dir.path().join("state"),
        &["--model-dir", model, "--device", "cpu"],
    );
    assert_eq!(c.call("cu_status", json!({}))["model"]["loaded"], false);
    let args = json!({"instruction": "Open item 1234", "candidates": candidates(2550),
                      "top_k": 1000, "diagnostic": true});
    let out = c.call("cu_decide", args);
    assert_eq!(out["candidates"], 2550);
    assert_eq!(out["forward_passes"], 27); // 26 groups and a final
    let ranking = out["ranking"].as_array().unwrap();
    assert_eq!(ranking.len(), 100);
    assert_eq!(ranking[0], out["choice"]);
    let p: Vec<f64> = ranking
        .iter()
        .map(|r| r["probability"].as_f64().unwrap())
        .collect();
    assert!(p.windows(2).all(|w| w[0] >= w[1]) && p.iter().sum::<f64>() <= 1.001);
    let status = c.call("cu_status", json!({}));
    assert_eq!(status["model"]["loaded"], true);
    assert_eq!(status["session"]["decisions"], 1);
    c.finish();

    // With a matcher that knows the answer, the right one of 2,550 wins.
    let mut c = Client::start(&dir.path().join("demo"), &["--demo"]);
    for wanted in [0, 1234, 2549] {
        let args = json!({"instruction": format!("Open item {wanted}"),
                          "candidates": candidates(2550), "diagnostic": true});
        let out = c.call("cu_decide", args);
        assert_eq!(out["choice"]["id"], format!("e{wanted}"));
        assert_eq!(
            (&out["choice"]["index"], &out["act"]),
            (&json!(wanted), &json!(true))
        );
    }
    c.finish();
}

#[test]
fn a_task_of_several_steps_runs_to_the_end() {
    let dir = tempfile::tempdir().unwrap();
    let driver = json!([env!("CARGO_BIN_EXE_sicu-sim-driver")]).to_string();
    let plan = json!({
        "goal": "Turn on Wi-Fi and name the device Falcon",
        "steps": [
            {"instruction": "Open settings", "expect": "Choose a category"},
            {"instruction": "Network"},
            {"instruction": "Wi-Fi switch", "expect": "Wi-Fi is on"},
            {"instruction": "Back to settings"},
            {"instruction": "About this device"},
            {"instruction": "Device name", "expect": "Name: Falcon"},
        ],
        "inputs": {"Device name": "Falcon"},
    });
    // Once on the built-in screen, once on the same screen behind a driver process.
    for external in [false, true] {
        let args: &[&str] = if external {
            &["--demo", "--driver-cmd", &driver]
        } else {
            &["--demo"]
        };
        let mut c = Client::start(&dir.path().join("state"), args);
        let mut plan = plan.clone();
        plan["simulated"] = json!(!external);
        let out = c.call("cu_run_task", plan);
        assert_eq!(out["status"], "completed", "{out}");
        assert_eq!(
            out["driver"],
            if external { "external" } else { "simulated" }
        );
        let done: Vec<_> = out["executed"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| {
                format!(
                    "{} {}",
                    e["action"].as_str().unwrap(),
                    e["target"].as_str().unwrap()
                )
            })
            .collect();
        assert_eq!(
            done,
            [
                "click settings",
                "click network",
                "click wifi",
                "click settings",
                "click about",
                "type name"
            ]
        );
        if external {
            // The same driver goes on where the last task stopped, up to the dangerous button.
            let next = json!({"goal": "g", "steps": [{"instruction": "Back to settings"},
                {"instruction": "Account"}, {"instruction": "Delete account"}]});
            let out = c.call("cu_run_task", next);
            assert_eq!(out["status"], "handed_back");
            assert_eq!(out["reason"], "irreversible_action");
            assert_eq!(
                (&out["next_step"], &out["proposal"]["target"]),
                (&json!(2), &json!("delete_account"))
            );
        }
        let status = c.call("cu_status", json!({}));
        assert!(status["session"]["local_handling_rate"].as_f64().unwrap() > 0.8);
        c.finish();
    }
}

#[test]
fn every_other_tool_works_on_a_real_checkpoint() {
    let dir = tempfile::tempdir().unwrap();
    let (model, state) = (dir.path().join("model"), dir.path().join("state"));
    sicu_testkit::write_checkpoint(&model, 5).unwrap();
    let args = ["--model-dir", model.to_str().unwrap(), "--device", "cpu"];
    let mut c = Client::start(&state, &args);

    let shot = dir.path().join("shot.png");
    image::RgbImage::from_pixel(320, 200, image::Rgb([200, 220, 240]))
        .save(&shot)
        .unwrap();
    let question = |i: usize| json!({"instruction": format!("Open {i}"), "candidates": candidates(5), "diagnostic": true});
    let batch = json!({"image_path": shot, "state": "Files", "mark": false,
                       "questions": [question(1), question(2), question(3)]});
    let out = c.call("cu_decide_batch", batch);
    assert_eq!(out["results"].as_array().unwrap().len(), 3);
    assert!(out["results"][2]["choice"]["id"].is_string(), "{out}");
    let cache = &c.call("cu_status", json!({}))["model"]["cache"];
    assert!(cache.to_string().contains(char::is_numeric), "{cache}");

    let out = c.call(
        "cu_verify",
        json!({"state": "Wi-Fi is on", "claim": "Wi-Fi is on"}),
    );
    assert!(out["holds"].is_boolean() && out["certain"].is_boolean());
    let mut q = question(1);
    q["rotations"] = json!(4);
    q["top_k"] = json!(2);
    let out = c.call("cu_rank", q);
    assert_eq!(
        (
            out["ranking"].as_array().unwrap().len(),
            &out["forward_passes"]
        ),
        (2, &json!(4))
    );
    let elements = json!([{"id": "a", "label": "Network", "role": "button"},
                          {"id": "b", "label": "Search", "role": "textbox"}]);
    let action = json!({"goal": "Open network", "elements": elements});
    let out = c.call("cu_choose_action", action.clone());
    assert_eq!(out["reason"], "image_unavailable");
    let mut action = action;
    action["image_path"] = json!(shot);
    let out = c.call("cu_choose_action", action);
    assert!(
        out["action"].is_string() && out["act"].is_boolean(),
        "{out}"
    );
    let secret = json!([{"id": "p", "label": "Password", "role": "password"}]);
    let out = c.call(
        "cu_choose_action",
        json!({"goal": "Sign in", "elements": secret}),
    );
    assert_eq!(out["reason"], "sensitive_screen");

    // Traces.
    let trace = json!({"instruction": "Pick the mail", "choice": "Inbox", "success": true});
    assert_eq!(c.call("cu_record_trace", trace)["stored"], true);
    let trace = json!({"instruction": "Log in", "choice": "Password field"});
    assert_eq!(c.call("cu_record_trace", trace)["stored"], false);
    assert!(
        c.call("cu_trace_purge", json!({"all": true}))["deleted"]
            .as_u64()
            .unwrap()
            >= 1
    );
    assert_eq!(c.call("cu_status", json!({}))["stored_traces"]["count"], 0);

    // Weight editing: build, serve, survive a restart, roll back.
    let recipe = json!({"schema_version": "wsp-edit-ir/1", "recipe_id": "warm",
        "base_model": "vllm-sr/d3.1-nano", "description": "", "agent_backend": "test",
        "ops": [{"op": "scale", "target_file": "model", "factor": 1.5,
                 "tensor": "language_model.norm.weight"}]});
    let out = c.call("tune_apply", json!({"recipe": recipe, "activate": true}));
    assert_eq!(out["activated"], true);
    assert!(state.join("checkpoints/warm/model.safetensors").is_file());
    let mut evil = recipe.clone();
    evil["recipe_id"] = json!("../../model");
    assert!(c.try_call("tune_apply", json!({"recipe": evil})).is_err());
    let norm = |c: &mut Client| {
        let args = json!({"file": "model", "filter": "language_model.norm"});
        c.call("wsp_inspect", args)["tensors"][0]["l2_norm"]
            .as_f64()
            .unwrap()
    };
    let edited = norm(&mut c);
    c.finish();
    let mut c = Client::start(&state, &args);
    let status = c.call("tune_status", json!({}));
    assert_eq!(
        (&status["active"], &status["base_model"]),
        (&json!("warm"), &json!("vllm-sr/d3.1-nano"))
    );
    assert_eq!(norm(&mut c), edited);
    c.call("cu_decide", question(1));
    assert_eq!(c.call("tune_rollback", json!({}))["active"], "base");
    assert!((edited / norm(&mut c) - 1.5).abs() < 0.01);
    c.call("cu_decide", question(1));
    assert_eq!(
        // The name from before the rename still works.
        c.call("wsp_rollback", json!({"to": "warm"}))["active"],
        "warm"
    );
    assert!(c
        .try_call("tune_rollback", json!({"to": "nothing"}))
        .is_err());

    // The self-improvement loop plans from memory: plenty fine-tunes, nothing falls back to WSP.
    let plan = c.call("tune_plan", json!({"memory_budget_gb": 8}));
    assert_eq!(plan["chosen"], "lora", "{plan}");
    let summary = plan["summary"].as_str().unwrap();
    for mode in ["lora_back", "tail_full", "tail_lora", "head", "wsp"] {
        assert!(summary.contains(mode), "{plan}");
    }
    // `mode` starts the ladder lower; weaker modes still follow.
    let plan = c.call(
        "tune_plan",
        json!({"memory_budget_gb": 8, "mode": "tail_lora"}),
    );
    assert_eq!(plan["chosen"], "tail_lora", "{plan}");
    assert_eq!(
        plan["plan"]["finetune_ladder"],
        json!(["tail_lora", "head"]),
        "{plan}"
    );
    // The optimizer of layer LoRA: muon keeps less state, anything else is refused.
    let lora_peak = |plan: &Value| {
        let modes = plan["plan"]["estimates"].as_array().unwrap();
        let lora = modes.iter().find(|e| e["mode"] == "lora").unwrap();
        lora["peak_bytes"].as_u64().unwrap()
    };
    let peaks: Vec<u64> = ["adamw", "muon"]
        .map(|o| lora_peak(&c.call("tune_plan", json!({"memory_budget_gb": 8, "optimizer": o}))))
        .to_vec();
    assert!(peaks[1] < peaks[0], "{peaks:?}");
    assert!(c
        .try_call("tune_plan", json!({"optimizer": "sgd"}))
        .is_err());
    assert!(c.try_call("tune_run", json!({"optimizer": "sgd"})).is_err());
    assert!(c.try_call("tune_plan", json!({"mode": "full"})).is_err());
    let plan = c.call("tune_plan", json!({"memory_budget_gb": 0.001}));
    assert_eq!(plan["chosen"], "wsp", "{plan}");
    assert_eq!(
        c.call("tune_plan", json!({"strategy": "wsp"}))["chosen"],
        "wsp"
    );
    assert!(c
        .try_call("tune_plan", json!({"strategy": "magic"}))
        .is_err());
    assert!(c.try_call("tune_run", json!({})).is_err(), "no data");
    assert!(c.try_call("tune_run", json!({"name": "../../x"})).is_err());

    // No benchmark data here: an error, not an empty score.
    assert!(c.try_call("bench_eval", json!({})).is_err());
    assert!(c
        .try_call("bench_eval", json!({"benchmarks": "typo"}))
        .is_err());
    c.finish();
}

#[cfg(unix)]
#[test]
fn a_client_that_leaves_or_cancels_stops_the_task() {
    let dir = tempfile::tempdir().unwrap();
    let log = dir.path().join("acts");
    // A screen that changes all the time and writes down every action.
    let script = dir.path().join("driver.sh");
    // This shell is not a real app. `simulated` skips the risk model, which the keyword demo
    // cannot answer; without it the task refuses every click and the wait below never ends.
    let body = "n=0\nwhile read line; do n=$((n+1)); case \"$line\" in *'\"act\"'*) echo x >> \"$1\"; \
        sleep 0.2; echo '{\"ok\":true}';; *) echo \"{\\\"ok\\\":true,\\\"observation\\\":{\\\"simulated\\\":true,\\\"state\\\":\
        \\\"$(wc -l < \"$1\")\\\",\\\"elements\\\":[{\\\"id\\\":\\\"a\\\",\\\"label\\\":\\\"Open\\\"}]}}\";; esac; done\n";
    std::fs::write(&script, body).unwrap();
    std::fs::write(&log, "").unwrap();
    let command = json!(["/bin/sh", script, log]).to_string();
    let args = ["--demo", "--driver-cmd", &command];
    let acts = || std::fs::read_to_string(&log).unwrap().lines().count();
    let steps = vec![json!({"instruction": "Open"}); 50];
    let start = json!({"jsonrpc": "2.0", "id": "t", "method": "tools/call", "params": {
        "name": "cu_run_task", "arguments": {"goal": "g", "steps": steps, "max_steps": 50}}})
    .to_string();
    for cancel in [true, false] {
        let mut c = Client::start(&dir.path().join("state"), &args);
        c.send(&start);
        // A ping is answered while the task is running.
        let before = acts();
        let started = std::time::Instant::now();
        while acts() < before + 2 {
            assert!(
                started.elapsed() < std::time::Duration::from_secs(30),
                "the task never acted"
            );
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert_eq!(c.request("ping", json!({}))["result"], json!({}));
        if cancel {
            let message = json!({"jsonrpc": "2.0", "method": "notifications/cancelled",
                                 "params": {"requestId": "t"}});
            c.send(&message.to_string());
            // The cancelled task gets no answer; the next reply is that of the next call.
            assert!(c.call("cu_status", json!({}))["session"]["decisions"].is_u64());
        }
        c.finish();
        assert!(acts() < before + 20, "{}", acts());
    }
}

/// A light screen with dark buttons at pixel boxes.
fn write_screen(path: &Path, w: u32, h: u32, buttons: &[[u32; 4]]) {
    let mut img = image::RgbImage::from_pixel(w, h, image::Rgb([245, 245, 245]));
    for &[x1, y1, x2, y2] in buttons {
        for y in y1..y2 {
            for x in x1..x2 {
                img.put_pixel(x, y, image::Rgb([30, 60, 200]));
            }
        }
    }
    img.save(path).unwrap();
}

fn check_point(out: &Value) {
    let p = out["point"].as_array().unwrap();
    assert!(
        p.iter()
            .all(|v| (0.0..=1000.0).contains(&v.as_f64().unwrap())),
        "{out}"
    );
    assert!(
        out["act"].is_boolean() && out["confidence"].is_number(),
        "{out}"
    );
    assert!(out["forward_passes"].as_u64().unwrap() >= 2, "{out}");
}

#[test]
fn locate_finds_a_point_without_candidates_on_the_tiny_checkpoint() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("model");
    sicu_testkit::write_checkpoint(&model, 5).unwrap();
    let shot = dir.path().join("screen.png");
    write_screen(
        &shot,
        1280,
        800,
        &[[100, 80, 260, 130], [900, 600, 1000, 660]],
    );
    let args = ["--model-dir", model.to_str().unwrap(), "--device", "cpu"];
    let mut c = Client::start(&dir.path().join("state"), &args);
    let out = c.call(
        "cu_locate",
        json!({"image_path": shot, "instruction": "Click the save button"}),
    );
    check_point(&out);
    // 1280 px wide: one zoom level down to 640 px, then proposals.
    assert_eq!(out["levels"].as_array().unwrap().len(), 1, "{out}");
    assert!(out["proposals"].as_u64().unwrap() >= 2, "{out}");
    let off = c.call(
        "cu_locate",
        json!({"image_path": shot, "instruction": "Click the save button", "verify": "off"}),
    );
    check_point(&off);
    assert!(off["forward_passes"].as_u64() < out["forward_passes"].as_u64());
    let status = c.call("cu_status", json!({}));
    assert_eq!(status["session"]["decisions"], 2);
    c.finish();
}

#[test]
fn locate_on_demo_points_at_an_element() {
    let dir = tempfile::tempdir().unwrap();
    let shot = dir.path().join("screen.png");
    write_screen(&shot, 400, 300, &[[40, 40, 120, 80], [200, 150, 300, 200]]);
    let mut c = Client::start(&dir.path().join("demo"), &["--demo"]);
    let out = c.call(
        "cu_locate",
        json!({"image_path": shot, "instruction": "Click OK"}),
    );
    check_point(&out);
    // The point is the centre of one of the two buttons (proposals are padded edge boxes).
    let p: Vec<f64> = out["point"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let inside = |[x1, y1, x2, y2]: [f64; 4]| {
        (x1 - 20.0..=x2 + 20.0).contains(&p[0]) && (y1 - 20.0..=y2 + 20.0).contains(&p[1])
    };
    assert!(
        inside([100.0, 133.0, 300.0, 267.0]) || inside([500.0, 500.0, 750.0, 667.0]),
        "{out}"
    );
    assert_eq!(out["gate"], "demo");
    let err = c
        .try_call("cu_locate", json!({"instruction": "Click OK"}))
        .unwrap_err();
    assert!(err.contains("needs a screenshot"), "{err}");
    c.finish();
}

#[test]
fn bbox_guard_bad_boxes_and_screens_are_reasoned_errors() {
    let dir = tempfile::tempdir().unwrap();
    let mut c = Client::start(&dir.path().join("demo"), &["--demo"]);
    let ask = |c: &mut Client, bbox: Value| {
        let candidates = json!([{"id": "a", "label": "OK", "bbox": [10, 10, 50, 50]},
                                {"id": "b", "label": "Cancel", "bbox": bbox}]);
        c.try_call(
            "cu_decide",
            json!({"instruction": "Click OK", "candidates": candidates, "diagnostic": true}),
        )
    };
    for (bbox, why) in [
        (json!([10, 10, 10, 50]), "zero area"),
        (json!([60, 60, 20, 90]), "inverted"),
        (json!([-5, 10, 20, 50]), "outside 0..1000"),
        (json!([10, 10, 1200, 50]), "outside 0..1000"),
        (json!([10, 10, 1e39, 50]), "not a finite number"),
    ] {
        let err = ask(&mut c, bbox.clone()).unwrap_err();
        assert!(
            err.contains(why) && err.contains("candidate 1"),
            "{bbox}: {err}"
        );
    }
    let tiny = dir.path().join("tiny.png");
    image::RgbImage::new(1, 1).save(&tiny).unwrap();
    let candidates = json!([{"id": "a", "label": "OK", "bbox": [10, 10, 50, 50]}]);
    for args in [
        json!({"instruction": "Click OK", "candidates": candidates, "image_path": tiny}),
        json!({"instruction": "Click OK", "image_path": tiny}),
    ] {
        let tool = if args["candidates"].is_null() {
            "cu_locate"
        } else {
            "cu_decide"
        };
        let err = c.try_call(tool, args).unwrap_err();
        assert!(err.contains("1x1 pixels"), "{tool}: {err}");
    }
    let err = c
        .try_call(
            "cu_decide",
            json!({"instruction": "Click OK", "candidates": candidates,
                   "image_base64": "aGVsbG8="}),
        )
        .unwrap_err();
    assert!(err.contains("decode"), "{err}");
    // Still serving after all of these.
    let out = ask(&mut c, json!([100, 100, 200, 200])).unwrap();
    assert_eq!(out["choice"]["id"], "a");
    c.finish();
}

#[test]
fn local_trace_learning() {
    use sicu_core::types::BenchmarkId;

    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("model");
    let state = dir.path().join("state");
    let data = dir.path().join("benchmarks");
    sicu_testkit::write_checkpoint(&model, 5).unwrap();
    for id in BenchmarkId::ALL {
        let root = data.join(id.slug());
        std::fs::create_dir_all(&root).unwrap();
        image::RgbImage::from_pixel(320, 200, image::Rgb([160, 180, 200]))
            .save(root.join("screen.png"))
            .unwrap();
        let manifest = sicu_bench::loader::default_manifest(id, 42);
        std::fs::write(
            root.join("manifest.json"),
            serde_json::to_vec(&manifest).unwrap(),
        )
        .unwrap();
        let rows = ["Find the calendar", "Find the address book"]
            .into_iter()
            .enumerate()
            .map(|(i, instruction)| {
                json!({
                "sample_id": format!("val-{i}"),
                "benchmark": id,
                "instruction": instruction,
                "state_context": "The office",
                "image_path": "screen.png",
                "dataset_split": "val",
                "candidates": [
                    {"id":"a", "label":"Calendar", "bbox":{"x1":0.0,"y1":0.0,"x2":0.2,"y2":0.2}},
                    {"id":"b", "label":"Address book", "bbox":{"x1":0.5,"y1":0.5,"x2":0.8,"y2":0.8}}
                ],
                "ground_truth_index": i
            }).to_string()
            })
            .collect::<Vec<_>>()
            .join("\n");
        std::fs::write(root.join("samples.jsonl"), rows).unwrap();
    }

    let driver = json!([env!("CARGO_BIN_EXE_sicu-sim-driver")]).to_string();
    // Seed the inputs at the persisted-log seam. task_safety covers their creation from a
    // verified observation and click; this test exercises the vision encoder and activation gate.
    use base64::Engine as _;
    let mut png = std::io::Cursor::new(Vec::new());
    image::RgbImage::from_pixel(96, 60, image::Rgb([160u8, 180, 200]))
        .write_to(&mut png, image::ImageFormat::Png)
        .unwrap();
    let png = base64::engine::general_purpose::STANDARD.encode(png.into_inner());
    let row = |instruction: &str| {
        json!({
            "at_utc": chrono::Utc::now(), "source": "cu_run_task",
            "instruction": instruction, "state": "The office", "choice": "Calendar",
            "local": true, "candidates": 2, "options": ["Calendar", "Address book"],
            "verified_click": {"option_index": 0, "driver": "external"},
            "visual": {"png_base64": png,
                       "boxes": [[0, 0, 200, 200], [500, 500, 800, 800]]}
        })
    };
    let trace_path = state.join("traces.jsonl");
    std::fs::create_dir(&state).unwrap();
    let mut legacy = row("Legacy without image");
    legacy.as_object_mut().unwrap().remove("visual");
    let mut duplicate = row("Show today");
    duplicate["options"].as_array_mut().unwrap().reverse();
    duplicate["visual"]["boxes"]
        .as_array_mut()
        .unwrap()
        .reverse();
    duplicate["verified_click"]["option_index"] = json!(1);
    let mut expired = row("Expired instruction");
    expired["at_utc"] = json!("2000-01-01T00:00:00Z");
    let rows = [
        expired,
        row("Show today"),
        row("Show the week"),
        legacy,
        duplicate,
    ];
    std::fs::write(
        &trace_path,
        rows.iter()
            .map(Value::to_string)
            .collect::<Vec<_>>()
            .join("\n")
            + "\n",
    )
    .unwrap();

    let args = [
        "--model-dir",
        model.to_str().unwrap(),
        "--data-root",
        data.to_str().unwrap(),
        "--device",
        "cpu",
    ];
    let mut c = Client::start(&state, &args);
    let cfg = json!({"local":true,"min_examples":1,"benchmarks":"screenspot-v2,omniact",
                     "vision":false,"epochs":1,"memory_budget_gb":8,"activate":true});
    assert_eq!(
        c.call("tune_status", json!({}))["pending_local_examples"],
        2
    );
    assert_eq!(
        c.call("tune_run", json!({"local":true}))["status"],
        "insufficient_examples"
    );
    let mut other = Client::start(&state, &args);
    let (first, second) = std::thread::scope(|scope| {
        let cfg2 = cfg.clone();
        let concurrent = scope.spawn(move || {
            let result = other.call("tune_run", cfg2);
            other.finish();
            result
        });
        (c.call("tune_run", cfg.clone()), concurrent.join().unwrap())
    });
    let (result, skipped) = if first["status"] == "insufficient_examples" {
        (second, first)
    } else {
        (first, second)
    };
    assert_eq!(skipped["pending"], 0, "{skipped}");
    eprintln!(
        "local training: {} examples, {} steps, val {}, holdout {} → {}, swapped {} → {}, {} changed tensors, {}",
        result["trained_examples"], result["finetune"]["steps"], result["val_overall_pct"],
        result["steps"][0]["holdout_before_pct"], result["steps"][0]["holdout_after_pct"],
        result["steps"][0]["shortcut"]["baseline_pct"], result["steps"][0]["shortcut"]["candidate_pct"],
        result["steps"][0]["tensor_deltas"].as_array().map_or(0, Vec::len), result["status"]
    );
    assert_eq!(result["trained_examples"], 2, "{result}");
    assert!(result["finetune"]["steps"].as_u64().unwrap() > 0);
    assert_eq!(result["status"], "rejected", "{result}");
    assert!(
        !result["steps"][0]["tensor_deltas"]
            .as_array()
            .unwrap()
            .is_empty(),
        "{result}"
    );
    assert!(
        result["steps"][0]["holdout_after_pct"].is_number(),
        "{result}"
    );
    assert!(result["steps"][0]["shortcut"].is_object(), "{result}");
    let status = c.call("tune_status", json!({}));
    assert_eq!(status["active"], "base");
    assert_eq!(status["checkpoints"], json!([]));
    c.finish();

    let mut c = Client::start(&state, &args);
    assert_eq!(c.call("tune_run", cfg.clone())["pending"], 0);
    assert_eq!(
        c.call("tune_status", json!({}))["last_local_run"]["status"],
        "rejected"
    );
    let mut failed = Client::start(&state, &["--demo", "--driver-cmd", &driver]);
    let outcome = failed.call(
        "cu_run_task",
        json!({"goal":"Open", "steps":[
            {"instruction":"Open settings", "expect":"A screen that never appears"}
        ]}),
    );
    assert_eq!(outcome["reason"], "expectation_failed", "{outcome}");
    failed.finish();
    assert_eq!(c.call("tune_run", cfg.clone())["pending"], 0);
    c.finish();

    // Automatic collection also excludes a simulated driver across the subprocess boundary.
    let mut args = args.to_vec();
    args.extend(["--driver-cmd", &driver, "--local-tune-auto", "1"]);
    let mut c = Client::start(&state, &args);
    assert_eq!(
        c.call("tune_status", json!({}))["local_tune_auto_min_examples"],
        1
    );
    c.call("cu_trace_purge", json!({"all":true}));
    assert!(!trace_path.exists());
    let outcome = c.call(
        "cu_run_task",
        json!({"goal":"Open", "steps":[
            {"instruction":"Open settings", "expect":"Choose a category"}
        ]}),
    );
    assert!(outcome["local_tune"].is_null(), "{outcome}");
    assert_eq!(c.call("tune_run", cfg)["status"], "insufficient_examples");
    c.finish();
}

#[test]
fn locate_experimental_budgets_are_diagnostic_only() {
    let dir = tempfile::tempdir().unwrap();
    let shot = dir.path().join("screen.png");
    write_screen(
        &shot,
        400,
        300,
        &[[20, 20, 80, 50], [230, 210, 280, 230], [30, 180, 80, 200]],
    );
    let mut c = Client::start(&dir.path().join("demo"), &["--demo"]);
    let args = json!({"image_path":shot,"instruction":"Click OK","proposal_strategy":"tile","proposal_budget":2});
    let out = c.call("cu_locate", args.clone());
    assert_eq!(out["proposals"], 2);
    assert_eq!(out["act"], false);
    assert_eq!(out["diagnostic"], true);
    let mut bad = args;
    bad["proposal_budget"] = json!(49);
    assert!(c.try_call("cu_locate", bad).is_err());
    c.finish();
}

#[cfg(unix)]
struct CoordinateFixture {
    dir: tempfile::TempDir,
    command: String,
}

#[cfg(unix)]
impl CoordinateFixture {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let script = dir.path().join("driver.py");
        let shot = dir.path().join("capture.png");
        write_screen(&shot, 400, 300, &[[40, 40, 120, 80], [200, 150, 300, 200]]);
        std::fs::write(&script, r#"
import json, pathlib, sys, time
root = pathlib.Path(sys.argv[1])
log, mode = root / "actions", root / "mode"
state = "Ready"
reads_in_mode = 0
previous_mode = None
regions = [
    {"id": "", "label": "Canvas", "bbox": [100, 100, 350, 350]},
    {"id": "", "label": "Editor", "role": "textbox", "bbox": [450, 100, 850, 350]},
    {"id": "", "label": "Panel", "bbox": [100, 500, 350, 850]},
    {"id": "", "label": "Tray", "bbox": [450, 500, 850, 850]}
]
for line in sys.stdin:
    request = json.loads(line)
    variant = mode.read_text()
    if variant != previous_mode:
        reads_in_mode = 0
        previous_mode = variant
    op = request["op"]
    result = {"ok": True}
    if op == "observe_coordinates":
        reads_in_mode += 1
        if variant == "capture_denied":
            result = {"ok": False, "refused": True, "error": "permission_denied"}
        else:
            result["observation"] = {
                "simulated": True, "state": state, "elements": regions,
                "sensitive": variant == "sensitive",
                "surface_id": "changed" if variant == "switch" or (variant == "mid_switch" and reads_in_mode == 2) else "fixture",
                "capture_bounds": [-200, 40, 400, 300],
            }
            if variant != "missing_image":
                result["observation"]["image_path"] = str(root / "capture.png")
    elif op == "act_at":
        if variant == "denied":
            result["result"] = "permission_denied"
        elif variant == "unsupported":
            result["result"] = "unsupported"
        else:
            action = request["action"]
            assert action["surface_id"] == "fixture"
            assert action["bounds"] == [-200, 40, 400, 300]
            kind = action["input"]["type"]
            # Only metadata goes to the fixture log. Coordinates are used without element IDs.
            point = action["point"]
            expected = {"drag": [225, 225], "scroll": [225, 675], "type": [650, 225], "press_key": [650, 225]}
            assert point == expected.get(kind, [225, 225])
            assert "target" not in action
            if kind == "drag":
                assert action["input"]["destination"] == [650, 675]
            if kind == "scroll":
                assert action["input"]["direction"] == "down" and action["input"]["amount"] == 0.5
            if variant == "focus":
                state = "Focus click only"
                with log.open("a") as file:
                    file.write("focus_click\n")
                result["result"] = "partial_focus_failed"
            else:
                with log.open("a") as file:
                    file.write(kind + "\n")
                if variant == "slow":
                    time.sleep(0.3)
                    with log.open("a") as file:
                        file.write("released\n")
                state = "Changed by " + kind
                result["result"] = "executed"
    else:
        result = {"ok": False, "error": "unknown op"}
    print(json.dumps(result), flush=True)
"#).unwrap();
        std::fs::write(dir.path().join("actions"), "").unwrap();
        let command = json!(["python3", script, dir.path()]).to_string();
        Self { dir, command }
    }

    fn mode(&self, mode: &str) {
        std::fs::write(self.dir.path().join("mode"), mode).unwrap();
    }

    fn actions(&self) -> String {
        std::fs::read_to_string(self.dir.path().join("actions")).unwrap()
    }

    fn client(&self) -> Client {
        self.mode("normal");
        Client::start(
            &self.dir.path().join("state"),
            &["--demo", "--driver-cmd", &self.command],
        )
    }
}

#[cfg(unix)]
fn capture(client: &mut Client) -> Value {
    let capture = client.call("cu_capture", json!({}));
    assert!(capture["image_base64"].is_string(), "{capture}");
    capture["capture_id"].clone()
}

#[cfg(unix)]
fn coordinate_plan(
    id: Value,
    target: Value,
    instruction: &str,
    action: Value,
    expect: &str,
) -> Value {
    json!({"goal":"Fixture", "steps":[{"instruction":instruction, "capture_id":id,
        "target":target, "action":action, "expect":expect}]})
}

#[cfg(unix)]
#[test]
fn coordinate_actions_verify_through_public_mcp_without_weights() {
    let fixture = CoordinateFixture::new();
    let mut client = fixture.client();
    for (instruction, target, action) in [
        (
            "Canvas",
            json!({"bbox":[100,100,350,350]}),
            json!({"type":"click"}),
        ),
        (
            "Canvas",
            json!({"point":[225,225]}),
            json!({"type":"double_click"}),
        ),
        (
            "Canvas",
            json!({"point":[225,225]}),
            json!({"type":"right_click"}),
        ),
        (
            "Editor",
            json!({"point":[650,225]}),
            json!({"type":"type","text":"WCD85-PRIVATE-INPUT"}),
        ),
        (
            "Editor",
            json!({"point":[650,225]}),
            json!({"type":"press_key","key":"cmd+a"}),
        ),
        (
            "Panel",
            json!({"point":[225,675]}),
            json!({"type":"scroll","direction":"down","amount":0.5}),
        ),
        (
            "Canvas",
            json!({"point":[225,225]}),
            json!({"type":"drag","to":{
                "instruction":"Tray", "target":{"point":[650,675]}
            }}),
        ),
    ] {
        let kind = action["type"].as_str().unwrap().to_owned();
        let plan = coordinate_plan(
            capture(&mut client),
            target,
            instruction,
            action,
            &format!("Changed by {kind}"),
        );
        let result = client.call("cu_run_task", plan.clone());
        assert_eq!(result["status"], "completed", "{result}");
        assert_eq!(result["executed"][0]["action"], kind);
        assert_eq!(result["steps"][0]["verification"], "matched");
        assert!(!result.to_string().contains("WCD85-PRIVATE-INPUT"));
        let replay = client.call("cu_run_task", plan);
        assert_eq!(replay["reason"], "stale_capture", "{replay}");
    }
    assert_eq!(
        fixture.actions(),
        "click\ndouble_click\nright_click\ntype\npress_key\nscroll\ndrag\n"
    );
    assert!(!fixture.dir.path().join("state/traces.jsonl").exists());
    let plan = coordinate_plan(
        capture(&mut client),
        json!({"point":[225,225]}),
        "Canvas",
        json!({"type":"click"}),
        "Wrong result",
    );
    let failure = client.call("cu_run_task", plan);
    assert_eq!(failure["reason"], "expectation_failed", "{failure}");
    assert_eq!(failure["steps"][0]["execution"], "executed");
    assert_eq!(failure["steps"][0]["verification"], "failed");
    assert_eq!(failure["next_step"], 1);
    client.finish();
}

#[cfg(unix)]
#[test]
fn coordinate_actions_withhold_input_and_report_partial_focus() {
    let fixture = CoordinateFixture::new();
    let mut client = fixture.client();
    for (mode, instruction, target, reason) in [
        (
            "switch",
            "Canvas",
            json!({"point":[225,225]}),
            "screen_changed",
        ),
        (
            "mid_switch",
            "Canvas",
            json!({"point":[225,225]}),
            "screen_changed",
        ),
        (
            "normal",
            "Unrelated",
            json!({"point":[225,225]}),
            "low_confidence",
        ),
        (
            "normal",
            "Canvas",
            json!({"point":[225,225],"act":false}),
            "act_false",
        ),
        (
            "normal",
            "Canvas",
            json!({"point":[1001,225]}),
            "invalid_coordinate",
        ),
        (
            "denied",
            "Canvas",
            json!({"point":[225,225]}),
            "permission_denied",
        ),
        (
            "capture_denied",
            "Canvas",
            json!({"point":[225,225]}),
            "permission_denied",
        ),
        (
            "unsupported",
            "Canvas",
            json!({"point":[225,225]}),
            "unsupported",
        ),
        (
            "missing_image",
            "Canvas",
            json!({"point":[225,225]}),
            "image_unavailable",
        ),
        (
            "sensitive",
            "Canvas",
            json!({"point":[225,225]}),
            "sensitive_screen",
        ),
    ] {
        fixture.mode("normal");
        let plan = coordinate_plan(
            capture(&mut client),
            target,
            instruction,
            json!({"type":"click"}),
            "Changed",
        );
        fixture.mode(mode);
        let result = client.call("cu_run_task", plan);
        assert_eq!(result["reason"], reason, "{result}");
        assert_eq!(result["steps"][0]["execution"], "withheld");
    }
    assert!(fixture.actions().is_empty());

    fixture.mode("normal");
    let plan = coordinate_plan(
        capture(&mut client),
        json!({"point":[650,225]}),
        "Editor",
        json!({"type":"type","text":"Do not send"}),
        "Changed",
    );
    fixture.mode("focus");
    let result = client.call("cu_run_task", plan.clone());
    assert_eq!(result["reason"], "focus_failed", "{result}");
    assert_eq!(result["steps"][0]["execution"], "partial");
    assert_eq!(result["steps"][0]["verification"], "unverified");
    assert_eq!(result["next_step"], 1);
    assert_eq!(client.call("cu_run_task", plan)["reason"], "stale_capture");
    assert_eq!(fixture.actions(), "focus_click\n");
    client.finish();
}

#[cfg(unix)]
#[test]
fn coordinate_cancellation_finishes_the_gesture_and_never_replays_it() {
    let fixture = CoordinateFixture::new();
    let mut client = fixture.client();
    let plan = coordinate_plan(
        capture(&mut client),
        json!({"point":[225,225]}),
        "Canvas",
        json!({"type":"drag","to":{"instruction":"Tray","target":{"point":[650,675]}}}),
        "Changed",
    );
    fixture.mode("slow");
    client.send(
        &json!({"jsonrpc":"2.0","id":"drag","method":"tools/call","params":{
        "name":"cu_run_task","arguments":plan}})
        .to_string(),
    );
    let start = std::time::Instant::now();
    while fixture.actions().is_empty() {
        assert!(start.elapsed().as_secs() < 10);
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    client.send(
        &json!({"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":"drag"}})
            .to_string(),
    );
    assert_eq!(client.call("cu_run_task", plan)["reason"], "stale_capture");
    assert_eq!(fixture.actions(), "drag\nreleased\n");
    client.finish();
}

#[test]
fn locate_with_a_screen_bbox_checkpoint_returns_a_diagnostic_click() {
    use sicu_engine::{screen_bbox::ScreenBbox, DeviceChoice};

    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("model");
    sicu_testkit::write_checkpoint(&model, 5).unwrap();
    let shot = dir.path().join("screen.png");
    write_screen(&shot, 400, 300, &[[40, 40, 120, 80], [200, 150, 300, 200]]);
    let stem = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../artifacts/screen-bbox-v1/stem.safetensors");
    let bbox = dir.path().join("bbox.safetensors");
    let device = DeviceChoice::Cpu.select().unwrap().device;
    ScreenBbox::initialize(&stem, &device)
        .unwrap()
        .save(&bbox)
        .unwrap();
    let mut c = Client::start(
        &dir.path().join("state"),
        &[
            "--model-dir",
            model.to_str().unwrap(),
            "--device",
            "auto",
            "--screen-bbox-checkpoint",
            bbox.to_str().unwrap(),
        ],
    );
    let out = c.call(
        "cu_locate",
        json!({
            "image_path": shot, "instruction": "Click Save", "proposal_strategy": "bbox"
        }),
    );
    check_point(&out);
    assert_eq!(out["act"], false);
    assert_eq!(out["proposal_source"], "screen_bbox_v1");
    assert!(out["detector_confidence"].is_number());
    assert!(out["procedure"]
        .as_str()
        .unwrap()
        .contains(&sicu_engine::sha256_file(&bbox).unwrap()));
    c.finish();
}

#[cfg(unix)]
#[test]
fn target_and_observe_switch_apps_invalidate_captures_and_redact_screens() {
    let dir = tempfile::tempdir().unwrap();
    // Without an external driver: no_driver, while simulated cu_observe works.
    let mut no_drv = Client::start(&dir.path().join("nodrv"), &["--demo"]);
    let list = no_drv.request("tools/list", json!({}));
    let tools = list["result"]["tools"].as_array().unwrap();
    let find_tool = |name: &str| tools.iter().find(|t| t["name"] == name).unwrap();
    assert_eq!(find_tool("cu_observe")["annotations"]["readOnlyHint"], true);
    assert_eq!(find_tool("cu_target")["annotations"]["readOnlyHint"], false);

    assert_eq!(
        no_drv.call("cu_target", json!({"app": "Notes"}))["reason"],
        "no_driver"
    );
    assert!(no_drv.try_call("cu_target", json!({"app": "   "})).is_err());
    assert!(no_drv
        .try_call("cu_target", json!({"app": "Bad\nApp"}))
        .is_err());
    assert!(no_drv
        .try_call("cu_target", json!({"app": "a".repeat(257)}))
        .is_err());
    assert_eq!(no_drv.call("cu_observe", json!({}))["reason"], "no_driver");
    let sim = no_drv.call("cu_observe", json!({"simulated": true}));
    assert_eq!(sim["sensitive"], false);
    assert!(!sim["elements"].as_array().unwrap().is_empty());
    no_drv.finish();

    let shot = dir.path().join("capture.png");
    write_screen(&shot, 400, 300, &[[40, 40, 120, 80]]);
    let script = dir.path().join("multi_app_driver.py");
    std::fs::write(
        &script,
        r#"
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
app = "Finder"
for line in sys.stdin:
    req = json.loads(line)
    op = req["op"]
    if op == "target":
        if req["app"] == "CrashApp":
            sys.exit(1)
        app = req["app"]
        print(json.dumps({"ok": True}), flush=True)
    elif op == "observe_coordinates":
        print(json.dumps({
            "ok": True,
            "observation": {
                "simulated": True,
                "app": app,
                "state": f"{app} ready",
                "surface_id": f"surf-{app}",
                "capture_bounds": [0, 0, 400, 300],
                "image_path": str(root / "capture.png"),
                "elements": [{"id": "c1", "label": "Canvas", "bbox": [50, 50, 500, 500]}]
            }
        }), flush=True)
    elif op == "observe":
        if app == "Vault":
            obs = {
                "app": "Vault",
                "window": "Login",
                "state": "Enter your password",
                "elements": [{"id": "p", "label": "Master password", "role": "password", "value": "topsecret"}]
            }
        else:
            obs = {
                "app": app,
                "window": f"{app} - user@example.com",
                "state": f"Viewing {app} for user@example.com",
                "dialog": "Token np" + "m_1234567890abcdef123456",
                "elements": [{
                    "id": "e1",
                    "label": "Mail user@example.com",
                    "role": "textbox",
                    "bbox": [10, 20, 200, 60],
                    "enabled": True,
                    "checked": False,
                    "value": "RAW_FIELD_VALUE_MUST_NOT_APPEAR",
                    "help": "RAW_HELP_TEXT"
                }]
            }
        print(json.dumps({"ok": True, "observation": obs}), flush=True)
    elif op == "act_at":
        print(json.dumps({"ok": True, "result": "executed"}), flush=True)
    else:
        print(json.dumps({"ok": False, "error": "unknown op"}), flush=True)
"#,
    )
    .unwrap();
    let command = json!(["python3", script, dir.path()]).to_string();
    let mut c = Client::start(
        &dir.path().join("state"),
        &["--demo", "--driver-cmd", &command],
    );
    let old_cap = capture(&mut c);
    let switched = c.call("cu_target", json!({"app": "Notes"}));
    assert_eq!(switched, json!({"ok": true, "app": "Notes"}));

    // Old capture lease from Finder must be invalidated immediately on cu_target.
    let stale = c.call(
        "cu_run_task",
        coordinate_plan(
            old_cap,
            json!({"point": [200, 200]}),
            "Canvas",
            json!({"type": "click"}),
            "Changed",
        ),
    );
    assert_eq!(stale["reason"], "stale_capture", "{stale}");

    // Normal screen: field values stripped and PII/secrets masked.
    let obs = c.call("cu_observe", json!({}));
    assert_eq!(obs["sensitive"], false);
    assert_eq!(obs["app"], "Notes");
    assert!(!obs.to_string().contains("user@example.com"), "{obs}");
    assert!(!obs.to_string().contains("1234567890abcdef"), "{obs}");
    assert!(!obs.to_string().contains("RAW_FIELD_VALUE_MUST_NOT_APPEAR"));
    assert!(obs["elements"][0].get("value").is_none());
    assert_eq!(obs["elements"][0]["id"], "e1");
    assert_eq!(obs["elements"][0]["enabled"], true);

    // Sensitive screen: hides all text and elements.
    assert_eq!(c.call("cu_target", json!({"app": "Vault"}))["ok"], true);
    let priv_obs = c.call("cu_observe", json!({}));
    assert_eq!(
        priv_obs,
        json!({"sensitive": true, "reason": "sensitive_screen", "elements": []})
    );

    // Driver crash on cu_target clears self.driver so the next call spawns a fresh driver.
    let crash = c.call("cu_target", json!({"app": "CrashApp"}));
    assert_eq!(crash["ok"], false);
    let recovered = c.call("cu_observe", json!({}));
    assert_eq!(recovered["app"], "Finder", "{recovered}");
    c.finish();
}

#[cfg(unix)]
#[test]
fn mixed_element_and_coordinate_task_runs_in_sequence_and_keeps_coordinate_inputs_private() {
    let dir = tempfile::tempdir().unwrap();
    let shot = dir.path().join("capture.png");
    write_screen(&shot, 400, 300, &[[40, 40, 120, 80], [200, 150, 300, 200]]);
    let script = dir.path().join("mixed_driver.py");
    std::fs::write(
        &script,
        r#"
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
log = root / "events"
stage = 0
for line in sys.stdin:
    req = json.loads(line)
    op = req["op"]
    if op == "observe_coordinates":
        print(json.dumps({
            "ok": True,
            "observation": {
                "simulated": True,
                "state": f"Stage {stage}",
                "surface_id": "mixed-win",
                "capture_bounds": [0, 0, 400, 300],
                "image_path": str(root / "capture.png"),
                "elements": [
                    {"id": "ed", "label": "Title box", "role": "textbox", "bbox": [100, 100, 400, 300]},
                    {"id": "btn", "label": "Next tab", "role": "button", "bbox": [500, 100, 800, 300]}
                ]
            }
        }), flush=True)
    elif op == "act_at":
        kind = req["action"]["input"]["type"]
        with log.open("a") as f:
            f.write(f"coord:{kind}\n")
        stage += 1
        print(json.dumps({"ok": True, "result": "executed"}), flush=True)
    elif op == "observe":
        print(json.dumps({
            "ok": True,
            "observation": {
                "simulated": True,
                "state": f"Stage {stage}",
                "elements": [
                    {"id": "btn", "label": "Next tab", "role": "button", "bbox": [500, 100, 800, 300]}
                ]
            }
        }), flush=True)
    elif op == "act":
        target = req["action"]["target"]
        with log.open("a") as f:
            f.write(f"elem:{target}\n")
        stage += 1
        print(json.dumps({"ok": True}), flush=True)
    else:
        print(json.dumps({"ok": False, "error": "unknown op"}), flush=True)
"#,
    )
    .unwrap();
    std::fs::write(dir.path().join("events"), "").unwrap();
    let state_path = dir.path().join("state");
    let command = json!(["python3", script, dir.path()]).to_string();
    let mut c = Client::start(&state_path, &["--demo", "--driver-cmd", &command]);

    // 1) Coordinate step (with capture_id + private typed text) followed by Element step.
    let cap_id = capture(&mut c);
    let plan = json!({
        "goal": "Type title and advance tab",
        "steps": [
            {
                "instruction": "Title box",
                "capture_id": cap_id,
                "target": {"point": [250, 200]},
                "action": {"type": "type", "text": "WCD97-COORD-SECRET"},
                "expect": "Stage 1"
            },
            {
                "instruction": "Next tab",
                "expect": "Stage 2"
            }
        ]
    });
    let out = c.call("cu_run_task", plan);
    assert_eq!(out["status"], "completed", "{out}");
    assert_eq!(out["next_step"], 2);
    assert_eq!(out["executed"].as_array().unwrap().len(), 2);
    assert_eq!(
        std::fs::read_to_string(dir.path().join("events")).unwrap(),
        "coord:type\nelem:btn\n"
    );
    let traces = std::fs::read_to_string(state_path.join("traces.jsonl")).unwrap();
    assert!(!traces.contains("WCD97-COORD-SECRET"), "{traces}");
    assert!(!traces.contains("png_base64"), "{traces}");

    // 2) Element step running first must clear any active coordinate_capture lease so a following
    //    coordinate step cannot reuse a pre-element capture_id.
    let stale_id = capture(&mut c);
    let plan2 = json!({
        "goal": "Element then stale coordinate",
        "steps": [
            {"instruction": "Next tab", "expect": "Stage 3"},
            {
                "instruction": "Title box",
                "capture_id": stale_id,
                "target": {"point": [250, 200]},
                "action": {"type": "click"},
                "expect": "Stage 4"
            }
        ]
    });
    let out2 = c.call("cu_run_task", plan2);
    assert_eq!(out2["status"], "handed_back", "{out2}");
    assert_eq!(out2["reason"], "stale_capture", "{out2}");
    assert_eq!(out2["next_step"], 1, "{out2}");
    c.finish();
}
