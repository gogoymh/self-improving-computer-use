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
                      "top_k": 1000});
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
                          "candidates": candidates(2550)});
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
    let question =
        |i: usize| json!({"instruction": format!("Open {i}"), "candidates": candidates(5)});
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
    let out = c.call(
        "cu_choose_action",
        json!({"goal": "Open network", "elements": elements}),
    );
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
    assert_eq!(plan["chosen"], "full_finetune", "{plan}");
    assert!(plan["summary"].as_str().unwrap().contains("lora"), "{plan}");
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
    let body = "n=0\nwhile read line; do n=$((n+1)); case \"$line\" in *'\"act\"'*) echo x >> \"$1\"; \
        sleep 0.2; echo '{\"ok\":true}';; *) echo \"{\\\"ok\\\":true,\\\"observation\\\":{\\\"state\\\":\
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
        while acts() < before + 2 {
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
