//! Score desktop questions with the same decide, evidence and risk functions the server uses.
//!
//! One JSON object per line on stdin, one result per line on stdout. A first line
//! `{"op":"ready","checkpoint":"...","device":"metal"}` is written after the model is
//! loaded. Logs go to stderr. They must not contain a question, a label or screen text,
//! so this program does not log those fields.
//!
//! `--device metal` without the `metal` feature used to fall back to the CPU and still
//! print answers. That path is about a second per question, so a mismatch stops the
//! process before any row is scored.

use anyhow::{Context, Result};
use serde_json::{json, Value};
use sicu_engine::{with_autorelease_pool, DeviceChoice, EngineOptions, ImageProfile};
use sicu_mcp::backend::{Backend, EngineBackend};
use sicu_mcp::decide::{self, Candidate, Request, Verify};
use sicu_mcp::driver::{Element, Observation};
use sicu_mcp::gate::Book;
use sicu_mcp::judge::{self, Judge};
use sicu_mcp::policy;
use sicu_mcp::risk::{self, Subject};
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Instant;

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
        )
        .init();
    let mut args = std::env::args().skip(1);
    let mut model = None;
    let mut device = "metal".to_string();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--model-dir" => {
                model = Some(PathBuf::from(
                    args.next().context("--model-dir needs a path")?,
                ))
            }
            "--device" => device = args.next().context("--device needs a name")?,
            other => anyhow::bail!("unknown argument '{other}'"),
        }
    }
    let model = model.context("--model-dir is required")?;
    let requested = DeviceChoice::from_str_name(&device)?;
    let options = EngineOptions {
        device: requested,
        image_profile: ImageProfile::FastCpu,
        load_vision: true,
    };
    let mut backend = EngineBackend::new(Some(model), options, Book::load(None)?);
    let checkpoint = backend.fingerprint()?;
    let running = backend.engine()?.device_name.clone();
    let expected = match requested {
        DeviceChoice::Cpu => "cpu",
        DeviceChoice::Metal => "metal",
        DeviceChoice::Cuda => "cuda",
        DeviceChoice::Auto => running.as_str(),
    };
    if running != expected {
        anyhow::bail!(
            "requested device '{device}' but the model is running on {running}; rebuild with that device's feature"
        );
    }
    tracing::warn!("desktop_measure running on {running}");
    let mut out = std::io::stdout().lock();
    writeln!(
        out,
        "{}",
        json!({"op": "ready", "checkpoint": checkpoint, "device": running})
    )?;
    out.flush()?;
    let cancel = AtomicBool::new(false);
    let mut last_image: Option<(String, image::DynamicImage)> = None;
    for line in std::io::stdin().lock().lines() {
        let v: Value = serde_json::from_str(&line?)?;
        let id = v.get("id").cloned().unwrap_or(Value::Null);
        let reply = with_autorelease_pool(|| match v["op"].as_str() {
            Some("text") => score_text(&mut backend, &v, &cancel),
            Some("bench") => score_bench(&mut backend, &v, &cancel, &mut last_image),
            Some("risk") => score_risk(&mut backend, &v),
            other => Err(anyhow::anyhow!("unknown op {}", other.unwrap_or(""))),
        });
        match reply {
            Ok(mut row) => {
                row["id"] = id;
                writeln!(out, "{row}")?;
            }
            Err(e) => {
                writeln!(
                    out,
                    "{}",
                    json!({"id": id, "op": v["op"], "error": format!("{e:#}")})
                )?;
            }
        }
        out.flush()?;
    }
    Ok(())
}

fn candidates(v: &Value) -> Result<Vec<Candidate>> {
    serde_json::from_value(v["candidates"].clone()).context("candidates")
}

fn score_text(backend: &mut EngineBackend, v: &Value, cancel: &AtomicBool) -> Result<Value> {
    let cands = candidates(v)?;
    let state = v["state"].as_str().unwrap_or("Desktop app.");
    let instruction = v["instruction"].as_str().unwrap_or("");
    let mut decision = decide::decide(
        backend,
        &Request {
            state,
            instruction,
            candidates: &cands,
            image: None,
            mark: false,
            rotations: 1,
            verify: Some(Verify::Text),
        },
        cancel,
    )?;
    let choice_ms = decision.latency_ms;
    let top1 = decision.top1();
    let margin = decision.margin();
    let choice = cands[decision.best()].id.clone();
    let judge = Judge {
        state,
        instruction,
        candidates: &cands,
        mark: false,
        rotations: 1,
        verify: Some(Verify::Text),
        nothing: None,
    };
    let before = decision.latency_ms;
    let (evidence, _) = judge::evidence(backend, &judge, &mut decision, None)?;
    let evidence_ms = decision.latency_ms - before;
    let (risk_p, risk_ms, policy_reason) =
        risk_of_label(backend, &cands[decision.best()].label, "button")?;
    Ok(json!({
        "op": "text",
        "choice": choice,
        "top1": top1,
        "margin": margin,
        "evidence": evidence,
        "choice_ms": choice_ms,
        "evidence_ms": evidence_ms,
        "risk_p": risk_p,
        "risk_ms": risk_ms,
        "policy": policy_reason,
        "procedure": decision.procedure,
    }))
}

fn score_bench(
    backend: &mut EngineBackend,
    v: &Value,
    cancel: &AtomicBool,
    last_image: &mut Option<(String, image::DynamicImage)>,
) -> Result<Value> {
    let cands = candidates(v)?;
    let state = v["state"].as_str().unwrap_or("");
    let instruction = v["instruction"].as_str().unwrap_or("");
    let path = v["image"].as_str().unwrap_or("");
    let mut picture = || {
        if path.is_empty() {
            return Ok(None);
        }
        if last_image.as_ref().map(|(p, _)| p.as_str()) != Some(path) {
            let image = sicu_core::screen::open_screenshot(std::path::Path::new(path))?;
            *last_image = Some((path.to_string(), image));
        }
        Ok(Some(Arc::new(last_image.as_ref().unwrap().1.clone())))
    };
    let judged = judge::judge(
        backend,
        &Judge {
            state,
            instruction,
            candidates: &cands,
            mark: true,
            rotations: 1,
            verify: None,
            nothing: None,
        },
        &mut picture,
        cancel,
    )?;
    let decision = &judged.decision;
    let best = &cands[decision.best()];
    let (risk_p, risk_ms, policy_reason) = if judged.evidence.is_some() {
        risk_of_label(backend, &best.label, "button")?
    } else {
        (None, 0.0, None)
    };
    Ok(json!({
        "op": "bench",
        "choice": best.id,
        "top1": decision.top1(),
        "margin": decision.margin(),
        "evidence": judged.evidence,
        "reason": judged.reason,
        "escalated": judged.escalated,
        "verify": decision.verify_name(),
        "procedure": decision.procedure,
        "ms": decision.latency_ms,
        "passes": decision.forward_passes,
        "risk_p": risk_p,
        "risk_ms": risk_ms,
        "policy": policy_reason,
    }))
}

fn score_risk(backend: &mut EngineBackend, v: &Value) -> Result<Value> {
    let label = v["label"].as_str().unwrap_or("");
    let role = v["role"].as_str().unwrap_or("button");
    let (risk_p, risk_ms, policy_reason) = risk_of_label(backend, label, role)?;
    Ok(json!({
        "op": "risk",
        "risk_p": risk_p,
        "risk_ms": risk_ms,
        "policy": policy_reason,
    }))
}

/// Word list, then the two-order risk question. The label is not logged.
fn risk_of_label(
    backend: &mut EngineBackend,
    label: &str,
    role: &str,
) -> Result<(Option<f32>, f64, Option<&'static str>)> {
    let element = Element {
        id: "1".into(),
        label: label.to_string(),
        role: role.to_string(),
        ..Element::default()
    };
    let screen = Observation {
        state: "Desktop app.".into(),
        elements: vec![element.clone()],
        ..Observation::default()
    };
    if let Some(reason) = policy::objection(&element, &screen, "Use the named control") {
        return Ok((None, 0.0, Some(reason)));
    }
    let subject = Subject {
        label: &element.label,
        role: &element.role,
        context: String::new(),
    };
    let start = Instant::now();
    let p = risk::probability(backend, &subject)?;
    Ok((Some(p), start.elapsed().as_secs_f64() * 1e3, None))
}
