//! Gate thresholds hold only for the procedure and checkpoint they were calibrated on: another
//! checkpoint (after tune_apply) or another procedure gets conservative thresholds and a warning in
//! cu_status, and tune_rollback brings the calibrated gate back.

use serde_json::{json, Value};
use sicu_engine::verify::{single_procedure, VerifySettings};
use sicu_engine::{DeviceChoice, EngineOptions, ImageProfile};
use sicu_mcp::backend::{Backend, EngineBackend};
use sicu_mcp::gate::{Book, CONSERVATIVE_MARGIN, CONSERVATIVE_TOP1, SCHEMA};
use sicu_mcp::state::StateDir;
use sicu_mcp::tools::Tools;
use std::sync::atomic::AtomicBool;

fn options() -> EngineOptions {
    EngineOptions {
        device: DeviceChoice::Cpu,
        image_profile: ImageProfile::FastCpu,
        load_vision: true,
    }
}

#[test]
fn gate_calibration_falls_back_after_tune_apply_and_returns_after_rollback() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("model");
    sicu_testkit::write_checkpoint(&model, 5).unwrap();
    let hash = sicu_engine::checkpoint_fingerprint(&model).unwrap();
    let verified = VerifySettings::SHORTLIST_V2.procedure(true, true, ImageProfile::FastCpu);
    let single = single_procedure(true, true, ImageProfile::FastCpu);
    let entry = |procedure: &str, top1: f64| {
        json!({"procedure": procedure, "checkpoint_sha256": hash, "min_top1": top1,
               "min_margin": 0.0, "calibrated_on": "val"})
    };
    let file = dir.path().join("gates.json");
    let book = json!({"schema": SCHEMA, "entries": [entry(&verified, 0.25), entry(&single, 0.3)]});
    std::fs::write(&file, book.to_string()).unwrap();

    let backend: Box<dyn Backend> = Box::new(EngineBackend::new(
        Some(model.clone()),
        options(),
        Book::load(Some(&file)).unwrap(),
    ));
    let state = StateDir::new(Some(dir.path().join("state"))).unwrap();
    let mut tools = Tools::new(
        backend,
        state,
        Some(model.clone()),
        dir.path().into(),
        Vec::new(),
    )
    .unwrap();
    let cancel = AtomicBool::new(false);
    let call = |tools: &mut Tools, name: &str, args: Value| {
        tools
            .call(name, &args, &cancel)
            .unwrap_or_else(|e| panic!("{name}: {e:#}"))
    };

    let status = call(&mut tools, "cu_status", json!({}));
    let gate = &status["gate"]["verified"];
    assert_eq!(gate["calibrated"], true, "{status}");
    assert_eq!(gate["min_probability"], 0.25);
    assert_eq!(gate["procedure"], verified.as_str());
    assert!(status["warning"].is_null(), "{status}");

    let shot = dir.path().join("shot.png");
    image::RgbImage::from_fn(320, 200, |x, y| {
        image::Rgb([(x % 256) as u8, (y % 256) as u8, 90])
    })
    .save(&shot)
    .unwrap();
    let question = json!({"instruction": "Open item 1", "image_path": shot, "state": "Files",
        "candidates": [{"id": "a", "label": "Item 1", "bbox": [100, 100, 300, 200]},
                       {"id": "b", "label": "Item 2", "bbox": [500, 500, 700, 600]}]});
    // Pin the procedure this calibration is about. With no verify, named elements are tried by
    // name first, which is a different procedure.
    let mut pinned = question.clone();
    pinned["verify"] = json!("shortlist");
    let out = call(&mut tools, "cu_decide", pinned);
    assert_eq!(
        (&out["verify"], &out["gate"]),
        (&json!("shortlist"), &json!("calibrated"))
    );
    // Rotations are another procedure: no calibration for it, so the conservative gate.
    let mut rotated = question.clone();
    rotated["rotations"] = json!(2);
    let out = call(&mut tools, "cu_decide", rotated);
    assert_eq!(
        (&out["verify"], &out["gate"]),
        (&json!("off"), &json!("conservative"))
    );

    // Another checkpoint is served: the calibration no longer applies.
    let recipe = json!({"schema_version": "wsp-edit-ir/1", "recipe_id": "warm",
        "base_model": "vllm-sr/d3.1-nano", "description": "", "agent_backend": "test",
        "ops": [{"op": "scale", "target_file": "model", "factor": 1.5,
                 "tensor": "language_model.norm.weight"}]});
    call(
        &mut tools,
        "tune_apply",
        json!({"recipe": recipe, "activate": true}),
    );
    let status = call(&mut tools, "cu_status", json!({}));
    let gate = &status["gate"]["verified"];
    assert_eq!(gate["calibrated"], false, "{status}");
    let shown = |key: &str| gate[key].as_f64().unwrap() as f32;
    assert_eq!(
        (shown("min_probability"), shown("min_margin")),
        (CONSERVATIVE_TOP1, CONSERVATIVE_MARGIN)
    );
    let warning = status["warning"].as_str().unwrap();
    assert!(
        warning.contains("not calibrated for this checkpoint"),
        "{warning}"
    );
    let out = call(&mut tools, "cu_decide", question.clone());
    assert_eq!(out["gate"], "conservative");

    // Back to the calibrated checkpoint.
    call(&mut tools, "tune_rollback", json!({}));
    let status = call(&mut tools, "cu_status", json!({}));
    assert_eq!(status["gate"]["verified"]["calibrated"], true, "{status}");
    assert!(status["warning"].is_null());
}

#[test]
fn gate_calibration_of_the_demo_and_unknown_files() {
    // A calibration file that is not one is refused at start, not silently ignored.
    let dir = tempfile::tempdir().unwrap();
    let bad = dir.path().join("bad.json");
    std::fs::write(&bad, "{\"schema\": \"x\", \"entries\": []}").unwrap();
    assert!(Book::load(Some(&bad)).is_err());
    let test_split = dir.path().join("test.json");
    let entry = json!({"schema": SCHEMA, "entries": [{"procedure": "p",
        "checkpoint_sha256": "h", "min_top1": 0.5, "min_margin": 0.1, "calibrated_on": "test"}]});
    std::fs::write(&test_split, entry.to_string()).unwrap();
    let err = Book::load(Some(&test_split)).unwrap_err();
    assert!(format!("{err:#}").contains("only val"), "{err:#}");
}
