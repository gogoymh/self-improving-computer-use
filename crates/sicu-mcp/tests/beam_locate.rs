//! Regression tests for the diagnostic `beam` proposal strategy in `cu_locate`.

use anyhow::Result;
use image::{DynamicImage, Rgb, RgbImage};
use serde_json::{json, Value};
use sicu_core::coords::NormalizedBBox;
use sicu_core::prompt::DecisionQuestion;
use sicu_mcp::backend::{Answer, Backend};
use sicu_mcp::decide::Verify;
use sicu_mcp::gate::Gate;
use sicu_mcp::locate::{beam_edge_proposals, edge_proposals, locate_with, LocateRequest, Strategy};
use sicu_mcp::state::StateDir;
use sicu_mcp::tools::Tools;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

/// Models an ambiguous stage-1 tile choice (`top1 = 0.45 < 0.65`) where tile 1 is a wrong guess
/// and tile 9 (2nd place, `0.40`) actually holds the target button in the bottom-right corner.
struct AmbiguousTileBackend {
    target_screen_center: [f32; 2],
}

impl Backend for AmbiguousTileBackend {
    fn codes(&mut self) -> Result<Vec<String>> {
        Ok((0..64).map(|i| format!("#{i}")).collect())
    }

    fn decide(&mut self, q: &DecisionQuestion, _image: Option<&DynamicImage>) -> Result<Answer> {
        let n = q.options.len();
        // Stage-1 3x3 region selection: region_1 gets ~0.45, region_9 gets ~0.40 (< 0.65).
        if n == 9 && q.options.iter().all(|(k, _)| k.starts_with("region_")) {
            let mut probs = vec![0.15 / 7.0; 9];
            probs[0] = 0.45; // Wrong 1st tile (top-left)
            probs[8] = 0.40; // Right 2nd tile (bottom-right)
            let logits = probs.iter().map(|p: &f32| p.ln()).collect();
            return Ok(Answer {
                probabilities: probs,
                logits,
                input_tokens: 20,
                latency_ms: 0.0,
            });
        }
        // Final proposal selection: pick the proposal closest to the bottom-right button.
        let mut best = 0usize;
        let mut best_dist = f32::MAX;
        for (i, (_, desc)) in q.options.iter().enumerate() {
            if let Some(raw) = desc
                .split("bbox [")
                .nth(1)
                .and_then(|s| s.split(']').next())
            {
                let nums: Vec<f32> = raw
                    .split(',')
                    .filter_map(|t| t.trim().parse::<f32>().ok())
                    .collect();
                if nums.len() == 4 {
                    let cx = (nums[0] + nums[2]) * 0.5;
                    let cy = (nums[1] + nums[3]) * 0.5;
                    let dist = (cx - self.target_screen_center[0]).powi(2)
                        + (cy - self.target_screen_center[1]).powi(2);
                    if dist < best_dist {
                        best_dist = dist;
                        best = i;
                    }
                }
            }
        }
        let logits: Vec<f32> = (0..n).map(|i| if i == best { 12.0 } else { 0.0 }).collect();
        let (probabilities, _) = sicu_engine::verify::softmax_and_argmax(&logits);
        Ok(Answer {
            probabilities,
            logits,
            input_tokens: 20,
            latency_ms: 0.0,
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
}

fn flat_screen_with_buttons(
    w: u32,
    h: u32,
    bg: [u8; 3],
    buttons: &[([u32; 4], [u8; 3])],
) -> DynamicImage {
    let mut img = RgbImage::from_pixel(w, h, Rgb(bg));
    for &([x1, y1, x2, y2], color) in buttons {
        for y in y1..y2 {
            for x in x1..x2 {
                img.put_pixel(x, y, Rgb(color));
            }
        }
    }
    DynamicImage::ImageRgb8(img)
}

#[test]
fn beam_locate_finds_low_contrast_flat_buttons_missed_by_default_tile() {
    // Background luma 240, flat button luma 224 -> edge delta = 16 (<= 24, > 10).
    let img = flat_screen_with_buttons(
        600,
        400,
        [240, 240, 240],
        &[([220, 160, 360, 210], [224, 224, 224])],
    );
    let want = NormalizedBBox::from_pixels(220.0, 160.0, 360.0, 210.0, 600, 400);

    // Default tile edge detector (> 24) misses the low-contrast flat button completely.
    let tile_found = edge_proposals(&img);
    assert!(
        tile_found.is_empty(),
        "expected default tile threshold >24 to miss delta=16, got {tile_found:?}"
    );

    // Beam multi-threshold detector (10 & 24) recovers the exact flat button.
    let beam_found = beam_edge_proposals(&img, 48);
    assert!(
        beam_found.iter().any(|b| b.iou(want) > 0.7),
        "beam proposals {beam_found:?} did not cover {want:?}"
    );
}

#[test]
fn beam_locate_recovers_second_tile_when_stage1_below_065_and_stays_diagnostic_only() {
    // 1280x800 screen: distractor in top-left tile 1, low-contrast target in bottom-right tile 9.
    let img = flat_screen_with_buttons(
        1280,
        800,
        [240, 240, 240],
        &[
            ([80, 70, 200, 120], [40, 60, 180]),
            ([1040, 640, 1180, 700], [224, 224, 224]),
        ],
    );
    let cancel = AtomicBool::new(false);
    let req = LocateRequest {
        state: "Settings",
        instruction: "Click subtle apply button in bottom right",
        image: &img,
        verify: Verify::Off,
    };

    // 1. Default Tile zooms exclusively into tile 1 (top-left) and cannot reach [1040..1180, 640..700].
    let mut backend_tile = AmbiguousTileBackend {
        target_screen_center: [867.0, 838.0],
    };
    let tile_out = locate_with(&mut backend_tile, &req, &cancel, Strategy::Tile, 48).unwrap();
    assert!(
        tile_out
            .procedure
            .starts_with("locate,grid=3,pad=0.25,zoom_until=640,max_levels=3,proposals=edges48;"),
        "tile procedure changed: {}",
        tile_out.procedure
    );
    assert!(
        tile_out.point[0] < 500.0 && tile_out.point[1] < 500.0,
        "tile stayed in wrong top-left tile: {:?}",
        tile_out.point
    );

    // 2. Beam sees p1 = 0.45 < 0.65, expands both tile 1 and tile 9, and hits the low-contrast
    //    bottom-right target ([812.5..921.9, 800..875] in thousandths).
    //    In the union crop (here full screen [0..1000, 0..1000] since tile 1 + tile 9 span corners),
    //    center of target is ~(867, 838).
    let mut backend_beam = AmbiguousTileBackend {
        target_screen_center: [867.0, 838.0],
    };
    let beam_out = locate_with(&mut backend_beam, &req, &cancel, Strategy::Beam, 48).unwrap();
    assert!(
        beam_out.procedure.starts_with("locate,beam="),
        "unexpected beam procedure: {}",
        beam_out.procedure
    );
    assert!(
        (800.0..=935.0).contains(&beam_out.point[0])
            && (790.0..=890.0).contains(&beam_out.point[1]),
        "beam should recover target in tile 9, got {:?}",
        beam_out.point
    );

    // 3. Through MCP `cu_locate`, `beam` is strictly diagnostic: `act: false`, `reason: "diagnostic_only"`
    //    when above gate (or gate reason), and listed in tools::list().
    let listed = sicu_mcp::tools::list();
    let locate_tool = listed
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "cu_locate")
        .unwrap();
    let strategies = locate_tool["inputSchema"]["properties"]["proposal_strategy"]["enum"]
        .as_array()
        .unwrap();
    assert!(strategies.contains(&json!("beam")), "{strategies:?}");

    let dir = tempfile::tempdir().unwrap();
    let shot = dir.path().join("beam.png");
    // 600x400 skips stage-1 tile split so final confidence = ~1.0 (clears legacy gate), proving
    // `diagnostic_only` still vetoes `act`.
    let small = flat_screen_with_buttons(
        600,
        400,
        [240, 240, 240],
        &[([220, 160, 360, 210], [224, 224, 224])],
    );
    small.save(&shot).unwrap();
    let state = StateDir::new(Some(dir.path().join("state"))).unwrap();
    let mut tools = Tools::new(
        Box::new(AmbiguousTileBackend {
            target_screen_center: [483.0, 462.0],
        }),
        state,
        None,
        dir.path().into(),
        Vec::new(),
    )
    .unwrap();
    let mcp_out = tools
        .call(
            "cu_locate",
            &json!({
                "image_path": shot,
                "instruction": "Click flat button",
                "proposal_strategy": "beam",
                "verify": "off"
            }),
            &cancel,
        )
        .unwrap();
    assert_eq!(mcp_out["act"], false, "{mcp_out}");
    assert_eq!(mcp_out["diagnostic"], true, "{mcp_out}");
    assert_eq!(mcp_out["reason"], "diagnostic_only", "{mcp_out}");
    assert!(mcp_out["procedure"]
        .as_str()
        .unwrap()
        .starts_with("locate,beam="));
}
