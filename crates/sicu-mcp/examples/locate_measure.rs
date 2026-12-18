//! Read only blind inputs. The separate scorer owns the answer file.
use anyhow::{ensure, Result};
use serde::Deserialize;
use serde_json::json;
use sicu_core::screen::open_screenshot;
use sicu_engine::{with_autorelease_pool, DeviceChoice, EngineOptions, ImageProfile};
use sicu_mcp::backend::{Backend, EngineBackend};
use sicu_mcp::decide::Verify;
use sicu_mcp::gate::Book;
use sicu_mcp::locate::{
    locate_with_ocr, recognize, run_image_command, LocateRequest, Strategy, Word,
};
use std::{io::BufRead, path::PathBuf, process::Command, sync::atomic::AtomicBool, time::Instant};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    sample_id: String,
    instruction: String,
    image_path: PathBuf,
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let strategy: Strategy = serde_json::from_value(json!(args.next()))?;
    let budget: usize = args.next().unwrap_or_default().parse()?;
    let ocr = args.next();
    let name = match ocr.as_deref() {
        Some("paddle") => "ppocrv6-small-1536",
        Some("tesseract") | None => "eng11",
        _ => anyhow::bail!("expected tesseract or paddle"),
    };
    ensure!(
        ocr.is_none() || strategy == Strategy::Screen,
        "OCR requires screen"
    );
    let mut backend = EngineBackend::new(
        Some("artifacts/v1".into()),
        EngineOptions {
            device: DeviceChoice::Metal,
            image_profile: ImageProfile::FastCpu,
            load_vision: true,
        },
        Book::load(None)?,
    );
    let checkpoint = backend.fingerprint()?;
    ensure!(
        checkpoint == "124d90360b79124918c138681ca9ef9d7997c43f96017cfe6711b564a73587aa",
        "unexpected checkpoint {checkpoint}"
    );
    ensure!(
        backend.engine()?.device_name == "metal",
        "requires --features metal"
    );
    for line in std::io::stdin().lock().lines() {
        let input: Input = serde_json::from_str(&line?)?;
        with_autorelease_pool(|| -> Result<()> {
            let image = open_screenshot(&input.image_path)?;
            let req = LocateRequest {
                image: &image,
                instruction: &input.instruction,
                state: "",
                verify: Verify::Shortlist,
            };
            let mut trace = None;
            let found = locate_with_ocr(
                &mut backend,
                &req,
                &AtomicBool::new(false),
                strategy,
                budget,
                name,
                |pixels| {
                    let start = Instant::now();
                    let words = if ocr.as_deref() == Some("paddle") {
                        let mut cmd = Command::new(std::env::var("SICU_OCR_PYTHON")?);
                        cmd.args(["-I", "scripts/locate_paddle.py"])
                            .arg(std::env::var("SICU_OCR_DIR")?);
                        serde_json::from_slice::<Vec<Word>>(&run_image_command(&mut cmd, pixels)?)?
                    } else {
                        recognize(pixels)?
                    };
                    if ocr.is_some() {
                        trace = Some((start.elapsed().as_secs_f64() * 1000., words.clone()));
                    }
                    Ok(words)
                },
            )?;
            let mut row = json!({"sample_id":input.sample_id,"checkpoint":checkpoint,"strategy":strategy,
                "budget":budget,"result":found,"hold":found.doubt(),"candidates":found.trace});
            if let Some((ms, labels)) = trace {
                row["ocr"] = json!({"engine":ocr, "ms":ms, "labels":labels});
                row["gate"] = json!(found.gate);
            }
            println!("{row}");
            Ok(())
        })?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::Input;
    #[test]
    fn rejects_labels_and_metadata_in_blind_input() {
        for key in [
            "target_bbox",
            "candidates",
            "state_context",
            "ground_truth_index",
        ] {
            let mut row =
                serde_json::json!({"sample_id":"1","instruction":"save","image_path":"s.png"});
            row[key] = serde_json::json!([0, 0, 999, 999]);
            assert!(serde_json::from_value::<Input>(row).is_err());
        }
    }
}
