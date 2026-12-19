//! Render the training mosaic at an absolute exposure cursor without running the model.
use anyhow::{ensure, Context, Result};
use sicu_engine::{bbox_augmentation::Augmentation, bbox_train::epoch_order, screen_bbox::Dataset};
use std::path::Path;
fn main() -> Result<()> {
    let args = std::env::args().collect::<Vec<_>>();
    ensure!(
        args.len() == 5,
        "usage: yolox_mosaic_view DATASET SEED ZERO_BASED_CURSOR OUTPUT_PNG"
    );
    let output = Path::new(&args[4]);
    ensure!(!output.exists(), "output already exists");
    let seed = args[2].parse()?;
    let step: usize = args[3].parse()?;
    let dataset = Dataset::open(Path::new(&args[1]))?;
    ensure!(dataset.len() >= 4, "need four training screens");
    let order = epoch_order(seed, step / dataset.len(), dataset.len());
    let index = *order
        .get(step % dataset.len())
        .context("missing source index")?;
    let m = dataset.mosaic(
        index,
        step,
        &Augmentation {
            seed,
            ..Default::default()
        },
    )?;
    m.image.save(output)?;
    println!(
        "{}",
        serde_json::json!({"cursor":step,"index":index,"sources":m.sources,"labels":m.labels,
        "approved_background":m.background,"ignore":m.ignore})
    );
    Ok(())
}
