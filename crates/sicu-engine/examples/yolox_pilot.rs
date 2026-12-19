use anyhow::{ensure, Context, Result};
use candle_core::Device;
use serde::Deserialize;
use sicu_engine::{
    bbox_train::{AccumulatedGradients, Parameters},
    yolox::YoloxS,
};
use std::path::Path;
#[derive(Deserialize)]
struct Data {
    images: Vec<Row>,
}
#[derive(Deserialize)]
struct Row {
    image: String,
    boxes: Vec<Label>,
    review: Review,
}
#[derive(Deserialize)]
struct Label {
    bbox: [f32; 4],
}
#[derive(Deserialize)]
struct Review {
    background: Vec<Label>,
    ignore: Vec<[f32; 4]>,
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    ensure!(
        args.len() == 4,
        "expected initial weights, pilot manifest and output checkpoint"
    );
    let output = Path::new(&args[3]);
    ensure!(!output.exists(), "output already exists");
    let device = Device::new_metal(0)?;
    let model = YoloxS::load(Path::new(&args[1]), &device)?;
    let data: Data = serde_json::from_slice(&std::fs::read(&args[2])?)?;
    ensure!(data.images.len() == 8, "expected eight real pilot screens");
    let mut optim = model.optimizer()?;
    let mut grads = AccumulatedGradients::default();
    let weight = model
        .parameters()
        .last()
        .context("missing trainable parameter")?
        .flatten_all()?
        .to_vec1::<f32>()?;
    for (i, r) in data.images.iter().enumerate() {
        sicu_engine::with_autorelease_pool(|| -> Result<()> {
            let image = image::ImageReader::open(&r.image)?
                .with_guessed_format()?
                .decode()?;
            let b = r.boxes.iter().map(|b| b.bbox).collect::<Vec<_>>();
            let bg = r
                .review
                .background
                .iter()
                .map(|b| b.bbox)
                .collect::<Vec<_>>();
            let loss = model
                .loss(&image, &b, &bg, &r.review.ignore)?
                .context("no pilot supervision")?;
            grads.add(&model, &loss.total)?;
            device.synchronize()?;
            println!(
                "screen={} positive={} reviewed_background={} loss={}",
                i + 1,
                loss.positives,
                loss.background,
                loss.total.to_scalar::<f32>()?
            );
            Ok(())
        })?;
    }
    let norm = grads
        .apply(&model, &mut optim, 0.0003)?
        .context("no gradient")?;
    device.synchronize()?;
    let new_weight = model
        .parameters()
        .last()
        .context("missing parameter")?
        .flatten_all()?
        .to_vec1::<f32>()?;
    ensure!(
        weight != new_weight,
        "optimizer did not change the convolution weights"
    );
    model.save(output)?;
    println!("device=metal effective_batch=8 exposures=8 optimizer_steps=1 grad_norm={norm} weights_changed=true");
    Ok(())
}
