use candle_core::Device;
use image::{Rgb, RgbImage};
use serde_json::json;
use sicu_engine::{bbox_train::DetectorTrainer, screen_bbox::Dataset};

#[test]
fn unproposed_labels_and_reviewed_background_contribute_separately() {
    let directory = tempfile::tempdir().unwrap();
    RgbImage::from_fn(96, 96, |x, y| Rgb([x as u8, y as u8, 40]))
        .save(directory.path().join("screen.png"))
        .unwrap();
    let manifest = directory.path().join("data.json");
    std::fs::write(&manifest,json!({"schema":"sicu-screen-bbox/2","images":[{"image":"screen.png","coverage":"partial","boxes":[{"bbox":[2,2,9,10]},{"bbox":[450,450,550,550]}],"review":{"background":[{"bbox":[700,700,800,800],"reason":"empty gutter","source":"fixture area 3"}],"ignore":[[100,100,300,300]]}}]}).to_string()).unwrap();
    let checkpoint = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../artifacts/screen-bbox-v1/model.safetensors");
    let model = DetectorTrainer::initialize(&Device::Cpu, 17, Some(&checkpoint)).unwrap();
    let data = Dataset::open(&manifest).unwrap();
    let loss = model.loss(&data, 0, |_| vec![]).unwrap().unwrap();
    assert_eq!((loss.positives, loss.background), (2, 1));
    assert!(loss.total.to_scalar::<f32>().unwrap().is_finite());
}
