use candle_core::Device;
use image::{DynamicImage, Rgb, RgbImage};
use sicu_engine::bbox_train::Parameters;
use sicu_engine::dense_bbox::DenseBBox;

#[test]
fn predicts_from_pixels_and_round_trips_weights_without_anchors() {
    let image = DynamicImage::ImageRgb8(RgbImage::from_pixel(200, 80, Rgb([120, 55, 12])));
    let model = DenseBBox::new(&Device::Cpu, 17).unwrap();
    let predictions = model.detect(&image, 8).unwrap();
    assert!(!predictions.is_empty() && predictions.len() <= 8);
    for detection in &predictions {
        let [left, top, right, bottom] = detection.bbox;
        assert!(0. <= left && left < right && right <= 1000.);
        assert!(0. <= top && top < bottom && bottom <= 1000.);
    }
    let temp = tempfile::tempdir().unwrap();
    let file = temp.path().join("dense.safetensors");
    model.save(&file).unwrap();
    let loaded = DenseBBox::load(&file, &Device::Cpu).unwrap();
    assert_eq!(
        serde_json::to_value(loaded.detect(&image, 8).unwrap()).unwrap(),
        serde_json::to_value(predictions).unwrap()
    );
}

#[test]
fn trains_on_pixels_and_masks_unreviewed_cells() {
    let image = DynamicImage::ImageRgb8(RgbImage::from_pixel(80, 80, Rgb([90, 115, 210])));
    let model = DenseBBox::new(&Device::Cpu, 42).unwrap();
    let region = [[200., 200., 600., 600.]];
    assert!(model.loss(&image, &[], &region, &region).unwrap().is_none());
    let mut optimizer = model.optimizer().unwrap();
    let loss = || model.loss(&image, &region, &[], &[]).unwrap().unwrap();
    let initial = loss().to_scalar::<f32>().unwrap();
    for _ in 0..12 {
        let norm = model.update(&loss(), &mut optimizer, 0.001).unwrap();
        assert!(norm.is_finite() && norm > 0.);
    }
    assert!(loss().to_scalar::<f32>().unwrap() < initial);
}
