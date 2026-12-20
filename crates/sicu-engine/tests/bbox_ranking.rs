use candle_core::Device;
use image::{DynamicImage, Rgb, RgbImage};
use sicu_core::coords::NormalizedBBox;
use sicu_engine::screen_bbox::ScreenBbox;

#[test]
fn concentric_button_and_card_survive_while_duplicate_is_removed() {
    let model = ScreenBbox::initialize(
        &std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../artifacts/screen-bbox-v1/stem.safetensors"),
        &Device::Cpu,
    )
    .unwrap();
    let image =
        DynamicImage::ImageRgb8(RgbImage::from_fn(96, 96, |x, y| Rgb([x as u8, y as u8, 0])));
    let button = NormalizedBBox::new(0.4, 0.45, 0.6, 0.55);
    let card = NormalizedBBox::new(0.1, 0.1, 0.9, 0.9);
    let boxes = model.detect(&image, &[button, card, button], 48).unwrap();
    assert_eq!(boxes.len(), 2);
    assert_eq!(boxes[0].bbox, [400., 450., 600., 550.]);
    assert_eq!(boxes[1].bbox, [100., 100., 900., 900.]);
}

#[test]
fn ranked_budget_reserves_a_grid_slot_and_seven_contour_slots() {
    let model = ScreenBbox::initialize(
        &std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../artifacts/screen-bbox-v1/stem.safetensors"),
        &Device::Cpu,
    )
    .unwrap();
    let image =
        DynamicImage::ImageRgb8(RgbImage::from_fn(96, 96, |x, y| Rgb([x as u8, y as u8, 0])));
    let anchors: Vec<_> = (0..16)
        .map(|i| {
            let x = (i % 8) as f32 / 8.;
            let y = (i / 8) as f32 / 2.;
            NormalizedBBox::new(x, y, x + 0.05, y + 0.05)
        })
        .collect();
    let boxes = model.detect_grouped(&image, &anchors, 8, 8).unwrap();
    assert_eq!(boxes.len(), 8);
    assert_eq!(boxes.iter().filter(|b| b.bbox[1] == 500.).count(), 1);
    assert_eq!(
        model.detect_grouped(&image, &anchors, 0, 8).unwrap().len(),
        8
    );
}
