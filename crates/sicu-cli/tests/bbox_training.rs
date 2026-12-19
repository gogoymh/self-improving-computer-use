use serde_json::json;
use sicu_engine::screen_bbox::{Dataset, ScreenBbox};
use std::{fs, path::Path};

#[test]
fn reviewed_background_only_trains_contained_unambiguous_candidates() {
    let dir = tempfile::tempdir().unwrap();
    let mut shot = image::RgbImage::from_pixel(128, 128, image::Rgb([20, 30, 40]));
    for y in 0..64 {
        for x in 0..64 {
            shot.put_pixel(x, y, image::Rgb([200, 230, 240]));
        }
    }
    shot.save(dir.path().join("shot.png")).unwrap();
    let manifest = dir.path().join("dataset.json");
    fs::write(&manifest, json!({
        "schema":"sicu-screen-bbox/2",
        "images":[{"image":"shot.png","coverage":"partial","boxes":[{"bbox":[0,0,500,500]}],
        "review":{"background":[{"bbox":[500,500,1000,1000],"reason":"empty panel","source":"fixture pixels"}],
        "ignore":[[0,500,200,1000]]}}]
    }).to_string()).unwrap();
    let dataset = Dataset::open(&manifest).unwrap();
    let model = ScreenBbox::load(
        &Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../artifacts/screen-bbox-v1/model.safetensors"),
        &sicu_engine::DeviceChoice::Cpu.select().unwrap().device,
    )
    .unwrap();
    use sicu_core::coords::NormalizedBBox as B;
    let (_, report) = model
        .fine_tune_configured(
            &dataset,
            1,
            0.001,
            8,
            &sicu_engine::bbox_augmentation::Augmentation {
                enabled: false,
                ..Default::default()
            },
            |_| {
                vec![
                    B::new(0., 0., 0.5, 0.5),
                    B::new(0.6, 0.6, 0.9, 0.9),
                    B::new(0.4, 0.6, 0.8, 0.9),
                    B::new(0., 0.6, 0.1, 0.9),
                ]
            },
        )
        .unwrap();
    assert_eq!(report.positive_anchors, 1);
    assert_eq!(report.background_anchors, 1);
}
