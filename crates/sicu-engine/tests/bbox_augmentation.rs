use image::{DynamicImage, Rgb, RgbImage};
use sicu_engine::bbox_augmentation::{Augmentation, Transform};
#[test]
fn translation_clips_labels_at_the_same_pixel_as_content() {
    let t = Transform {
        zoom: 1.,
        dx: 0.1,
        dy: 0.,
        contrast: 1.,
        brightness: 1.,
        resolution: None,
    };
    let pixels = RgbImage::from_fn(10, 10, |x, _| Rgb([x as u8 + 1, 0, 0]));
    let out = t.image(pixels.into()).into_rgb8();
    assert_eq!(out.get_pixel(0, 4).0, [0; 3]);
    assert_eq!(out.get_pixel(5, 4).0, [5, 0, 0]);
    assert_eq!(
        t.bbox([400., 100., 1000., 800.]),
        Some(([500., 100., 1000., 800.], true))
    );
    assert_eq!(t.bbox([900., 0., 1000., 100.]), None);
}
#[test]
fn seeded_schedule_replays_and_disabled_transform_preserves_pixels() {
    let mut aug = Augmentation {
        resolutions: vec![160, 224],
        ..Default::default()
    };
    let sequence = |aug: &Augmentation| (0..20).map(|i| aug.sample(i, 2)).collect::<Vec<_>>();
    let a = sequence(&aug);
    assert_eq!(a, sequence(&aug));
    assert!(a.iter().any(|t| t.resolution == Some(160)));
    assert!(a.iter().any(|t| t.resolution == Some(224)));
    aug.seed += 1;
    assert_ne!(a, sequence(&aug));
    aug.enabled = false;
    let t = aug.sample(2, 0);
    let image = DynamicImage::ImageRgb8(RgbImage::from_pixel(5, 3, Rgb([15, 30, 45])));
    assert_eq!(t.image(image.clone()), image);
    assert_eq!(t.resolution, None);
    assert_eq!(
        t.bbox([100., 200., 700., 800.]),
        Some(([100., 200., 700., 800.], false))
    );
}

#[test]
fn dense_background_count_tracks_the_training_grid() {
    use serde_json::json;
    use sicu_engine::{bbox_train::DetectorTrainer, screen_bbox::Dataset, DeviceChoice};
    let dir = tempfile::tempdir().unwrap();
    RgbImage::from_pixel(96, 96, Rgb([10, 30, 50]))
        .save(dir.path().join("screen.png"))
        .unwrap();
    let manifest = dir.path().join("data.json");
    std::fs::write(&manifest,json!({"schema":"sicu-screen-bbox/2","images":[{"image":"screen.png","coverage":"partial","boxes":[],"review":{"background":[{"bbox":[0,0,1000,1000],"reason":"solid color","source":"fixture"}],"ignore":[]}}]}).to_string()).unwrap();
    let data = Dataset::open(&manifest).unwrap();
    let model =
        DetectorTrainer::initialize(&DeviceChoice::Cpu.select().unwrap().device, 17, None).unwrap();
    let mut transform = Augmentation {
        enabled: false,
        ..Default::default()
    }
    .sample(0, 0);
    for (side, count) in [(160, 1600), (224, 3136)] {
        transform.resolution = Some(side);
        let loss = model
            .training_loss(&data, 0, transform, |_| unreachable!())
            .unwrap()
            .unwrap();
        assert_eq!(loss.background, count);
    }
}

#[test]
fn restores_geometry_when_translation_would_remove_every_positive() {
    use candle_core::Device;
    use serde_json::json;
    use sicu_engine::{bbox_train::DetectorTrainer, screen_bbox::Dataset};
    let dir = tempfile::tempdir().unwrap();
    RgbImage::from_fn(80, 80, |x, y| Rgb([x as u8, y as u8, 100]))
        .save(dir.path().join("ui.png"))
        .unwrap();
    let data = dir.path().join("data.json");
    std::fs::write(&data,json!({"schema":"sicu-screen-bbox/2","images":[{"coverage":"partial","image":"ui.png","boxes":[{"bbox":[960,450,999,550]}],"review":{"ignore":[],"background":[]}}]}).to_string()).unwrap();
    let data = Dataset::open(&data).unwrap();
    let detector = DetectorTrainer::Dense(
        sicu_engine::dense_bbox::DenseBBox::compact(&Device::Cpu, 17).unwrap(),
    );
    let translate = Transform {
        zoom: 1.,
        dx: 0.2,
        dy: 0.,
        brightness: 1.,
        contrast: 1.,
        resolution: None,
    };
    let sample = detector
        .training_loss(&data, 0, translate, |_| unreachable!())
        .unwrap()
        .unwrap();
    assert_eq!(sample.label_outcomes, ["loss"]);
    assert_eq!(sample.positives, 1);
}
