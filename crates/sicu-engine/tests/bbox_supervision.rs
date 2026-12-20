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
    assert_eq!(loss.label_indices, vec![0, 1]);
    assert_eq!(loss.label_outcomes, vec!["loss", "loss"]);
    assert!(loss.total.to_scalar::<f32>().unwrap().is_finite());
}

#[test]
fn hardest_reviewed_negative_and_positive_get_equal_class_weight() {
    use sicu_core::coords::NormalizedBBox as Rect;
    use sicu_engine::screen_bbox::ScreenBbox;
    let dir = tempfile::tempdir().unwrap();
    let image = image::DynamicImage::ImageRgb8(RgbImage::from_fn(96, 96, |x, y| {
        Rgb([x as u8, y as u8, 80])
    }));
    image.save(dir.path().join("screen.png")).unwrap();
    let manifest = dir.path().join("dataset.json");
    std::fs::write(&manifest,json!({"schema":"sicu-screen-bbox/2","images":[{
        "image":"screen.png","coverage":"partial","boxes":[{"bbox":[100,100,200,200]}],
        "review":{"background":[{"bbox":[500,500,900,900],"reason":"reviewed solid panel","source":"fixture:2"}],"ignore":[]}
    }]}).to_string()).unwrap();
    let data = Dataset::open(&manifest).unwrap();
    let root =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../artifacts/screen-bbox-v1");
    let screen_model =
        ScreenBbox::initialize(&root.join("stem.safetensors"), &Device::Cpu).unwrap();
    let checkpoint = dir.path().join("initial.safetensors");
    screen_model.save(&checkpoint).unwrap();
    let regions = [
        Rect::new(0.1, 0.1, 0.2, 0.2),
        Rect::new(0.5, 0.5, 0.9, 0.9),
        Rect::new(0.6, 0.6, 0.63, 0.64),
    ];
    let trace = screen_model.trace(&image, &regions).unwrap();
    let scores = |id| trace.iter().find(|r| r.anchor_id == id).unwrap().confidence;
    assert!((scores(1) - scores(2)).abs() > 0.1);
    let expected = ((1. - scores(0)).powi(2) + scores(1).max(scores(2)).powi(2)) * 0.5;
    let model = DetectorTrainer::initialize(&Device::Cpu, 17, Some(&checkpoint)).unwrap();
    let sample = model.loss(&data, 0, |_| regions.to_vec()).unwrap().unwrap();
    assert_eq!((sample.positives, sample.background), (1, 1));
    assert!((sample.classification - expected).abs() < 1e-5);
}
