use image::{DynamicImage, Rgb, RgbImage};
use sicu_core::coords::NormalizedBBox as Box2;
use sicu_mcp::locate::{screen_proposals, Word};

#[test]
fn screen_proposals_map_overlapping_crops_and_use_the_instruction() {
    let mut screen = RgbImage::from_pixel(1200, 800, Rgb([255; 3]));
    for (x, y, pixel) in screen.enumerate_pixels_mut() {
        if (900..1000).contains(&x) && (600..640).contains(&y) {
            *pixel = Rgb([0; 3]);
        }
    }
    let image = DynamicImage::ImageRgb8(screen);
    let icon = Box2::from_pixels(900., 600., 1000., 640., 1200, 800);
    let boxes = screen_proposals(&image, "save", &[], 48);
    assert_eq!(boxes.iter().filter(|p| p.bbox.iou(icon) > 0.5).count(), 1);
    let words = [
        Word {
            score: 0.35,
            bbox: Box2::new(0.1, 0.2, 0.15, 0.25),
            text: "Open".into(),
        },
        Word {
            score: 0.35,
            bbox: Box2::from_pixels(810., 610., 880., 630., 1200, 800),
            text: "Save".into(),
        },
    ];
    let boxes = screen_proposals(&image, "click SAVE", &words, 2);
    assert_eq!(boxes.len(), 2);
    assert_eq!(boxes[0].bbox, words[1].bbox);
    assert_eq!(boxes[1].source, "ocr_neighbor");
    assert!(boxes[1].bbox.iou(icon) > 0.5);
}

#[test]
fn empty_screen_has_no_element_proposals() {
    assert!(screen_proposals(&DynamicImage::new_rgb8(160, 90), "x", &[], 12).is_empty());
}

#[test]
fn ocr_confidence_filters_lines_before_matching_the_instruction() {
    let image = DynamicImage::new_rgb8(800, 500);
    let words = [
        Word {
            text: "Save".into(),
            score: 0.34,
            bbox: Box2::new(0.1, 0.2, 0.3, 0.4),
        },
        Word {
            text: "Save as PDF".into(),
            score: 0.35,
            bbox: Box2::new(0.5, 0.6, 0.8, 0.7),
        },
    ];
    let proposals = screen_proposals(&image, "save", &words, 12);
    assert_eq!(proposals.len(), 1);
    assert_eq!(proposals[0].bbox, words[1].bbox);
}

#[test]
fn low_contrast_geometry_covers_nested_card_field_and_edge_icon() {
    let screen = DynamicImage::new_rgb8(800, 600);
    let anchors = sicu_mcp::locate::bbox_anchors(&screen);
    assert!(anchors.len() <= 276);
    for expected in [
        Box2::from_pixels(0., 0., 28., 25., 800, 600),
        Box2::from_pixels(0., 0., 255., 32., 800, 600),
        Box2::from_pixels(0., 0., 268., 285., 800, 600),
        Box2::from_pixels(774., 574., 800., 600., 800, 600),
    ] {
        assert!(
            anchors.iter().any(|r| r.iou(expected) > 0.6),
            "{expected:?}"
        );
    }
}

#[test]
fn released_checkpoint_reproduces_frozen_contours_and_ranking() {
    use image::{Rgb, RgbImage};
    use sicu_mcp::locate::BboxDetector;
    let raster = RgbImage::from_fn(240, 160, |x, y| {
        if ((10..=30).contains(&x) && (20..=40).contains(&y))
            || ((60..=199).contains(&x) && (65..=89).contains(&y))
        {
            Rgb([20, 35, 70])
        } else {
            Rgb([255, 255, 255])
        }
    });
    let model = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../artifacts/screen-bbox-v1/model.safetensors");
    let package = BboxDetector::load(&model, sicu_engine::DeviceChoice::Cpu).unwrap();
    let actual = package.detect(&DynamicImage::ImageRgb8(raster), 4).unwrap();
    // Measured with the frozen WCD-90 release executable on the same raster.
    let boxes: Vec<_> = actual.into_iter().map(|d| d.bbox).collect();
    assert_eq!(
        boxes,
        [
            [34., 95., 146., 274.],
            [311., 397., 828., 562.],
            [0., 19., 206., 353.]
        ]
    );
}

#[test]
fn bbox_detector_loads_both_yolox_v1_and_yolox_relu2_checkpoints() {
    use sicu_engine::{
        yolox::{Activation, YoloxS},
        DeviceChoice,
    };
    use sicu_mcp::locate::BboxDetector;

    let dir = tempfile::tempdir().unwrap();
    let cpu = DeviceChoice::Cpu.select().unwrap().device;
    let base = YoloxS::seeded(&cpu, 17, Activation::SquaredRelu).unwrap();
    let relu2_path = dir.path().join("yolox-relu2.safetensors");
    let silu_path = dir.path().join("yolox-silu.safetensors");
    base.save(&relu2_path).unwrap();
    base.with_activation(Activation::Silu)
        .save(&silu_path)
        .unwrap();

    let image = DynamicImage::ImageRgb8(RgbImage::from_fn(160, 120, |x, y| {
        Rgb([(x % 200) as u8, (y % 200) as u8, 120])
    }));
    let det_relu2 = BboxDetector::load(&relu2_path, DeviceChoice::Cpu).unwrap();
    let det_silu = BboxDetector::load(&silu_path, DeviceChoice::Cpu).unwrap();
    assert_ne!(det_relu2.fingerprint(), det_silu.fingerprint());
    let boxes_relu2 = det_relu2.detect(&image, 8).unwrap();
    let boxes_silu = det_silu.detect(&image, 8).unwrap();
    assert!(boxes_relu2.len() <= 8 && boxes_silu.len() <= 8);

    let ui_v2_path = dir.path().join("yolox-ui-v2.safetensors");
    YoloxS::seeded(&cpu, 17, Activation::SquaredRelu)
        .unwrap()
        .into_ui_v2()
        .unwrap()
        .save(&ui_v2_path)
        .unwrap();
    let det_ui_v2 = BboxDetector::load(&ui_v2_path, DeviceChoice::Cpu).unwrap();
    assert_ne!(det_ui_v2.fingerprint(), det_relu2.fingerprint());
    let boxes_ui_v2 = det_ui_v2.detect(&image, 8).unwrap();
    assert!(boxes_ui_v2.len() <= 8);
}
