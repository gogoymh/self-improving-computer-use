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

#[test]
fn learns_a_single_center_and_four_distances() {
    let mut frame = RgbImage::from_pixel(192, 192, Rgb([30, 30, 35]));
    for y in 56..92 {
        for x in 112..148 {
            frame.put_pixel(x, y, Rgb([110, 90, 160]));
        }
    }
    for y in 70..78 {
        for x in 126..134 {
            frame.put_pixel(x, y, Rgb([255, 245, 210]));
        }
    }
    let image = DynamicImage::ImageRgb8(frame);
    let target = [583.3333, 291.6667, 770.8333, 479.1667];
    let expected = sicu_core::screen::bbox_from_1000(target).unwrap();
    let model = DenseBBox::new(&Device::Cpu, 42).unwrap();
    let mut optimizer = model.optimizer().unwrap();
    let bg = [
        [0., 0., 1000., 270.],
        [0., 500., 1000., 1000.],
        [0., 270., 550., 500.],
        [800., 270., 1000., 500.],
    ];
    for _ in 0..80 {
        let loss = model.loss(&image, &[target], &bg, &[]).unwrap().unwrap();
        model.update(&loss, &mut optimizer, 0.003).unwrap();
    }
    let detection = model.detect(&image, 1).unwrap();
    let found = sicu_core::screen::bbox_from_1000(detection[0].bbox).unwrap();
    assert!(
        found.iou(expected) >= 0.50,
        "learned box {:?} for {target:?}",
        detection[0].bbox
    );
}

#[test]
fn changed_pixels_in_a_distant_ignored_region_do_not_change_the_supervised_loss() {
    let model = DenseBBox::new(&Device::Cpu, 87).unwrap();
    let mut image = RgbImage::from_pixel(192, 192, Rgb([88, 47, 120]));
    let loss = |pixels: RgbImage| {
        model
            .loss(
                &DynamicImage::ImageRgb8(pixels),
                &[[100., 100., 240., 240.]],
                &[[0., 300., 190., 400.]],
                &[[750., 750., 1000., 1000.]],
            )
            .unwrap()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap()
    };
    let before = loss(image.clone());
    for y in 144..192 {
        for x in 144..192 {
            image.put_pixel(x, y, Rgb([200, 180, 12]));
        }
    }
    assert_eq!(before, loss(image));
}

#[test]
fn restores_the_first_content_cell_after_horizontal_or_vertical_padding() {
    let detector = DenseBBox::new(&Device::Cpu, 17).unwrap();
    for (width, height, expected) in [
        (200, 100, [0., 0., 31., 63.]),
        (100, 200, [0., 0., 63., 31.]),
    ] {
        let image = DynamicImage::ImageRgb8(RgbImage::new(width, height));
        let first = detector.detect(&image, 1).unwrap();
        // Zero logits give four canvas pixels per side and a center two pixels inside the content.
        assert_eq!(first[0].bbox, expected);
        assert_eq!(first[0].confidence, 0.5);
    }
}

#[test]
fn wider_head_updates_for_substride_targets_with_colliding_centers() {
    let model = DenseBBox::with_capacity(&Device::Cpu, 17, true).unwrap();
    let img = DynamicImage::ImageRgb8(RgbImage::from_pixel(96, 96, Rgb([20, 100, 125])));
    let file = tempfile::tempdir().unwrap();
    let path = file.path().join("wide.safetensors");
    model.save(&path).unwrap();
    let reloaded = DenseBBox::load(&path, &Device::Cpu).unwrap();
    let loss = reloaded
        .loss(&img, &[[1., 1., 3., 3.], [0., 0., 5., 5.]], &[], &[])
        .unwrap()
        .unwrap();
    let norm = reloaded
        .update(&loss, &mut reloaded.optimizer().unwrap(), 0.0003)
        .unwrap();
    assert!(norm.is_finite() && norm > 0.);
}

#[test]
fn legacy_grid_can_learn_a_substride_label_via_a_local_crop() {
    let image = DynamicImage::ImageRgb8(RgbImage::from_pixel(96, 96, Rgb([80, 150, 10])));
    let model = DenseBBox::new(&Device::Cpu, 42).unwrap();
    let tiny = [[1., 1., 2., 2.]];
    assert!(model.loss(&image, &tiny, &[], &tiny).unwrap().is_none());
    let loss = model.loss(&image, &tiny, &[], &[]).unwrap().unwrap();
    assert!(
        model
            .update(&loss, &mut model.optimizer().unwrap(), 0.0003)
            .unwrap()
            > 0.
    );
}
