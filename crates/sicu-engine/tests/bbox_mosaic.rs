use image::{Rgb, RgbImage};
use serde_json::json;
use sicu_engine::{bbox_augmentation::Augmentation, screen_bbox::Dataset};

#[test]
fn mosaic_moves_pixels_labels_and_reviewed_regions_together() {
    let dir = tempfile::tempdir().unwrap();
    let colors = [[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 0]];
    let mut images = vec![];
    for (i, color) in colors.into_iter().enumerate() {
        let name = format!("{i}.png");
        RgbImage::from_pixel(80, 40, Rgb(color))
            .save(dir.path().join(&name))
            .unwrap();
        images.push(json!({"image":name,"coverage":"partial","boxes":[{"bbox":[500,0,1000,500]}],
            "review":{"background":[{"bbox":[0,0,500,500],"source":"fixture","reason":"geometry fixture"}],"ignore":[[500,500,1000,1000]]}}));
    }
    let path = dir.path().join("dataset.json");
    std::fs::write(
        &path,
        json!({"schema":"sicu-screen-bbox/2","images":images}).to_string(),
    )
    .unwrap();
    let data = Dataset::open(&path).unwrap();
    let cfg = Augmentation {
        enabled: false,
        ..Default::default()
    };
    let m = data.mosaic(0, 16, &cfg).unwrap();
    let pix = m.image.to_rgb8();
    assert_eq!(pix.dimensions(), (640, 640));
    let mut ids = m.sources.clone();
    ids.sort_unstable();
    assert_eq!(ids, vec![(0, 1), (1, 1), (2, 1), (3, 1)]);
    for (slot, &(id, _)) in m.sources.iter().enumerate() {
        // Find the literal color footprint independently from annotation coordinates.
        let (mut x, mut y, mut right, mut bottom) = (640, 640, 0, 0);
        for (a, b, p) in pix.enumerate_pixels() {
            if p.0 == colors[id] {
                x = x.min(a);
                y = y.min(b);
                right = right.max(a + 1);
                bottom = bottom.max(b + 1);
            }
        }
        assert!(right > x && bottom > y);
        let scale = |v: u32| v as f32 * 1000. / 640.;
        let midx = (scale(x) + scale(right)) / 2.;
        let midy = (scale(y) + scale(bottom)) / 2.;
        assert_eq!(m.labels[slot], [midx, scale(y), scale(right), midy]);
        assert_eq!(m.background[slot], [scale(x), scale(y), midx, midy]);
        assert_eq!(m.ignore[slot], [midx, midy, scale(right), scale(bottom)]);
    }
    let again = data.mosaic(0, 16, &cfg).unwrap();
    assert_eq!(m.sources, again.sources);
    assert_eq!(m.labels, again.labels);
}
