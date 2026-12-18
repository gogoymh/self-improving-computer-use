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
            bbox: Box2::new(0.1, 0.2, 0.15, 0.25),
            text: "Open".into(),
        },
        Word {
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
