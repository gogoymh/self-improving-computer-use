//! Input guards for screenshots and boxes from outside: a bad input is an error with a reason,
//! never a panic, in the server and in the benchmark harness alike.

use crate::coords::NormalizedBBox;
use anyhow::{Context, Result};
use image::DynamicImage;
use std::path::Path;

/// Smallest screenshot side that a crop and the vision encoder can work with.
pub const MIN_SIDE: u32 = 8;
/// Largest screenshot side accepted. Full-page web captures are tall (Multimodal-Mind2Web has
/// 1280x58079), so the side limit is wide and the pixel count and allocation are bounded instead.
pub const MAX_SIDE: u32 = 65_535;
/// Most pixels accepted; more is a decompression bomb, not a screen.
pub const MAX_PIXELS: u64 = 128 * 1024 * 1024;

/// Enough for any screenshot, too small for a decompression bomb.
pub fn image_limits() -> image::Limits {
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_SIDE);
    limits.max_image_height = Some(MAX_SIDE);
    limits.max_alloc = Some(1 << 30);
    limits
}

/// Why `image` cannot be used as a screenshot, if it cannot.
pub fn screenshot_problem(image: &DynamicImage) -> Option<String> {
    let (w, h) = (image.width(), image.height());
    if w < MIN_SIDE || h < MIN_SIDE {
        Some(format!(
            "the screenshot is {w}x{h} pixels; at least {MIN_SIDE}x{MIN_SIDE} is needed"
        ))
    } else if w > MAX_SIDE || h > MAX_SIDE || u64::from(w) * u64::from(h) > MAX_PIXELS {
        Some(format!(
            "the screenshot is {w}x{h} pixels; at most {MAX_SIDE} pixels a side and {MAX_PIXELS} \
             pixels in all are accepted"
        ))
    } else {
        None
    }
}

pub fn check_screenshot(image: DynamicImage) -> Result<DynamicImage> {
    match screenshot_problem(&image) {
        Some(why) => anyhow::bail!(why),
        None => Ok(image),
    }
}

/// Decode a screenshot file within [`image_limits`] and check its size.
pub fn open_screenshot(path: &Path) -> Result<DynamicImage> {
    let mut reader = image::ImageReader::open(path)
        .with_context(|| format!("failed to open image {}", path.display()))?
        .with_guessed_format()?;
    reader.limits(image_limits());
    let image = reader
        .decode()
        .with_context(|| format!("failed to decode image {}", path.display()))?;
    check_screenshot(image).with_context(|| format!("{}", path.display()))
}

/// Decode screenshot bytes within [`image_limits`] and check its size.
pub fn decode_screenshot(bytes: &[u8]) -> Result<DynamicImage> {
    let mut reader = image::ImageReader::new(std::io::Cursor::new(bytes)).with_guessed_format()?;
    reader.limits(image_limits());
    check_screenshot(reader.decode().context("failed to decode the image")?)
}

/// A box given as `[x1, y1, x2, y2]` in thousandths of the screen, checked: every corner finite
/// and within 0..=1000, `x1 < x2`, `y1 < y2`.
pub fn bbox_from_1000(b: [f32; 4]) -> std::result::Result<NormalizedBBox, String> {
    let [x1, y1, x2, y2] = b;
    if b.iter().any(|v| !v.is_finite()) {
        return Err(format!(
            "bbox {b:?} has a value that is not a finite number"
        ));
    }
    if b.iter().any(|&v| !(0.0..=1000.0).contains(&v)) {
        return Err(format!("bbox {b:?} is outside 0..1000"));
    }
    if x1 > x2 || y1 > y2 {
        return Err(format!("bbox {b:?} is inverted (x1 > x2 or y1 > y2)"));
    }
    if x1 == x2 || y1 == y2 {
        return Err(format!("bbox {b:?} has zero area"));
    }
    Ok(NormalizedBBox::new(
        x1 / 1000.0,
        y1 / 1000.0,
        x2 / 1000.0,
        y2 / 1000.0,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bbox_guard_rejects_bad_boxes_with_a_reason() {
        let bad = [
            ([10.0, 10.0, 10.0, 50.0], "zero area"),
            ([50.0, 10.0, 10.0, 50.0], "inverted"),
            ([-1.0, 10.0, 20.0, 50.0], "outside"),
            ([10.0, 10.0, 1000.5, 50.0], "outside"),
            ([f32::NAN, 10.0, 20.0, 50.0], "finite"),
            ([10.0, f32::INFINITY, 20.0, 50.0], "finite"),
        ];
        for (b, why) in bad {
            let err = bbox_from_1000(b).unwrap_err();
            assert!(err.contains(why), "{b:?}: {err}");
        }
        let ok = bbox_from_1000([0.0, 0.0, 1000.0, 500.0]).unwrap();
        assert_eq!((ok.x2, ok.y2), (1.0, 0.5));
    }

    #[test]
    fn bbox_guard_rejects_empty_and_tiny_screenshots() {
        for (w, h) in [(0, 0), (1, 1), (7, 100), (100, 7)] {
            let img = DynamicImage::new_rgb8(w, h);
            let err = check_screenshot(img).unwrap_err().to_string();
            assert!(err.contains("at least"), "{w}x{h}: {err}");
        }
        assert!(check_screenshot(DynamicImage::new_rgb8(8, 8)).is_ok());
        let mut png = Vec::new();
        DynamicImage::new_rgb8(1, 1)
            .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
            .unwrap();
        assert!(decode_screenshot(&png).is_err());
        assert!(decode_screenshot(b"not an image").is_err());
        // Past the size limit: refused while decoding, with a reason.
        let mut wide = Vec::new();
        DynamicImage::new_luma8(MAX_SIDE + 1, 8)
            .write_to(
                &mut std::io::Cursor::new(&mut wide),
                image::ImageFormat::Png,
            )
            .unwrap();
        assert!(decode_screenshot(&wide).is_err());
        // A tall full-page capture is a screenshot, not a bomb.
        let mut tall = Vec::new();
        DynamicImage::new_luma8(64, 40_600)
            .write_to(
                &mut std::io::Cursor::new(&mut tall),
                image::ImageFormat::Png,
            )
            .unwrap();
        assert!(decode_screenshot(&tall).is_ok());
    }
}
