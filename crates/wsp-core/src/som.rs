use crate::coords::NormalizedBBox;
use image::{DynamicImage, Rgb, RgbImage};
use serde::{Deserialize, Serialize};

/// A UI candidate to overlay with a Set-of-Marks label.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SomCandidate {
    pub code: String,
    pub label: String,
    pub bbox: NormalizedBBox,
}

/// Configuration for Set-of-Marks visual overlay rendering.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SomConfig {
    /// Maximum number of candidates to draw (prevents clutter on dense UIs).
    pub max_candidates: usize,
    /// Bounding box border thickness in pixels (auto-scaled on high-res images).
    pub border_px: u32,
    /// Opacity of label background badge `[0.0, 1.0]`.
    pub badge_alpha: f32,
    /// Draw center crosshair dot inside each candidate box.
    pub draw_center_point: bool,
}

impl Default for SomConfig {
    fn default() -> Self {
        Self {
            max_candidates: 64,
            border_px: 2,
            badge_alpha: 0.78,
            draw_center_point: true,
        }
    }
}

const PALETTE: [[u8; 3]; 8] = [
    [230, 57, 70],   // red
    [29, 132, 181],  // blue
    [42, 157, 143],  // teal
    [233, 196, 106], // amber
    [155, 93, 229],  // purple
    [244, 162, 97],  // orange
    [0, 180, 216],   // cyan
    [82, 183, 136],  // green
];

/// Render Set-of-Marks bounding boxes, center dots, and uppercase code badges onto a screenshot.
pub fn render_som_overlay(
    image: &DynamicImage,
    candidates: &[SomCandidate],
    cfg: &SomConfig,
) -> DynamicImage {
    let mut rgb: RgbImage = image.to_rgb8();
    let (w, h) = rgb.dimensions();
    if w == 0 || h == 0 || candidates.is_empty() {
        return DynamicImage::ImageRgb8(rgb);
    }

    // Adaptive font scale based on resolution and candidate density.
    let density_penalty = if candidates.len() > 30 { 1 } else { 0 };
    let base_scale = if w >= 1920 { 2u32 } else { 1u32 };
    let font_scale = base_scale.saturating_sub(density_penalty).max(1);
    let border = cfg.border_px.max(1);

    for (idx, cand) in candidates.iter().take(cfg.max_candidates).enumerate() {
        let color = PALETTE[idx % PALETTE.len()];
        let pb = cand.bbox.to_pixels(w, h);
        let x1 = pb.x1.min(w.saturating_sub(1));
        let y1 = pb.y1.min(h.saturating_sub(1));
        let x2 = pb.x2.min(w.saturating_sub(1)).max(x1);
        let y2 = pb.y2.min(h.saturating_sub(1)).max(y1);

        // Draw rectangle border.
        for b in 0..border {
            let bx1 = x1.saturating_add(b).min(x2);
            let by1 = y1.saturating_add(b).min(y2);
            let bx2 = x2.saturating_sub(b).max(bx1);
            let by2 = y2.saturating_sub(b).max(by1);
            for x in bx1..=bx2 {
                rgb.put_pixel(x, by1, Rgb(color));
                rgb.put_pixel(x, by2, Rgb(color));
            }
            for y in by1..=by2 {
                rgb.put_pixel(bx1, y, Rgb(color));
                rgb.put_pixel(bx2, y, Rgb(color));
            }
        }

        // Optional center point marker.
        if cfg.draw_center_point {
            let cx = (x1 + x2) / 2;
            let cy = (y1 + y2) / 2;
            for dy in -2i32..=2 {
                for dx in -2i32..=2 {
                    let px = (cx as i32 + dx).clamp(0, w as i32 - 1) as u32;
                    let py = (cy as i32 + dy).clamp(0, h as i32 - 1) as u32;
                    rgb.put_pixel(px, py, Rgb(color));
                }
            }
        }

        // Draw code badge at top-left (or slightly above if room).
        let text = cand.code.to_ascii_uppercase();
        let glyph_w = 5 * font_scale;
        let glyph_h = 7 * font_scale;
        let pad = 2 * font_scale;
        let badge_w = (text.len() as u32) * (glyph_w + font_scale) + pad * 2;
        let badge_h = glyph_h + pad * 2;
        let bx = x1.min(w.saturating_sub(badge_w.max(1)));
        let by = if y1 >= badge_h {
            y1 - badge_h
        } else {
            y1.min(h.saturating_sub(badge_h.max(1)))
        };

        let alpha = cfg.badge_alpha.clamp(0.2, 1.0);
        for yy in by..(by + badge_h).min(h) {
            for xx in bx..(bx + badge_w).min(w) {
                let dst = rgb.get_pixel(xx, yy).0;
                let blended = [
                    (color[0] as f32 * alpha + dst[0] as f32 * (1.0 - alpha)) as u8,
                    (color[1] as f32 * alpha + dst[1] as f32 * (1.0 - alpha)) as u8,
                    (color[2] as f32 * alpha + dst[2] as f32 * (1.0 - alpha)) as u8,
                ];
                rgb.put_pixel(xx, yy, Rgb(blended));
            }
        }

        // Draw crisp white text glyphs.
        let mut cursor_x = bx + pad;
        let cursor_y = by + pad;
        for ch in text.chars() {
            let bits = glyph_5x7(ch);
            for (row, &row_bits) in bits.iter().enumerate() {
                for col in 0..5u32 {
                    if (row_bits >> (4 - col)) & 1 == 1 {
                        for sy in 0..font_scale {
                            for sx in 0..font_scale {
                                let px = cursor_x + col * font_scale + sx;
                                let py = cursor_y + (row as u32) * font_scale + sy;
                                if px < w && py < h {
                                    rgb.put_pixel(px, py, Rgb([255, 255, 255]));
                                }
                            }
                        }
                    }
                }
            }
            cursor_x += glyph_w + font_scale;
        }
    }

    DynamicImage::ImageRgb8(rgb)
}

/// Crop a high-density screen region for 2-stage zoom-in grounding, returning the cropped image
/// and a function to remap cropped normalized coordinates back to full-screen normalized coordinates.
pub fn zoom_crop_region(
    image: &DynamicImage,
    region: NormalizedBBox,
) -> (DynamicImage, NormalizedBBox) {
    let w = image.width().max(1);
    let h = image.height().max(1);
    let pb = region.to_pixels(w, h);
    let cw = pb.x2.saturating_sub(pb.x1).max(16).min(w - pb.x1);
    let ch = pb.y2.saturating_sub(pb.y1).max(16).min(h - pb.y1);
    let cropped = image.crop_imm(pb.x1, pb.y1, cw, ch);
    let actual_norm = NormalizedBBox::from_pixels(
        pb.x1 as f32,
        pb.y1 as f32,
        (pb.x1 + cw) as f32,
        (pb.y1 + ch) as f32,
        w,
        h,
    );
    (cropped, actual_norm)
}

/// Minimal 5x7 uppercase ASCII & digit bitmap font (zero external font dependency).
fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0E],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x0E, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        _ => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_som_overlay_draws_without_panic() {
        let img = DynamicImage::ImageRgb8(RgbImage::from_pixel(320, 200, Rgb([240, 240, 240])));
        let cands = vec![
            SomCandidate {
                code: "A".into(),
                label: "Submit".into(),
                bbox: NormalizedBBox::new(0.1, 0.2, 0.3, 0.4),
            },
            SomCandidate {
                code: "B".into(),
                label: "Cancel".into(),
                bbox: NormalizedBBox::new(0.5, 0.5, 0.8, 0.7),
            },
        ];
        let out = render_som_overlay(&img, &cands, &SomConfig::default());
        assert_eq!(out.width(), 320);
        assert_eq!(out.height(), 200);
        // Verify pixels changed
        assert_ne!(out.to_rgb8().as_raw(), img.to_rgb8().as_raw());
    }

    #[test]
    fn test_zoom_crop_region() {
        let img = DynamicImage::ImageRgb8(RgbImage::from_pixel(1000, 500, Rgb([0, 0, 0])));
        let (cropped, norm) = zoom_crop_region(&img, NormalizedBBox::new(0.2, 0.2, 0.6, 0.8));
        assert_eq!(cropped.width(), 400);
        assert_eq!(cropped.height(), 300);
        assert!((norm.x1 - 0.2).abs() < 1e-3);
        assert!((norm.x2 - 0.6).abs() < 1e-3);
    }
}
