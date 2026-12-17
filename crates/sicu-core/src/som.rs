use crate::coords::NormalizedBBox;
use image::{imageops::FilterType, DynamicImage, GenericImageView, Rgb, RgbImage};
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

/// Render a high-contrast, resolution-aware Set-of-Marks overlay for full-screen grounding:
/// scales borders and code badges proportionally to image resolution so labels stay legible
/// after vision preprocessing, and omits the center dot to avoid occluding small icons/text.
pub fn render_enhanced_som_overlay(
    image: &DynamicImage,
    candidates: &[SomCandidate],
) -> DynamicImage {
    let (w, _) = image.dimensions();
    let scale = ((w as f32) / 900.0).ceil().clamp(1.0, 4.0) as u32;
    let cfg = SomConfig {
        // Every answer code of the model can be marked.
        max_candidates: 255,
        border_px: (2 * scale).max(2),
        badge_alpha: 0.90,
        draw_center_point: false,
    };
    render_som_overlay_with_font_scale(image, candidates, &cfg, (2 * scale).max(2))
}

fn render_som_overlay_with_font_scale(
    image: &DynamicImage,
    candidates: &[SomCandidate],
    cfg: &SomConfig,
    font_scale: u32,
) -> DynamicImage {
    let mut rgb: RgbImage = image.to_rgb8();
    let (w, h) = rgb.dimensions();
    if w == 0 || h == 0 || candidates.is_empty() {
        return DynamicImage::ImageRgb8(rgb);
    }

    let border = cfg.border_px.max(1);
    for (idx, cand) in candidates.iter().take(cfg.max_candidates).enumerate() {
        if cand.bbox.width() < 1e-4 && cand.bbox.height() < 1e-4 {
            continue;
        }
        let color = PALETTE[idx % PALETTE.len()];
        let pb = cand.bbox.to_pixels(w, h);
        // Outward-offset border by 2px so target text/icon pixels are not occluded
        let x1 = pb.x1.saturating_sub(2).min(w.saturating_sub(1));
        let y1 = pb.y1.saturating_sub(2).min(h.saturating_sub(1));
        let x2 = pb.x2.saturating_add(2).min(w.saturating_sub(1)).max(x1);
        let y2 = pb.y2.saturating_add(2).min(h.saturating_sub(1)).max(y1);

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
            y2.saturating_add(1).min(h.saturating_sub(badge_h.max(1)))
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

/// Render a native-resolution 2-stage Candidate Zoom Grid (contact sheet) where each
/// visual candidate gets a crisp context crop with a bold code header (`A`, `B`, `C`, ...)
/// and a non-occluding outline around the exact target UI element.
pub fn render_candidate_zoom_grid(
    image: &DynamicImage,
    candidates: &[SomCandidate],
) -> Option<DynamicImage> {
    let (img_w, img_h) = image.dimensions();
    if img_w == 0 || img_h == 0 {
        return None;
    }

    let visual_cands: Vec<(usize, &SomCandidate)> = candidates
        .iter()
        .enumerate()
        .filter(|(_, c)| c.bbox.width() >= 1e-4 || c.bbox.height() >= 1e-4)
        .take(16)
        .collect();
    if visual_cands.is_empty() {
        return None;
    }

    let k = visual_cands.len();
    let cols: u32 = if k <= 4 { k as u32 } else { 4 };
    let rows: u32 = (k as u32).div_ceil(cols);

    let tile_w: u32 = 256;
    let header_h: u32 = 26;
    let crop_h_dst: u32 = 166;
    let tile_h: u32 = header_h + crop_h_dst;
    let gap: u32 = 4;

    let canvas_w = cols * tile_w + (cols + 1) * gap;
    let canvas_h = rows * tile_h + (rows + 1) * gap;
    let mut canvas = RgbImage::from_pixel(canvas_w, canvas_h, Rgb([28, 28, 32]));
    let target_aspect = (tile_w as f32) / (crop_h_dst as f32);

    for (slot, &(orig_idx, cand)) in visual_cands.iter().enumerate() {
        let col = (slot as u32) % cols;
        let row = (slot as u32) / cols;
        let ox = gap + col * (tile_w + gap);
        let oy = gap + row * (tile_h + gap);
        let color = PALETTE[orig_idx % PALETTE.len()];

        // 1. Draw header banner with large crisp code label
        for yy in oy..(oy + header_h) {
            for xx in ox..(ox + tile_w) {
                canvas.put_pixel(xx, yy, Rgb(color));
            }
        }
        let text = cand.code.to_ascii_uppercase();
        let font_scale = 2u32;
        let glyph_w = 5 * font_scale;
        let glyph_h = 7 * font_scale;
        let total_text_w = (text.len() as u32) * (glyph_w + font_scale);
        let mut cursor_x = ox + (tile_w.saturating_sub(total_text_w)) / 2;
        let cursor_y = oy + (header_h.saturating_sub(glyph_h)) / 2;
        for ch in text.chars() {
            let bits = glyph_5x7(ch);
            for (r_i, &row_bits) in bits.iter().enumerate() {
                for c_i in 0..5u32 {
                    if (row_bits >> (4 - c_i)) & 1 == 1 {
                        for sy in 0..font_scale {
                            for sx in 0..font_scale {
                                let px = cursor_x + c_i * font_scale + sx;
                                let py = cursor_y + (r_i as u32) * font_scale + sy;
                                if px < canvas_w && py < canvas_h {
                                    canvas.put_pixel(px, py, Rgb([255, 255, 255]));
                                }
                            }
                        }
                    }
                }
            }
            cursor_x += glyph_w + font_scale;
        }

        // 2. Compute generous native-resolution context crop around candidate bbox
        let pb = cand.bbox.to_pixels(img_w, img_h);
        let bw = pb.x2.saturating_sub(pb.x1).max(8) as f32;
        let bh = pb.y2.saturating_sub(pb.y1).max(8) as f32;
        let mut cw = (bw * 3.0).max(256.0).min(img_w as f32);
        let mut ch = (bh * 3.0).max(166.0).min(img_h as f32);

        if cw / ch < target_aspect {
            cw = (ch * target_aspect).min(img_w as f32);
        } else {
            ch = (cw / target_aspect).min(img_h as f32);
        }

        let cx = ((pb.x1 + pb.x2) as f32) * 0.5;
        let cy = ((pb.y1 + pb.y2) as f32) * 0.5;
        let cw_u = (cw.round() as u32).clamp(16.min(img_w), img_w);
        let ch_u = (ch.round() as u32).clamp(16.min(img_h), img_h);
        let crop_x1 = (cx - cw * 0.5).round().clamp(0.0, (img_w - cw_u) as f32) as u32;
        let crop_y1 = (cy - ch * 0.5).round().clamp(0.0, (img_h - ch_u) as f32) as u32;

        let cropped = image
            .crop_imm(crop_x1, crop_y1, cw_u, ch_u)
            .resize_exact(tile_w, crop_h_dst, FilterType::CatmullRom)
            .to_rgb8();

        // Blit resized crop into tile body
        let body_y = oy + header_h;
        for yy in 0..crop_h_dst {
            for xx in 0..tile_w {
                canvas.put_pixel(ox + xx, body_y + yy, *cropped.get_pixel(xx, yy));
            }
        }

        // 3. Draw crisp non-occluding outline around the exact target box inside the tile
        let sx = (tile_w as f32) / (cw_u as f32);
        let sy = (crop_h_dst as f32) / (ch_u as f32);
        let rel_x1 = ((pb.x1.saturating_sub(crop_x1) as f32) * sx).floor() as u32;
        let rel_y1 = ((pb.y1.saturating_sub(crop_y1) as f32) * sy).floor() as u32;
        let rel_x2 = ((pb.x2.saturating_sub(crop_x1) as f32) * sx).ceil() as u32;
        let rel_y2 = ((pb.y2.saturating_sub(crop_y1) as f32) * sy).ceil() as u32;

        let tx1 = rel_x1.saturating_sub(2).min(tile_w.saturating_sub(1));
        let ty1 = rel_y1.saturating_sub(2).min(crop_h_dst.saturating_sub(1));
        let tx2 = rel_x2
            .saturating_add(2)
            .min(tile_w.saturating_sub(1))
            .max(tx1);
        let ty2 = rel_y2
            .saturating_add(2)
            .min(crop_h_dst.saturating_sub(1))
            .max(ty1);

        // White 1px outer halo + 2px bright red/palette inner border for contrast on any theme
        let draw_rect = |img: &mut RgbImage, x1: u32, y1: u32, x2: u32, y2: u32, c: [u8; 3]| {
            for x in x1..=x2 {
                img.put_pixel(ox + x, body_y + y1, Rgb(c));
                img.put_pixel(ox + x, body_y + y2, Rgb(c));
            }
            for y in y1..=y2 {
                img.put_pixel(ox + x1, body_y + y, Rgb(c));
                img.put_pixel(ox + x2, body_y + y, Rgb(c));
            }
        };
        draw_rect(
            &mut canvas,
            tx1.saturating_sub(1),
            ty1.saturating_sub(1),
            (tx2 + 1).min(tile_w - 1),
            (ty2 + 1).min(crop_h_dst - 1),
            [255, 255, 255],
        );
        draw_rect(&mut canvas, tx1, ty1, tx2, ty2, [235, 45, 55]);
        if tx2 > tx1 + 2 && ty2 > ty1 + 2 {
            draw_rect(
                &mut canvas,
                tx1 + 1,
                ty1 + 1,
                tx2 - 1,
                ty2 - 1,
                [235, 45, 55],
            );
        }
    }

    Some(DynamicImage::ImageRgb8(canvas))
}

/// Render a native-resolution `320x224` close-up crop centered on a single candidate bbox,
/// outlining the exact target UI element with a non-occluding red border + white halo.
pub fn render_single_candidate_crop(image: &DynamicImage, bbox: NormalizedBBox) -> DynamicImage {
    let (img_w, img_h) = image.dimensions();
    let dst_w: u32 = 320;
    let dst_h: u32 = 224;
    if img_w == 0 || img_h == 0 {
        return DynamicImage::ImageRgb8(RgbImage::from_pixel(dst_w, dst_h, Rgb([0, 0, 0])));
    }

    let pb = bbox.to_pixels(img_w, img_h);
    let bw = pb.x2.saturating_sub(pb.x1).max(12) as f32;
    let bh = pb.y2.saturating_sub(pb.y1).max(12) as f32;
    let target_aspect = (dst_w as f32) / (dst_h as f32);

    let mut cw = (bw * 3.5).max(dst_w as f32).min(img_w as f32);
    let mut ch = (bh * 3.5).max(dst_h as f32).min(img_h as f32);
    if cw / ch < target_aspect {
        cw = (ch * target_aspect).min(img_w as f32);
    } else {
        ch = (cw / target_aspect).min(img_h as f32);
    }

    let cx = ((pb.x1 + pb.x2) as f32) * 0.5;
    let cy = ((pb.y1 + pb.y2) as f32) * 0.5;
    // `clamp(16, side)` would panic on a screenshot narrower than 16 pixels.
    let cw_u = (cw.round() as u32).clamp(16.min(img_w), img_w);
    let ch_u = (ch.round() as u32).clamp(16.min(img_h), img_h);
    let crop_x1 = (cx - cw * 0.5).round().clamp(0.0, (img_w - cw_u) as f32) as u32;
    let crop_y1 = (cy - ch * 0.5).round().clamp(0.0, (img_h - ch_u) as f32) as u32;

    let mut out = image
        .crop_imm(crop_x1, crop_y1, cw_u, ch_u)
        .resize_exact(dst_w, dst_h, FilterType::CatmullRom)
        .to_rgb8();

    let sx = (dst_w as f32) / (cw_u as f32);
    let sy = (dst_h as f32) / (ch_u as f32);
    let rel_x1 = ((pb.x1.saturating_sub(crop_x1) as f32) * sx).floor() as u32;
    let rel_y1 = ((pb.y1.saturating_sub(crop_y1) as f32) * sy).floor() as u32;
    let rel_x2 = ((pb.x2.saturating_sub(crop_x1) as f32) * sx).ceil() as u32;
    let rel_y2 = ((pb.y2.saturating_sub(crop_y1) as f32) * sy).ceil() as u32;

    let tx1 = rel_x1.saturating_sub(3).min(dst_w.saturating_sub(1));
    let ty1 = rel_y1.saturating_sub(3).min(dst_h.saturating_sub(1));
    let tx2 = rel_x2
        .saturating_add(3)
        .min(dst_w.saturating_sub(1))
        .max(tx1);
    let ty2 = rel_y2
        .saturating_add(3)
        .min(dst_h.saturating_sub(1))
        .max(ty1);

    let draw_rect = |img: &mut RgbImage, x1: u32, y1: u32, x2: u32, y2: u32, c: [u8; 3]| {
        for x in x1..=x2 {
            img.put_pixel(x, y1, Rgb(c));
            img.put_pixel(x, y2, Rgb(c));
        }
        for y in y1..=y2 {
            img.put_pixel(x1, y, Rgb(c));
            img.put_pixel(x2, y, Rgb(c));
        }
    };
    draw_rect(
        &mut out,
        tx1.saturating_sub(1),
        ty1.saturating_sub(1),
        (tx2 + 1).min(dst_w - 1),
        (ty2 + 1).min(dst_h - 1),
        [255, 255, 255],
    );
    draw_rect(&mut out, tx1, ty1, tx2, ty2, [235, 35, 45]);
    if tx2 > tx1 + 2 && ty2 > ty1 + 2 {
        draw_rect(&mut out, tx1 + 1, ty1 + 1, tx2 - 1, ty2 - 1, [235, 35, 45]);
    }

    DynamicImage::ImageRgb8(out)
}

/// Crop a high-density screen region for 2-stage zoom-in grounding, returning the cropped image
/// and a function to remap cropped normalized coordinates back to full-screen normalized coordinates.
///
/// The crop is never empty: a region with NaN corners, of zero size or at the very edge becomes
/// the nearest crop of at least 16 pixels (or the whole image when it is smaller).
pub fn zoom_crop_region(
    image: &DynamicImage,
    region: NormalizedBBox,
) -> (DynamicImage, NormalizedBBox) {
    let w = image.width().max(1);
    let h = image.height().max(1);
    let pb = region.to_pixels(w, h);
    let (min_w, min_h) = (16.min(w), 16.min(h));
    let x1 = pb.x1.min(w - min_w);
    let y1 = pb.y1.min(h - min_h);
    let cw = pb.x2.saturating_sub(x1).max(min_w).min(w - x1);
    let ch = pb.y2.saturating_sub(y1).max(min_h).min(h - y1);
    let cropped = image.crop_imm(x1, y1, cw, ch);
    let actual_norm = NormalizedBBox::from_pixels(
        x1 as f32,
        y1 as f32,
        (x1 + cw) as f32,
        (y1 + ch) as f32,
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

    #[test]
    fn bbox_guard_crops_never_panic_on_bad_boxes_or_tiny_screens() {
        let boxes = [
            NormalizedBBox {
                x1: f32::NAN,
                y1: 0.1,
                x2: 0.5,
                y2: 0.5,
            },
            NormalizedBBox {
                x1: 0.1,
                y1: 0.1,
                x2: f32::INFINITY,
                y2: 0.5,
            },
            NormalizedBBox {
                x1: f32::NEG_INFINITY,
                y1: -3.0,
                x2: 0.2,
                y2: 9.0,
            },
            NormalizedBBox {
                x1: 0.8,
                y1: 0.8,
                x2: 0.2,
                y2: 0.2,
            },
            NormalizedBBox {
                x1: 1.0,
                y1: 1.0,
                x2: 1.0,
                y2: 1.0,
            },
            NormalizedBBox::new(0.0, 0.0, 0.0, 0.0),
            NormalizedBBox::new(0.1, 0.1, 0.4, 0.4),
        ];
        for (w, h) in [
            (1, 1),
            (2, 9),
            (8, 8),
            (15, 15),
            (16, 16),
            (300, 20),
            (1920, 1080),
        ] {
            let img = DynamicImage::ImageRgb8(RgbImage::from_pixel(w, h, Rgb([9, 9, 9])));
            let marks: Vec<SomCandidate> = boxes
                .iter()
                .enumerate()
                .map(|(i, &bbox)| SomCandidate {
                    code: format!("{i}"),
                    label: String::new(),
                    bbox,
                })
                .collect();
            let _ = render_som_overlay(&img, &marks, &SomConfig::default());
            let _ = render_enhanced_som_overlay(&img, &marks);
            let _ = render_candidate_zoom_grid(&img, &marks);
            for &b in &boxes {
                let crop = render_single_candidate_crop(&img, b);
                assert_eq!((crop.width(), crop.height()), (320, 224));
                let (region, norm) = zoom_crop_region(&img, b);
                assert!(region.width() >= 1 && region.height() >= 1, "{w}x{h} {b:?}");
                assert!(norm.x1.is_finite() && norm.x2 <= 1.0, "{norm:?}");
            }
        }
    }

    #[test]
    fn test_candidate_zoom_grid_renders_contact_sheet() {
        let img = DynamicImage::ImageRgb8(RgbImage::from_pixel(1920, 1080, Rgb([240, 240, 240])));
        let cands: Vec<SomCandidate> = (0..8)
            .map(|i| {
                let x = 0.05 + (i as f32) * 0.1;
                SomCandidate {
                    code: ((b'A' + i as u8) as char).to_string(),
                    label: format!("UI element {}", i + 1),
                    bbox: NormalizedBBox::new(x, 0.2, x + 0.05, 0.25),
                }
            })
            .collect();
        let grid = render_candidate_zoom_grid(&img, &cands).expect("grid should render");
        assert_eq!(grid.width(), 4 * 256 + 5 * 4);
        assert_eq!(grid.height(), 2 * (26 + 166) + 3 * 4);
    }
}
