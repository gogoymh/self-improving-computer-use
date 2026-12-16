use anyhow::Result;
use candle_core::{Device, Tensor};
use image::{imageops::FilterType, DynamicImage};

/// Resolution profile for memory/latency tradeoff (PRD: CPU 0.5-0.8MP, GPU up to 1.6MP).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageProfile {
    /// Fast / low-memory CPU profile (max ~0.25 MP -> ~256 vision tokens).
    FastCpu,
    /// Standard CPU profile (max ~0.55 MP -> ~540 vision tokens).
    CpuBalanced,
    /// High-resolution GPU / Metal profile (max ~1.0 MP -> ~1000 vision tokens).
    GpuHigh,
    /// Full native d3 profile (max 1.6 MP -> ~1600 vision tokens).
    Full16Mp,
}

impl ImageProfile {
    pub fn max_pixels(self) -> usize {
        match self {
            ImageProfile::FastCpu => 262_144,
            ImageProfile::CpuBalanced => 550_000,
            ImageProfile::GpuHigh => 1_048_576,
            ImageProfile::Full16Mp => 1_638_400,
        }
    }

    pub fn min_pixels(self) -> usize {
        65_536
    }

    /// Parse a profile name; an unknown name is an error rather than a silent fallback.
    pub fn from_str_name(s: &str) -> Result<Self> {
        Ok(match s.trim().to_ascii_lowercase().as_str() {
            "fast" | "fast-cpu" | "fast_cpu" => Self::FastCpu,
            "cpu" | "balanced" | "cpu-balanced" => Self::CpuBalanced,
            "gpu" | "gpu-high" | "metal" | "cuda" => Self::GpuHigh,
            "full" | "1.6mp" | "full16mp" => Self::Full16Mp,
            _ => anyhow::bail!(
                "unknown image profile '{s}' (expected fast-cpu, cpu-balanced, gpu-high or full)"
            ),
        })
    }
}

/// Preprocessed image patches ready for `Qwen3_5VisionModel`.
#[derive(Debug, Clone)]
pub struct PreparedImage {
    /// Patch matrix `[num_patches, 3 * temporal_patch_size * patch_size * patch_size]` in F32.
    pub pixel_values: Tensor,
    /// `[t, h, w]` patch grid dimensions (before spatial merge).
    pub grid_thw: (usize, usize, usize),
    /// Number of merged visual tokens `(grid_h / merge) * (grid_w / merge)`.
    pub num_vision_tokens: usize,
}

/// Compute smart-resized `(height, width)` divisible by `factor = patch_size * merge_size` (32),
/// matching `Qwen2VLImageProcessorFast::smart_resize`.
pub fn smart_resize(
    height: u32,
    width: u32,
    factor: u32,
    min_pixels: usize,
    max_pixels: usize,
) -> (u32, u32) {
    let mut h_bar = ((height as f64 / factor as f64).round() as u32).max(1) * factor;
    let mut w_bar = ((width as f64 / factor as f64).round() as u32).max(1) * factor;
    let area = (h_bar as usize) * (w_bar as usize);
    if area > max_pixels {
        let beta = ((height as f64 * width as f64) / max_pixels as f64).sqrt();
        h_bar = (((height as f64 / beta) / factor as f64).floor() as u32).max(1) * factor;
        w_bar = (((width as f64 / beta) / factor as f64).floor() as u32).max(1) * factor;
    } else if area < min_pixels {
        let beta = (min_pixels as f64 / (height as f64 * width as f64).max(1.0)).sqrt();
        h_bar = (((height as f64 * beta) / factor as f64).ceil() as u32).max(1) * factor;
        w_bar = (((width as f64 * beta) / factor as f64).ceil() as u32).max(1) * factor;
    }
    (h_bar, w_bar)
}

/// Preprocess a `DynamicImage` into patchified `[N_patches, 1536]` tensor in the exact
/// Qwen2.5-VL / Qwen3.5-VL spatial-merge patch ordering.
pub fn preprocess_image(
    img: &DynamicImage,
    patch_size: usize,
    temporal_patch_size: usize,
    merge_size: usize,
    profile: ImageProfile,
    device: &Device,
) -> Result<PreparedImage> {
    let factor = (patch_size * merge_size) as u32;
    let (new_h, new_w) = smart_resize(
        img.height(),
        img.width(),
        factor,
        profile.min_pixels(),
        profile.max_pixels(),
    );
    let resized = img
        .resize_exact(new_w, new_h, FilterType::CatmullRom)
        .to_rgb8();
    let h = new_h as usize;
    let w = new_w as usize;
    let grid_h = h / patch_size;
    let grid_w = w / patch_size;
    let grid_t = 1usize; // single image duplicated across temporal_patch_size=2

    let raw = resized.as_raw();
    // Normalize pixel -> (val / 255.0 - 0.5) / 0.5 = val / 127.5 - 1.0
    // Patch order matches Qwen2VLImageProcessorFast:
    // (grid_t, grid_h/merge, grid_w/merge, merge, merge, C, temporal_patch_size, patch_size, patch_size)
    let num_patches = grid_t * grid_h * grid_w;
    let patch_dim = 3 * temporal_patch_size * patch_size * patch_size;
    let mut data = Vec::with_capacity(num_patches * patch_dim);

    for bh in 0..(grid_h / merge_size) {
        for bw in 0..(grid_w / merge_size) {
            for mh in 0..merge_size {
                for mw in 0..merge_size {
                    let ph = bh * merge_size + mh;
                    let pw = bw * merge_size + mw;
                    let y0 = ph * patch_size;
                    let x0 = pw * patch_size;
                    for c in 0..3usize {
                        for _t in 0..temporal_patch_size {
                            for dy in 0..patch_size {
                                let row_off = (y0 + dy) * w;
                                for dx in 0..patch_size {
                                    let idx = (row_off + (x0 + dx)) * 3 + c;
                                    let val = (raw[idx] as f32) / 127.5 - 1.0;
                                    data.push(val);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let pixel_values = Tensor::from_vec(data, (num_patches, patch_dim), device)?;
    let num_vision_tokens = (grid_h / merge_size) * (grid_w / merge_size);
    Ok(PreparedImage {
        pixel_values,
        grid_thw: (grid_t, grid_h, grid_w),
        num_vision_tokens,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgb, RgbImage};

    #[test]
    fn test_smart_resize_divisible_by_32() {
        let (h, w) = smart_resize(1080, 1920, 32, 65_536, 262_144);
        assert_eq!(h % 32, 0);
        assert_eq!(w % 32, 0);
        assert!((h as usize) * (w as usize) <= 262_144);
    }

    #[test]
    fn test_preprocess_image_shape() {
        let img = DynamicImage::ImageRgb8(RgbImage::from_pixel(320, 256, Rgb([128, 128, 128])));
        let prep = preprocess_image(&img, 16, 2, 2, ImageProfile::FastCpu, &Device::Cpu).unwrap();
        let (n, d) = prep.pixel_values.dims2().unwrap();
        assert_eq!(d, 3 * 2 * 16 * 16);
        assert_eq!(n, prep.grid_thw.1 * prep.grid_thw.2);
        assert_eq!(prep.num_vision_tokens, n / 4);
    }
}
