//! Deterministic screen-space transforms. Coordinates use the annotation scale 0..1000.
use image::{DynamicImage, Rgb, RgbImage};
use serde::Serialize;
use sha2::{Digest, Sha256};

#[derive(Clone, Debug, Serialize)]
pub struct Augmentation {
    pub enabled: bool,
    pub seed: u64,
    pub scale: bool,
    pub crop: bool,
    pub translate: bool,
    pub brightness: bool,
    pub contrast: bool,
    pub resolutions: Vec<u32>,
}

impl Default for Augmentation {
    fn default() -> Self {
        Self {
            enabled: true,
            seed: 17,
            scale: true,
            crop: true,
            translate: true,
            brightness: true,
            contrast: true,
            resolutions: vec![],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transform {
    pub zoom: f32,
    pub dx: f32,
    pub dy: f32,
    pub brightness: f32,
    pub contrast: f32,
    pub resolution: Option<u32>,
}

impl Augmentation {
    pub fn sample(&self, exposure: usize, index: usize) -> Transform {
        let mut t = Transform {
            zoom: 1.,
            dx: 0.,
            dy: 0.,
            brightness: 1.,
            contrast: 1.,
            resolution: None,
        };
        if !self.enabled {
            return t;
        }
        let hash = Sha256::digest(format!("{}/{exposure}/{index}", self.seed));
        let unit = |i: usize| hash[i] as f32 / 255.;
        let choices: Vec<_> = [self.scale, self.crop, self.translate]
            .into_iter()
            .enumerate()
            .filter_map(|(i, on)| on.then_some(i))
            .collect();
        if !choices.is_empty() {
            match choices[hash[0] as usize % choices.len()] {
                0 => t.zoom = 0.75 + 0.75 * unit(1),
                1 => {
                    t.zoom = 1. / (0.7 + 0.3 * unit(1)).sqrt();
                    t.dx = (unit(2) - 0.5) * (t.zoom - 1.);
                    t.dy = (unit(3) - 0.5) * (t.zoom - 1.);
                }
                _ => {
                    t.dx = 0.2 * unit(2) - 0.1;
                    t.dy = 0.2 * unit(3) - 0.1;
                }
            }
        }
        if self.brightness && (!self.contrast || hash[4] % 2 == 0) {
            t.brightness = 0.85 + 0.3 * unit(5);
        } else if self.contrast {
            t.contrast = 0.85 + 0.3 * unit(5);
        }
        if !self.resolutions.is_empty() {
            t.resolution = Some(self.resolutions[hash[6] as usize % self.resolutions.len()]);
        }
        t
    }
}

impl Transform {
    pub fn bbox(self, b: [f32; 4]) -> Option<([f32; 4], bool)> {
        if self.zoom == 1. && self.dx == 0. && self.dy == 0. {
            return Some((b, false));
        }
        let mut out = b;
        let mut clipped = false;
        for (i, c) in out.iter_mut().enumerate() {
            let v =
                (*c - 500.) * self.zoom + 500. + 1000. * if i % 2 == 0 { self.dx } else { self.dy };
            *c = v.clamp(0., 1000.);
            clipped |= *c != v;
        }
        (out[0] < out[2] && out[1] < out[3]).then_some((out, clipped))
    }
    pub fn image(self, image: DynamicImage) -> DynamicImage {
        if self.zoom == 1.
            && self.dx == 0.
            && self.dy == 0.
            && self.brightness == 1.
            && self.contrast == 1.
        {
            return image;
        }
        let src = image.into_rgb8();
        let (w, h) = src.dimensions();
        let inverse = |i: u32, n: u32, shift: f32| {
            (((i as f32 + 0.5) / n as f32 - 0.5 - shift) / self.zoom + 0.5) * n as f32
        };
        RgbImage::from_fn(w, h, |x, y| {
            let (sx, sy) = (inverse(x, w, self.dx), inverse(y, h, self.dy));
            if sx < 0. || sy < 0. || sx >= w as f32 || sy >= h as f32 {
                return Rgb([0; 3]);
            }
            Rgb(src.get_pixel(sx as u32, sy as u32).0.map(|v| {
                (((v as f32 - 127.5) * self.contrast + 127.5) * self.brightness)
                    .round()
                    .clamp(0., 255.) as u8
            }))
        })
        .into()
    }
}
