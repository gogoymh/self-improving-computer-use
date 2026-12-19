//! Fully convolutional pixel-only detector with stride 4/8/16 feature fusion.
use crate::screen_bbox::Detection;
use anyhow::{ensure, Context, Result};
use candle_core::{Device, Tensor, Var};
use image::{imageops, DynamicImage, GenericImageView, Pixel, RgbImage};
use sicu_core::coords::NormalizedBBox as Rect;
use std::{io::Write, path::Path};

const SIDE: usize = 192;
const GRID: usize = SIDE / 4;
const KERNELS: [(&str, [usize; 4]); 4] = [
    ("dense_v1.stride4", [8, 3, 5, 5]),
    ("dense_v1.stride8", [8, 8, 3, 3]),
    ("dense_v1.stride16", [8, 8, 3, 3]),
    ("dense_v1.head", [5, 24, 1, 1]),
];

const WIDE: [(&str, [usize; 4]); 4] = [
    ("dense_v2.stride4", [48, 3, 5, 5]),
    ("dense_v2.stride8", [48, 48, 3, 3]),
    ("dense_v2.stride16", [48, 48, 3, 3]),
    ("dense_v2.head", [7, 144, 1, 1]),
];

const COMPACT: [(&str, [usize; 4]); 4] = [
    ("dense_v2_compact.stride4", [8, 3, 5, 5]),
    ("dense_v2_compact.stride8", [8, 8, 3, 3]),
    ("dense_v2_compact.stride16", [8, 8, 3, 3]),
    ("dense_v2_compact.head", [7, 24, 1, 1]),
];
type Architecture = [(&'static str, [usize; 4]); 4];

pub struct DenseBBox {
    spec: &'static Architecture,
    kernels: Vec<Var>,
}

struct Frame {
    grid: usize,
    input: Tensor,
    width: usize,
    height: usize,
    left: usize,
    top: usize,
}

impl Frame {
    fn new(image: &DynamicImage, device: &Device, side: usize) -> Result<Self> {
        ensure!(image.width() > 0 && image.height() > 0, "empty image");
        let resized = image
            .resize(side as u32, side as u32, imageops::FilterType::Triangle)
            .to_rgb8();
        let (width, height) = (resized.width() as usize, resized.height() as usize);
        let (left, top) = ((side - width) / 2, (side - height) / 2);
        let mut values = vec![0.; 3 * side * side];
        for (x, y, pixel) in resized.enumerate_pixels() {
            for c in 0..3 {
                values[(c * side + top + y as usize) * side + left + x as usize] =
                    pixel[c] as f32 / 255.;
            }
        }
        Ok(Self {
            grid: side / 4,
            input: Tensor::from_vec(values, (1, 3, side, side), device)?,
            width,
            height,
            left,
            top,
        })
    }

    fn center(&self, index: usize) -> Option<(f32, f32)> {
        let x = ((index % self.grid) * 4 + 2) as f32 - self.left as f32;
        let y = ((index / self.grid) * 4 + 2) as f32 - self.top as f32;
        (x >= 0. && x < self.width as f32 && y >= 0. && y < self.height as f32).then_some((x, y))
    }
}

impl DenseBBox {
    pub fn new(device: &Device, seed: u64) -> Result<Self> {
        Self::with_capacity(device, seed, false)
    }

    pub fn with_capacity(device: &Device, seed: u64, wide: bool) -> Result<Self> {
        Self::initialize(device, seed, if wide { &WIDE } else { &KERNELS })
    }

    pub fn compact(device: &Device, seed: u64) -> Result<Self> {
        Self::initialize(device, seed, &COMPACT)
    }

    fn offset_head(&self) -> bool {
        self.spec[3].1[0] == 7
    }

    fn initialize(device: &Device, seed: u64, spec: &'static Architecture) -> Result<Self> {
        // SplitMix64 makes initialization reproducible across devices.
        let mut state = seed;
        let mut kernels = Vec::new();
        for &(_, shape) in spec {
            let scale = (6. / shape[1..].iter().product::<usize>() as f32).sqrt();
            let values = (0..shape.iter().product::<usize>())
                .map(|_| {
                    state = state.wrapping_add(0x9e3779b97f4a7c15);
                    let mut z = state;
                    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
                    let u = ((z ^ (z >> 31)) >> 40) as f32 / 16777216.;
                    (2. * u - 1.) * scale
                })
                .collect();
            kernels.push(Var::from_tensor(&Tensor::from_vec(
                values,
                &shape[..],
                device,
            )?)?);
        }
        Ok(Self { kernels, spec })
    }

    fn forward(&self, frame: &Frame) -> Result<Tensor> {
        let k = &self.kernels;
        let fine = frame.input.conv2d(&k[0], 2, 4, 1, 1)?.relu()?;
        let mid = fine.conv2d(&k[1], 1, 2, 1, 1)?.relu()?;
        let coarse = mid.conv2d(&k[2], 1, 2, 1, 1)?.relu()?;
        let fused = Tensor::cat(
            &[
                fine,
                mid.upsample_nearest2d(frame.grid, frame.grid)?,
                coarse.upsample_nearest2d(frame.grid, frame.grid)?,
            ],
            1,
        )?;
        Ok(fused.conv2d(&k[3], 0, 1, 1, 1)?.reshape((
            if self.offset_head() { 7 } else { 5 },
            frame.grid * frame.grid,
        ))?)
    }

    pub fn detect(&self, image: &DynamicImage, budget: usize) -> Result<Vec<Detection>> {
        ensure!((1..=48).contains(&budget), "expected budget 1..48");
        crate::with_autorelease_pool(|| {
            let frame = Frame::new(image, self.kernels[0].device(), SIDE)?;
            let output = self.forward(&frame)?.to_vec2::<f32>()?;
            ensure!(
                output.iter().flatten().all(|v| v.is_finite()),
                "non-finite dense output"
            );
            let mut indices: Vec<_> = (0..GRID * GRID).collect();
            indices.sort_by(|a, b| output[0][*b].total_cmp(&output[0][*a]));
            let mut selected = Vec::new();
            let mut boxes: Vec<Rect> = Vec::new();
            for i in indices {
                let Some((x, y)) = frame.center(i) else {
                    continue;
                };
                let (x, y) = if self.offset_head() {
                    (
                        x + output[5][i].clamp(-4., 4.) * 4.,
                        y + output[6][i].clamp(-4., 4.) * 4.,
                    )
                } else {
                    (x, y)
                };
                let d = |c: usize| output[c][i].clamp(-6., 6.).exp() * 4.;
                let norm = |v: f32, n: usize| (1000. * v / n as f32).round().clamp(0., 1000.);
                let bbox = [
                    norm(x - d(1), frame.width),
                    norm(y - d(2), frame.height),
                    norm(x + d(3), frame.width),
                    norm(y + d(4), frame.height),
                ];
                let Ok(rect) = sicu_core::screen::bbox_from_1000(bbox) else {
                    continue;
                };
                if boxes.iter().any(|b| b.iou(rect) > 0.55) {
                    continue;
                }
                boxes.push(rect);
                selected.push(Detection {
                    bbox,
                    confidence: 1. / (1. + (-output[0][i]).exp()),
                });
                if selected.len() == budget {
                    break;
                }
            }
            Ok(selected)
        })
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        let mut temp = tempfile::NamedTempFile::new_in(
            path.parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or(Path::new(".")),
        )?;
        let spec = self.spec;
        let tensors = spec
            .iter()
            .zip(&self.kernels)
            .map(|((name, _), var)| (*name, var.as_tensor()));
        temp.write_all(&safetensors::tensor::serialize(tensors, None)?)?;
        temp.as_file().sync_all()?;
        Self::load(temp.path(), &Device::Cpu)?;
        temp.persist_noclobber(path)?;
        Ok(())
    }

    pub fn load(path: &Path, device: &Device) -> Result<Self> {
        let mut tensors = candle_core::safetensors::load(path, device)?;
        let mut kernels = Vec::new();
        let spec = if tensors.contains_key(WIDE[0].0) {
            &WIDE
        } else if tensors.contains_key(COMPACT[0].0) {
            &COMPACT
        } else {
            &KERNELS
        };
        for &(name, shape) in spec {
            let tensor = tensors.remove(name).context("missing dense kernel")?;
            ensure!(
                tensor.dims() == shape && tensor.dtype() == candle_core::DType::F32,
                "invalid dense kernel"
            );
            ensure!(
                tensor
                    .flatten_all()?
                    .to_vec1::<f32>()?
                    .iter()
                    .all(|v| v.is_finite()),
                "non-finite dense kernel"
            );
            kernels.push(Var::from_tensor(&tensor)?);
        }
        ensure!(tensors.is_empty(), "unexpected dense tensors");
        Ok(Self { kernels, spec })
    }
}

/// Build a masked focal and intersection-over-union objective. Coordinates are on
/// the original image in [0,1000]. Smaller boxes take priority on center collisions.
impl DenseBBox {
    pub fn loss(
        &self,
        image: &DynamicImage,
        positives: &[[f32; 4]],
        background: &[[f32; 4]],
        ignored: &[[f32; 4]],
    ) -> Result<Option<Tensor>> {
        Ok(self
            .loss_details(image, positives, background, ignored, SIDE)?
            .map(|loss| loss.total))
    }

    pub(crate) fn loss_details(
        &self,
        image: &DynamicImage,
        positives: &[[f32; 4]],
        background: &[[f32; 4]],
        ignored: &[[f32; 4]],
        side: usize,
    ) -> Result<Option<crate::bbox_train::ScreenLoss>> {
        let mut loss = self.grid_loss(image, positives, background, ignored, side)?;
        let mut matched = vec![false; positives.len()];
        if let Some(base) = &loss {
            for &i in &base.label_indices {
                matched[i] = true;
            }
        }
        let mut parts = usize::from(loss.is_some());
        for (index, &target) in positives.iter().enumerate() {
            if matched[index] {
                continue;
            }
            let rect = sicu_core::screen::bbox_from_1000(target).map_err(anyhow::Error::msg)?;
            if ignored
                .iter()
                .any(|b| sicu_core::screen::bbox_from_1000(*b).is_ok_and(|r| r.iou(rect) > 0.))
            {
                continue;
            }
            // A stride cell cannot represent every subpixel label or arbitrarily
            // many colliding labels. Learn from a local crop with visible context.
            // Edges are replicated, retaining a centered target at screen borders.
            let center = rect.center();
            let crop = RgbImage::from_fn(32, 32, |x, y| {
                let pixel = |pos: u32, mid: f32, extent: f32, size: u32| {
                    ((mid + ((pos as f32 + 0.5) / 32. - 0.5) * 2. * extent) * size as f32)
                        .floor()
                        .clamp(0., size as f32 - 1.) as u32
                };
                image
                    .get_pixel(
                        pixel(x, center.x, rect.width(), image.width()),
                        pixel(y, center.y, rect.height(), image.height()),
                    )
                    .to_rgb()
            });
            let mut extra = self
                .grid_loss(
                    &DynamicImage::ImageRgb8(crop),
                    &[[250., 250., 750., 750.]],
                    &[],
                    &[],
                    32,
                )?
                .context("missing centered crop supervision")?;
            extra.label_indices = vec![index];
            if let Some(base) = &mut loss {
                base.total = (&base.total + extra.total)?;
                base.classification += extra.classification;
                base.regression += extra.regression;
                base.positives += extra.positives;
                base.label_indices.push(index);
            } else {
                loss = Some(extra);
            }
            parts += 1;
        }
        if parts > 1 {
            let value = loss.as_mut().context("missing crop loss")?;
            value.total = (&value.total / parts as f64)?;
            value.classification /= parts as f32;
            value.regression /= parts as f32;
        }
        Ok(loss)
    }

    fn grid_loss(
        &self,
        image: &DynamicImage,
        positives: &[[f32; 4]],
        background: &[[f32; 4]],
        ignored: &[[f32; 4]],
        side: usize,
    ) -> Result<Option<crate::bbox_train::ScreenLoss>> {
        let device = self.kernels[0].device();
        let frame = Frame::new(image, device, side)?;
        let n = frame.grid * frame.grid;
        let mut mask = vec![0f32; n];
        let mut labels = vec![0f32; n];
        let mut offsets = vec![0.; 2 * n];
        let mut distances = vec![0f32; 4 * n];
        let convert = |boxes: &[[f32; 4]]| {
            boxes
                .iter()
                .map(|&b| sicu_core::screen::bbox_from_1000(b).map_err(anyhow::Error::msg))
                .collect::<Result<Vec<_>>>()
        };
        let bg = convert(background)?;
        let ignore = convert(ignored)?;
        let mut pos: Vec<_> = convert(positives)?.into_iter().enumerate().collect();
        let mut label_indices = Vec::new();
        pos.sort_by(|(_, a), (_, b)| (a.width() * a.height()).total_cmp(&(b.width() * b.height())));
        let contains = |r: &Rect, x: f32, y: f32| r.x1 <= x && x <= r.x2 && r.y1 <= y && y <= r.y2;
        for (i, m) in mask.iter_mut().enumerate() {
            let Some((x, y)) = frame.center(i) else {
                continue;
            };
            let (x, y) = (x / frame.width as f32, y / frame.height as f32);
            if !ignore.iter().any(|r| contains(r, x, y)) && bg.iter().any(|r| contains(r, x, y)) {
                *m = 1.;
            }
        }
        for (index, target) in pos {
            if ignore.iter().any(|r| target.iou(*r) > 0.) {
                continue;
            }
            let center = target.center();
            let col = ((center.x * frame.width as f32 + frame.left as f32) / 4.).floor() as usize;
            let row = ((center.y * frame.height as f32 + frame.top as f32) / 4.).floor() as usize;
            if col >= frame.grid || row >= frame.grid {
                continue;
            }
            let (w, h) = (frame.width as f32, frame.height as f32);
            let valid_cell = |i: usize| {
                let (x, y) = frame.center(i)?;
                (labels[i] == 0. && !ignore.iter().any(|r| contains(r, x / w, y / h)))
                    .then_some((i, x, y))
            };
            let cell = if self.offset_head() {
                // Match only nearby cells whose offset head can reach this center.
                let mut best = None;
                for r in row.saturating_sub(4)..=(row + 4).min(frame.grid - 1) {
                    for c in col.saturating_sub(4)..=(col + 4).min(frame.grid - 1) {
                        if let Some((i, x, y)) = valid_cell(r * frame.grid + c) {
                            let dx = center.x * w - x;
                            let dy = center.y * h - y;
                            let dist = dx * dx + dy * dy;
                            if dx.abs() <= 16.
                                && dy.abs() <= 16.
                                && best.is_none_or(|(d, _, _, _)| dist < d)
                            {
                                best = Some((dist, i, x, y));
                            }
                        }
                    }
                }
                best.map(|(_, i, x, y)| (i, x, y))
            } else {
                valid_cell(row * frame.grid + col)
            };
            let Some((i, mut x, mut y)) = cell else {
                continue;
            };
            if self.offset_head() {
                offsets[i] = (center.x * w - x) / 4.;
                offsets[n + i] = (center.y * h - y) / 4.;
                x = center.x * w;
                y = center.y * h;
            }
            let d = [
                x - target.x1 * w,
                y - target.y1 * h,
                target.x2 * w - x,
                target.y2 * h - y,
            ];
            // A center outside a sub-stride target cannot encode it using positive distances.
            if d.iter().any(|&v| v <= 0.) {
                continue;
            }
            label_indices.push(index);
            labels[i] = 1.;
            mask[i] = 1.;
            for k in 0..4 {
                distances[k * n + i] = d[k];
            }
        }
        let count: f32 = mask.iter().sum();
        if count == 0. {
            return Ok(None);
        }
        let positives: f32 = labels.iter().sum();
        let output = self.forward(&frame)?;
        let p = candle_nn::ops::sigmoid(&output.get(0)?)?.clamp(1e-6f32, 1. - 1e-6f32)?;
        let labels = Tensor::from_vec(labels, n, device)?;
        let mask = Tensor::from_vec(mask, n, device)?;
        let one_minus_p = (1. - &p)?;
        let fg = ((&one_minus_p.sqr()? * p.log()?)? * &labels)?;
        let bg = ((p.sqr()? * one_minus_p.log()?)? * (1. - &labels)?)?;
        // Normalize the two reviewed classes separately: one positive center must
        // retain its training signal even in a screen with many reviewed pixels.
        let fg_loss = (fg.sum_all()? * (-0.25 / f64::from(positives.max(1.))))?;
        let bg_loss = ((bg * mask)?.sum_all()? * (-0.75 / f64::from((count - positives).max(1.))))?;
        let focal = (fg_loss + bg_loss)?;
        let classification = focal.to_scalar::<f32>()?;
        let details = |total, regression| crate::bbox_train::ScreenLoss {
            total,
            classification,
            regression,
            label_indices,
            label_outcomes: vec![],
            positives: positives as usize,
            background: (count - positives) as usize,
        };
        if positives == 0. {
            return Ok(Some(details(focal, 0.)));
        }
        let actual = (output.narrow(0, 1, 4)?.clamp(-6f32, 6f32)?.exp()? * 4.)?;
        let expected = Tensor::from_vec(distances, (4, n), device)?;
        let area = |d: &Tensor| -> candle_core::Result<Tensor> {
            (d.get(0)? + d.get(2)?)? * (d.get(1)? + d.get(3)?)?
        };
        let overlap = area(&actual.minimum(&expected)?)?;
        let union = ((area(&actual)? + area(&expected)?)? - &overlap)?;
        let center_loss = if self.offset_head() {
            let expected = Tensor::from_vec(offsets, (2, n), device)?;
            let residual = (output.narrow(0, 5, 2)?.clamp(-4f32, 4f32)? - expected)?;
            (residual.sqr()?.broadcast_mul(&labels)?.sum_all()? / (2. * f64::from(positives)))?
        } else {
            Tensor::zeros((), candle_core::DType::F32, device)?
        };
        let localization =
            (((1. - (&overlap / union)?)? * labels)?.sum_all()? / f64::from(positives))?;
        let localization = (localization + center_loss)?;
        let regression = localization.to_scalar::<f32>()?;
        Ok(Some(details((focal + localization)?, regression)))
    }
}

impl crate::bbox_train::Parameters for DenseBBox {
    fn parameters(&self) -> Vec<&Var> {
        self.kernels.iter().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgb, RgbImage};

    #[test]
    fn head_derivative_matches_central_difference() {
        let model = DenseBBox::new(&Device::Cpu, 17).unwrap();
        let image = DynamicImage::ImageRgb8(RgbImage::from_pixel(96, 96, Rgb([150, 130, 220])));
        let loss = || {
            model
                .loss(&image, &[[100., 200., 450., 700.]], &[], &[])
                .unwrap()
                .unwrap()
        };
        let head = &model.kernels[3];
        let grad = loss().backward().unwrap();
        let values = grad
            .get(head.as_tensor())
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let index = values
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
            .unwrap()
            .0;
        let initial = head.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let probe = |offset: f32| {
            let mut changed = initial.clone();
            changed[index] += offset;
            head.set(&Tensor::from_vec(changed, head.shape(), head.device()).unwrap())
                .unwrap();
            loss().to_scalar::<f32>().unwrap()
        };
        let estimate = (probe(0.001) - probe(-0.001)) / 0.002;
        assert!(values[index].abs() > 0.001);
        assert!(
            (estimate - values[index]).abs() < 0.0002 + 0.02 * values[index].abs(),
            "{estimate} vs {}",
            values[index]
        );
    }
}
