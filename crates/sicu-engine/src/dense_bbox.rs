//! Fully convolutional pixel-only detector with stride 4/8/16 feature fusion.
use crate::screen_bbox::Detection;
use anyhow::{ensure, Context, Result};
use candle_core::{Device, Tensor, Var};
use image::{imageops, DynamicImage};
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

pub struct DenseBBox {
    kernels: Vec<Var>,
}

struct Frame {
    input: Tensor,
    width: usize,
    height: usize,
    left: usize,
    top: usize,
}

impl Frame {
    fn new(image: &DynamicImage, device: &Device) -> Result<Self> {
        ensure!(image.width() > 0 && image.height() > 0, "empty image");
        let resized = image
            .resize(SIDE as u32, SIDE as u32, imageops::FilterType::Triangle)
            .to_rgb8();
        let (width, height) = (resized.width() as usize, resized.height() as usize);
        let (left, top) = ((SIDE - width) / 2, (SIDE - height) / 2);
        let mut values = vec![0.; 3 * SIDE * SIDE];
        for (x, y, pixel) in resized.enumerate_pixels() {
            for c in 0..3 {
                values[(c * SIDE + top + y as usize) * SIDE + left + x as usize] =
                    pixel[c] as f32 / 255.;
            }
        }
        Ok(Self {
            input: Tensor::from_vec(values, (1, 3, SIDE, SIDE), device)?,
            width,
            height,
            left,
            top,
        })
    }

    fn center(&self, index: usize) -> Option<(f32, f32)> {
        let x = ((index % GRID) * 4 + 2) as f32 - self.left as f32;
        let y = ((index / GRID) * 4 + 2) as f32 - self.top as f32;
        (x >= 0. && x < self.width as f32 && y >= 0. && y < self.height as f32).then_some((x, y))
    }
}

impl DenseBBox {
    pub fn new(device: &Device, seed: u64) -> Result<Self> {
        // SplitMix64 makes initialization reproducible across devices.
        let mut state = seed;
        let mut kernels = Vec::new();
        for (_, shape) in KERNELS {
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
        Ok(Self { kernels })
    }

    fn forward(&self, frame: &Frame) -> Result<Tensor> {
        let k = &self.kernels;
        let fine = frame.input.conv2d(&k[0], 2, 4, 1, 1)?.relu()?;
        let mid = fine.conv2d(&k[1], 1, 2, 1, 1)?.relu()?;
        let coarse = mid.conv2d(&k[2], 1, 2, 1, 1)?.relu()?;
        let fused = Tensor::cat(
            &[
                fine,
                mid.upsample_nearest2d(GRID, GRID)?,
                coarse.upsample_nearest2d(GRID, GRID)?,
            ],
            1,
        )?;
        Ok(fused.conv2d(&k[3], 0, 1, 1, 1)?.reshape((5, GRID * GRID))?)
    }

    pub fn detect(&self, image: &DynamicImage, budget: usize) -> Result<Vec<Detection>> {
        ensure!((1..=48).contains(&budget), "expected budget 1..48");
        crate::with_autorelease_pool(|| {
            let frame = Frame::new(image, self.kernels[0].device())?;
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
        let tensors = KERNELS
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
        for (name, shape) in KERNELS {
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
        Ok(Self { kernels })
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
        let device = self.kernels[0].device();
        let frame = Frame::new(image, device)?;
        let n = GRID * GRID;
        let mut mask = vec![0f32; n];
        let mut labels = vec![0f32; n];
        let mut distances = vec![0f32; 4 * n];
        let convert = |boxes: &[[f32; 4]]| {
            boxes
                .iter()
                .map(|&b| sicu_core::screen::bbox_from_1000(b).map_err(anyhow::Error::msg))
                .collect::<Result<Vec<_>>>()
        };
        let bg = convert(background)?;
        let ignore = convert(ignored)?;
        let mut pos = convert(positives)?;
        pos.sort_by(|a, b| (a.width() * a.height()).total_cmp(&(b.width() * b.height())));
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
        for target in pos {
            let center = target.center();
            let col = ((center.x * frame.width as f32 + frame.left as f32) / 4.).floor() as usize;
            let row = ((center.y * frame.height as f32 + frame.top as f32) / 4.).floor() as usize;
            if col >= GRID || row >= GRID {
                continue;
            }
            let i = row * GRID + col;
            let Some((x, y)) = frame.center(i) else {
                continue;
            };
            let (w, h) = (frame.width as f32, frame.height as f32);
            if labels[i] > 0. || ignore.iter().any(|r| contains(r, x / w, y / h)) {
                continue;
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
        let focal = ((((fg * -0.25)? + (bg * -0.75)?)? * mask)?.sum_all()? / f64::from(count))?;
        if positives == 0. {
            return Ok(Some(focal));
        }
        let actual = (output.narrow(0, 1, 4)?.clamp(-6f32, 6f32)?.exp()? * 4.)?;
        let expected = Tensor::from_vec(distances, (4, n), device)?;
        let area = |d: &Tensor| -> candle_core::Result<Tensor> {
            (d.get(0)? + d.get(2)?)? * (d.get(1)? + d.get(3)?)?
        };
        let overlap = area(&actual.minimum(&expected)?)?;
        let union = ((area(&actual)? + area(&expected)?)? - &overlap)?;
        let localization =
            (((1. - (&overlap / union)?)? * labels)?.sum_all()? / f64::from(positives))?;
        Ok(Some((focal + localization)?))
    }

    pub fn optimizer(&self) -> Result<crate::Optimizer> {
        crate::Optimizer::new(
            crate::OptimizerConfig::default().kind(),
            &self.kernels.iter().collect::<Vec<_>>(),
        )
    }

    pub fn update(&self, loss: &Tensor, optimizer: &mut crate::Optimizer, lr: f64) -> Result<f32> {
        ensure!(
            loss.to_scalar::<f32>()?.is_finite(),
            "non-finite dense loss"
        );
        let config = crate::OptimizerConfig::default().with_lr(lr);
        config.validate()?;
        let grads = loss.backward()?;
        let vars = self.kernels.iter().collect::<Vec<_>>();
        let gradients = vars
            .iter()
            .map(|v| grads.get(v.as_tensor()))
            .collect::<Vec<_>>();
        optimizer.step(&vars, &gradients, &config)
    }
}

impl DenseBBox {
    pub fn save_optimizer(&self, optimizer: &crate::Optimizer, path: &Path) -> Result<()> {
        let mut tensors = std::collections::HashMap::new();
        optimizer.write_state(&mut tensors)?;
        candle_core::safetensors::save(&tensors, path)?;
        self.load_optimizer(path)?;
        Ok(())
    }

    pub fn load_optimizer(&self, path: &Path) -> Result<crate::Optimizer> {
        let tensors = candle_core::safetensors::load(path, self.kernels[0].device())?;
        for (key, tensor) in &tensors {
            if key == "steps" {
                let steps = tensor.to_vec1::<i64>()?;
                ensure!(steps.len() == 1 && steps[0] >= 0, "invalid optimizer step");
            } else {
                ensure!(
                    tensor
                        .flatten_all()?
                        .to_vec1::<f32>()?
                        .iter()
                        .all(|v| v.is_finite()),
                    "invalid optimizer moment"
                );
            }
        }
        let mut optimizer = self.optimizer()?;
        optimizer.read_state(&tensors)?;
        Ok(optimizer)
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
