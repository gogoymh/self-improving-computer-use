//! A 2×2 training canvas assembled only from the training manifest.
use super::{Augmentation, Dataset};
use anyhow::{ensure, Context, Result};
use image::{imageops, DynamicImage, Rgb, RgbImage};
use sha2::{Digest, Sha256};

pub struct Mosaic {
    pub image: DynamicImage,
    pub labels: Vec<[f32; 4]>,
    pub background: Vec<[f32; 4]>,
    pub ignore: Vec<[f32; 4]>,
    complete_regions: Vec<[f32; 4]>,
    pub sources: Vec<(usize, usize)>, // index and original label count, in tile order
    kept: Vec<usize>,
    outcomes: Vec<String>,
}
impl Mosaic {
    pub fn loss(
        &self,
        model: &crate::yolox::YoloxS,
    ) -> Result<Option<crate::bbox_train::ScreenLoss>> {
        let loss = model.loss_with_coverage(
            &self.image,
            &self.labels,
            &self.background,
            &self.ignore,
            &self.complete_regions,
        )?;
        Ok(self.restore_label_ids(loss))
    }

    fn restore_label_ids(
        &self,
        mut loss: Option<crate::bbox_train::ScreenLoss>,
    ) -> Option<crate::bbox_train::ScreenLoss> {
        if let Some(v) = &mut loss {
            v.label_outcomes = self.outcomes.clone();
            for id in &mut v.label_indices {
                *id = self.kept[*id];
                v.label_outcomes[*id] = "loss".into();
            }
        }
        loss
    }
}
impl Dataset {
    /// Prepare and forward a complete YOLOX minibatch, preserving the label identities
    /// and source order for both single-screen and mosaic inputs.
    pub fn yolox_batch_loss(
        &self,
        model: &crate::yolox::YoloxS,
        indices: &[usize],
        first: usize,
        aug: &Augmentation,
        mosaic_from: Option<usize>,
    ) -> Result<
        Vec<(
            Option<crate::bbox_train::ScreenLoss>,
            Option<Vec<(usize, usize)>>,
        )>,
    > {
        use rayon::prelude::*;
        let ui_v2 = model.is_ui_v2();
        let prepared = indices
            .par_iter()
            .enumerate()
            .map(|(offset, &index)| -> Result<_> {
                let step = first + offset;
                let is_mosaic = mosaic_from.is_some_and(|s| step >= s && (step - s) % 2 == 0);
                let mut sample = if is_mosaic {
                    self.mosaic_with_tiles(index, step, aug, ui_v2)?
                } else {
                    let tile_seed = (ui_v2 && aug.enabled && aug.crop && (step / 2) % 2 == 0)
                        .then_some(step.wrapping_add(index).wrapping_add(aug.seed as usize));
                    let (row, image, kept, outcomes, complete) =
                        self.augmented_example(index, aug.sample(step, index), tile_seed)?;
                    let review = row
                        .review
                        .context("YOLOX training requires reviewed regions")?;
                    Mosaic {
                        image,
                        labels: row.boxes.iter().map(|r| r.bbox).collect(),
                        background: review.background.iter().map(|r| r.bbox).collect(),
                        ignore: review.ignore,
                        complete_regions: complete.into_iter().collect(),
                        sources: vec![],
                        kept,
                        outcomes,
                    }
                };
                let image = std::mem::take(&mut sample.image);
                let frame = if sample.labels.is_empty()
                    && sample.background.is_empty()
                    && (!ui_v2 || sample.complete_regions.is_empty())
                {
                    None
                } else {
                    Some(crate::yolox::YoloxS::frame_vec(&image, ui_v2)?)
                };
                Ok((frame, sample))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut batch = Vec::with_capacity(prepared.len());
        let mut flat_frames = Vec::new();
        let mut frame_count = 0usize;
        for (frame, sample) in prepared {
            let meta = frame.map(|(bgr, w, h)| {
                let idx = frame_count;
                frame_count += 1;
                flat_frames.extend_from_slice(&bgr);
                (idx, w, h)
            });
            batch.push((meta, sample));
        }
        let heads = if frame_count == 0 {
            None
        } else {
            let side = crate::yolox::SIDE;
            let stacked = candle_core::Tensor::from_vec(
                flat_frames,
                (frame_count, 3, side, side),
                model.device(),
            )?;
            Some(model.raw(&stacked, true)?)
        };
        let mut result = Vec::with_capacity(batch.len());
        for (frame, sample) in batch {
            let loss = match (frame, &heads) {
                (Some((idx, w, h)), Some(heads)) => {
                    sample.restore_label_ids(crate::yolox::YoloxS::loss_from_heads(
                        heads,
                        idx,
                        (w, h),
                        &sample.labels,
                        &sample.background,
                        &sample.ignore,
                        &sample.complete_regions,
                    )?)
                }
                _ => None,
            };
            result.push((loss, (!sample.sources.is_empty()).then_some(sample.sources)));
        }
        Ok(result)
    }
    pub fn mosaic(&self, primary: usize, step: usize, aug: &Augmentation) -> Result<Mosaic> {
        self.mosaic_with_tiles(primary, step, aug, false)
    }

    fn mosaic_with_tiles(
        &self,
        primary: usize,
        step: usize,
        aug: &Augmentation,
        tiled: bool,
    ) -> Result<Mosaic> {
        ensure!(
            self.len() >= 4 && primary < self.len(),
            "mosaic requires four distinct training screens"
        );
        let hash = Sha256::digest(format!("mosaic/{}/{step}/{primary}", aug.seed));
        let mut indices = vec![primary];
        for chunk in hash[..24].chunks_exact(8) {
            let mut index = (u64::from_le_bytes(chunk.try_into()?) % self.len() as u64) as usize;
            while indices.contains(&index) {
                index = (index + 1) % self.len();
            }
            indices.push(index);
        }
        indices.rotate_left(hash[26] as usize % 4);
        const SIDE: u32 = 640;
        let center = |v: u8| 256 + u32::from(v) * 128 / 255;
        let (cx, cy) = (center(hash[24]), center(hash[25]));
        let mut canvas = RgbImage::from_pixel(SIDE, SIDE, Rgb([114; 3]));
        let mut result = Mosaic {
            image: DynamicImage::default(),
            labels: vec![],
            background: vec![],
            ignore: vec![],
            complete_regions: vec![],
            sources: vec![],
            kept: vec![],
            outcomes: vec![],
        };
        for (slot, idx) in indices.into_iter().enumerate() {
            let tile_seed = (tiled && aug.enabled && aug.crop && slot % 2 == 0)
                .then_some(step.wrapping_add(idx).wrapping_add(aug.seed as usize));
            let (row, image, kept, outcomes, complete) =
                self.augmented_example(idx, aug.sample(step, idx), tile_seed)?;
            let (x0, x1) = if slot % 2 == 0 { (0, cx) } else { (cx, SIDE) };
            let (y0, y1) = if slot < 2 { (0, cy) } else { (cy, SIDE) };
            let tile = image
                .resize(x1 - x0, y1 - y0, imageops::FilterType::Triangle)
                .into_rgb8();
            let (w, h) = tile.dimensions();
            let x = x0 + (x1 - x0 - w) / 2;
            let y = y0 + (y1 - y0 - h) / 2;
            imageops::replace(&mut canvas, &tile, x.into(), y.into());
            let project = |b: [f32; 4]| {
                let px = |v: f32| (x as f32 * 1000. + v * w as f32) / SIDE as f32;
                let py = |v: f32| (y as f32 * 1000. + v * h as f32) / SIDE as f32;
                [px(b[0]), py(b[1]), px(b[2]), py(b[3])]
            };
            let review = row.review.context("mosaic requires reviewed annotations")?;
            result
                .labels
                .extend(row.boxes.iter().map(|v| project(v.bbox)));
            result
                .background
                .extend(review.background.iter().map(|v| project(v.bbox)));
            result.complete_regions.extend(complete.map(project));
            result.ignore.extend(review.ignore.into_iter().map(project));
            let offset = result.outcomes.len();
            result.kept.extend(kept.into_iter().map(|i| offset + i));
            result.sources.push((idx, outcomes.len()));
            result.outcomes.extend(outcomes);
        }
        result.image = canvas.into();
        Ok(result)
    }
}

#[cfg(test)]
mod yolox_crop_tests {
    use super::*;
    use crate::bbox_augmentation::Transform;

    #[test]
    fn yolox_native_crop_enlarges_the_small_label_and_ignores_boundary_fragments() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let root = directory.path();
        let pixels = RgbImage::from_fn(1280, 640, |x, y| {
            if (172..184).contains(&x) && (140..152).contains(&y) {
                Rgb([255, 0, 0])
            } else {
                Rgb([114; 3])
            }
        });
        pixels.save(root.join("screen.png"))?;
        // The crop with seed 0 starts at x=0. Its right edge crosses the second label.
        std::fs::write(
            root.join("manifest.json"),
            r#"{
            "schema": "sicu-screen-bbox/2",
            "images": [{
                "image": "screen.png",
                "coverage": "complete",
                "boxes": [{"bbox": [134.375, 218.75, 143.75, 237.5]},
                          {"bbox": [490.625, 100, 515.625, 200]}],
                "review": {"background": [], "ignore": []}
            }]
        }"#,
        )?;
        let dataset = Dataset::open(&root.join("manifest.json"))?;
        let transform = Transform {
            zoom: 1.,
            dx: 0.,
            dy: 0.,
            brightness: 1.,
            contrast: 1.,
            resolution: None,
        };
        let (row, tile, kept, outcomes, complete) =
            dataset.augmented_example(0, transform, Some(0))?;
        assert_eq!((tile.width(), tile.height()), (640, 640));
        assert_eq!(tile.to_rgb8().get_pixel(172, 140).0, [255, 0, 0]);
        assert_eq!(row.boxes[0].bbox, [268.75, 218.75, 287.5, 237.5]);
        assert_eq!(kept, [0]);
        assert_eq!(outcomes, ["unmatched", "clipped"]);
        assert_eq!(row.review.unwrap().ignore, [[981.25, 100., 1000., 200.]]);
        assert_eq!(complete, Some([0., 0., 1000., 1000.]));
        Ok(())
    }
}
