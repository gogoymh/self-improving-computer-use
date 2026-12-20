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
    pub sources: Vec<(usize, usize)>, // index and original label count, in tile order
    kept: Vec<usize>,
    outcomes: Vec<String>,
}
impl Mosaic {
    pub fn loss(
        &self,
        model: &crate::yolox::YoloxS,
    ) -> Result<Option<crate::bbox_train::ScreenLoss>> {
        let loss = model.loss(&self.image, &self.labels, &self.background, &self.ignore)?;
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
        let mut batch = Vec::with_capacity(indices.len());
        let mut frames = Vec::with_capacity(indices.len());
        for (offset, &index) in indices.iter().enumerate() {
            let step = first + offset;
            let is_mosaic = mosaic_from.is_some_and(|s| step >= s && (step - s) % 2 == 0);
            let mut sample = if is_mosaic {
                self.mosaic(index, step, aug)?
            } else {
                let (row, image, kept, outcomes) =
                    self.augmented_example(index, aug.sample(step, index))?;
                let review = row
                    .review
                    .context("YOLOX training requires reviewed regions")?;
                Mosaic {
                    image,
                    labels: row.boxes.iter().map(|r| r.bbox).collect(),
                    background: review.background.iter().map(|r| r.bbox).collect(),
                    ignore: review.ignore,
                    sources: vec![],
                    kept,
                    outcomes,
                }
            };
            let image = std::mem::take(&mut sample.image);
            let frame = if sample.labels.is_empty() && sample.background.is_empty() {
                None
            } else {
                let (tensor, w, h) = model.frame(&image)?;
                frames.push(tensor);
                Some((frames.len() - 1, w, h))
            };
            batch.push((frame, sample));
        }
        let heads = if frames.is_empty() {
            None
        } else {
            Some(model.raw(&candle_core::Tensor::cat(&frames, 0)?, true)?)
        };
        let mut result = Vec::with_capacity(batch.len());
        for (frame, sample) in batch {
            let loss = match (frame, &heads) {
                (Some((idx, w, h)), Some(heads)) => {
                    sample.restore_label_ids(crate::yolox::YoloxS::loss_from_heads(
                        heads,
                        idx,
                        w,
                        h,
                        &sample.labels,
                        &sample.background,
                        &sample.ignore,
                    )?)
                }
                _ => None,
            };
            result.push((loss, (!sample.sources.is_empty()).then_some(sample.sources)));
        }
        Ok(result)
    }
    pub fn mosaic(&self, primary: usize, step: usize, aug: &Augmentation) -> Result<Mosaic> {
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
            sources: vec![],
            kept: vec![],
            outcomes: vec![],
        };
        for (slot, idx) in indices.into_iter().enumerate() {
            let (row, image, kept, outcomes) =
                self.augmented_example(idx, aug.sample(step, idx))?;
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
