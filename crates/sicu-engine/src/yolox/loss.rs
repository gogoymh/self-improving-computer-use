//! Match annotated UI regions to nearby cells; unknown areas carry no background loss.
use super::*;
use crate::bbox_train::ScreenLoss;

impl YoloxS {
    pub fn loss(
        &self,
        image: &DynamicImage,
        labels: &[[f32; 4]],
        background: &[[f32; 4]],
        ignore: &[[f32; 4]],
    ) -> Result<Option<ScreenLoss>> {
        self.loss_with_coverage(image, labels, background, ignore, &[])
    }

    pub(crate) fn loss_with_coverage(
        &self,
        image: &DynamicImage,
        labels: &[[f32; 4]],
        background: &[[f32; 4]],
        ignore: &[[f32; 4]],
        complete_regions: &[[f32; 4]],
    ) -> Result<Option<ScreenLoss>> {
        if labels.is_empty()
            && background.is_empty()
            && (!self.is_ui_v2() || complete_regions.is_empty())
        {
            return Ok(None);
        }
        let (frame, w, h) = self.frame(image)?;
        let heads = self.raw(&frame, true)?;
        Self::loss_from_heads(
            &heads,
            0,
            (w, h),
            labels,
            background,
            ignore,
            complete_regions,
        )
    }

    pub(crate) fn loss_from_heads(
        heads: &[Tensor; 3],
        batch_index: usize,
        size: (f32, f32),
        labels: &[[f32; 4]],
        background: &[[f32; 4]],
        ignore: &[[f32; 4]],
        complete_regions: &[[f32; 4]],
    ) -> Result<Option<ScreenLoss>> {
        let (w, h) = size;
        let channels = heads[0].dim(1)?;
        let mut outputs = Vec::new();
        let mut cells = Vec::new();
        for (head, s) in heads.iter().zip([8, 16, 32]) {
            let (_, _, height, width) = head.dims4()?;
            outputs.push(
                head.get(batch_index)?
                    .reshape((channels, height * width))?
                    .t()?
                    .contiguous()?,
            );
            for y in 0..height {
                for x in 0..width {
                    cells.push((x as f32, y as f32, s as f32));
                }
            }
        }
        let out = Tensor::cat(&outputs, 0)?;
        if channels == 5 {
            let cells = cells
                .into_iter()
                .map(|(x, y, s)| ui_loss::Cell(x, y, s))
                .collect::<Vec<_>>();
            return ui_loss::loss(
                &out,
                &cells,
                size,
                labels,
                background,
                ignore,
                complete_regions,
            );
        }
        let mut used = vec![false; cells.len()];
        let contains =
            |b: &[f32; 4], x: f32, y: f32| b[0] <= x && x <= b[2] && b[1] <= y && y <= b[3];
        let mut label_indices = Vec::new();
        let mut pos = Vec::new();
        let mut targets = Vec::new();
        let mut order = (0..labels.len()).collect::<Vec<_>>();
        order.sort_by(|a, b| {
            let area = |i: usize| (labels[i][2] - labels[i][0]) * (labels[i][3] - labels[i][1]);
            area(*a).total_cmp(&area(*b))
        });
        for idx in order {
            let b = labels[idx];
            if ignore
                .iter()
                .any(|r| b[2].min(r[2]) > b[0].max(r[0]) && b[3].min(r[3]) > b[1].max(r[1]))
            {
                continue;
            }
            let cx = (b[0] + b[2]) * w / 2000.;
            let cy = (b[1] + b[3]) * h / 2000.;
            let bw = (b[2] - b[0]) * w / 1000.;
            let bh = (b[3] - b[1]) * h / 1000.;
            ensure!(bw > 0. && bh > 0., "empty annotated box");
            let mut best = None;
            for (i, &(x, y, s)) in cells.iter().enumerate() {
                let dx = cx / s - x;
                let dy = cy / s - y;
                if used[i]
                    || (dx - 0.5).abs() > 2.5
                    || (dy - 0.5).abs() > 2.5
                    || x * s >= w
                    || y * s >= h
                {
                    continue;
                }
                let cost = (dx - 0.5).powi(2)
                    + (dy - 0.5).powi(2)
                    + ((bw * bh).sqrt() / (s * 4.)).ln().abs();
                if best.is_none_or(|(c, _, _)| cost < c) {
                    best = Some((cost, i, [dx, dy, (bw / s).ln(), (bh / s).ln()]));
                }
            }
            if let Some((_, i, target)) = best {
                used[i] = true;
                pos.push(i as u32);
                targets.extend(target);
                label_indices.push(idx);
            }
        }
        let mut neg = Vec::new();
        for (i, &(x, y, s)) in cells.iter().enumerate() {
            let x = (x + 0.5) * s / w * 1000.;
            let y = (y + 0.5) * s / h * 1000.;
            if !used[i]
                && background.iter().any(|r| contains(r, x, y))
                && !labels.iter().chain(ignore).any(|r| contains(r, x, y))
            {
                neg.push(i as u32);
            }
        }
        if pos.is_empty() && neg.is_empty() {
            return Ok(None);
        }
        let device = out.device();
        let zero = Tensor::zeros((), out.dtype(), device)?;
        let mut cls = zero.clone();
        let mut reg = zero;
        use ui_loss::softplus;
        if !pos.is_empty() {
            let pred = out.index_select(&Tensor::from_vec(pos.clone(), pos.len(), device)?, 0)?;
            let target = Tensor::from_vec(targets, (pos.len(), 4), device)?;
            reg = (pred.narrow(1, 0, 4)? - target)?.abs()?.mean_all()?;
            cls = softplus(&pred.narrow(1, 4, 2)?.neg()?)?.mean_all()?;
        }
        if !neg.is_empty() {
            let scores = out
                .narrow(1, 4, 1)?
                .detach()
                .flatten_all()?
                .to_vec1::<f32>()?;
            neg.sort_by(|a, b| scores[*b as usize].total_cmp(&scores[*a as usize]));
            neg.truncate(pos.len().max(1));
            let bg = out
                .index_select(&Tensor::from_vec(neg.clone(), neg.len(), device)?, 0)?
                .narrow(1, 4, 1)?;
            cls = (cls + softplus(&bg)?.mean_all()?)?;
        }
        Ok(Some(ScreenLoss {
            classification: cls.to_scalar()?,
            regression: reg.to_scalar()?,
            total: (cls + reg)?,
            positives: pos.len(),
            background: neg.len(),
            label_indices,
            label_outcomes: vec![],
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device, Var};

    #[test]
    fn mixed_batch_supervises_only_the_correct_image_and_keeps_empty_rows_out_of_mean() -> Result<()>
    {
        let dev = &Device::Cpu;
        let vars = [8, 4, 2].map(|s| Var::zeros((3, 6, s, s), DType::F32, dev).unwrap());
        let heads = vars.each_ref().map(|v| v.as_tensor().clone());
        let gt = [[250., 250., 500., 500.]];
        let fg = YoloxS::loss_from_heads(&heads, 0, (64., 64.), &gt, &[], &[], &[])?.unwrap();
        let bg = YoloxS::loss_from_heads(
            &heads,
            1,
            (64., 64.),
            &[],
            &[[0., 0., 1000., 1000.]],
            &[],
            &[],
        )?
        .unwrap();
        assert!(YoloxS::loss_from_heads(&heads, 2, (64., 64.), &[], &[], &[], &[])?.is_none());
        assert_eq!(fg.positives, 1);
        assert_eq!(bg.background, 1);
        let grads = ((fg.total + bg.total)? / 2.)?.backward()?;
        let mut obj = [0.; 3];
        for v in &vars {
            if let Some(g) = grads.get(v.as_tensor()) {
                for (i, x) in obj.iter_mut().enumerate() {
                    *x += g.get(i)?.get(4)?.sum_all()?.to_scalar::<f32>()?;
                }
            }
        }
        assert_eq!(obj, [-0.125, 0.25, 0.]);
        Ok(())
    }
}
