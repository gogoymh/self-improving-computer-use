//! Objectness and decoded GIoU for the five-channel head.
use super::*;
use crate::bbox_train::ScreenLoss;
use candle_core::DType;

pub(super) fn softplus(x: &Tensor) -> candle_core::Result<Tensor> {
    let shift = x.detach().maximum(0.)?;
    let sum = ((x - &shift)?.exp()? + shift.neg()?.exp()?)?;
    shift + sum.log()?
}

#[derive(Clone, Copy)]
pub(super) struct Cell(pub f32, pub f32, pub f32);

impl Cell {
    fn center(self) -> (f32, f32) {
        ((self.0 + 0.5) * self.2, (self.1 + 0.5) * self.2)
    }

    pub(super) fn decode(self, delta: [f32; 4]) -> [f32; 4] {
        let cx = (delta[0] + self.0) * self.2;
        let cy = (delta[1] + self.1) * self.2;
        let hw = delta[2].clamp(-8., 8.).exp() * self.2 / 2.;
        let hh = delta[3].clamp(-8., 8.).exp() * self.2 / 2.;
        [cx - hw, cy - hh, cx + hw, cy + hh]
    }
}

fn intersection(a: [f32; 4], b: [f32; 4]) -> f32 {
    (a[2].min(b[2]) - a[0].max(b[0])).max(0.) * (a[3].min(b[3]) - a[1].max(b[1])).max(0.)
}

fn area(a: [f32; 4]) -> f32 {
    (a[2] - a[0]) * (a[3] - a[1])
}

fn iou(a: [f32; 4], b: [f32; 4]) -> f32 {
    let overlap = intersection(a, b);
    overlap / (area(a) + area(b) - overlap).max(1e-6)
}

fn contains(b: [f32; 4], x: f32, y: f32) -> bool {
    b[0] <= x && x <= b[2] && b[1] <= y && y <= b[3]
}

fn giou_loss(pred: &Tensor, grid: &Tensor, target: &Tensor) -> Result<Tensor> {
    let col = |t: &Tensor, i| t.narrow(1, i, 1);
    let stride = col(grid, 2)?;
    let cx = ((col(pred, 0)? + col(grid, 0)?)? * &stride)?;
    let cy = ((col(pred, 1)? + col(grid, 1)?)? * &stride)?;
    let w = (col(pred, 2)?.clamp(-8., 8.)?.exp()? * &stride)?;
    let h = (col(pred, 3)?.clamp(-8., 8.)?.exp()? * &stride)?;
    let a = (&cx - (&w * 0.5)?)?;
    let b = (&cy - (&h * 0.5)?)?;
    let c = (&cx + (&w * 0.5)?)?;
    let d = (&cy + (&h * 0.5)?)?;
    let (x1, y1, x2, y2) = (
        col(target, 0)?,
        col(target, 1)?,
        col(target, 2)?,
        col(target, 3)?,
    );
    let intersect = ((c.minimum(&x2)? - a.maximum(&x1)?)?.relu()?
        * (d.minimum(&y2)? - b.maximum(&y1)?)?.relu()?)?;
    let truth_area = ((&x2 - &x1)? * (&y2 - &y1)?)?;
    let union = (((w * h)? + truth_area)? - &intersect)?.maximum(1e-6)?;
    let enclosing = ((c.maximum(&x2)? - a.minimum(&x1)?)?
        * (d.maximum(&y2)? - b.minimum(&y1)?)?)?
    .maximum(1e-6)?;
    let iou = (intersect / &union)?;
    Ok(((iou.affine(-1., 1.)? + ((&enclosing - union)? / enclosing)?)?).mean_all()?)
}

/// Weight of the objectness negative on screen area no annotation covers.
const UNLABELED_WEIGHT: f64 = 0.1;

/// YOLOX's auxiliary L1 on raw outputs: center offsets and log size per stride.
/// Unlike GIoU through the clamped `exp`, its gradient never vanishes, so a cell
/// whose size output saturated beyond ±8 is still pulled back toward its label.
fn raw_l1_loss(pred: &Tensor, grid: &Tensor, target: &Tensor) -> Result<Tensor> {
    let col = |t: &Tensor, i| t.narrow(1, i, 1);
    let stride = col(grid, 2)?;
    let (x1, y1, x2, y2) = (
        col(target, 0)?,
        col(target, 1)?,
        col(target, 2)?,
        col(target, 3)?,
    );
    let tx = ((((&x1 + &x2)? * 0.5)? / &stride)? - col(grid, 0)?)?;
    let ty = ((((&y1 + &y2)? * 0.5)? / &stride)? - col(grid, 1)?)?;
    let tw = ((&x2 - &x1)?.maximum(1e-3)? / &stride)?.log()?;
    let th = ((&y2 - &y1)?.maximum(1e-3)? / &stride)?.log()?;
    let raw = Tensor::cat(&[tx, ty, tw, th], 1)?.detach();
    Ok((pred.narrow(1, 0, 4)? - raw)?.abs()?.sum(1)?.mean_all()?)
}

// Assign a distinct primary to each label where the candidate graph permits it.
fn assign(
    label: usize,
    candidates: &[Vec<usize>],
    owners: &mut [Option<usize>],
    visited: &mut [bool],
) -> bool {
    for &cell in &candidates[label] {
        if std::mem::replace(&mut visited[cell], true) {
            continue;
        }
        if owners[cell].is_none_or(|other| assign(other, candidates, owners, visited)) {
            owners[cell] = Some(label);
            return true;
        }
    }
    false
}

pub(super) fn loss(
    out: &Tensor,
    cells: &[Cell],
    size: (f32, f32),
    labels: &[[f32; 4]],
    approved: &[[f32; 4]],
    ignore: &[[f32; 4]],
    complete_regions: &[[f32; 4]],
) -> Result<Option<ScreenLoss>> {
    let (w, h) = size;
    let pixels = |b: &[f32; 4]| {
        [
            b[0] * w / 1000.,
            b[1] * h / 1000.,
            b[2] * w / 1000.,
            b[3] * h / 1000.,
        ]
    };
    let gt: Vec<_> = labels.iter().map(pixels).collect();
    let ignored: Vec<_> = ignore.iter().map(pixels).collect();
    let approved: Vec<_> = approved.iter().map(pixels).collect();
    let complete: Vec<_> = complete_regions.iter().map(pixels).collect();
    let data = out.detach().to_vec2::<f32>()?;
    ensure!(
        data.iter().flatten().all(|v| v.is_finite()),
        "nonfinite YOLOX UI predictions"
    );
    let decoded: Vec<_> = cells
        .iter()
        .zip(&data)
        .map(|(&c, row)| c.decode([row[0], row[1], row[2], row[3]]))
        .collect();
    ensure!(
        decoded.iter().flatten().all(|v| v.is_finite()),
        "nonfinite YOLOX UI geometry"
    );
    let valid: Vec<_> = cells
        .iter()
        .map(|c| {
            let (x, y) = c.center();
            c.0 * c.2 < w && c.1 * c.2 < h && !ignored.iter().any(|&b| contains(b, x, y))
        })
        .collect();

    let mut candidates = vec![Vec::new(); gt.len()];
    let mut counts = vec![1; gt.len()];
    for (label, &b) in gt.iter().enumerate() {
        if ignored.iter().any(|&r| intersection(b, r) > 0.) {
            continue;
        }
        let (cx, cy) = ((b[0] + b[2]) / 2., (b[1] + b[3]) / 2.);
        let mut ranked = Vec::new();
        for (i, c) in cells.iter().enumerate() {
            let (x, y) = c.center();
            let distance = ((x - cx) / c.2).powi(2) + ((y - cy) / c.2).powi(2);
            if valid[i] && (distance <= 6.25 || contains(b, x, y)) {
                let overlap = iou(b, decoded[i]);
                let score = data[i][4];
                let obj_cost = (-score).max(0.) + (-score.abs()).exp().ln_1p();
                let scale_cost = (area(b).sqrt() / (4. * c.2)).ln().abs();
                ranked.push((
                    i,
                    3. * (1. - overlap) + obj_cost + 0.15 * distance + 0.4 * scale_cost,
                    overlap,
                ));
            }
        }
        ranked.sort_by(|a, b| a.1.total_cmp(&b.1));
        // Dynamic top-k with two nearby positives for boxes spanning several cells.
        let overlaps = ranked.iter().take(10).map(|v| v.2).sum::<f32>() as usize;
        let minimum = if (b[2] - b[0]).min(b[3] - b[1]) >= 16. {
            2
        } else {
            1
        };
        counts[label] = overlaps.clamp(minimum, 6);
        candidates[label] = ranked.into_iter().map(|v| v.0).collect();
    }

    let mut owners = vec![None; cells.len()];
    let mut order: Vec<_> = (0..gt.len()).collect();
    order.sort_by(|&a, &b| area(gt[a]).total_cmp(&area(gt[b])));
    let mut used_labels = Vec::new();
    for &label in &order {
        if !candidates[label].is_empty()
            && assign(
                label,
                &candidates,
                &mut owners,
                &mut vec![false; cells.len()],
            )
        {
            used_labels.push(label);
        }
    }
    for &label in &used_labels {
        let mut extra = counts[label] - 1;
        for &cell in candidates[label].iter().take(counts[label] * 2) {
            if extra == 0 {
                break;
            }
            if owners[cell].is_none() {
                owners[cell] = Some(label);
                extra -= 1;
            }
        }
    }

    let mut pos = Vec::new();
    let mut targets = Vec::new();
    let mut grid = Vec::new();
    let mut neg = Vec::new();
    let mut soft = Vec::new();
    let mut unlabeled = Vec::new();
    for (i, &cell) in cells.iter().enumerate() {
        if let Some(label) = owners[i] {
            pos.push(i as u32);
            targets.extend(gt[label]);
            grid.extend([cell.0, cell.1, cell.2]);
            continue;
        }
        let (x, y) = cell.center();
        if !valid[i] || x >= w || y >= h {
            continue;
        }
        let pred = decoded[i];
        let approved_cell = approved.iter().any(|&b| contains(b, x, y));
        let inside_gt = gt.iter().any(|&b| contains(b, x, y));
        if approved_cell && !inside_gt {
            neg.push((0, i));
            continue;
        }
        if ignored.iter().any(|&b| intersection(pred, b) > 0.) {
            continue;
        }
        if complete.iter().any(|&b| contains(b, x, y)) {
            neg.push((1, i));
            continue;
        }
        // Partial annotations: a non-primary cell on a reviewed object learns how good its
        // own box is (soft IoU target) instead of being pushed to zero, which ranked every
        // well-placed duplicate below arbitrary cells. Elsewhere unlabeled screen area is a
        // weak negative, so blank regions rank below the objects the labels resemble.
        let quality = gt
            .iter()
            .filter(|&&b| contains(b, x, y))
            .map(|&b| iou(pred, b))
            .fold(None, |a: Option<f32>, v| Some(a.map_or(v, |a| a.max(v))));
        match quality {
            Some(q) => soft.push((i as u32, q)),
            None => unlabeled.push(i as u32),
        }
    }
    neg.sort_unstable_by(|&(ap, a), &(bp, b)| {
        ap.cmp(&bp)
            .then_with(|| data[b][4].total_cmp(&data[a][4]))
            .then(a.cmp(&b))
    });
    neg.truncate(pos.len().saturating_mul(3).max(16));
    if pos.is_empty() && neg.is_empty() && soft.is_empty() {
        return Ok(None);
    }
    let device = out.device();
    let mut cls = Tensor::zeros((), DType::F32, device)?;
    let mut reg = cls.clone();
    let mut l1 = cls.clone();
    let select = |ids: Vec<u32>| -> Result<Tensor> {
        let n = ids.len();
        Ok(out.index_select(&Tensor::from_vec(ids, n, device)?, 0)?)
    };
    let positives = pos.len();
    if positives > 0 {
        let pred = select(pos)?;
        let grid = Tensor::from_vec(grid, (positives, 3), device)?;
        let targets = Tensor::from_vec(targets, (positives, 4), device)?;
        reg = giou_loss(&pred, &grid, &targets)?;
        l1 = raw_l1_loss(&pred, &grid, &targets)?;
        cls = softplus(&pred.narrow(1, 4, 1)?.neg()?)?.mean_all()?;
    }
    if !neg.is_empty() {
        let bg = select(neg.iter().map(|&(_, i)| i as u32).collect())?.narrow(1, 4, 1)?;
        cls = (cls + softplus(&bg)?.mean_all()?)?;
    }
    let background = neg.len() + unlabeled.len();
    if !soft.is_empty() {
        let n = soft.len();
        let (ids, quality): (Vec<u32>, Vec<f32>) = soft.into_iter().unzip();
        let score = select(ids)?.narrow(1, 4, 1)?;
        let target = Tensor::from_vec(quality, (n, 1), device)?;
        cls = (cls + (softplus(&score)? - (score * target)?)?.mean_all()?)?;
    }
    if !unlabeled.is_empty() {
        let score = select(unlabeled)?.narrow(1, 4, 1)?;
        cls = (cls + (softplus(&score)?.mean_all()? * UNLABELED_WEIGHT)?)?;
    }
    used_labels.sort_unstable();
    Ok(Some(ScreenLoss {
        classification: cls.to_scalar()?,
        regression: reg.to_scalar()?,
        total: ((cls + (reg * 5.)?)? + l1)?,
        positives,
        background,
        label_indices: used_labels,
        label_outcomes: vec![],
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn giou_matches_known_value_and_central_difference() -> Result<()> {
        for device in super::super::tests::test_devices() {
            crate::with_autorelease_pool(|| -> Result<()> {
                let grid = Tensor::new(&[[0f32, 0., 8.]], &device)?;
                let target = Tensor::new(&[[4f32, 2., 12., 10.]], &device)?;
                let make = |dx, dw| Var::new(&[[dx, 0.5f32, dw, 0.]], &device);
                let var = make(0.5, 0.)?;
                let loss = giou_loss(&var, &grid, &target)?;
                assert!((loss.to_scalar::<f32>()? - 0.902_564_1).abs() < 1e-5);
                let grads = loss.backward()?;
                let dx = grads.get(&var).unwrap().to_vec2::<f32>()?[0][0];
                let shifted = |x| -> Result<f32> {
                    let shifted = make(x, 0.)?;
                    Ok(giou_loss(&shifted, &grid, &target)?.to_scalar::<f32>()?)
                };
                let approx = (shifted(0.501)? - shifted(0.499)?) / 0.002;
                assert!((approx - dx).abs() < 1e-3);
                for scale in [-1000., 1000.] {
                    let extreme = make(0.5, scale)?;
                    let loss = giou_loss(&extreme, &grid, &target)?;
                    assert!(loss.to_scalar::<f32>()?.is_finite());
                    assert!(loss
                        .backward()?
                        .get(&extreme)
                        .unwrap()
                        .flatten_all()?
                        .to_vec1::<f32>()?
                        .into_iter()
                        .all(f32::is_finite));
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    #[test]
    fn raw_l1_keeps_gradient_where_clamped_giou_saturates() -> Result<()> {
        let dev = &Device::Cpu;
        let grid = Tensor::new(&[[2f32, 3., 8.]], dev)?;
        // Center (20, 28) on stride 8 is offset (0.5, 0.5); a 16 x 8 box is log 2, log 1.
        let target = Tensor::new(&[[12f32, 24., 28., 32.]], dev)?;
        let exact = Var::new(&[[0.5f32, 0.5, 2f32.ln(), 0., 0.]], dev)?;
        assert!(raw_l1_loss(&exact, &grid, &target)?.to_scalar::<f32>()?.abs() < 1e-6);
        // Size outputs past the ±8 clamp: GIoU has no size gradient, L1 still does.
        let saturated = Var::new(&[[0.5f32, 0.5, 12., 12., 0.]], dev)?;
        let giou = giou_loss(&saturated, &grid, &target)?.backward()?;
        let g = giou.get(&saturated).unwrap().to_vec2::<f32>()?[0].clone();
        assert_eq!((g[2], g[3]), (0., 0.));
        let l1 = raw_l1_loss(&saturated, &grid, &target)?;
        assert!((l1.to_scalar::<f32>()? - (24. - 2f32.ln())).abs() < 1e-4);
        let g = l1.backward()?.get(&saturated).unwrap().to_vec2::<f32>()?[0].clone();
        assert_eq!((g[2], g[3]), (1., 1.));
        Ok(())
    }

    #[test]
    fn matches_multiple_cells_and_limits_partial_background_to_gt_duplicates() -> Result<()> {
        let dev = &Device::Cpu;
        let cells: Vec<_> = (0..8)
            .flat_map(|y| (0..8).map(move |x| Cell(x as f32, y as f32, 8.)))
            .collect();
        let out = Var::from_vec(
            vec![[0.5f32, 0.5, 0., 0., -2.]; 64]
                .into_iter()
                .flatten()
                .collect(),
            (64, 5),
            dev,
        )?;
        let labels = [[125., 125., 625., 625.], [825., 825., 845., 845.]];
        let ignore = [[0., 875., 125., 1000.]];
        let partial = loss(&out, &cells, (64., 64.), &labels, &[], &ignore, &[])?.unwrap();
        assert!(partial.positives > 2);
        assert_eq!(partial.label_indices, [0, 1]);
        assert!(partial.background > 0);
        let grad = |loss: ScreenLoss| -> Result<Vec<Vec<f32>>> {
            Ok(loss.total.backward()?.get(&out).unwrap().to_vec2()?)
        };
        let partial_grad = grad(partial)?;
        // Unlabeled area is a weak negative; ignored area receives nothing.
        let weak = partial_grad[7][4];
        assert!(weak > 0. && weak < 1e-3, "{weak}");
        assert_eq!(partial_grad[56][4], 0.);
        // Strong push-down only where a duplicate on a labeled object predicts a poor box.
        assert!(partial_grad
            .iter()
            .enumerate()
            .filter(|(_, v)| v[4] > 2. * weak)
            .all(|(i, _)| (1..5).contains(&(i % 8)) && (1..5).contains(&(i / 8))));
        // A duplicate whose box matches the label is not pushed below its quality.
        let good = Var::from_vec(
            (0..64)
                .flat_map(|i| {
                    let (x, y) = ((i % 8) as f32, (i / 8) as f32);
                    // Cell (3, 3) predicts exactly label 0: center 375, size 500 on 64 px.
                    if (x, y) == (3., 3.) {
                        [0.5, 0.5, 4f32.ln(), 4f32.ln(), 3.]
                    } else {
                        [0.5, 0.5, 0., 0., -2.]
                    }
                })
                .collect(),
            (64, 5),
            dev,
        )?;
        let one = [[125., 125., 625., 625.]];
        let soft = loss(&good, &cells, (64., 64.), &one, &[], &[], &[])?.unwrap();
        let g = soft.total.backward()?.get(&good).unwrap().to_vec2::<f32>()?;
        assert!(g[27][4] <= 0., "a perfect box must not be pushed down: {}", g[27][4]);
        let complete = loss(
            &out,
            &cells,
            (64., 64.),
            &[],
            &[],
            &ignore,
            &[[0., 0., 1000., 1000.]],
        )?
        .unwrap();
        assert_eq!(complete.positives, 0);
        assert!(complete.background > 0);
        let complete_grad = grad(complete)?;
        assert!(complete_grad[7][4] > 0.);
        assert_eq!(complete_grad[56][4], 0.);
        assert!(loss(&out, &cells, (64., 64.), &[], &[], &ignore, &[])?.is_none());
        let approved = loss(
            &out,
            &cells,
            (64., 64.),
            &[],
            &[[875., 0., 1000., 125.]],
            &ignore,
            &[],
        )?
        .unwrap();
        assert!(grad(approved)?[7][4] > 0.);
        let corrupted = out.affine(f64::INFINITY, 0.)?;
        assert!(loss(&corrupted, &cells, (64., 64.), &labels, &[], &ignore, &[]).is_err());
        Ok(())
    }
}
