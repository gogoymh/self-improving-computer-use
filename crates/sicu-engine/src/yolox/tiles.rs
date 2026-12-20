use super::*;

const MAX_TILES: usize = 24;
const TILE_BATCH: usize = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Tile {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

impl Tile {
    pub(crate) fn crop(self, image: &DynamicImage) -> DynamicImage {
        image.crop_imm(self.x, self.y, self.w, self.h)
    }

    pub(crate) fn unproject(self, b: [f32; 4], w: u32, h: u32) -> [f32; 4] {
        if self.x == 0 && self.y == 0 && self.w == w && self.h == h {
            return b;
        }
        let x = |p| (self.x as f32 + p * self.w as f32) / w as f32;
        let y = |p| (self.y as f32 + p * self.h as f32) / h as f32;
        [x(b[0]), y(b[1]), x(b[2]), y(b[3])]
    }
}

pub(crate) fn tiles(w: u32, h: u32) -> Vec<Tile> {
    let long = w.max(h);
    if w == 0
        || h == 0
        || long <= SIDE as u32
        || (long < 1280 && long as u64 <= 2 * w.min(h) as u64)
    {
        return vec![];
    }
    let count = |length: u32, side: u32| 1 + length.saturating_sub(side).div_ceil(side - side / 5);
    let mut side = SIDE as u32;
    while count(w, side) as u64 * count(h, side) as u64 > MAX_TILES as u64 {
        side += side / 8;
    }
    let tw = w.min(side);
    let th = h.min(side);
    let nx = count(w, side);
    let ny = count(h, side);
    let offset = |i: u32, last: u32, n: u32| {
        (u64::from(i) * u64::from(last) / u64::from((n - 1).max(1))) as u32
    };
    (0..ny)
        .flat_map(|j| {
            (0..nx).map(move |i| Tile {
                x: offset(i, w - tw, nx),
                y: offset(j, h - th, ny),
                w: tw,
                h: th,
            })
        })
        .collect()
}

type Candidate = (f32, Rect);

impl YoloxS {
    pub fn detect(&self, image: &DynamicImage, budget: usize) -> Result<Vec<Detection>> {
        self.detect_with_tiles(image, budget, self.ui_v2)
    }

    pub fn detect_with_tiles(
        &self,
        image: &DynamicImage,
        budget: usize,
        tiled: bool,
    ) -> Result<Vec<Detection>> {
        ensure!((1..=48).contains(&budget), "YOLOX budget must be 1..48");
        Ok(nms(self.candidates(image, tiled)?, budget))
    }

    /// Unrounded decoded candidates in confidence order, for offline diagnostics.
    pub fn decoded_candidates(&self, image: &DynamicImage, tiled: bool) -> Result<Vec<Detection>> {
        let mut boxes = self.candidates(image, tiled)?;
        boxes.sort_by(|a, b| b.0.total_cmp(&a.0));
        Ok(boxes
            .into_iter()
            .filter_map(|(confidence, r)| {
                (r.x1 < r.x2 && r.y1 < r.y2).then(|| Detection {
                    bbox: [r.x1, r.y1, r.x2, r.y2].map(|v| v * 1000.),
                    confidence,
                })
            })
            .collect())
    }

    fn candidates(&self, image: &DynamicImage, tiled: bool) -> Result<Vec<Candidate>> {
        let (w, h) = (image.width(), image.height());
        let full = Tile { x: 0, y: 0, w, h };
        let mut boxes = self.infer_tiles(image, &[full])?;
        if tiled {
            for batch in tiles(w, h).chunks(TILE_BATCH) {
                boxes.extend(self.infer_tiles(image, batch)?);
            }
        }
        Ok(boxes)
    }

    fn infer_tiles(&self, image: &DynamicImage, windows: &[Tile]) -> Result<Vec<Candidate>> {
        crate::with_autorelease_pool(|| {
            let (w, h) = (image.width(), image.height());
            let mut frames = Vec::new();
            let mut sizes = Vec::new();
            for &tile in windows {
                let crop;
                let input = if (tile.w, tile.h) == (w, h) {
                    image
                } else {
                    crop = tile.crop(image);
                    &crop
                };
                let (frame, iw, ih) = self.frame(input)?;
                frames.push(frame);
                sizes.push((iw, ih));
            }
            let raw = self.raw(&Tensor::cat(&frames, 0)?, false)?;
            let mut boxes = Vec::new();
            for (level, stride) in raw.iter().zip([8., 16., 32.]) {
                let (_, channels, height, width) = level.dims4()?;
                for (row, (&tile, &(iw, ih))) in windows.iter().zip(&sizes).enumerate() {
                    let values = level
                        .get(row)?
                        .reshape((channels, height * width))?
                        .to_vec2::<f32>()?;
                    for i in 0..height * width {
                        let cell = ui_loss::Cell((i % width) as f32, (i / width) as f32, stride);
                        if self.ui_v2 && (cell.0 * stride >= iw || cell.1 * stride >= ih) {
                            continue;
                        }
                        let coords = if self.ui_v2 {
                            cell.decode([values[0][i], values[1][i], values[2][i], values[3][i]])
                        } else {
                            // Keep the original numerical path for published checkpoints.
                            let cx = (values[0][i] + cell.0) * stride;
                            let cy = (values[1][i] + cell.1) * stride;
                            let rw = values[2][i].exp() * stride / 2.;
                            let rh = values[3][i].exp() * stride / 2.;
                            [cx - rw, cy - rh, cx + rw, cy + rh]
                        };
                        ensure!(
                            coords.iter().all(|x| x.is_finite()),
                            "nonfinite YOLOX geometry"
                        );
                        let [a, b, c, d] = tile.unproject(
                            [
                                (coords[0] / iw).clamp(0., 1.),
                                (coords[1] / ih).clamp(0., 1.),
                                (coords[2] / iw).clamp(0., 1.),
                                (coords[3] / ih).clamp(0., 1.),
                            ],
                            w,
                            h,
                        );
                        let sigmoid = |x: f32| 1. / (1. + (-x).exp());
                        let confidence = sigmoid(values[4][i])
                            * if channels == 6 {
                                sigmoid(values[5][i])
                            } else {
                                1.
                            };
                        ensure!(confidence.is_finite(), "nonfinite YOLOX score");
                        boxes.push((confidence, Rect::new(a, b, c, d)));
                    }
                }
            }
            Ok(boxes)
        })
    }
}

fn nms(mut boxes: Vec<Candidate>, budget: usize) -> Vec<Detection> {
    boxes.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut kept: Vec<Rect> = Vec::new();
    let mut out = Vec::new();
    for (confidence, r) in boxes {
        let bbox = [r.x1, r.y1, r.x2, r.y2].map(|x| (x * 1000.).round());
        if bbox[0] < bbox[2] && bbox[1] < bbox[3] && kept.iter().all(|b| b.iou(r) <= 0.55) {
            kept.push(r);
            out.push(Detection { bbox, confidence });
        }
        if out.len() == budget {
            break;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spans_high_resolution_frames_and_merges_candidates_into_one_budget() {
        for (w, h) in [(3456, 2234), (980, 11108), (1700, 800)] {
            let windows = tiles(w, h);
            assert!((2..=MAX_TILES).contains(&windows.len()));
            let last = windows.last().unwrap();
            assert_eq!((last.x + last.w, last.y + last.h), (w, h));
            assert!(windows
                .windows(2)
                .all(|p| p[0].y != p[1].y || p[0].x + p[0].w > p[1].x));
        }
        assert!(tiles(800, 600).is_empty());
        let tile = Tile {
            x: 640,
            y: 320,
            w: 640,
            h: 640,
        };
        let rect = tile.unproject([0., 0., 0.5, 0.5], 1280, 1280);
        assert_eq!(rect, [0.5, 0.25, 0.75, 0.5]);
        let projected = Rect::new(rect[0], rect[1], rect[2], rect[3]);
        let mut candidates = vec![(0.9, projected), (0.8, projected)];
        candidates.extend((0..60).map(|i| {
            let x = i as f32 / 100.;
            (0.5, Rect::new(x, 0., x + 0.005, 0.01))
        }));
        let result = nms(candidates, 48);
        assert_eq!(result.len(), 48);
        assert_eq!(result[0].bbox, [500., 250., 750., 500.]);
        assert_eq!(
            result.iter().filter(|p| p.bbox == result[0].bbox).count(),
            1
        );
    }
}
