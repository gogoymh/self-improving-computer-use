//! Trainable pixel features, objectness and box regression for screen region proposals.
mod mosaic;
use crate::{
    bbox_augmentation::{Augmentation, Transform},
    bbox_train::{AccumulatedGradients, DetectorTrainer, Parameters},
    tensor_file::TensorFile,
    with_autorelease_pool,
};
use anyhow::{ensure, Context, Result};
use candle_core::{DType, Device, Tensor, Var};
use candle_nn::{ops::sigmoid, Linear, Module};
use image::DynamicImage;
use serde::{Deserialize, Serialize};
use sicu_core::{
    coords::NormalizedBBox as Rect,
    screen::{bbox_from_1000, open_screenshot, screenshot_problem},
};
use std::{
    fs::File,
    io::{BufReader, Write},
    path::{Path, PathBuf},
};

const CHANNELS: usize = 24;
const PATCH: usize = 27;
const GRID: usize = 5;
const FEATURES: usize = CHANNELS * GRID * GRID + 2;
const HIDDEN: usize = 48;
const FIELDS: usize = 5;
const MIN_MATCH: f32 = 0.25;
const SHAPES: [(&str, &[usize]); 6] = [
    ("screen_bbox_v1.stem.weight", &[CHANNELS, PATCH]),
    ("screen_bbox_v1.stem.bias", &[CHANNELS]),
    ("screen_bbox_v1.hidden.weight", &[HIDDEN, FEATURES]),
    ("screen_bbox_v1.hidden.bias", &[HIDDEN]),
    ("screen_bbox_v1.output.weight", &[FIELDS, HIDDEN]),
    ("screen_bbox_v1.output.bias", &[FIELDS]),
];

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Detection {
    pub bbox: [f32; 4],
    /// Learned objectness ranking score in [0, 1].
    pub confidence: f32,
}

#[derive(Debug, Serialize)]
pub struct CandidateTrace {
    pub anchor_id: usize,
    pub original: Rect,
    pub corrected: Rect,
    pub rounded: [f32; 4],
    pub confidence: f32,
    pub valid: bool,
    pub suppressed_by: Option<usize>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Dataset {
    schema: String,
    images: Vec<Example>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct Example {
    image: PathBuf,
    coverage: Coverage,
    boxes: Vec<Label>,
    review: Option<Review>,
    sha256: Option<String>,
    dimensions: Option<[u32; 2]>,
    #[serde(skip)]
    identity: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct Review {
    background: Vec<Background>,
    ignore: Vec<[f32; 4]>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct Background {
    bbox: [f32; 4],
    reason: String,
    source: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Coverage {
    Partial,
    #[serde(alias = "complete")]
    Exhaustive,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct Label {
    bbox: [f32; 4],
    role: Option<String>,
}

impl Dataset {
    pub fn open(path: &Path) -> Result<Self> {
        let mut dataset: Self = serde_json::from_reader(BufReader::new(File::open(path)?))
            .with_context(|| format!("invalid screen box dataset {}", path.display()))?;
        ensure!(
            matches!(
                dataset.schema.as_str(),
                "sicu-screen-bbox/1" | "sicu-screen-bbox/2"
            ),
            "unknown screen box dataset schema"
        );
        ensure!(
            !dataset.images.is_empty(),
            "no images in screen box dataset"
        );
        let root = path.parent().unwrap_or_else(|| Path::new("."));
        let mut identities = std::collections::HashSet::new();
        for row in &mut dataset.images {
            ensure!(
                row.review.is_some() == (dataset.schema == "sicu-screen-bbox/2"),
                "review must be supplied only for schema 2"
            );
            if let Some(review) = &row.review {
                let mut occupied = Vec::new();
                for b in &review.background {
                    ensure!(
                        !b.reason.trim().is_empty() && !b.source.trim().is_empty(),
                        "background needs a reason and source"
                    );
                    let rect = bbox_from_1000(b.bbox).map_err(anyhow::Error::msg)?;
                    ensure!(!occupied.contains(&b.bbox), "duplicate background");
                    occupied.push(b.bbox);
                    for other in row.boxes.iter().map(|l| &l.bbox).chain(&review.ignore) {
                        ensure!(
                            rect.iou(bbox_from_1000(*other).map_err(anyhow::Error::msg)?) == 0.,
                            "conflicting background annotation"
                        );
                    }
                }
                for b in &review.ignore {
                    bbox_from_1000(*b).map_err(anyhow::Error::msg)?;
                }
            }
            ensure!(!row.image.as_os_str().is_empty(), "empty image path");
            row.image = root.join(&row.image);
            ensure!(
                row.review.is_some() || (row.sha256.is_none() && row.dimensions.is_none()),
                "source identities require schema 2"
            );
            if row.review.is_some() {
                let fingerprint = crate::sha256_file(&row.image)?;
                ensure!(
                    row.sha256.as_ref().is_none_or(|v| v == &fingerprint),
                    "training source hash mismatch"
                );
                if let Some([width, height]) = row.dimensions {
                    let size = image::ImageReader::open(&row.image)?
                        .with_guessed_format()?
                        .into_dimensions()?;
                    ensure!(size == (width, height), "training image dimensions differ");
                }
                ensure!(
                    identities.insert(fingerprint.clone()),
                    "repeated training image"
                );
                row.identity = Some(fingerprint);
                let mut positives = Vec::new();
                for label in &row.boxes {
                    ensure!(!positives.contains(&label.bbox), "duplicate positive box");
                    positives.push(label.bbox);
                }
            }
            ensure!(
                row.coverage == Coverage::Exhaustive
                    || !row.boxes.is_empty()
                    || row
                        .review
                        .as_ref()
                        .is_some_and(|r| !r.background.is_empty()),
                "partial image {} has no approved boxes",
                row.image.display()
            );
            for label in &row.boxes {
                bbox_from_1000(label.bbox)
                    .map_err(anyhow::Error::msg)
                    .with_context(|| format!("invalid approved box in {}", row.image.display()))?;
                ensure!(
                    label
                        .role
                        .as_ref()
                        .is_none_or(|role| !role.trim().is_empty()),
                    "empty role label in {}",
                    row.image.display()
                );
            }
        }
        Ok(dataset)
    }
}

pub struct ScreenBbox {
    weights: [Tensor; SHAPES.len()],
}

#[derive(Debug, Serialize)]
pub struct TrainingReport {
    pub images: usize,
    pub epochs: usize,
    pub updates: usize,
    pub valid_samples: usize,
    pub effective_batch: usize,
    pub concurrent_images: usize,
    pub positive_anchors: usize,
    pub background_anchors: usize,
    pub first_epoch_loss: f64,
    pub last_epoch_loss: f64,
}

impl ScreenBbox {
    /// The stem file contains the verified PP-OCRv6 first fused convolution in OIHW
    /// order, flattened to [24, 27]. Heads start with zero box deltas and a size prior.
    pub fn initialize(stem: &Path, device: &Device) -> Result<Self> {
        let stem = TensorFile::open(stem)?;
        let seeded = crate::with_autorelease_pool(|| -> Result<_> {
            // Generate the same initial heads on every backend.
            let mut state = 42u32;
            let hidden = (0..HIDDEN * FEATURES)
                .map(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    ((state >> 8) as f32 / 16_777_216. - 0.5) * 0.06
                })
                .collect::<Vec<_>>();
            Ok([
                read_weight(&stem, 0, device)?,
                read_weight(&stem, 1, device)?,
                Tensor::from_vec(hidden, (HIDDEN, FEATURES), device)?,
                Tensor::zeros(HIDDEN, DType::F32, device)?,
                Tensor::zeros((FIELDS, HIDDEN), DType::F32, device)?,
                Tensor::zeros(FIELDS, DType::F32, device)?,
            ])
        })?;
        Ok(Self { weights: seeded })
    }

    pub(crate) fn load_trainable(path: &Path, device: &Device) -> Result<(Self, Vec<Var>)> {
        let mut model = Self::load(path, device)?;
        let mut vars = Vec::new();
        for weight in &mut model.weights {
            let var = Var::from_tensor(weight)?;
            *weight = var.as_tensor().clone();
            vars.push(var);
        }
        Ok((model, vars))
    }

    pub fn load(path: &Path, device: &Device) -> Result<Self> {
        let file = TensorFile::open(path)?;
        Ok(Self {
            weights: [
                read_weight(&file, 0, device)?,
                read_weight(&file, 1, device)?,
                read_weight(&file, 2, device)?,
                read_weight(&file, 3, device)?,
                read_weight(&file, 4, device)?,
                read_weight(&file, 5, device)?,
            ],
        })
    }

    /// Save to a new path. Atomic publication also prevents a training retry from
    /// overwriting an existing checkpoint, including its input weights.
    pub fn save(&self, path: &Path) -> Result<()> {
        self.save_with_metadata(path, None)
    }
    pub fn save_with_metadata(
        &self,
        path: &Path,
        metadata: Option<std::collections::HashMap<String, String>>,
    ) -> Result<()> {
        let folder = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let mut temp = tempfile::NamedTempFile::new_in(folder)?;
        let tensors = SHAPES
            .iter()
            .zip(&self.weights)
            .map(|((name, _), weight)| (*name, weight));
        // Write through the existing handle. Saving by path inside this temp file
        // would attempt to rename a second tempfile over an open handle on Windows.
        let bytes = safetensors::tensor::serialize(tensors, metadata)?;
        temp.write_all(&bytes)?;
        temp.as_file().sync_all()?;
        temp.persist_noclobber(path)
            .with_context(|| format!("cannot save {}", path.display()))?;
        Ok(())
    }

    pub fn detect(
        &self,
        image: &DynamicImage,
        anchors: &[Rect],
        budget: usize,
    ) -> Result<Vec<Detection>> {
        self.detect_impl(image, anchors, Some(budget), None, false, None)
    }

    pub fn detect_grouped(
        &self,
        image: &DynamicImage,
        anchors: &[Rect],
        contours: usize,
        budget: usize,
    ) -> Result<Vec<Detection>> {
        self.detect_impl(image, anchors, Some(budget), None, false, Some(contours))
    }

    pub fn trace_grouped(
        &self,
        image: &DynamicImage,
        anchors: &[Rect],
        contours: usize,
    ) -> Result<Vec<CandidateTrace>> {
        let mut trace = Vec::new();
        self.detect_impl(
            image,
            anchors,
            None,
            Some(&mut trace),
            false,
            Some(contours),
        )?;
        Ok(trace)
    }

    /// The shipped v1 package uses the original contour order and rounded suppression.
    pub fn detect_historical(
        &self,
        image: &DynamicImage,
        anchors: &[Rect],
        budget: usize,
    ) -> Result<Vec<Detection>> {
        self.detect_impl(image, anchors, Some(budget), None, true, None)
    }

    pub fn trace(&self, image: &DynamicImage, anchors: &[Rect]) -> Result<Vec<CandidateTrace>> {
        let mut trace = Vec::new();
        self.detect_impl(image, anchors, None, Some(&mut trace), false, None)?;
        Ok(trace)
    }

    fn detect_impl(
        &self,
        image: &DynamicImage,
        anchors: &[Rect],
        budget: Option<usize>,
        mut trace: Option<&mut Vec<CandidateTrace>>,
        historical: bool,
        contours: Option<usize>,
    ) -> Result<Vec<Detection>> {
        ensure!(
            budget.is_none_or(|n| (1..=512).contains(&n)),
            "budget must be 1..=512"
        );
        if let Some(why) = screenshot_problem(image) {
            anyhow::bail!(why);
        }
        if anchors.is_empty() {
            return Ok(Vec::new());
        }
        with_autorelease_pool(|| {
            let device = self.weights[0].device();
            let input = Patches::new(image, anchors, device)?;
            let output = forward(self.weights.each_ref(), &input)?;
            let mut ranked = anchors
                .iter()
                .zip(output.to_vec2::<f32>()?)
                .enumerate()
                .map(|(id, (&anchor, row))| {
                    ensure!(
                        row.iter().all(|v| v.is_finite()),
                        "non-finite box prediction"
                    );
                    Ok((decode(anchor, &row[1..]), 1. / (1. + (-row[0]).exp()), id))
                })
                .collect::<Result<Vec<_>>>()?;
            if historical {
                ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
                ranked.reverse();
            }
            let mut boxes: Vec<(Rect, usize)> = Vec::new();
            let mut found = Vec::new();
            let mut coverage = [0usize; 48];
            let stratum = |rect: Rect| {
                let center = rect.center();
                let tile =
                    ((center.y * 4.) as usize).min(3) * 4 + ((center.x * 4.) as usize).min(3);
                let area = rect.width() * rect.height();
                tile + 16 * usize::from(area >= 0.003) + 16 * usize::from(area >= 0.04)
            };
            while !ranked.is_empty() {
                let priority = |(rect, score, id): &(Rect, f32, usize)| {
                    let quality = 0.9 + 0.1 * anchors[*id].iou(*rect);
                    score * quality / (1. + 0.04 * coverage[stratum(*rect)] as f32)
                };
                let next = if historical {
                    ranked.len() - 1
                } else {
                    ranked
                        .iter()
                        .enumerate()
                        .max_by(|(_, a), (_, b)| {
                            let preferred = |id: usize| {
                                contours.is_some_and(|n| (id < n) == (found.len() % 8 != 7))
                            };
                            preferred(a.2)
                                .cmp(&preferred(b.2))
                                .then_with(|| priority(a).total_cmp(&priority(b)))
                                .then_with(|| b.2.cmp(&a.2))
                        })
                        .unwrap()
                        .0
                };
                let (corrected, confidence, id) = ranked.swap_remove(next);
                let rounded = [corrected.x1, corrected.y1, corrected.x2, corrected.y2]
                    .map(|v| (v * 1000.).round());
                let bbox = bbox_from_1000(rounded).ok();
                let comparison = if historical {
                    bbox.unwrap_or(corrected)
                } else {
                    corrected
                };
                let suppressed_by = boxes
                    .iter()
                    .find(|(other, _)| {
                        let a = other.center();
                        let b = comparison.center();
                        other.iou(comparison) > 0.55
                            || (historical
                                && (a.x - b.x).abs() < 0.004
                                && (a.y - b.y).abs() < 0.004)
                    })
                    .map(|(_, id)| *id);
                if let Some(rows) = trace.as_mut() {
                    rows.push(CandidateTrace {
                        anchor_id: id,
                        original: anchors[id],
                        corrected,
                        rounded,
                        confidence,
                        valid: bbox.is_some(),
                        suppressed_by,
                    });
                }
                if bbox.is_none() {
                    continue;
                }
                if suppressed_by.is_some() {
                    continue;
                }
                coverage[stratum(corrected)] += 1;
                boxes.push((comparison, id));
                found.push(Detection {
                    bbox: rounded,
                    confidence,
                });
                if Some(found.len()) == budget {
                    break;
                }
            }
            Ok(found)
        })
    }

    pub fn fine_tune(
        &self,
        dataset: &Dataset,
        epochs: usize,
        lr: f64,
        propose: impl Fn(&DynamicImage) -> Vec<Rect>,
    ) -> Result<(Self, TrainingReport)> {
        self.fine_tune_configured(dataset, epochs, lr, 8, &Augmentation::default(), propose)
    }
    pub fn fine_tune_configured(
        &self,
        dataset: &Dataset,
        epochs: usize,
        lr: f64,
        batch: usize,
        aug: &Augmentation,
        propose: impl Fn(&DynamicImage) -> Vec<Rect>,
    ) -> Result<(Self, TrainingReport)> {
        ensure!(
            epochs > 0 && batch > 0 && lr.is_finite() && lr > 0.,
            "invalid training configuration"
        );
        let variables = self
            .weights
            .iter()
            .map(Var::from_tensor)
            .collect::<candle_core::Result<Vec<_>>>()?;
        let model = DetectorTrainer::Anchors {
            model: Self {
                weights: std::array::from_fn(|i| variables[i].as_tensor().clone()),
            },
            variables,
        };
        let mut optimizer = model.optimizer()?;
        let mut report = TrainingReport {
            images: dataset.images.len(),
            epochs,
            updates: 0,
            valid_samples: 0,
            effective_batch: batch,
            concurrent_images: 1,
            positive_anchors: 0,
            background_anchors: 0,
            first_epoch_loss: 0.,
            last_epoch_loss: 0.,
        };
        for epoch in 0..epochs {
            let mut total_loss = 0.;
            let start = report.valid_samples;
            let mut gradients = AccumulatedGradients::default();
            for i in 0..dataset.len() {
                with_autorelease_pool(|| -> Result<()> {
                    if let Some(loss) = model.training_loss(
                        dataset,
                        i,
                        aug.sample(epoch * dataset.len() + i, i),
                        &propose,
                    )? {
                        total_loss += loss.total.to_scalar::<f32>()? as f64;
                        gradients.add(&model, &loss.total)?;
                        report.valid_samples += 1;
                        report.positive_anchors += loss.positives;
                        report.background_anchors += loss.background;
                    }
                    if (i + 1) % batch == 0 || i + 1 == dataset.len() {
                        report.updates +=
                            usize::from(gradients.apply(&model, &mut optimizer, lr)?.is_some());
                    }
                    Ok(())
                })?;
            }
            ensure!(
                report.valid_samples > start,
                "no annotated regions matched any anchors"
            );
            report.last_epoch_loss = total_loss / (report.valid_samples - start) as f64;
            if epoch == 0 {
                report.first_epoch_loss = report.last_epoch_loss;
            }
        }
        ensure!(
            report.positive_anchors > 0,
            "training requires boxes that match visible regions"
        );
        let DetectorTrainer::Anchors { model: trained, .. } = model else {
            unreachable!()
        };
        Ok((trained, report))
    }
}

fn read_weight(file: &TensorFile, index: usize, device: &Device) -> Result<Tensor> {
    let (name, shape) = SHAPES[index];
    let tensor = file.read(name, DType::F32, device)?;
    ensure!(
        tensor.dims() == shape,
        "unexpected shape for {name}: {:?}",
        tensor.dims()
    );
    ensure!(
        tensor
            .flatten_all()?
            .to_vec1::<f32>()?
            .iter()
            .all(|v| v.is_finite()),
        "non-finite weights in {name}"
    );
    Ok(tensor)
}

struct Patches {
    pixels: Tensor,
    geometry: Tensor,
    prior: Tensor,
}

impl Patches {
    fn new(image: &DynamicImage, anchors: &[Rect], device: &Device) -> Result<Self> {
        // Convert once. Each ROI samples 3x3 BGR neighborhoods on a 5x5 grid
        // with context outside the anchor. The stem runs as a batched GEMM.
        let image = image.to_rgb8();
        let (w, h) = (image.width() as f32, image.height() as f32);
        let mut pixels = Vec::with_capacity(anchors.len() * GRID * GRID * PATCH);
        let mut geometry = Vec::with_capacity(anchors.len() * 2);
        let mut prior = Vec::with_capacity(anchors.len());
        for &b in anchors {
            ensure!(b.width() > 0. && b.height() > 0., "empty anchor");
            let height = (b.height() * h / (0.03 * w.min(h))).ln();
            let aspect = (b.width() * w / (b.height() * h)).ln();
            geometry.extend([height, aspect]);
            prior.push(1. - 0.6 * (height.abs() + 0.35 * aspect.abs()));
            let sample = |start: f32, size: f32, cell: usize, delta: i32, limit: f32| {
                let offset = (cell as f32 + delta as f32 / 3.) * 1.25 / (GRID - 1) as f32 - 0.125;
                ((start + offset * size) * limit)
                    .floor()
                    .clamp(0., limit - 1.) as u32
            };
            for iy in 0..GRID {
                for ix in 0..GRID {
                    for (ch, mean, std) in [(2, 0.485, 0.229), (1, 0.456, 0.224), (0, 0.406, 0.225)]
                    {
                        for dy in -1..=1 {
                            let y = sample(b.y1, b.height(), iy, dy, h);
                            for dx in -1..=1 {
                                let x = sample(b.x1, b.width(), ix, dx, w);
                                pixels.push(
                                    (f32::from(image.get_pixel(x, y)[ch]) / 255. - mean) / std,
                                );
                            }
                        }
                    }
                }
            }
        }
        let n = anchors.len();
        Ok(Self {
            pixels: Tensor::from_vec(pixels, (n * GRID * GRID, PATCH), device)?,
            geometry: Tensor::from_vec(geometry, (n, 2), device)?,
            prior: Tensor::from_vec(prior, (n, 1), device)?,
        })
    }
}

fn forward(
    [stem_w, stem_b, hid_w, hid_b, out_w, out_b]: [&Tensor; 6],
    input: &Patches,
) -> Result<Tensor> {
    let linear = |w: &Tensor, b: &Tensor| Linear::new(w.clone(), Some(b.clone()));
    let n = input.geometry.dim(0)?;
    let stem = linear(stem_w, stem_b)
        .forward(&input.pixels)?
        .relu()?
        .reshape((n, FEATURES - 2))?;
    let features = Tensor::cat(&[&stem, &input.geometry], 1)?;
    let hidden = linear(hid_w, hid_b).forward(&features)?.tanh()?;
    let output = linear(out_w, out_b).forward(&hidden)?;
    let logit = (&output.narrow(1, 0, 1)? + &input.prior)?;
    Ok(Tensor::cat(&[logit, output.narrow(1, 1, 4)?], 1)?)
}

fn encode(anchor: Rect, label: Rect) -> [f32; 4] {
    let (a, b) = (anchor.center(), label.center());
    [
        (b.x - a.x) / anchor.width(),
        (b.y - a.y) / anchor.height(),
        (label.width() / anchor.width()).ln(),
        (label.height() / anchor.height()).ln(),
    ]
}

fn decode(anchor: Rect, delta: &[f32]) -> Rect {
    let (w, h) = (anchor.width(), anchor.height());
    let center = anchor.center();
    let x = center.x + delta[0].clamp(-0.75, 0.75) * w;
    let y = center.y + delta[1].clamp(-0.75, 0.75) * h;
    let rw = w * delta[2].clamp(-1.4, 1.4).exp() / 2.;
    let rh = h * delta[3].clamp(-1.4, 1.4).exp() / 2.;
    Rect::new(x - rw, y - rh, x + rw, y + rh)
}

struct Supervision {
    anchors: Vec<Rect>,
    confidences: Vec<f32>,
    deltas: Vec<f32>,
    mask: Vec<f32>,
    positives: usize,
    label_indices: Vec<usize>,
}

impl Supervision {
    fn match_anchors(
        anchors: Vec<Rect>,
        labels: &[Rect],
        coverage: Coverage,
        review: Option<&Review>,
    ) -> Result<Self> {
        let mut background = Vec::new();
        let mut ignored = Vec::new();
        if let Some(r) = review {
            for b in &r.background {
                background.push(bbox_from_1000(b.bbox).map_err(anyhow::Error::msg)?);
            }
            for b in &r.ignore {
                ignored.push(bbox_from_1000(*b).map_err(anyhow::Error::msg)?);
            }
        }
        let mut result = Self {
            anchors: Vec::new(),
            confidences: Vec::new(),
            deltas: Vec::new(),
            mask: Vec::new(),
            positives: 0,
            label_indices: vec![],
        };
        let mut used = vec![false; labels.len()];
        // Reviewed background rectangles can supervise a patch even without a contour.
        let mut anchors = anchors;
        for &region in &background {
            if !anchors.contains(&region) {
                anchors.insert(0, region);
            }
        }
        for anchor in anchors {
            if ignored.iter().any(|&r| anchor.iou(r) > 0.) {
                continue;
            }
            let best = labels
                .iter()
                .enumerate()
                .map(|(index, &label)| (anchor.iou(label), index))
                .max_by(|a, b| a.0.total_cmp(&b.0));
            if let Some((iou, index)) = best.filter(|(iou, index)| {
                let offsets = encode(anchor, labels[*index]);
                *iou >= MIN_MATCH
                    && offsets
                        .iter()
                        .zip([0.75, 0.75, 1.4, 1.4])
                        .all(|(d, limit)| d.abs() <= limit)
            }) {
                used[index] = true;
                let label = labels[index];
                result.anchors.push(anchor);
                result.confidences.push(0.5 + 0.5 * iou);
                result.deltas.extend(encode(anchor, label));
                result.mask.push(1.);
                result.positives += 1;
            } else if (review.is_none() && coverage == Coverage::Exhaustive
                || background.iter().any(|r| {
                    r.x1 <= anchor.x1 && r.y1 <= anchor.y1 && r.x2 >= anchor.x2 && r.y2 >= anchor.y2
                }))
                && best.is_none_or(|(iou, _)| iou < 0.05)
            {
                result.anchors.push(anchor);
                result.confidences.push(0.);
                result.deltas.extend([0.; 4]);
                result.mask.push(0.);
            }
        }
        for (index, (&label, matched)) in labels.iter().zip(used).enumerate() {
            if matched {
                result.label_indices.push(index);
            }
            if matched || ignored.iter().any(|&r| label.iou(r) > 0.) {
                continue;
            }
            // Supervised ROI for a missed label. It never enters proposal inference.
            result.label_indices.push(index);
            result.anchors.push(label);
            result.confidences.push(1.);
            result.deltas.extend([0.; 4]);
            result.mask.push(1.);
            result.positives += 1;
        }
        Ok(result)
    }

    fn components(&self, output: &Tensor) -> Result<(Tensor, Tensor)> {
        let (n, _) = output.dims2()?;
        let device = output.device();
        let confidence = Tensor::from_slice(&self.confidences, (n, 1), device)?;
        let deltas = Tensor::from_slice(&self.deltas, (n, 4), device)?;
        let mask = Tensor::from_slice(&self.mask, (n, 1), device)?;
        let squared = (sigmoid(&output.narrow(1, 0, 1)?)? - confidence)?.sqr()?;
        // Select reviewed false positives by detached current score. Keep both
        // classes represented even on heavily annotated pages.
        let mut negatives: Vec<_> = self
            .mask
            .iter()
            .enumerate()
            .filter(|(_, v)| **v == 0.)
            .map(|(i, _)| i)
            .collect();
        let values = squared.detach().flatten_all()?.to_vec1::<f32>()?;
        negatives.sort_by(|a, b| values[*b].total_cmp(&values[*a]));
        negatives.truncate(self.positives.clamp(1, 32));
        let mut weights: Vec<_> = self
            .mask
            .iter()
            .map(|v| *v / self.positives.max(1) as f32)
            .collect();
        for &i in &negatives {
            weights[i] = 1. / negatives.len() as f32;
        }
        let classes = usize::from(self.positives > 0) + usize::from(!negatives.is_empty());
        let score_loss =
            ((squared * Tensor::from_vec(weights, (n, 1), device)?)?.sum_all()? / classes as f64)?;
        let error = (output.narrow(1, 1, 4)? - deltas)?.broadcast_mul(&mask)?;
        let box_loss = (error.sqr()?.sum_all()? / (4 * self.positives.max(1)) as f64)?;
        Ok((score_loss, box_loss))
    }
}

impl Dataset {
    pub fn image_fingerprint(&self) -> Result<String> {
        use sha2::{Digest, Sha256};
        let mut hasher = Sha256::new();
        for row in &self.images {
            hasher.update(
                row.identity
                    .as_ref()
                    .context("experiment requires schema 2")?
                    .as_bytes(),
            );
        }
        Ok(hex::encode(hasher.finalize()))
    }
    pub fn len(&self) -> usize {
        self.images.len()
    }

    pub fn dense_loss(
        &self,
        index: usize,
        model: &crate::dense_bbox::DenseBBox,
    ) -> Result<Option<crate::bbox_train::ScreenLoss>> {
        let row = self.images.get(index).context("invalid dense index")?;
        row.dense_loss(&row.open_image()?, model, 192)
    }
    fn augmented_example(
        &self,
        index: usize,
        t: Transform,
        tile_seed: Option<usize>,
    ) -> Result<(
        Example,
        DynamicImage,
        Vec<usize>,
        Vec<String>,
        Option<[f32; 4]>,
    )> {
        let mut row = self
            .images
            .get(index)
            .context("invalid training index")?
            .clone();
        let mut image = row.open_image()?;
        let mut crop = None;
        if let Some(seed) = tile_seed {
            let (w, h) = (image.width(), image.height());
            let mut eligible = crate::yolox::tiles(w, h);
            eligible.retain(|tile| {
                row.boxes.is_empty()
                    || row.boxes.iter().any(|label| {
                        let region = tile.unproject([0., 0., 1., 1.], w, h).map(|p| p * 1000.);
                        (0..4).all(|i| {
                            if i < 2 {
                                label.bbox[i] >= region[i]
                            } else {
                                label.bbox[i] <= region[i]
                            }
                        })
                    })
            });
            if !eligible.is_empty() {
                let tile = eligible[seed % eligible.len()];
                crop = Some((tile, w, h));
                image = tile.crop(&image);
            }
        }
        let cropped_box = |b: [f32; 4]| {
            let Some((tile, w, h)) = crop else {
                return Some((b, false));
            };
            let projected: [f32; 4] = std::array::from_fn(|i| {
                if i % 2 == 0 {
                    (b[i] * w as f32 - tile.x as f32 * 1000.) / tile.w as f32
                } else {
                    (b[i] * h as f32 - tile.y as f32 * 1000.) / tile.h as f32
                }
            });
            let clipped = projected.map(|p| p.clamp(0., 1000.));
            (clipped[0] < clipped[2] && clipped[1] < clipped[3])
                .then_some((clipped, projected != clipped))
        };
        let t = if !row.boxes.is_empty()
            && row.boxes.iter().all(|b| {
                !matches!(
                    cropped_box(b.bbox).and_then(|(b, c)| t.bbox(b).map(|(a, d)| (a, c || d))),
                    Some((_, false))
                )
            }) {
            Transform {
                zoom: 1.,
                dx: 0.,
                dy: 0.,
                ..t
            }
        } else {
            t
        };
        let project = |b| {
            let (b, clipped_by_tile) = cropped_box(b)?;
            t.bbox(b)
                .map(|(b, clipped)| (b, clipped || clipped_by_tile))
        };
        let image = t.image(image);
        let mut ignore = Vec::new();
        let mut kept = Vec::new();
        let mut outcomes = Vec::new();
        row.boxes.retain_mut(|label| {
            let index = outcomes.len();
            match project(label.bbox) {
                Some((b, false)) => {
                    kept.push(index);
                    outcomes.push("unmatched".to_string());
                    label.bbox = b;
                    true
                }
                Some((b, true)) => {
                    outcomes.push("clipped".into());
                    ignore.push(b);
                    false
                }
                None => {
                    outcomes.push("outside".into());
                    false
                }
            }
        });
        if row.review.is_none() && (t.zoom != 1. || t.dx != 0. || t.dy != 0.) {
            let background = if row.coverage == Coverage::Exhaustive {
                vec![Background {
                    bbox: [0., 0., 1000., 1000.],
                    reason: String::new(),
                    source: String::new(),
                }]
            } else {
                vec![]
            };
            row.review = Some(Review {
                background,
                ignore: vec![],
            });
        }
        if let Some(r) = &mut row.review {
            r.background.retain_mut(|bg| {
                if let Some((b, _)) = project(bg.bbox) {
                    bg.bbox = b;
                    true
                } else {
                    false
                }
            });
            r.ignore = r
                .ignore
                .iter()
                .filter_map(|b| project(*b).map(|x| x.0))
                .chain(ignore)
                .collect();
        }
        let complete_region = (row.coverage == Coverage::Exhaustive)
            .then(|| t.bbox([0., 0., 1000., 1000.]).map(|(b, _)| b))
            .flatten();
        Ok((row, image, kept, outcomes, complete_region))
    }
    pub(crate) fn training_loss(
        &self,
        index: usize,
        model: &DetectorTrainer,
        t: Transform,
        propose: impl FnOnce(&DynamicImage) -> Vec<Rect>,
    ) -> Result<Option<crate::bbox_train::ScreenLoss>> {
        let (row, mut image, kept, mut outcomes, complete) =
            self.augmented_example(index, t, None)?;
        let mut result = match model {
            DetectorTrainer::YoloxS(m) => {
                let review = row
                    .review
                    .as_ref()
                    .context("YOLOX training requires reviewed regions")?;
                let labels = row.boxes.iter().map(|r| r.bbox).collect::<Vec<_>>();
                let background = review.background.iter().map(|r| r.bbox).collect::<Vec<_>>();
                m.loss_with_coverage(
                    &image,
                    &labels,
                    &background,
                    &review.ignore,
                    complete.as_slice(),
                )
            }
            DetectorTrainer::Dense(m) => {
                row.dense_loss(&image, m, t.resolution.unwrap_or(192) as usize)
            }
            DetectorTrainer::Anchors { model, .. } => {
                if let Some(side) = t.resolution {
                    image = image.resize(side, side, image::imageops::FilterType::Triangle);
                }
                row.anchor_loss(&image, model, propose)
            }
        }?;
        if let Some(loss) = &mut result {
            for index in &mut loss.label_indices {
                *index = kept[*index];
                outcomes[*index] = "loss".into();
            }
            loss.label_outcomes = outcomes;
        }
        Ok(result)
    }
}
impl Example {
    fn dense_loss(
        &self,
        image: &DynamicImage,
        model: &crate::dense_bbox::DenseBBox,
        side: usize,
    ) -> Result<Option<crate::bbox_train::ScreenLoss>> {
        let review = self
            .review
            .as_ref()
            .context("dense training requires v2 reviewed regions")?;
        let positives = self.boxes.iter().map(|b| b.bbox).collect::<Vec<_>>();
        let background = review.background.iter().map(|b| b.bbox).collect::<Vec<_>>();
        model.loss_details(image, &positives, &background, &review.ignore, side)
    }
    fn anchor_loss(
        &self,
        image: &DynamicImage,
        model: &ScreenBbox,
        propose: impl FnOnce(&DynamicImage) -> Vec<Rect>,
    ) -> Result<Option<crate::bbox_train::ScreenLoss>> {
        let positives = self
            .boxes
            .iter()
            .map(|b| bbox_from_1000(b.bbox).map_err(anyhow::Error::msg))
            .collect::<Result<Vec<_>>>()?;
        let supervision = Supervision::match_anchors(
            propose(image),
            &positives,
            self.coverage,
            self.review.as_ref(),
        )?;
        if supervision.anchors.is_empty() {
            return Ok(None);
        }
        let input = Patches::new(image, &supervision.anchors, model.weights[0].device())?;
        let output = forward(model.weights.each_ref(), &input)?;
        let (classification, regression) = supervision.components(&output)?;
        Ok(Some(crate::bbox_train::ScreenLoss {
            classification: classification.to_scalar::<f32>()?,
            regression: regression.to_scalar::<f32>()?,
            total: (classification + regression)?,
            label_indices: supervision.label_indices,
            label_outcomes: vec![],
            positives: supervision.positives,
            background: (supervision.anchors.len() - supervision.positives)
                .min(supervision.positives.clamp(1, 32)),
        }))
    }
}

impl Example {
    fn open_image(&self) -> Result<DynamicImage> {
        if let Some(expected) = &self.identity {
            use sha2::{Digest, Sha256};
            let bytes = std::fs::read(&self.image)?;
            ensure!(
                hex::encode(Sha256::digest(&bytes)) == *expected,
                "training pixels changed: {}",
                self.image.display()
            );
            sicu_core::screen::decode_screenshot(&bytes)
        } else {
            open_screenshot(&self.image)
        }
    }
}
