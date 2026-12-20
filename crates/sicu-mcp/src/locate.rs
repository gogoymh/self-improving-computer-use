//! `cu_locate`: a click point from a screenshot and an instruction alone, without candidate boxes.
//!
//! 1. Zoom: the screen is split into a 3x3 grid of marked tiles and the model picks the tile of the
//!    target (one pass). The tile, padded by a quarter on each side, is cropped and split again,
//!    until the region is at most `ZOOM_UNTIL_PX` on its longer side (at most `MAX_LEVELS`).
//! 2. Proposals: boxes of connected edges in the final region, at a fine scale (icons, words) and
//!    a coarse one (buttons, labels).
//! 3. The proposals are decided by the same procedure as `cu_decide` (zoom verification by
//!    default) on the region crop; the click point is the centre of the winner.
//!
//! The diagnostic screen and icons strategies skip step 1 and search the entire
//! screenshot. The original strategy and its gate key stay the default.
//!
//! The confidence is the product of the tile probabilities and the final probability; below the
//! gate the point goes back to the caller like every other decision.

mod proposals;
use crate::backend::Backend;
use crate::decide::{decide, Candidate, Request, Verify};
use crate::gate::Gate;
use anyhow::Result;
use image::{DynamicImage, GenericImageView};
pub use proposals::{
    bbox_anchor_groups, bbox_anchors, recognize, run as run_image_command, screen_proposals,
    Proposal, Word,
};
use serde::Serialize;
use sicu_core::coords::NormalizedBBox;
use sicu_core::screen::{bbox_from_1000, screenshot_problem};
use sicu_core::som::zoom_crop_region;
use sicu_engine::{
    screen_bbox::{Detection, ScreenBbox},
    sha256_file, DeviceChoice,
};
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

const GRID: usize = 3;
/// A chosen tile grows by this share of its size on each side before it is cropped.
const PAD: f32 = 0.25;
const ZOOM_UNTIL_PX: u32 = 640;
const MAX_LEVELS: usize = 3;
pub(crate) const MAX_PROPOSALS: usize = 48;
/// Proposals are found on a copy at most this large on its longer side.
const PROPOSAL_MAX_SIDE: u32 = 1024;

#[derive(Clone, Copy, Debug, PartialEq, serde::Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Strategy {
    Tile,
    Beam,
    Screen,
    Icons,
    Bbox,
}

const BEAM_THRESHOLD: f32 = 0.65;

#[derive(Debug, Clone, Serialize)]
pub struct ProposalTrace {
    pub source: String,
    pub bbox: NormalizedBBox,
    pub point: [f32; 2],
    pub probability: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detector_confidence: Option<f32>,
}

fn click(b: NormalizedBBox) -> [f32; 2] {
    let c = b.center();
    [(c.x * 1000.).round(), (c.y * 1000.).round()]
}

pub struct LocateRequest<'a> {
    pub state: &'a str,
    pub instruction: &'a str,
    pub image: &'a DynamicImage,
    /// Verification of the final choice between proposals.
    pub verify: Verify,
}

#[derive(Debug, Clone, Serialize)]
pub struct Level {
    /// The region the tiles were cut from, `[x1, y1, x2, y2]` in thousandths of the screen.
    pub region: [f32; 4],
    pub tile: usize,
    pub probability: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct Located {
    /// Click point `[x, y]` in thousandths of the screen.
    pub point: [f32; 2],
    /// The chosen proposal, in thousandths of the screen.
    pub bbox: [f32; 4],
    /// Product of the tile probabilities and the final probability.
    pub confidence: f32,
    /// Margin of the final choice.
    pub margin: f32,
    pub final_probability: f32,
    pub levels: Vec<Level>,
    pub proposals: usize,
    pub forward_passes: usize,
    pub latency_ms: f64,
    pub procedure: String,
    #[serde(skip)]
    pub gate: Gate,
    #[serde(skip)]
    pub trace: Vec<ProposalTrace>,
    #[serde(skip)]
    no_elements: bool,
    pub selected: usize,
    #[serde(skip)]
    pub before_verification: Option<usize>,
    pub generation_ms: f64,
}

impl Located {
    pub fn doubt(&self) -> Option<&'static str> {
        if self.no_elements {
            return Some("no_elements");
        }
        self.gate.doubt(self.confidence, self.margin)
    }
}

fn thousandths(b: NormalizedBBox) -> [f32; 4] {
    [b.x1, b.y1, b.x2, b.y2].map(|v| (v * 1000.0).round())
}

/// `inner` (relative to `outer`) in the coordinates `outer` is given in.
fn to_outer(outer: NormalizedBBox, inner: NormalizedBBox) -> NormalizedBBox {
    let (w, h) = (outer.width(), outer.height());
    NormalizedBBox::new(
        outer.x1 + inner.x1 * w,
        outer.y1 + inner.y1 * h,
        outer.x1 + inner.x2 * w,
        outer.y1 + inner.y2 * h,
    )
}

/// `inner` (in the same outer coordinate space as `outer`) expressed relative to `outer`.
fn from_outer(outer: NormalizedBBox, inner: NormalizedBBox) -> NormalizedBBox {
    let w = outer.width().max(1e-6);
    let h = outer.height().max(1e-6);
    NormalizedBBox::new(
        ((inner.x1 - outer.x1) / w).clamp(0.0, 1.0),
        ((inner.y1 - outer.y1) / h).clamp(0.0, 1.0),
        ((inner.x2 - outer.x1) / w).clamp(0.0, 1.0),
        ((inner.y2 - outer.y1) / h).clamp(0.0, 1.0),
    )
}

fn tiles(n: usize) -> Vec<NormalizedBBox> {
    let step = 1.0 / n as f32;
    (0..n * n)
        .map(|i| {
            let (r, c) = ((i / n) as f32, (i % n) as f32);
            NormalizedBBox::new(c * step, r * step, (c + 1.0) * step, (r + 1.0) * step)
        })
        .collect()
}

fn as_candidate(id: String, label: String, b: NormalizedBBox) -> Candidate {
    Candidate {
        id,
        label,
        bbox: Some(thousandths(b)),
    }
}

pub fn locate(
    backend: &mut dyn Backend,
    req: &LocateRequest<'_>,
    cancel: &AtomicBool,
) -> Result<Located> {
    locate_with(backend, req, cancel, Strategy::Tile, MAX_PROPOSALS)
}

pub fn locate_with(
    backend: &mut dyn Backend,
    req: &LocateRequest<'_>,
    cancel: &AtomicBool,
    strategy: Strategy,
    budget: usize,
) -> Result<Located> {
    locate_with_ocr(backend, req, cancel, strategy, budget, "eng11", recognize)
}

/// Measurement hook. Bind a different OCR provider to its own gate key.
/// Only the Screen strategy calls it, with pixels alone.
pub fn locate_with_ocr(
    backend: &mut dyn Backend,
    req: &LocateRequest<'_>,
    cancel: &AtomicBool,
    strategy: Strategy,
    budget: usize,
    ocr_name: &str,
    ocr: impl FnOnce(&DynamicImage) -> Result<Vec<Word>>,
) -> Result<Located> {
    let provider = match strategy {
        Strategy::Tile => Provider::Tile,
        Strategy::Beam => Provider::Beam,
        Strategy::Icons => Provider::Icons,
        Strategy::Screen => Provider::Screen {
            name: ocr_name,
            recognize: Box::new(ocr),
        },
        Strategy::Bbox => anyhow::bail!("use locate_with_detector for bbox"),
    };
    locate_with_provider(backend, req, cancel, budget, provider)
}

enum DetectorModel {
    YoloxS(sicu_engine::yolox::YoloxS),
    Anchor(ScreenBbox),
    Dense(sicu_engine::dense_bbox::DenseBBox),
}

pub struct BboxDetector {
    historical: bool,
    model: DetectorModel,
    fingerprint: String,
    selection: sicu_engine::runtime::DeviceSelection,
}

impl BboxDetector {
    pub fn load(path: &Path, choice: DeviceChoice) -> Result<Self> {
        let selection = choice.select()?;
        let device = &selection.device;
        // Read through the shared checkpoint loader. Checkpoints are saved under new paths.
        let header = sicu_engine::tensor_file::TensorFile::open(path)?;
        let model = if sicu_engine::yolox::is_yolox_checkpoint(&header) {
            DetectorModel::YoloxS(sicu_engine::yolox::YoloxS::load(path, device)?)
        } else if header.contains("dense_v1.stride4")
            || header.contains("dense_v2.stride4")
            || header.contains("dense_v2_compact.stride4")
        {
            DetectorModel::Dense(sicu_engine::dense_bbox::DenseBBox::load(path, device)?)
        } else {
            DetectorModel::Anchor(ScreenBbox::load(path, device)?)
        };
        let fingerprint = sha256_file(path)?;
        let shipped: serde_json::Value = serde_json::from_str(include_str!(
            "../../../artifacts/screen-bbox-v1/MODEL_MANIFEST.json"
        ))?;
        let historical =
            shipped["files_sha256"]["model.safetensors"].as_str() == Some(&fingerprint);
        Ok(Self {
            model,
            fingerprint,
            historical,
            selection,
        })
    }

    pub fn fingerprint(&self) -> &str {
        &self.fingerprint
    }

    pub fn device_name(&self) -> &str {
        &self.selection.name
    }

    pub fn device_allocated_bytes(&self) -> Option<u64> {
        sicu_engine::bbox_train::device_allocated_bytes(&self.selection.device)
    }

    pub fn decoded_yolox_candidates(
        &self,
        image: &DynamicImage,
        tiled: bool,
    ) -> Result<Vec<Detection>> {
        if let Some(why) = screenshot_problem(image) {
            anyhow::bail!(why);
        }
        let DetectorModel::YoloxS(model) = &self.model else {
            anyhow::bail!("decoded diagnostics require YOLOX");
        };
        model.decoded_candidates(image, tiled)
    }

    pub fn detect(&self, image: &DynamicImage, budget: usize) -> Result<Vec<Detection>> {
        self.detect_with_tiles(image, budget, None)
    }

    /// Override the YOLOX tiling policy for a controlled detector measurement.
    pub fn detect_with_tiles(
        &self,
        image: &DynamicImage,
        budget: usize,
        tiled: Option<bool>,
    ) -> Result<Vec<Detection>> {
        if let Some(why) = screenshot_problem(image) {
            anyhow::bail!(why);
        }
        match &self.model {
            DetectorModel::Anchor(model) if self.historical => {
                model.detect_historical(image, &proposals::historical_anchors(image), budget)
            }
            DetectorModel::Anchor(model) => {
                let (anchors, contours) = bbox_anchor_groups(image);
                model.detect_grouped(image, &anchors, contours, budget)
            }
            DetectorModel::Dense(model) => model.detect(image, budget),
            DetectorModel::YoloxS(model) => match tiled {
                Some(enabled) => model.detect_with_tiles(image, budget, enabled),
                None => model.detect(image, budget),
            },
        }
    }
}

pub fn locate_with_detector(
    backend: &mut dyn Backend,
    req: &LocateRequest<'_>,
    cancel: &AtomicBool,
    budget: usize,
    detector: &BboxDetector,
) -> Result<Located> {
    locate_with_provider(backend, req, cancel, budget, Provider::Bbox(detector))
}

/// Reuse the selector with frozen, pixel-derived candidates for controlled offline comparisons.
pub fn locate_fixed(
    backend: &mut dyn Backend,
    request: &LocateRequest<'_>,
    cancel: &AtomicBool,
    name: &str,
    candidates: Vec<Detection>,
) -> Result<Located> {
    anyhow::ensure!(
        candidates.len() <= MAX_PROPOSALS,
        "too many diagnostic candidates"
    );
    locate_with_provider(
        backend,
        request,
        cancel,
        MAX_PROPOSALS,
        Provider::Fixed(name, candidates),
    )
}

type OcrProvider<'a> = Box<dyn FnOnce(&DynamicImage) -> Result<Vec<Word>> + 'a>;

enum Provider<'a> {
    Tile,
    Beam,
    Icons,
    Screen {
        name: &'a str,
        recognize: OcrProvider<'a>,
    },
    Bbox(&'a BboxDetector),
    Fixed(&'a str, Vec<Detection>),
}

fn zoom_tile_branch(
    backend: &mut dyn Backend,
    req: &LocateRequest<'_>,
    cancel: &AtomicBool,
    start_crop: DynamicImage,
    start_region: NormalizedBBox,
    mut depth: usize,
    passes: &mut usize,
) -> Result<(DynamicImage, NormalizedBBox, Vec<Level>, f32)> {
    let mut crop = start_crop;
    let mut region = start_region;
    let mut levels = Vec::new();
    let mut prob = 1.0f32;
    while depth < MAX_LEVELS && crop.width().max(crop.height()) > ZOOM_UNTIL_PX {
        let cells = tiles(GRID);
        let candidates: Vec<Candidate> = cells
            .iter()
            .enumerate()
            .map(|(i, &b)| {
                as_candidate(format!("region_{}", i + 1), format!("Region {}", i + 1), b)
            })
            .collect();
        let state = format!(
            "{} The screenshot is divided into {} numbered regions; choose the region that \
             contains the target of the instruction.",
            req.state.trim(),
            cells.len()
        );
        let d = decide(
            backend,
            &Request {
                state: state.trim(),
                instruction: req.instruction,
                candidates: &candidates,
                image: Some(&crop),
                mark: true,
                rotations: 1,
                verify: Some(Verify::Off),
            },
            cancel,
        )?;
        *passes += d.forward_passes;
        let tile = cells[d.best()];
        let (pw, ph) = (tile.width() * PAD, tile.height() * PAD);
        let padded = NormalizedBBox::new(tile.x1 - pw, tile.y1 - ph, tile.x2 + pw, tile.y2 + ph);
        let (next, actual) = zoom_crop_region(&crop, padded);
        levels.push(Level {
            region: thousandths(region),
            tile: d.best() + 1,
            probability: d.top1(),
        });
        prob *= d.top1();
        region = to_outer(region, actual);
        crop = next;
        depth += 1;
    }
    Ok((crop, region, levels, prob))
}

fn locate_with_provider(
    backend: &mut dyn Backend,
    req: &LocateRequest<'_>,
    cancel: &AtomicBool,
    budget: usize,
    provider: Provider<'_>,
) -> Result<Located> {
    anyhow::ensure!(
        (2..=MAX_PROPOSALS).contains(&budget),
        "budget must be 2..=48"
    );
    let start = Instant::now();
    if let Some(why) = screenshot_problem(req.image) {
        anyhow::bail!(why);
    }
    anyhow::ensure!(
        !req.instruction.trim().is_empty(),
        "the instruction is empty"
    );
    anyhow::ensure!(
        !cancel.load(std::sync::atomic::Ordering::Relaxed),
        "cancelled"
    );
    let (w, h) = req.image.dimensions();
    let mut region = NormalizedBBox::new(0.0, 0.0, 1.0, 1.0);
    let mut crop = req.image.clone();
    let mut levels = Vec::new();
    let mut passes = 0usize;
    let mut confidence = 1.0f32;

    // 1. Zoom in tile by tile (or top-2 beam when stage-1 confidence < 0.65).
    let mut beam_proposals: Option<Vec<(NormalizedBBox, String)>> = None;
    if matches!(&provider, Provider::Beam) && crop.width().max(crop.height()) > ZOOM_UNTIL_PX {
        let cells = tiles(GRID);
        let candidates: Vec<Candidate> = cells
            .iter()
            .enumerate()
            .map(|(i, &b)| {
                as_candidate(format!("region_{}", i + 1), format!("Region {}", i + 1), b)
            })
            .collect();
        let state = format!(
            "{} The screenshot is divided into {} numbered regions; choose the region that \
             contains the target of the instruction.",
            req.state.trim(),
            cells.len()
        );
        let d = decide(
            backend,
            &Request {
                state: state.trim(),
                instruction: req.instruction,
                candidates: &candidates,
                image: Some(&crop),
                mark: true,
                rotations: 1,
                verify: Some(Verify::Off),
            },
            cancel,
        )?;
        passes += d.forward_passes;
        let best1 = d.best();
        let p1 = d.top1();
        let cut_tile = |idx: usize| {
            let tile = cells[idx];
            let (pw, ph) = (tile.width() * PAD, tile.height() * PAD);
            let padded =
                NormalizedBBox::new(tile.x1 - pw, tile.y1 - ph, tile.x2 + pw, tile.y2 + ph);
            zoom_crop_region(req.image, padded)
        };
        levels.push(Level {
            region: thousandths(region),
            tile: best1 + 1,
            probability: p1,
        });
        if p1 < BEAM_THRESHOLD && d.ranking.len() >= 2 {
            let best2 = d.ranking[1];
            let p2 = d.probabilities[best2];
            let (c1, r1) = cut_tile(best1);
            let (c2, r2) = cut_tile(best2);
            let (leaf1, reg1, sub_levels1, sub_p1) =
                zoom_tile_branch(backend, req, cancel, c1, r1, 1, &mut passes)?;
            let (leaf2, reg2, _sub_levels2, sub_p2) =
                zoom_tile_branch(backend, req, cancel, c2, r2, 1, &mut passes)?;
            levels.extend(sub_levels1);
            confidence *= ((p1 * sub_p1) + (p2 * sub_p2)).min(1.0);

            let props1: Vec<(NormalizedBBox, String)> = beam_edges(&leaf1, budget)
                .into_iter()
                .map(|(b, src)| (to_outer(reg1, b), src))
                .collect();
            let props2: Vec<(NormalizedBBox, String)> = beam_edges(&leaf2, budget)
                .into_iter()
                .map(|(b, src)| (to_outer(reg2, b), src))
                .collect();
            let union_want = NormalizedBBox::new(
                reg1.x1.min(reg2.x1),
                reg1.y1.min(reg2.y1),
                reg1.x2.max(reg2.x2),
                reg1.y2.max(reg2.y2),
            );
            let (union_crop, actual_union) = zoom_crop_region(req.image, union_want);
            let mut merged_screen: Vec<(NormalizedBBox, String)> = Vec::new();
            let max_len = props1.len().max(props2.len());
            for i in 0..max_len {
                for list in [&props1, &props2] {
                    if merged_screen.len() >= budget {
                        break;
                    }
                    if let Some((b, src)) = list.get(i) {
                        if !merged_screen.iter().any(|(o, _)| o.iou(*b) > 0.7) {
                            merged_screen.push((*b, src.clone()));
                        }
                    }
                }
            }
            let mut rel: Vec<(NormalizedBBox, String)> = merged_screen
                .into_iter()
                .map(|(b, src)| (from_outer(actual_union, b), src))
                .filter(|(b, _)| bbox_from_1000(thousandths(*b)).is_ok())
                .collect();
            rel.sort_by(|a, b| {
                let (ca, cb) = (a.0.center(), b.0.center());
                ((ca.y * 20.0) as i32, ca.x)
                    .partial_cmp(&((cb.y * 20.0) as i32, cb.x))
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            region = actual_union;
            crop = union_crop;
            beam_proposals = Some(rel);
        } else {
            let (c1, r1) = cut_tile(best1);
            let (leaf1, reg1, sub_levels1, sub_p1) =
                zoom_tile_branch(backend, req, cancel, c1, r1, 1, &mut passes)?;
            levels.extend(sub_levels1);
            confidence *= p1 * sub_p1;
            region = reg1;
            crop = leaf1;
        }
    }

    while matches!(&provider, Provider::Tile)
        && levels.len() < MAX_LEVELS
        && crop.width().max(crop.height()) > ZOOM_UNTIL_PX
    {
        let cells = tiles(GRID);
        let candidates: Vec<Candidate> = cells
            .iter()
            .enumerate()
            .map(|(i, &b)| {
                as_candidate(format!("region_{}", i + 1), format!("Region {}", i + 1), b)
            })
            .collect();
        let state = format!(
            "{} The screenshot is divided into {} numbered regions; choose the region that \
             contains the target of the instruction.",
            req.state.trim(),
            cells.len()
        );
        let d = decide(
            backend,
            &Request {
                state: state.trim(),
                instruction: req.instruction,
                candidates: &candidates,
                image: Some(&crop),
                mark: true,
                rotations: 1,
                verify: Some(Verify::Off),
            },
            cancel,
        )?;
        passes += d.forward_passes;
        let tile = cells[d.best()];
        let (pw, ph) = (tile.width() * PAD, tile.height() * PAD);
        let padded = NormalizedBBox::new(tile.x1 - pw, tile.y1 - ph, tile.x2 + pw, tile.y2 + ph);
        // Cut in pixels of the current crop, then express in screen coordinates.
        let (next, actual) = zoom_crop_region(&crop, padded);
        levels.push(Level {
            region: thousandths(region),
            tile: d.best() + 1,
            probability: d.top1(),
        });
        confidence *= d.top1();
        region = to_outer(region, actual);
        crop = next;
        tracing::debug!(
            "locate: level {} tile {} p={:.3} -> region {:?} ({}x{} px)",
            levels.len(),
            d.best() + 1,
            d.top1(),
            thousandths(region),
            crop.width(),
            crop.height()
        );
    }

    // 2. Proposals inside the region.
    let tile = matches!(&provider, Provider::Tile);
    let generator = match &provider {
        Provider::Fixed(name, _) => format!("locate,fixed={name},budget={budget}"),
        Provider::Icons => format!("locate,icons=omniparser640,budget={budget}"),
        Provider::Screen { name, .. } => format!("locate,screen={name}+edges1-3,budget={budget}"),
        Provider::Tile => format!(
            "locate,grid={GRID},pad={PAD:.2},zoom_until={ZOOM_UNTIL_PX},max_levels={MAX_LEVELS},\
         proposals=edges{budget}"
        ),
        Provider::Beam => format!(
            "locate,beam=top2@{BEAM_THRESHOLD:.2},grid={GRID},pad={PAD:.2},\
         zoom_until={ZOOM_UNTIL_PX},max_levels={MAX_LEVELS},proposals=edges10_24_{budget}"
        ),
        Provider::Bbox(detector) => format!(
            "locate,bbox={},sha256={},budget={budget}",
            match &detector.model {
                DetectorModel::Anchor(_) => "screen-bbox-v1",
                DetectorModel::Dense(_) => "dense-bbox-v1",
                DetectorModel::YoloxS(m) => m.activation().model_kind(),
            },
            detector.fingerprint()
        ),
    };
    let mut scores = Vec::new();
    let (mut boxes, mut sources): (Vec<_>, Vec<_>) = match provider {
        Provider::Tile => edges(&crop, budget)
            .into_iter()
            .map(|b| (b, "tile_edge".to_string()))
            .unzip(),
        Provider::Beam => beam_proposals
            .unwrap_or_else(|| beam_edges(&crop, budget))
            .into_iter()
            .unzip(),
        Provider::Icons => proposals::icons(&crop, budget)?
            .into_iter()
            .map(|p| (p.bbox, p.source))
            .unzip(),
        Provider::Screen { recognize, .. } => {
            let words = recognize(&crop)?;
            screen_proposals(&crop, req.instruction, &words, budget)
                .into_iter()
                .map(|p| (p.bbox, p.source))
                .unzip()
        }
        Provider::Fixed(name, candidates) => candidates
            .into_iter()
            .map(|candidate| {
                scores.push(candidate.confidence);
                Ok((
                    bbox_from_1000(candidate.bbox).map_err(anyhow::Error::msg)?,
                    name.to_string(),
                ))
            })
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .unzip(),
        Provider::Bbox(detector) => detector
            .detect(&crop, budget)?
            .into_iter()
            .map(|candidate| {
                scores.push(candidate.confidence);
                // The detector returns already-validated coordinates in capture space.
                Ok((
                    bbox_from_1000(candidate.bbox).map_err(anyhow::Error::msg)?,
                    match &detector.model {
                        DetectorModel::Anchor(_) => "screen_bbox_v1",
                        DetectorModel::Dense(_) => "dense_bbox_v1",
                        DetectorModel::YoloxS(m) => m.activation().architecture(),
                    }
                    .to_string(),
                ))
            })
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .unzip(),
    };
    let no_elements = !tile && boxes.is_empty();
    if boxes.len() < 2 {
        for b in tiles(4).into_iter().take(budget - boxes.len()) {
            boxes.push(b);
            sources.push("fallback_grid".to_string());
        }
    }
    let generation_ms = start.elapsed().as_secs_f64() * 1e3;
    let candidates: Vec<Candidate> = boxes
        .iter()
        .enumerate()
        .map(|(i, &b)| as_candidate(format!("p{i}"), String::new(), b))
        .collect();

    // 3. The same decision as cu_decide, on the region crop.
    let d = decide(
        backend,
        &Request {
            state: req.state,
            instruction: req.instruction,
            candidates: &candidates,
            image: Some(&crop),
            mark: true,
            rotations: 1,
            verify: Some(match req.verify {
                Verify::Text => Verify::Off,
                visual => visual,
            }),
        },
        cancel,
    )?;
    passes += d.forward_passes;
    let chosen = to_outer(region, boxes[d.best()]);

    confidence *= d.top1();
    let procedure = format!("{generator};{}", d.procedure);
    let gate = backend.gate(&procedure);
    let located = Located {
        point: click(chosen),
        no_elements,
        selected: d.best(),
        before_verification: d.before_verification,
        generation_ms,
        trace: boxes
            .iter()
            .zip(sources)
            .zip(&d.probabilities)
            .enumerate()
            .map(|(index, ((&b, source), &probability))| {
                let bbox = to_outer(region, b);
                ProposalTrace {
                    source,
                    bbox,
                    point: click(bbox),
                    probability,
                    detector_confidence: scores.get(index).copied(),
                }
            })
            .collect(),
        bbox: thousandths(chosen),
        confidence,
        margin: d.margin(),
        final_probability: d.top1(),
        levels,
        proposals: boxes.len(),
        forward_passes: passes,
        latency_ms: start.elapsed().as_secs_f64() * 1e3,
        procedure,
        gate,
    };
    tracing::info!(
        "locate: {w}x{h} screen, {} levels, {} proposals, point {:?}, confidence {:.3}, {} passes, {:.0} ms",
        located.levels.len(),
        located.proposals,
        located.point,
        located.confidence,
        located.forward_passes,
        located.latency_ms
    );
    Ok(located)
}

/// Element-like boxes of connected edges, relative to `image`, at most [`MAX_PROPOSALS`].
pub fn edge_proposals(image: &DynamicImage) -> Vec<NormalizedBBox> {
    edges(image, MAX_PROPOSALS)
}
fn edges(image: &DynamicImage, budget: usize) -> Vec<NormalizedBBox> {
    let (w0, h0) = image.dimensions();
    if w0 < 4 || h0 < 4 {
        return Vec::new();
    }
    let small;
    let image = if w0.max(h0) > PROPOSAL_MAX_SIDE {
        let s = PROPOSAL_MAX_SIDE as f32 / w0.max(h0) as f32;
        small = image.resize(
            ((w0 as f32 * s) as u32).max(4),
            ((h0 as f32 * s) as u32).max(4),
            image::imageops::FilterType::Triangle,
        );
        &small
    } else {
        image
    };
    let luma = image.to_luma8();
    let (w, h) = (luma.width() as usize, luma.height() as usize);
    let px = luma.as_raw();
    let mut edges = vec![false; w * h];
    for y in 0..h - 1 {
        for x in 0..w - 1 {
            let v = px[y * w + x] as i16;
            let dx = (px[y * w + x + 1] as i16 - v).abs();
            let dy = (px[(y + 1) * w + x] as i16 - v).abs();
            edges[y * w + x] = dx.max(dy) > 24;
        }
    }
    let area = (w * h) as f32;
    let mut out: Vec<(NormalizedBBox, bool)> = Vec::new();
    // Fine: icons and words. Coarse: buttons and labels of several words.
    for (fine, rx, ry) in [(true, 2usize, 1usize), (false, 8, 3)] {
        let mask = dilate(&edges, w, h, rx, ry);
        for [x1, y1, x2, y2] in components(&mask, w, h) {
            let (bw, bh) = ((x2 - x1 + 1) as f32, (y2 - y1 + 1) as f32);
            if bw < 4.0 || bh < 4.0 || bw * bh > 0.25 * area || bw > 0.95 * w as f32 {
                continue;
            }
            let b = NormalizedBBox::new(
                x1 as f32 / w as f32,
                y1 as f32 / h as f32,
                (x2 + 1) as f32 / w as f32,
                (y2 + 1) as f32 / h as f32,
            );
            if !out.iter().any(|(o, _)| o.iou(b) > 0.7) {
                out.push((b, fine));
            }
        }
    }
    // Middle-sized first: tiny specks and huge panels are the least likely targets.
    // Normalized area of a typical control in a zoomed region.
    let typical = 0.004f32;
    out.sort_by(|a, b| {
        let da = (a.0.area().max(1e-6) / typical).ln().abs();
        let db = (b.0.area().max(1e-6) / typical).ln().abs();
        da.total_cmp(&db)
    });
    out.truncate(budget);
    // Reading order, so that neighbouring codes mark neighbouring boxes.
    out.sort_by(|a, b| {
        let (ca, cb) = (a.0.center(), b.0.center());
        ((ca.y * 20.0) as i32, ca.x)
            .partial_cmp(&((cb.y * 20.0) as i32, cb.x))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    out.into_iter().map(|(b, _)| b).collect()
}

/// Multi-threshold edge proposals (thresholds 24 and 10) for the diagnostic `beam` strategy.
pub fn beam_edge_proposals(image: &DynamicImage, budget: usize) -> Vec<NormalizedBBox> {
    beam_edges(image, budget)
        .into_iter()
        .map(|(b, _)| b)
        .collect()
}

fn beam_edges(image: &DynamicImage, budget: usize) -> Vec<(NormalizedBBox, String)> {
    let (w0, h0) = image.dimensions();
    if w0 < 4 || h0 < 4 || budget == 0 {
        return Vec::new();
    }
    let small;
    let image = if w0.max(h0) > PROPOSAL_MAX_SIDE {
        let s = PROPOSAL_MAX_SIDE as f32 / w0.max(h0) as f32;
        small = image.resize(
            ((w0 as f32 * s) as u32).max(4),
            ((h0 as f32 * s) as u32).max(4),
            image::imageops::FilterType::Triangle,
        );
        &small
    } else {
        image
    };
    let luma = image.to_luma8();
    let (w, h) = (luma.width() as usize, luma.height() as usize);
    let px = luma.as_raw();
    let mut edges_hi = vec![false; w * h];
    let mut edges_lo = vec![false; w * h];
    for y in 0..h - 1 {
        for x in 0..w - 1 {
            let v = px[y * w + x] as i16;
            let dx = (px[y * w + x + 1] as i16 - v).abs();
            let dy = (px[(y + 1) * w + x] as i16 - v).abs();
            let g = dx.max(dy);
            edges_hi[y * w + x] = g > 24;
            edges_lo[y * w + x] = g > 10;
        }
    }
    let area = (w * h) as f32;
    let extract = |mask_in: &[bool], existing: &[(NormalizedBBox, String)], tag: &str| {
        let mut found: Vec<(NormalizedBBox, String)> = Vec::new();
        for (rx, ry) in [(2usize, 1usize), (8, 3)] {
            let mask = dilate(mask_in, w, h, rx, ry);
            for [x1, y1, x2, y2] in components(&mask, w, h) {
                let (bw, bh) = ((x2 - x1 + 1) as f32, (y2 - y1 + 1) as f32);
                if bw < 4.0 || bh < 4.0 || bw * bh > 0.25 * area || bw > 0.95 * w as f32 {
                    continue;
                }
                let b = NormalizedBBox::new(
                    x1 as f32 / w as f32,
                    y1 as f32 / h as f32,
                    (x2 + 1) as f32 / w as f32,
                    (y2 + 1) as f32 / h as f32,
                );
                if !existing.iter().any(|(o, _)| o.iou(b) > 0.7)
                    && !found.iter().any(|(o, _)| o.iou(b) > 0.7)
                {
                    found.push((b, tag.to_string()));
                }
            }
        }
        found
    };
    let typical = 0.004f32;
    let sort_typical = |list: &mut Vec<(NormalizedBBox, String)>| {
        list.sort_by(|a, b| {
            let da = (a.0.area().max(1e-6) / typical).ln().abs();
            let db = (b.0.area().max(1e-6) / typical).ln().abs();
            da.total_cmp(&db)
        });
    };
    let mut hi = extract(&edges_hi, &[], "beam_edge24");
    sort_typical(&mut hi);
    let mut lo = extract(&edges_lo, &hi, "beam_edge10");
    sort_typical(&mut lo);

    // Reserve at least one third of the budget for low-contrast candidates when present.
    let lo_quota = lo.len().min((budget / 3).max(1));
    let hi_take = hi.len().min(budget.saturating_sub(lo_quota));
    let mut out: Vec<(NormalizedBBox, String)> = Vec::with_capacity(budget);
    out.extend(hi.iter().take(hi_take).cloned());
    let lo_take = lo.len().min(budget.saturating_sub(out.len()));
    out.extend(lo.into_iter().take(lo_take));
    if out.len() < budget && hi_take < hi.len() {
        out.extend(hi.into_iter().skip(hi_take).take(budget - out.len()));
    }
    out.sort_by(|a, b| {
        let (ca, cb) = (a.0.center(), b.0.center());
        ((ca.y * 20.0) as i32, ca.x)
            .partial_cmp(&((cb.y * 20.0) as i32, cb.x))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    out
}

/// Separable box dilation of a mask by `rx` horizontally and `ry` vertically.
fn dilate(mask: &[bool], w: usize, h: usize, rx: usize, ry: usize) -> Vec<bool> {
    let mut horiz = vec![false; w * h];
    for y in 0..h {
        let row = &mask[y * w..(y + 1) * w];
        let mut count = 0usize;
        // Sliding window over [x - rx, x + rx].
        count += row.iter().take(rx + 1).filter(|&&b| b).count();
        for x in 0..w {
            horiz[y * w + x] = count > 0;
            if x + rx + 1 < w {
                count += usize::from(row[x + rx + 1]);
            }
            if x >= rx {
                count -= usize::from(row[x - rx]);
            }
        }
    }
    let mut out = vec![false; w * h];
    for x in 0..w {
        let mut count = 0usize;
        for y in 0..h.min(ry + 1) {
            count += usize::from(horiz[y * w + x]);
        }
        for y in 0..h {
            out[y * w + x] = count > 0;
            if y + ry + 1 < h {
                count += usize::from(horiz[(y + ry + 1) * w + x]);
            }
            if y >= ry {
                count -= usize::from(horiz[(y - ry) * w + x]);
            }
        }
    }
    out
}

/// Bounding boxes `[x1, y1, x2, y2]` (inclusive pixels) of the 4-connected parts of a mask.
fn components(mask: &[bool], w: usize, h: usize) -> Vec<[usize; 4]> {
    let mut seen = vec![false; w * h];
    let mut stack = Vec::new();
    let mut out = Vec::new();
    for start in 0..w * h {
        if !mask[start] || seen[start] {
            continue;
        }
        seen[start] = true;
        stack.push(start);
        let (mut x1, mut y1, mut x2, mut y2) = (w, h, 0, 0);
        while let Some(i) = stack.pop() {
            let (x, y) = (i % w, i / w);
            x1 = x1.min(x);
            y1 = y1.min(y);
            x2 = x2.max(x);
            y2 = y2.max(y);
            let mut visit = |j: usize| {
                if mask[j] && !seen[j] {
                    seen[j] = true;
                    stack.push(j);
                }
            };
            if x > 0 {
                visit(i - 1);
            }
            if x + 1 < w {
                visit(i + 1);
            }
            if y > 0 {
                visit(i - w);
            }
            if y + 1 < h {
                visit(i + w);
            }
        }
        out.push([x1, y1, x2, y2]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgb, RgbImage};

    /// A light screen with dark buttons.
    pub fn screen(w: u32, h: u32, buttons: &[[u32; 4]]) -> DynamicImage {
        let mut img = RgbImage::from_pixel(w, h, Rgb([245, 245, 245]));
        for &[x1, y1, x2, y2] in buttons {
            for y in y1..y2 {
                for x in x1..x2 {
                    img.put_pixel(x, y, Rgb([30, 60, 200]));
                }
            }
        }
        DynamicImage::ImageRgb8(img)
    }

    #[test]
    fn locate_edge_proposals_find_the_buttons() {
        let buttons = [[40, 30, 120, 60], [300, 200, 340, 240], [500, 50, 620, 80]];
        let img = screen(640, 400, &buttons);
        let found = edge_proposals(&img);
        for [x1, y1, x2, y2] in buttons {
            let want =
                NormalizedBBox::from_pixels(x1 as f32, y1 as f32, x2 as f32, y2 as f32, 640, 400);
            assert!(
                found.iter().any(|b| b.iou(want) > 0.6),
                "{want:?} not in {found:?}"
            );
        }
        assert!(found.len() <= MAX_PROPOSALS);
        // Nothing to find on a blank screen, and no panic on tiny ones.
        assert!(edge_proposals(&screen(64, 64, &[])).is_empty());
        assert!(edge_proposals(&screen(2, 2, &[])).is_empty());
    }

    #[test]
    fn locate_maps_regions_back_to_the_screen() {
        let outer = NormalizedBBox::new(0.5, 0.5, 1.0, 1.0);
        let inner = NormalizedBBox::new(0.0, 0.5, 0.5, 1.0);
        let b = to_outer(outer, inner);
        assert_eq!((b.x1, b.y1, b.x2, b.y2), (0.5, 0.75, 0.75, 1.0));
        assert_eq!(tiles(3).len(), 9);
    }
}
