//! Build visual training questions from confirmed clicks and bounded, redacted screenshots.

use crate::{
    driver::Observation,
    policy,
    trace::{Trace, VisualInput},
};
use base64::{engine::general_purpose::STANDARD, Engine as _};
use chrono::{DateTime, Utc};
use image::{DynamicImage, GenericImageView, Rgb, RgbImage};
use sha2::{Digest, Sha256};
use sicu_core::prompt::DecisionQuestion;
use sicu_core::{screen::bbox_from_1000, types::CandidateBox};
use sicu_engine::verify::global_options;
use sicu_tune::lora::LocalDecision;
use std::collections::{BTreeMap, HashSet};

pub(crate) const DEFAULT_MIN: usize = 50;
pub(crate) const MAX_BATCH: usize = 1000;
const IMAGE_SIDE: u32 = 320;

pub(crate) fn prepare_visual(
    screen: &Observation,
    image: &DynamicImage,
    answer: usize,
) -> Option<VisualInput> {
    if screen.simulated
        || !(2..=100).contains(&screen.elements.len())
        || !(1..=100).contains(&screen.learning_regions.len())
    {
        return None;
    }
    let boxes: Vec<_> = screen
        .elements
        .iter()
        .map(|e| e.bbox)
        .collect::<Option<_>>()?;
    let target = bbox_from_1000(*boxes.get(answer)?).ok()?;
    let (w, h) = image.dimensions();
    let scale = f64::from(IMAGE_SIDE) / f64::from(w.max(h));
    let width = w.min((f64::from(w) * scale).round() as u32);
    let height = h.min((f64::from(h) * scale).round() as u32);
    if width.min(height) < sicu_core::screen::MIN_SIDE {
        return None;
    }

    // Only sample pixels whose entire source cell is certified safe. Blank the rest.
    let mut redacted = RgbImage::new(width, height);
    let mut retained_target = false;
    for region in &screen.learning_regions {
        let b = bbox_from_1000(*region).ok()?;
        let x1 = (b.x1 * width as f32).ceil() as u32;
        let y1 = (b.y1 * height as f32).ceil() as u32;
        let x2 = (b.x2 * width as f32).floor() as u32;
        let y2 = (b.y2 * height as f32).floor() as u32;
        let sx1 = (b.x1 * w as f32).ceil() as u32;
        let sy1 = (b.y1 * h as f32).ceil() as u32;
        let sx2 = (b.x2 * w as f32).floor() as u32;
        let sy2 = (b.y2 * h as f32).floor() as u32;
        for y in y1..y2 {
            for x in x1..x2 {
                let sx = ((2 * x + 1) * w / (2 * width)).min(w - 1);
                let sy = ((2 * y + 1) * h / (2 * height)).min(h - 1);
                let nx = (sx as f32 + 0.5) / w as f32;
                let ny = (sy as f32 + 0.5) / h as f32;
                if sx >= sx1 && sx < sx2 && sy >= sy1 && sy < sy2 {
                    let [r, g, b, _] = image.get_pixel(sx, sy).0;
                    redacted.put_pixel(x, y, Rgb([r, g, b]));
                    retained_target |=
                        nx >= target.x1 && nx < target.x2 && ny >= target.y1 && ny < target.y2;
                }
            }
        }
    }
    if !retained_target {
        return None;
    }
    let mut png = std::io::Cursor::new(Vec::new());
    redacted.write_to(&mut png, image::ImageFormat::Png).ok()?;
    Some(VisualInput {
        png_base64: STANDARD.encode(png.into_inner()),
        boxes,
    })
}

pub(crate) struct Example {
    pub key: String,
    pub at: DateTime<Utc>,
    question: DecisionQuestion,
    candidates: Vec<CandidateBox>,
    png: Vec<u8>,
    answer: usize,
}

impl Example {
    pub(crate) fn train_input(&self) -> anyhow::Result<LocalDecision> {
        Ok(LocalDecision {
            question: self.question.clone(),
            candidates: self.candidates.clone(),
            image: std::sync::Arc::new(
                decode(&self.png).ok_or_else(|| anyhow::anyhow!("invalid saved learning image"))?,
            ),
            answer: self.answer,
        })
    }
}

fn decode(bytes: &[u8]) -> Option<DynamicImage> {
    let mut reader =
        image::ImageReader::with_format(std::io::Cursor::new(bytes), image::ImageFormat::Png);
    let mut limits = sicu_core::screen::image_limits();
    limits.max_image_width = Some(IMAGE_SIDE);
    limits.max_image_height = Some(IMAGE_SIDE);
    reader.limits(limits);
    sicu_core::screen::check_screenshot(reader.decode().ok()?).ok()
}

fn question(trace: Trace) -> Option<Example> {
    let click = trace.verified_click?;
    let state = trace.state?;
    let visual = trace.visual?;
    if trace.source != "cu_run_task"
        || click.driver != "external"
        || !trace.local
        || trace.reason.is_some()
        || !(2..=100).contains(&trace.options.len())
        || trace.candidates != trace.options.len()
        || trace.options.get(click.option_index)? != &trace.choice
        || trace.instruction.trim().is_empty()
    {
        return None;
    }
    let mut bytes = state.len() + trace.instruction.len();
    let mut labels = HashSet::new();
    for label in &trace.options {
        bytes += label.len();
        if !label.chars().any(char::is_alphanumeric)
            || !labels.insert(
                label
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
                    .to_lowercase(),
            )
        {
            return None;
        }
    }
    if bytes > 4096
        || [&state, &trace.instruction]
            .into_iter()
            .chain(&trace.options)
            .any(|s| policy::is_private_text(s) || crate::trace::mask(s) != *s)
    {
        return None;
    }
    if visual.boxes.len() != trace.options.len() || visual.png_base64.len() > 512 * 1024 {
        return None;
    }
    let png = STANDARD.decode(visual.png_base64).ok()?;
    // Validate one image at a time. The pending queue and status reads keep only compressed data.
    decode(&png)?;
    let candidates: Vec<_> = trace
        .options
        .into_iter()
        .zip(visual.boxes)
        .enumerate()
        .map(|(i, (label, bbox))| {
            Some(CandidateBox {
                id: format!("option_{i}"),
                label,
                bbox: bbox_from_1000(bbox).ok()?,
            })
        })
        .collect::<Option<_>>()?;
    let mut sorted: Vec<_> = candidates
        .iter()
        .map(|c| (&c.label, c.bbox.to_1000_str()))
        .collect();
    sorted.sort_unstable();
    let key = serde_json::to_vec(&(
        &state,
        &trace.instruction,
        sorted,
        Sha256::digest(&png).as_slice(),
    ))
    .ok()?;
    Some(Example {
        key: format!("{:x}", Sha256::digest(key)),
        at: trace.at_utc,
        question: DecisionQuestion {
            state,
            instructions: trace.instruction,
            options: global_options(&candidates),
        },
        candidates,
        png,
        answer: click.option_index,
    })
}

/// Keep the first copy even if a later run sees the same options in a different order.
pub(crate) fn pending(
    traces: Vec<Trace>,
    consumed: &BTreeMap<String, DateTime<Utc>>,
) -> Vec<Example> {
    let mut seen: BTreeMap<String, Option<Example>> = BTreeMap::new();
    for example in traces.into_iter().filter_map(question) {
        if consumed.contains_key(&example.key) {
            continue;
        }
        let entry = seen.entry(example.key.clone());
        use std::collections::btree_map::Entry;
        match entry {
            Entry::Vacant(slot) => {
                slot.insert(Some(example));
            }
            Entry::Occupied(mut slot) => {
                let selected = &example.candidates[example.answer].label;
                if slot
                    .get()
                    .as_ref()
                    .is_some_and(|prev| &prev.candidates[prev.answer].label != selected)
                {
                    slot.insert(None);
                }
            }
        }
    }
    let mut rows: Vec<_> = seen.into_values().flatten().collect();
    rows.sort_by_key(|row| row.at);
    rows
}
