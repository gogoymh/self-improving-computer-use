//! Full-screen proposals. No filesystem paths, dataset identifiers or model answers.
use super::{edge_proposals, thousandths, tiles, to_outer};
use anyhow::{ensure, Context, Result};
use image::{DynamicImage, GenericImageView, ImageFormat};
use sicu_core::{coords::NormalizedBBox as Rect, screen::bbox_from_1000, som::zoom_crop_region};
use std::io::{Cursor, Write};
use std::process::{Command, Stdio};

/// One OCR unit (word or line) with normalized recognition confidence.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct Word {
    pub score: f32,
    pub bbox: Rect,
    pub text: String,
}

pub struct Proposal {
    pub bbox: Rect,
    pub source: String,
}

pub fn recognize(image: &DynamicImage) -> Result<Vec<Word>> {
    let mut command = Command::new("tesseract");
    command
        .args(["stdin", "stdout", "-l", "eng", "--psm", "11", "tsv"])
        .env("OMP_THREAD_LIMIT", "1");
    let bytes = run(&mut command, image)
        .context("screen proposals require local tesseract with eng data")?;
    let (w, h) = image.dimensions();
    Ok(std::str::from_utf8(&bytes)?
        .lines()
        .filter_map(|line| {
            let cols: Vec<_> = line.splitn(12, '\t').collect();
            if cols.len() != 12 || cols[0] != "5" {
                return None;
            }
            let num = |i: usize| cols[i].parse::<f32>().ok();
            let (x, y) = (num(6)?, num(7)?);
            let bbox = Rect::from_pixels(x, y, x + num(8)?, y + num(9)?, w, h);
            Some(Word {
                score: cols[10].parse::<f32>().ok()? / 100.,
                bbox,
                text: cols[11].to_owned(),
            })
        })
        .collect())
}

fn visual(image: &DynamicImage) -> Vec<Proposal> {
    let mut result = Vec::new();
    for n in 1..=3 {
        for (i, tile) in tiles(n).into_iter().enumerate() {
            let pad = 0.18 / n as f32;
            let region = Rect::new(tile.x1 - pad, tile.y1 - pad, tile.x2 + pad, tile.y2 + pad);
            let (crop, actual) = zoom_crop_region(image, region);
            for b in edge_proposals(&crop) {
                // Drop components clipped by a crop seam. The next crop overlaps it.
                if (b.x1 == 0. && actual.x1 > 0.)
                    || (b.y1 == 0. && actual.y1 > 0.)
                    || (b.x2 == 1. && actual.x2 < 1.)
                    || (b.y2 == 1. && actual.y2 < 1.)
                {
                    continue;
                }
                result.push(Proposal {
                    bbox: to_outer(actual, b),
                    source: format!("edge_{n}x{n}_{}", i + 1),
                });
            }
        }
    }
    result
}

pub(super) fn historical_anchors(image: &DynamicImage) -> Vec<Rect> {
    let mut anchors: Vec<Rect> = Vec::new();
    for proposal in visual(image) {
        let bbox = proposal.bbox;
        if bbox_from_1000(thousandths(bbox)).is_ok()
            && !anchors.iter().any(|other| other.iou(bbox) > 0.85)
        {
            anchors.push(bbox);
        }
    }
    anchors
}

/// Generate the same screenshot-only proposals in training and inference.
pub fn bbox_anchors(image: &DynamicImage) -> Vec<Rect> {
    bbox_anchor_groups(image).0
}

pub fn bbox_anchor_groups(image: &DynamicImage) -> (Vec<Rect>, usize) {
    let mut anchors = historical_anchors(image);
    // Bound contour work and reserve space for regions with little or no edge contrast.
    anchors.truncate(192);
    let contours = anchors.len();
    let aspect = image.width() as f32 / image.height().max(1) as f32;
    for (cols, rows, width, height) in [
        (4, 3, 0.34, 0.48),
        (4, 6, 0.32, 0.055),
        (8, 6, 0.04 / aspect, 0.04),
    ] {
        for y in 0..rows {
            for x in 0..cols {
                let left = (1. - width) * x as f32 / (cols - 1) as f32;
                let top = (1. - height) * y as f32 / (rows - 1) as f32;
                let rect = Rect::new(left, top, left + width, top + height);
                if !anchors.iter().any(|other| other.iou(rect) > 0.85) {
                    anchors.push(rect);
                }
            }
        }
    }
    (anchors, contours)
}

fn tokens(s: &str) -> impl Iterator<Item = String> + '_ {
    s.split(|c: char| !c.is_alphanumeric())
        .filter(|v| v.len() > 1)
        .map(str::to_lowercase)
}

fn insert(out: &mut Vec<Proposal>, p: Proposal, budget: usize) {
    if out.len() >= budget || bbox_from_1000(thousandths(p.bbox)).is_err() {
        return;
    }
    let c = p.bbox.center();
    if out.iter().any(|q| {
        let d = q.bbox.center();
        p.bbox.iou(q.bbox) > 0.55 || ((c.x - d.x).abs() < 0.004 && (c.y - d.y).abs() < 0.004)
    }) {
        return;
    }
    out.push(p);
}

/// A label can refer to a nearby icon, an enclosing button, or a field below it.
/// Only snap to visible components, never invent a fixed offset click.
fn neighbors(label: Rect, edges: &[Proposal], aspect: f32) -> Vec<Proposal> {
    let c = label.center();
    let mut near = Vec::new();
    for p in edges {
        let b = p.bbox;
        let d = b.center();
        let dx = ((d.x - c.x).abs() - label.width() / 2.).max(0.) * aspect;
        let dy = (d.y - c.y).abs();
        let line = label.height();
        if b.height() > 5. * line || b.height() < line * 0.5 || b.iou(label) > 0.5 {
            continue;
        }
        if (dy < line && dx < 6. * line) || (dx < 2. * line && dy < 3. * line) {
            near.push((dx + dy, b));
        }
    }
    near.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut result = Vec::new();
    for (_, bbox) in near {
        insert(
            &mut result,
            Proposal {
                bbox,
                source: "ocr_neighbor".into(),
            },
            2,
        );
    }
    result
}

/// Reserve the first slots for literal matches, then interleave text with UI
/// components. Round-robin over spatial cells prevents one dense menu dominating.
pub fn screen_proposals(
    image: &DynamicImage,
    instruction: &str,
    words: &[Word],
    budget: usize,
) -> Vec<Proposal> {
    let (w, h) = image.dimensions();
    let query: Vec<_> = tokens(instruction)
        .filter(|t| {
            !matches!(
                t.as_str(),
                "click" | "the" | "element" | "to" | "of" | "in" | "on" | "for" | "and" | "with"
            )
        })
        .collect();
    let mut edges = visual(image);
    let mut out = Vec::new();
    let mut labels = Vec::new();
    let mut adjacent = Vec::new();
    for word in words.iter().filter(|w| (0.35..=1.).contains(&w.score)) {
        let bbox = word.bbox;
        let p = Proposal {
            bbox,
            source: "ocr_word".into(),
        };
        if tokens(&word.text).any(|s| query.contains(&s)) {
            insert(&mut out, p, budget);
            adjacent.extend(neighbors(bbox, &edges, w as f32 / h as f32));
        } else {
            labels.push(p);
        }
    }
    for p in adjacent {
        insert(&mut out, p, budget);
    }
    // Typical control height ~3% of the short side. Favor icons and horizontal controls.
    let cost = |b: Rect| {
        let height = b.height() * h as f32;
        let ratio = b.width() * w as f32 / height;
        (height / (0.03 * w.min(h) as f32)).ln().abs() + 0.35 * ratio.ln().abs()
    };
    edges.sort_by(|a, b| cost(a.bbox).total_cmp(&cost(b.bbox)));
    let mut cells: Vec<Vec<_>> = (0..16).map(|_| Vec::new()).collect();
    for p in edges {
        let c = p.bbox.center();
        let i = ((c.y * 4.) as usize).min(3) * 4 + ((c.x * 4.) as usize).min(3);
        insert(&mut cells[i], p, budget);
    }
    let mut labels = labels.into_iter();
    for rank in 0..budget {
        for (i, cell) in cells.iter().enumerate() {
            if out.len() >= budget {
                return out;
            }
            if i % 3 == 0 {
                if let Some(p) = labels.next() {
                    insert(&mut out, p, budget);
                }
            }
            if let Some(p) = cell.get(rank) {
                insert(
                    &mut out,
                    Proposal {
                        bbox: p.bbox,
                        source: p.source.clone(),
                    },
                    budget,
                );
            }
        }
    }
    out
}

pub fn run(command: &mut Command, image: &DynamicImage) -> Result<Vec<u8>> {
    let mut buf = Cursor::new(Vec::new());
    image.write_to(&mut buf, ImageFormat::Png)?;
    let mut child = command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()?;
    let sent = child.stdin.take().unwrap().write_all(buf.get_ref());
    let out = child.wait_with_output()?;
    ensure!(
        out.status.success(),
        "proposal process failed: {}",
        out.status
    );
    sent?;
    Ok(out.stdout)
}

pub(super) fn icons(image: &DynamicImage, budget: usize) -> Result<Vec<Proposal>> {
    let mut command =
        Command::new(std::env::var_os("SICU_ICON_PYTHON").context("set SICU_ICON_PYTHON")?);
    command
        .args([
            "-I",
            "-c",
            include_str!("../../../../scripts/locate_icons.py"),
        ])
        .arg(std::env::var_os("SICU_ICON_MODEL").context("set SICU_ICON_MODEL")?);
    let detections: Vec<[f32; 4]> = serde_json::from_slice(&run(&mut command, image)?)?;
    let mut result = Vec::new();
    for [x, y, r, b] in detections {
        insert(
            &mut result,
            Proposal {
                bbox: Rect::new(x, y, r, b),
                source: "omniparser".into(),
            },
            budget,
        );
    }
    Ok(result)
}
