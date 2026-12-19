//! Native YOLOX-S, with one UI class and unmodified stride-8/16/32 prediction heads.
//! Graph derived from Megvii YOLOX 0.3.0 under Apache-2.0 (see NOTICE).
use crate::{bbox_train::Parameters, screen_bbox::Detection};
use anyhow::{ensure, Context, Result};
use candle_core::{Device, Tensor, Var};
use image::{imageops::FilterType, DynamicImage};
use serde::Deserialize;
use sicu_core::coords::NormalizedBBox as Rect;
use std::{collections::BTreeMap, path::Path};

pub const SIGNATURE: &str = "yolox_s_v1.backbone.backbone.stem.conv.conv.weight";
pub const SIDE: usize = 640;

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "lowercase")]
enum Op {
    Conv {
        input: usize,
        name: String,
        focus: bool,
        normalized: bool,
        stride: usize,
        pad: usize,
        groups: usize,
    },
    Pool {
        input: usize,
        kernel: usize,
    },
    Up {
        input: usize,
    },
    Add {
        a: usize,
        b: usize,
    },
    Cat {
        inputs: Vec<usize>,
    },
}
#[derive(Deserialize)]
struct Graph {
    ops: Vec<Op>,
    outputs: [usize; 3],
}

pub struct YoloxS {
    graph: Graph,
    vars: BTreeMap<String, Var>,
    device: Device,
}

impl Parameters for YoloxS {
    fn parameters(&self) -> Vec<&Var> {
        self.vars
            .iter()
            .filter(|(k, _)| !k.ends_with(".running_mean") && !k.ends_with(".running_var"))
            .map(|(_, v)| v)
            .collect()
    }
}

impl YoloxS {
    pub fn load(path: &Path, device: &Device) -> Result<Self> {
        let mut vars = BTreeMap::new();
        for (key, tensor) in candle_core::safetensors::load(path, device)? {
            let name = key
                .strip_prefix("yolox_s_v1.")
                .context("unexpected YOLOX-S tensor")?;
            vars.insert(name.to_owned(), Var::from_tensor(&tensor)?);
        }
        let model = Self {
            vars,
            device: device.clone(),
            graph: serde_json::from_str(include_str!("s_graph.json"))?,
        };
        ensure!(
            model
                .parameters()
                .iter()
                .map(|v| v.elem_count())
                .sum::<usize>()
                == 8_937_682,
            "invalid one-class YOLOX-S parameter count"
        );
        Ok(model)
    }
    pub fn save(&self, path: &Path) -> Result<()> {
        use std::io::Write;
        let mut stage =
            tempfile::NamedTempFile::new_in(path.parent().context("checkpoint directory")?)?;
        stage.write_all(&safetensors::tensor::serialize(
            self.vars
                .iter()
                .map(|(k, v)| (format!("yolox_s_v1.{k}"), v.as_tensor())),
            None,
        )?)?;
        stage.as_file().sync_all()?;
        stage.persist_noclobber(path)?;
        Ok(())
    }
    fn var(&self, name: &str, suffix: &str) -> Result<&Var> {
        self.vars
            .get(&format!("{name}.{suffix}"))
            .with_context(|| format!("missing {name}.{suffix}"))
    }
    fn norm(&self, x: Tensor, name: &str, train: bool) -> Result<Tensor> {
        let rm = self.var(name, "bn.running_mean")?;
        let rv = self.var(name, "bn.running_var")?;
        let (mean, var) = if train {
            let m = x.mean_keepdim((0, 2, 3))?;
            let v = x.broadcast_sub(&m)?.sqr()?.mean_keepdim((0, 2, 3))?;
            let count = (x.elem_count() / x.dim(1)?) as f64;
            rm.set(&((rm.as_tensor() * 0.97)? + (m.flatten_all()?.detach() * 0.03)?)?)?;
            rv.set(
                &((rv.as_tensor() * 0.97)?
                    + (v.flatten_all()?.detach() * (0.03 * count / (count - 1.)))?)?,
            )?;
            (m, v)
        } else {
            (rm.reshape((1, (), 1, 1))?, rv.reshape((1, (), 1, 1))?)
        };
        let affine = |key| -> Result<Tensor> {
            let v = self.var(name, key)?.reshape((1, (), 1, 1))?;
            Ok(if train { v } else { v.detach() })
        };
        Ok(candle_nn::ops::silu(
            &x.broadcast_sub(&mean)?
                .broadcast_div(&(var + 0.001)?.sqrt()?)?
                .broadcast_mul(&affine("bn.weight")?)?
                .broadcast_add(&affine("bn.bias")?)?,
        )?)
    }
    pub fn raw(&self, input: &Tensor, train: bool) -> Result<[Tensor; 3]> {
        let mut nodes = vec![input.clone()];
        for op in &self.graph.ops {
            let value = match op {
                Op::Conv {
                    input,
                    name,
                    focus,
                    normalized,
                    stride,
                    pad,
                    groups,
                } => {
                    let mut x = nodes[*input].clone();
                    if *focus {
                        let (n, c, h, w) = x.dims4()?;
                        x = x
                            .reshape((n, c, h / 2, 2, w / 2, 2))?
                            .permute((0, 5, 3, 1, 2, 4))?
                            .contiguous()?
                            .reshape((n, 4 * c, h / 2, w / 2))?;
                    }
                    let w = self
                        .var(name, if *normalized { "conv.weight" } else { "weight" })?
                        .as_tensor();
                    let w = if train { w.clone() } else { w.detach() };
                    let x = x.conv2d(&w, *pad, *stride, 1, *groups)?;
                    if *normalized {
                        self.norm(x, name, train)?
                    } else {
                        let bias = self.var(name, "bias")?.reshape((1, (), 1, 1))?;
                        x.broadcast_add(&if train { bias } else { bias.detach() })?
                    }
                }
                Op::Pool { input, kernel } => {
                    let x = &nodes[*input];
                    // Border replication gives the same maximum as PyTorch's -inf padding.
                    // Separable sliding maximum supports stride-one backward in Candle.
                    let mut y = x.clone();
                    for axis in [2, 3] {
                        let len = y.dim(axis)?;
                        let p = y.pad_with_same(axis, kernel / 2, kernel / 2)?;
                        let mut m = p.narrow(axis, 0, len)?;
                        for j in 1..*kernel {
                            m = m.maximum(&p.narrow(axis, j, len)?)?;
                        }
                        y = m;
                    }
                    y
                }
                Op::Up { input } => {
                    let x = &nodes[*input];
                    x.upsample_nearest2d(x.dim(2)? * 2, x.dim(3)? * 2)?
                }
                Op::Add { a, b } => (&nodes[*a] + &nodes[*b])?,
                Op::Cat { inputs } => {
                    Tensor::cat(&inputs.iter().map(|i| &nodes[*i]).collect::<Vec<_>>(), 1)?
                }
            };
            nodes.push(value);
        }
        Ok(self.graph.outputs.map(|i| nodes[i].clone()))
    }
    pub fn detect(&self, image: &DynamicImage, budget: usize) -> Result<Vec<Detection>> {
        ensure!((1..=48).contains(&budget), "YOLOX budget must be 1..48");
        crate::with_autorelease_pool(|| {
            let (input, w, h) = self.frame(image)?;
            let raw = self.raw(&input, false)?;
            let mut boxes = Vec::new();
            for (level, stride) in raw.iter().zip([8, 16, 32]) {
                let (_, _, height, width) = level.dims4()?;
                let values = level.reshape((6, height * width))?.to_vec2::<f32>()?;
                for i in 0..height * width {
                    let stride = stride as f32;
                    let cx = (values[0][i] + (i % width) as f32) * stride;
                    let cy = (values[1][i] + (i / width) as f32) * stride;
                    let rw = values[2][i].exp() * stride / 2.;
                    let rh = values[3][i].exp() * stride / 2.;
                    let coords = [(cx - rw) / w, (cy - rh) / h, (cx + rw) / w, (cy + rh) / h];
                    ensure!(
                        coords.iter().all(|x| x.is_finite()),
                        "nonfinite YOLOX geometry"
                    );
                    let [a, b, c, d] = coords.map(|x| x.clamp(0., 1.));
                    let bbox = [a, b, c, d].map(|x| (x * 1000.).round());
                    if bbox[0] >= bbox[2] || bbox[1] >= bbox[3] {
                        continue;
                    }
                    let sigmoid = |x: f32| 1. / (1. + (-x).exp());
                    let confidence = sigmoid(values[4][i]) * sigmoid(values[5][i]);
                    ensure!(confidence.is_finite(), "nonfinite YOLOX score");
                    boxes.push((Detection { bbox, confidence }, Rect::new(a, b, c, d)));
                }
            }
            boxes.sort_by(|a, b| b.0.confidence.total_cmp(&a.0.confidence));
            let mut kept: Vec<Rect> = vec![];
            let mut out = vec![];
            for (d, r) in boxes {
                if kept.iter().all(|b| b.iou(r) <= 0.55) {
                    kept.push(r);
                    out.push(d);
                }
                if out.len() == budget {
                    break;
                }
            }
            Ok(out)
        })
    }
    pub(crate) fn frame(&self, image: &DynamicImage) -> Result<(Tensor, f32, f32)> {
        ensure!(image.width() > 0 && image.height() > 0, "empty frame");
        let scale = SIDE as f64 / image.width().max(image.height()) as f64;
        let (w, h) = (
            (image.width() as f64 * scale).floor().max(1.) as u32,
            (image.height() as f64 * scale).floor().max(1.) as u32,
        );
        let im = image.resize_exact(w, h, FilterType::Triangle).into_rgb8();
        let mut bgr = vec![114f32; 3 * SIDE * SIDE];
        for (x, y, p) in im.enumerate_pixels() {
            for c in 0..3 {
                bgr[c * SIDE * SIDE + y as usize * SIDE + x as usize] = f32::from(p[2 - c]);
            }
        }
        Ok((
            Tensor::from_vec(bgr, (1, 3, SIDE, SIDE), &self.device)?,
            w as f32,
            h as f32,
        ))
    }
}
mod loss;
