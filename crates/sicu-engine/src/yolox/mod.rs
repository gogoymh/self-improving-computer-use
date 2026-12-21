//! Native YOLOX-S with stride-8/16/32 heads and one UI class.
//! Graph derived from Megvii YOLOX 0.3.0 under Apache-2.0 (see NOTICE).
use crate::{bbox_train::Parameters, screen_bbox::Detection};
use anyhow::{ensure, Context, Result};
use candle_core::{Device, Tensor, Var};
use image::{imageops::FilterType, DynamicImage};
use serde::Deserialize;
use sicu_core::coords::NormalizedBBox as Rect;
use std::{collections::BTreeMap, path::Path};

mod act;
mod bn;
mod tiles;
mod ui_loss;
pub use act::squared_relu;
pub(crate) use tiles::tiles;

pub const SIGNATURE: &str = "yolox_s_v1.backbone.backbone.stem.conv.conv.weight";
pub const SIGNATURE_RELU2: &str = "yolox_s_relu2_v1.backbone.backbone.stem.conv.conv.weight";
pub const SIGNATURE_UI_V2: &str = "yolox_s_ui_v2.backbone.backbone.stem.conv.conv.weight";
pub const UI_V2_ARCHITECTURE: &str = "yolox_s_ui_v2";
pub const UI_V2_PARAMETER_COUNT: usize = 8_051_023;
const UI_V2_PREFIX: &str = "yolox_s_ui_v2.";
pub const PARAMETER_COUNT: usize = 8_937_682;
pub const SIDE: usize = 640;

const CONV_OUT_CHANNELS: [usize; 83] = [
    32, 64, 32, 32, 32, 32, 64, 128, 64, 64, 64, 64, 64, 64, 64, 64, 128, 256, 128, 128, 128, 128,
    128, 128, 128, 128, 256, 512, 256, 512, 256, 256, 256, 256, 512, 256, 128, 128, 128, 128, 256,
    128, 64, 64, 64, 64, 128, 128, 128, 128, 128, 128, 256, 256, 256, 256, 256, 256, 512, 128, 128,
    128, 128, 128, 4, 1, 1, 128, 128, 128, 128, 128, 4, 1, 1, 128, 128, 128, 128, 128, 4, 1, 1,
];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Activation {
    #[default]
    SquaredRelu,
    Silu,
}

impl Activation {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SquaredRelu => "squared-relu",
            Self::Silu => "silu",
        }
    }

    pub const fn tensor_prefix(self) -> &'static str {
        match self {
            Self::SquaredRelu => "yolox_s_relu2_v1.",
            Self::Silu => "yolox_s_v1.",
        }
    }

    pub const fn architecture(self) -> &'static str {
        match self {
            Self::SquaredRelu => "yolox_s_relu2_v1",
            Self::Silu => "yolox_s_v1",
        }
    }

    pub const fn model_kind(self) -> &'static str {
        match self {
            Self::SquaredRelu => "yolox-s-relu2-v1",
            Self::Silu => "yolox-s-v1",
        }
    }

    pub fn apply(self, x: &Tensor) -> candle_core::Result<Tensor> {
        match self {
            Self::SquaredRelu => squared_relu(x),
            Self::Silu => candle_nn::ops::silu(x),
        }
    }
}

impl std::str::FromStr for Activation {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "squared-relu" => Ok(Self::SquaredRelu),
            "silu" => Ok(Self::Silu),
            other => anyhow::bail!(
                "unsupported YOLOX activation `{other}` (expected `squared-relu` or `silu`)"
            ),
        }
    }
}

pub fn is_yolox_checkpoint(header: &crate::tensor_file::TensorFile) -> bool {
    header.contains(SIGNATURE)
        || header.contains(SIGNATURE_RELU2)
        || header.contains(SIGNATURE_UI_V2)
}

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

fn class_branch(name: &str) -> bool {
    name.starts_with("head.cls_")
}

impl Graph {
    fn without_class(mut self) -> Self {
        let mut indices = vec![Some(0)];
        let mut ops = Vec::new();
        for mut op in self.ops {
            if matches!(&op, Op::Conv { name, .. } if class_branch(name)) {
                indices.push(None);
                continue;
            }
            let remap = |i: &mut usize| *i = indices[*i].expect("class branch dependency");
            match &mut op {
                Op::Conv { input, .. } | Op::Pool { input, .. } | Op::Up { input } => remap(input),
                Op::Add { a, b } => {
                    remap(a);
                    remap(b);
                }
                Op::Cat { inputs } => {
                    *inputs = inputs.iter().filter_map(|&i| indices[i]).collect();
                }
            }
            ops.push(op);
            indices.push(Some(ops.len()));
        }
        self.ops = ops;
        self.outputs = self.outputs.map(|i| indices[i].expect("output removed"));
        self
    }
}

pub struct YoloxS {
    compute_dtype: candle_core::DType,
    graph: Graph,
    vars: BTreeMap<String, Var>,
    device: Device,
    activation: Activation,
    ui_v2: bool,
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
    pub fn set_training_bf16(&mut self, enabled: bool) {
        self.compute_dtype = if enabled {
            candle_core::DType::BF16
        } else {
            candle_core::DType::F32
        };
    }

    /// Exercise both input and filter gradients with the strides used in the graph.
    pub fn probe_bf16(device: &Device) -> Result<()> {
        use candle_core::DType;
        for stride in [1, 2] {
            let x = Var::ones((2, 4, 8, 8), DType::F32, device)?;
            let w = Var::ones((8, 4, 3, 3), DType::F32, device)?;
            let y = x
                .to_dtype(DType::BF16)?
                .conv2d(&w.to_dtype(DType::BF16)?, 1, stride, 1, 1)?;
            let grads = y.to_dtype(DType::F32)?.sum_all()?.backward()?;
            for var in [&x, &w] {
                let value = grads
                    .get(var)
                    .context("missing convolution gradient")?
                    .sum_all()?
                    .to_scalar::<f32>()?;
                ensure!(
                    value.is_finite() && value > 0.,
                    "invalid BF16 convolution gradient"
                );
            }
        }
        Ok(())
    }

    pub const fn activation(&self) -> Activation {
        self.activation
    }

    pub fn with_activation(mut self, activation: Activation) -> Self {
        if !self.ui_v2 {
            self.activation = activation;
        }
        self
    }

    pub fn is_ui_v2(&self) -> bool {
        self.ui_v2
    }

    pub const fn architecture(&self) -> &'static str {
        if self.ui_v2 {
            UI_V2_ARCHITECTURE
        } else {
            self.activation.architecture()
        }
    }

    pub const fn model_kind(&self) -> &'static str {
        if self.ui_v2 {
            "yolox-s-ui-v2"
        } else {
            self.activation.model_kind()
        }
    }

    pub(crate) fn device(&self) -> &Device {
        &self.device
    }

    pub fn into_ui_v2(mut self) -> Result<Self> {
        if !self.ui_v2 {
            self.graph = self.graph.without_class();
            self.vars.retain(|name, _| !class_branch(name));
            self.activation = Activation::SquaredRelu;
            self.ui_v2 = true;
        }
        self.check_parameter_count()?;
        Ok(self)
    }

    pub fn seeded(device: &Device, seed: u64, activation: Activation) -> Result<Self> {
        let graph: Graph = serde_json::from_str(include_str!("s_graph.json"))?;
        let mut state = seed ^ 0x9e37_79b9_7f4a_7c15;
        let mut next_unit = || -> f32 {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            ((z >> 40) as f32 / ((1u64 << 24) as f32)) * 2.0 - 1.0
        };
        let mut vars = BTreeMap::new();
        let mut channels = vec![3usize];
        let mut conv_idx = 0usize;
        for op in &graph.ops {
            match op {
                Op::Conv {
                    input,
                    name,
                    focus,
                    normalized,
                    pad,
                    groups,
                    ..
                } => {
                    let c_in = channels[*input] * if *focus { 4 } else { 1 };
                    let c_out = CONV_OUT_CHANNELS[conv_idx];
                    conv_idx += 1;
                    let k = 2 * pad + 1;
                    let fan_in = (c_in / groups) * k * k;
                    let scale = (1.0 / fan_in as f32).sqrt();
                    let w_len = c_out * (c_in / groups) * k * k;
                    let w_data: Vec<f32> = (0..w_len).map(|_| next_unit() * scale).collect();
                    let w_shape = (c_out, c_in / groups, k, k);
                    if *normalized {
                        vars.insert(
                            format!("{name}.conv.weight"),
                            Var::from_vec(w_data, w_shape, device)?,
                        );
                        vars.insert(
                            format!("{name}.bn.weight"),
                            Var::from_vec(vec![0.5f32; c_out], c_out, device)?,
                        );
                        let bias: Vec<f32> = (0..c_out)
                            .map(|i| if i % 2 == 0 { 0.1 } else { -0.05 })
                            .collect();
                        vars.insert(
                            format!("{name}.bn.bias"),
                            Var::from_vec(bias, c_out, device)?,
                        );
                        vars.insert(
                            format!("{name}.bn.running_mean"),
                            Var::from_vec(vec![0.0f32; c_out], c_out, device)?,
                        );
                        let init_rv = if *focus { 5000.0f32 } else { 1.0f32 };
                        vars.insert(
                            format!("{name}.bn.running_var"),
                            Var::from_vec(vec![init_rv; c_out], c_out, device)?,
                        );
                    } else {
                        vars.insert(
                            format!("{name}.weight"),
                            Var::from_vec(w_data, w_shape, device)?,
                        );
                        let bias_val = if name.contains("obj_preds") {
                            -4.595_12f32
                        } else {
                            0.0
                        };
                        vars.insert(
                            format!("{name}.bias"),
                            Var::from_vec(vec![bias_val; c_out], c_out, device)?,
                        );
                    }
                    channels.push(c_out);
                }
                Op::Pool { input, .. } | Op::Up { input } => channels.push(channels[*input]),
                Op::Add { a, b } => {
                    ensure!(channels[*a] == channels[*b], "mismatched add channels");
                    channels.push(channels[*a]);
                }
                Op::Cat { inputs } => {
                    channels.push(inputs.iter().map(|i| channels[*i]).sum());
                }
            }
        }
        let model = Self {
            compute_dtype: candle_core::DType::F32,
            graph,
            vars,
            device: device.clone(),
            activation,
            ui_v2: false,
        };
        model.check_parameter_count()?;
        Ok(model)
    }

    pub fn load(path: &Path, device: &Device) -> Result<Self> {
        let tensors = candle_core::safetensors::load(path, device)?;
        let ui_v2 = tensors.contains_key(SIGNATURE_UI_V2);
        let activation = if ui_v2 || tensors.contains_key(SIGNATURE_RELU2) {
            Activation::SquaredRelu
        } else if tensors.contains_key(SIGNATURE) {
            Activation::Silu
        } else {
            anyhow::bail!("unexpected YOLOX-S checkpoint: missing version signature");
        };
        let prefix = if ui_v2 {
            UI_V2_PREFIX
        } else {
            activation.tensor_prefix()
        };
        let mut vars = BTreeMap::new();
        for (key, tensor) in tensors {
            let name = key
                .strip_prefix(prefix)
                .with_context(|| format!("unexpected YOLOX-S tensor `{key}` for `{prefix}`"))?;
            vars.insert(name.to_owned(), Var::from_tensor(&tensor)?);
        }
        let graph: Graph = serde_json::from_str(include_str!("s_graph.json"))?;
        let model = Self {
            compute_dtype: candle_core::DType::F32,
            vars,
            device: device.clone(),
            graph: if ui_v2 { graph.without_class() } else { graph },
            activation,
            ui_v2,
        };
        model.check_parameter_count()?;
        Ok(model)
    }

    fn check_parameter_count(&self) -> Result<()> {
        ensure!(
            self.parameters()
                .iter()
                .map(|v| v.elem_count())
                .sum::<usize>()
                == if self.ui_v2 {
                    UI_V2_PARAMETER_COUNT
                } else {
                    PARAMETER_COUNT
                },
            "invalid one-class YOLOX-S parameter count"
        );
        Ok(())
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        use std::io::Write;
        let prefix = if self.ui_v2 {
            UI_V2_PREFIX
        } else {
            self.activation.tensor_prefix()
        };
        let mut stage =
            tempfile::NamedTempFile::new_in(path.parent().context("checkpoint directory")?)?;
        stage.write_all(&safetensors::tensor::serialize(
            self.vars
                .iter()
                .map(|(k, v)| (format!("{prefix}{k}"), v.as_tensor())),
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
    fn inference_activation(&self, normalized: &Tensor) -> candle_core::Result<Tensor> {
        if self.ui_v2 {
            // Bound outliers in a single fused buffer before repeated squaring.
            act::squared_relu_bounded(normalized)
        } else {
            self.activation.apply(normalized)
        }
    }

    fn norm(&self, x: Tensor, name: &str, train: bool) -> Result<Tensor> {
        let rm = self.var(name, "bn.running_mean")?;
        let rv = self.var(name, "bn.running_var")?;
        if self.ui_v2 {
            // Degree-2 Squared ReLU amplifies cross-image variance mismatch doubly-exponentially
            // across depth (alpha^(2^L) -> 0 or Inf). Normalize each frame over its spatial plane
            // (H, W) identically in training and inference so feature scale is invariant to image
            // contrast and microbatch composition.
            let stats = if train && x.device().is_cuda() {
                x.clone()
            } else {
                x.detach()
            };
            let m = stats.mean_keepdim((2, 3))?;
            let v = stats.broadcast_sub(&m)?.sqr()?.mean_keepdim((2, 3))?;
            if train {
                let spatial = (x.dim(2)? * x.dim(3)?) as f64;
                let m_avg = m.mean(0)?.flatten_all()?.detach();
                let v_avg = v.mean(0)?.flatten_all()?.detach();
                rm.set(&((rm.as_tensor() * 0.97)? + (m_avg * 0.03)?)?)?;
                rv.set(
                    &((rv.as_tensor() * 0.97)?
                        + (v_avg * (0.03 * spatial / (spatial - 1.).max(1.)))?)?,
                )?;
                if !x.device().is_cuda() {
                    let op = bn::BatchNorm {
                        mean: m,
                        inv: (v + 0.001)?.sqrt()?.recip()?,
                        per_sample: true,
                    };
                    let y = x.contiguous()?.apply_op3(
                        self.var(name, "bn.weight")?,
                        self.var(name, "bn.bias")?,
                        op,
                    )?;
                    return Ok(act::squared_relu_bounded(&y.to_dtype(self.compute_dtype)?)?);
                }
            }
            let affine = |key| -> Result<Tensor> {
                let v = self.var(name, key)?.reshape((1, (), 1, 1))?;
                Ok(if train { v } else { v.detach() })
            };
            let inv = (v + 0.001)?.sqrt()?.recip()?;
            let normalized = x
                .broadcast_sub(&m)?
                .broadcast_mul(&inv)?
                .broadcast_mul(&affine("bn.weight")?)?
                .broadcast_add(&affine("bn.bias")?)?;
            return if train {
                Ok(act::squared_relu_bounded(
                    &normalized.to_dtype(self.compute_dtype)?,
                )?)
            } else {
                Ok(self.inference_activation(&normalized)?)
            };
        }
        let (mean, var) = if train {
            let stats = if x.device().is_cuda() {
                x.clone()
            } else {
                x.detach()
            };
            let m = stats.mean_keepdim((0, 2, 3))?;
            let v = stats.broadcast_sub(&m)?.sqr()?.mean_keepdim((0, 2, 3))?;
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
        if train && !x.device().is_cuda() {
            let op = bn::BatchNorm {
                mean,
                inv: (var + 0.001)?.sqrt()?.recip()?,
                per_sample: false,
            };
            let y = x.contiguous()?.apply_op3(
                self.var(name, "bn.weight")?,
                self.var(name, "bn.bias")?,
                op,
            )?;
            return Ok(self.activation.apply(&y.to_dtype(self.compute_dtype)?)?);
        }
        let affine = |key| -> Result<Tensor> {
            let v = self.var(name, key)?.reshape((1, (), 1, 1))?;
            Ok(if train { v } else { v.detach() })
        };
        let normalized = x
            .broadcast_sub(&mean)?
            .broadcast_div(&(var + 0.001)?.sqrt()?)?
            .broadcast_mul(&affine("bn.weight")?)?
            .broadcast_add(&affine("bn.bias")?)?;
        if train {
            Ok(self
                .activation
                .apply(&normalized.to_dtype(self.compute_dtype)?)?)
        } else {
            Ok(self.inference_activation(&normalized)?)
        }
    }
    pub fn raw(&self, input: &Tensor, train: bool) -> Result<[Tensor; 3]> {
        let mut nodes = vec![if train {
            input.to_dtype(self.compute_dtype)?
        } else {
            input.clone()
        }];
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
                    let x = x.conv2d(&w.to_dtype(x.dtype())?, *pad, *stride, 1, *groups)?;
                    if *normalized {
                        self.norm(x.to_dtype(candle_core::DType::F32)?, name, train)?
                    } else {
                        let bias = self.var(name, "bias")?.reshape((1, (), 1, 1))?;
                        x.to_dtype(candle_core::DType::F32)?
                            .broadcast_add(&if train { bias } else { bias.detach() })?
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
    pub(crate) fn frame_vec(image: &DynamicImage, ui_v2: bool) -> Result<(Vec<f32>, f32, f32)> {
        ensure!(image.width() > 0 && image.height() > 0, "empty frame");
        let scale = SIDE as f64 / image.width().max(image.height()) as f64;
        let (w, h) = (
            (image.width() as f64 * scale).floor().max(1.) as u32,
            (image.height() as f64 * scale).floor().max(1.) as u32,
        );
        let im = if ui_v2 && (w, h) == (image.width(), image.height()) {
            image.to_rgb8()
        } else {
            image.resize_exact(w, h, FilterType::Triangle).into_rgb8()
        };
        let mut bgr = vec![114f32; 3 * SIDE * SIDE];
        for (x, y, p) in im.enumerate_pixels() {
            for c in 0..3 {
                bgr[c * SIDE * SIDE + y as usize * SIDE + x as usize] = f32::from(p[2 - c]);
            }
        }
        Ok((bgr, w as f32, h as f32))
    }

    pub(crate) fn frame(&self, image: &DynamicImage) -> Result<(Tensor, f32, f32)> {
        let (bgr, w, h) = Self::frame_vec(image, self.ui_v2)?;
        Ok((
            Tensor::from_vec(bgr, (1, 3, SIDE, SIDE), &self.device)?,
            w,
            h,
        ))
    }
}
mod loss;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bbox_train::DetectorTrainer;

    #[test]
    fn ui_v2_round_trips_and_keeps_finite_parameter_gradients() -> Result<()> {
        use candle_core::DType;
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("v2.safetensors");
        let model = YoloxS::seeded(&Device::Cpu, 42, Activation::SquaredRelu)?.into_ui_v2()?;
        assert_eq!(
            model
                .parameters()
                .iter()
                .map(|v| v.elem_count())
                .sum::<usize>(),
            UI_V2_PARAMETER_COUNT
        );
        assert!(model.vars.keys().all(|n| !class_branch(n)));
        let bn_outliers = Tensor::new(&[-1.0e20f32, -1., 0.5, 1.0e20], &Device::Cpu)?;
        assert_eq!(
            model.inference_activation(&bn_outliers)?.to_vec1::<f32>()?,
            [0., 0., 0.25, 64.],
        );
        model.save(&path)?;
        for device in test_devices() {
            crate::with_autorelease_pool(|| -> Result<()> {
                let DetectorTrainer::YoloxS(loaded) = DetectorTrainer::load(&path, &device, false)?
                else {
                    panic!("incorrect detector type");
                };
                assert!(loaded.is_ui_v2());
                let input = Tensor::ones((1, 3, 64, 64), DType::F32, &device)?;
                let heads = loaded.raw(&input, true)?;
                for (head, side) in heads.iter().zip([8, 4, 2]) {
                    assert_eq!(head.dims(), &[1, 5, side, side]);
                }
                let loss = YoloxS::loss_from_heads(
                    &heads,
                    0,
                    (64., 64.),
                    &[[200., 200., 500., 500.]],
                    &[],
                    &[],
                    &[],
                )?
                .unwrap();
                let grads = loss.total.backward()?;
                for var in loaded.parameters() {
                    assert!(grads
                        .get(var)
                        .expect("parameter gradient")
                        .abs()?
                        .max_all()?
                        .to_scalar::<f32>()?
                        .is_finite());
                }
                // Regression check: low-contrast and high-contrast frames evaluated singly must
                // match train-mode outputs and must not collapse to a constant objectness map
                // even after high-variance updates inflate running_var.
                let low: Vec<f32> = (0..3 * 64 * 64)
                    .map(|i| 220.0 + ((i * 19 + 3) % 7) as f32)
                    .collect();
                let high: Vec<f32> = (0..3 * 64 * 64)
                    .map(|i| ((i * 73 + 11) % 256) as f32)
                    .collect();
                let mut pair = low.clone();
                pair.extend_from_slice(&high);
                let batch2 = Tensor::from_slice(&pair, (2, 3, 64, 64), &device)?;
                let train_heads = loaded.raw(&batch2, true)?;
                let low_eval = loaded.raw(&Tensor::from_slice(&low, (1, 3, 64, 64), &device)?, false)?;
                let high_eval = loaded.raw(&Tensor::from_slice(&high, (1, 3, 64, 64), &device)?, false)?;
                for l in 0..3 {
                    let diff_low = (train_heads[l].narrow(0, 0, 1)? - &low_eval[l])?
                        .abs()?
                        .max_all()?
                        .to_scalar::<f32>()?;
                    let diff_high = (train_heads[l].narrow(0, 1, 1)? - &high_eval[l])?
                        .abs()?
                        .max_all()?
                        .to_scalar::<f32>()?;
                    let tol = if device.is_cpu() { 1e-5 } else { 5e-4 };
                    assert!(
                        diff_low < tol && diff_high < tol,
                        "train/eval mismatch on {device:?}: {diff_low}, {diff_high}"
                    );
                }
                let cross = (&low_eval[0] - &high_eval[0])?
                    .abs()?
                    .max_all()?
                    .to_scalar::<f32>()?;
                assert!(cross > 1e-3, "eval outputs collapsed to image-independent constants ({cross})");
                Ok(())
            })?;
        }
        Ok(())
    }

    pub(super) fn test_devices() -> Vec<Device> {
        #[allow(unused_mut)]
        let mut devices = vec![Device::Cpu];
        #[cfg(all(feature = "metal", target_os = "macos"))]
        {
            devices.push(Device::new_metal(0).expect("Metal device required"));
        }
        devices
    }

    #[test]
    fn yolox_relu2_eight_image_batch_produces_finite_gradients_and_versions_checkpoints(
    ) -> Result<()> {
        assert_eq!(Activation::default(), Activation::SquaredRelu);
        let side = 64usize;
        let batch_n = 8usize;
        let pixels: Vec<f32> = (0..batch_n * 3 * side * side)
            .map(|i| ((i * 29 + 7) % 256) as f32)
            .collect();
        let probe_pixels: Vec<f32> = (0..3 * side * side)
            .map(|i| (((i * 13 + 3) % 200) as f32 - 100.0) * 0.01)
            .collect();

        for dev in test_devices() {
            crate::with_autorelease_pool(|| -> Result<()> {
                let model = YoloxS::seeded(&dev, 42, Activation::SquaredRelu)?;
                assert_eq!(model.activation(), Activation::SquaredRelu);
                let params = model.parameters();
                let total_scalars: usize = params.iter().map(|v| v.elem_count()).sum();
                assert_eq!(total_scalars, PARAMETER_COUNT);

                let batch = Tensor::from_slice(&pixels, (batch_n, 3, side, side), &dev)?;
                let heads = model.raw(&batch, true)?;
                assert_eq!(heads[0].dims(), &[batch_n, 6, side / 8, side / 8]);
                assert_eq!(heads[1].dims(), &[batch_n, 6, side / 16, side / 16]);
                assert_eq!(heads[2].dims(), &[batch_n, 6, side / 32, side / 32]);

                let losses = heads
                    .iter()
                    .map(|h| h.sqr()?.mean_all())
                    .collect::<candle_core::Result<Vec<_>>>()?;
                let loss = Tensor::stack(&losses, 0)?.mean_all()?;
                assert!(loss.to_scalar::<f32>()?.is_finite());

                let grads = loss.backward()?;
                let mut counted = 0usize;
                let mut sq_norm = 0.0f64;
                for var in &params {
                    let g = grads
                        .get(var.as_tensor())
                        .context("missing gradient on YOLOX-S parameter")?;
                    let vals = g.flatten_all()?.to_vec1::<f32>()?;
                    assert!(
                        vals.iter().all(|v| v.is_finite()),
                        "non-finite gradient on {dev:?}"
                    );
                    sq_norm += vals.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>();
                    counted += vals.len();
                }
                assert_eq!(counted, PARAMETER_COUNT);
                assert!(sq_norm > 0.0, "expected positive gradient norm on {dev:?}");

                let dir = tempfile::tempdir()?;
                let relu2_path = dir.path().join("relu2.safetensors");
                model.save(&relu2_path)?;
                let relu2_header = crate::tensor_file::TensorFile::open(&relu2_path)?;
                assert!(relu2_header.contains(SIGNATURE_RELU2));
                assert!(!relu2_header.contains(SIGNATURE));

                let probe = Tensor::from_slice(&probe_pixels, (1, 3, side, side), &dev)?;
                let expected_heads = model.raw(&probe, false)?;
                for h in &expected_heads {
                    assert!(
                        h.flatten_all()?
                            .to_vec1::<f32>()?
                            .iter()
                            .all(|v| v.is_finite()),
                        "non-finite eval probe output on {dev:?}"
                    );
                }

                let reloaded = YoloxS::load(&relu2_path, &dev)?;
                assert_eq!(reloaded.activation(), Activation::SquaredRelu);
                let reloaded_heads = reloaded.raw(&probe, false)?;
                for (a, b) in expected_heads.iter().zip(&reloaded_heads) {
                    let diff = (a - b)?.abs()?.max_all()?.to_scalar::<f32>()?;
                    assert_eq!(diff, 0.0, "reloaded relu2 output differed on {dev:?}");
                }

                let trainer = DetectorTrainer::load(&relu2_path, &dev, false)?;
                let DetectorTrainer::YoloxS(trainer_yolox) = trainer else {
                    anyhow::bail!("expected DetectorTrainer::YoloxS for relu2 checkpoint");
                };
                assert_eq!(trainer_yolox.activation(), Activation::SquaredRelu);

                // Verify legacy yolox_s_v1 checkpoints still load as Activation::Silu.
                let silu_path = dir.path().join("silu.safetensors");
                model.with_activation(Activation::Silu).save(&silu_path)?;
                let silu_header = crate::tensor_file::TensorFile::open(&silu_path)?;
                assert!(silu_header.contains(SIGNATURE));
                assert!(!silu_header.contains(SIGNATURE_RELU2));

                let legacy = YoloxS::load(&silu_path, &dev)?;
                assert_eq!(legacy.activation(), Activation::Silu);
                let legacy_heads = legacy.raw(&probe, false)?;
                let mut max_diff = 0.0f32;
                for (a, b) in reloaded_heads.iter().zip(&legacy_heads) {
                    max_diff = max_diff.max((a - b)?.abs()?.max_all()?.to_scalar::<f32>()?);
                }
                assert!(
                    max_diff > 1e-4,
                    "SquaredRelu and Silu heads unexpectedly matched ({max_diff})"
                );
                Ok(())
            })?;
        }
        Ok(())
    }
}
