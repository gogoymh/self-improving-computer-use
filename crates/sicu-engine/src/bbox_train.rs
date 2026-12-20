//! Shared optimizer, checkpoint and backward pass for experimental screen detectors.
use crate::{
    dense_bbox::DenseBBox,
    screen_bbox::{Dataset, ScreenBbox},
};
use anyhow::{ensure, Result};
use candle_core::{Device, Tensor, Var};
use image::DynamicImage;
use sicu_core::coords::NormalizedBBox;
use std::path::Path;

/// Probe a detector backward pass before opening any user data or checkpoints.
pub fn training_device(
    choice: crate::DeviceChoice,
    dense: bool,
) -> Result<crate::runtime::DeviceSelection> {
    let selected = choice.select()?;
    if selected.device.is_cpu() {
        return Ok(selected);
    }
    let probe = |device: &Device| -> Result<()> {
        if dense {
            let model = DenseBBox::new(device, 0)?;
            let image = DynamicImage::ImageRgb8(image::RgbImage::from_pixel(
                32,
                32,
                image::Rgb([40, 80, 120]),
            ));
            let loss = model
                .loss_details(&image, &[[200., 200., 800., 800.]], &[], &[], 32)?
                .ok_or_else(|| anyhow::anyhow!("missing probe supervision"))?;
            model.update(&loss.total, &mut model.optimizer()?, 0.001)?;
            let act_probe = Var::from_slice(&[-1.0f32, 2.0], (2,), device)?;
            let act_grads = crate::yolox::squared_relu(act_probe.as_tensor())?
                .sum_all()?
                .backward()?;
            anyhow::ensure!(
                act_grads.get(&act_probe).is_some(),
                "missing squared_relu probe gradient"
            );
        } else {
            let var = Var::ones((4, 4), candle_core::DType::F32, device)?;
            let loss = candle_nn::ops::sigmoid(&var.matmul(&var.t()?)?.relu()?)?.sum_all()?;
            let grads = loss.backward()?;
            anyhow::ensure!(grads.get(&var).is_some(), "missing probe gradient");
        }
        device.synchronize()?;
        Ok(())
    };
    if let Err(error) = crate::with_autorelease_pool(|| probe(&selected.device)) {
        let detail = error.to_string().to_ascii_lowercase();
        let unsupported = error.downcast_ref::<candle_core::Error>().is_some()
            && [
                "not implemented",
                "not supported",
                "unsupported",
                "no kernel image",
                "invalid device function",
            ]
            .iter()
            .any(|s| detail.contains(s));
        if !unsupported {
            return Err(error);
        }
        let mut cpu = crate::DeviceChoice::Cpu.select()?;
        probe(&cpu.device)?;
        cpu.reason = format!(
            "{} detector training unavailable ({error}), falling back to cpu",
            selected.name
        );
        return Ok(cpu);
    }
    Ok(selected)
}

pub struct ScreenLoss {
    pub total: Tensor,
    pub classification: f32,
    pub regression: f32,
    pub label_indices: Vec<usize>,
    pub label_outcomes: Vec<String>,
    pub positives: usize,
    pub background: usize,
}

/// Detached sums keep the graph for at most one screen alive.
#[derive(Default)]
pub struct AccumulatedGradients {
    sums: Vec<Option<Tensor>>,
    count: usize,
}

impl AccumulatedGradients {
    pub fn add(&mut self, model: &impl Parameters, loss: &Tensor) -> Result<()> {
        self.add_sum(model, loss, 1)
    }

    pub fn add_batch(&mut self, model: &impl Parameters, losses: &[Tensor]) -> Result<()> {
        if losses.is_empty() {
            return Ok(());
        }
        self.add_sum(model, &Tensor::stack(losses, 0)?.sum_all()?, losses.len())
    }

    fn add_sum(&mut self, model: &impl Parameters, loss: &Tensor, valid: usize) -> Result<()> {
        ensure!(
            loss.to_scalar::<f32>()?.is_finite(),
            "non-finite training loss"
        );
        let grads = loss.backward()?;
        let vars = model.parameters();
        if self.sums.is_empty() {
            self.sums.resize(vars.len(), None);
        }
        for (sum, var) in self.sums.iter_mut().zip(vars) {
            if let Some(next) = grads.get(var.as_tensor()) {
                *sum = Some(match sum.take() {
                    Some(old) => (old + next.detach())?,
                    None => next.detach(),
                });
            }
        }
        self.count += valid;
        Ok(())
    }

    pub fn apply(
        &mut self,
        model: &impl Parameters,
        optimizer: &mut crate::Optimizer,
        lr: f64,
    ) -> Result<Option<f32>> {
        if self.count == 0 {
            return Ok(None);
        }
        let cfg = crate::OptimizerConfig::default().with_lr(lr);
        cfg.validate()?;
        let means = self
            .sums
            .drain(..)
            .map(|t| t.map(|v| v / self.count as f64).transpose())
            .collect::<candle_core::Result<Vec<_>>>()?;
        self.count = 0;
        Ok(Some(optimizer.step(
            &model.parameters(),
            &means.iter().map(Option::as_ref).collect::<Vec<_>>(),
            &cfg,
        )?))
    }
}
pub fn device_allocated_bytes(device: &Device) -> Option<u64> {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    if let Device::Metal(metal) = device {
        return Some(metal.device().current_allocated_size() as u64);
    }
    let _ = device;
    None
}

pub trait Parameters {
    fn parameters(&self) -> Vec<&Var>;
    fn device_bytes(&self) -> Option<u64> {
        device_allocated_bytes(self.parameters()[0].device())
    }
    fn optimizer(&self) -> Result<crate::Optimizer> {
        crate::Optimizer::new(crate::OptimizerConfig::default().kind(), &self.parameters())
    }

    /// Average valid per-image losses from one shared forward graph, then backpropagate once.
    fn update_batch(
        &self,
        losses: &[Tensor],
        optimizer: &mut crate::Optimizer,
        lr: f64,
    ) -> Result<Option<f32>> {
        if losses.is_empty() {
            return Ok(None);
        }
        let mean = Tensor::stack(losses, 0)?.mean_all()?;
        self.update(&mean, optimizer, lr).map(Some)
    }

    fn update(&self, loss: &Tensor, optimizer: &mut crate::Optimizer, lr: f64) -> Result<f32> {
        ensure!(
            loss.to_scalar::<f32>()?.is_finite(),
            "non-finite dense loss"
        );
        let config = crate::OptimizerConfig::default().with_lr(lr);
        config.validate()?;
        let grads = loss.backward()?;
        let vars = self.parameters();
        let gradients = vars
            .iter()
            .map(|v| grads.get(v.as_tensor()))
            .collect::<Vec<_>>();
        optimizer.step(&vars, &gradients, &config)
    }
    fn save_optimizer(&self, optimizer: &crate::Optimizer, path: &Path) -> Result<()> {
        let mut tensors = std::collections::HashMap::new();
        optimizer.write_state(&mut tensors)?;
        candle_core::safetensors::save(&tensors, path)?;
        self.load_optimizer(path)?;
        Ok(())
    }

    fn load_optimizer(&self, path: &Path) -> Result<crate::Optimizer> {
        let tensors = candle_core::safetensors::load(path, self.parameters()[0].device())?;
        for (key, tensor) in &tensors {
            if key == "steps" {
                let steps = tensor.to_vec1::<i64>()?;
                ensure!(steps.len() == 1 && steps[0] >= 0, "invalid optimizer step");
            } else {
                ensure!(
                    tensor
                        .flatten_all()?
                        .to_vec1::<f32>()?
                        .iter()
                        .all(|v| v.is_finite()),
                    "invalid optimizer moment"
                );
            }
        }
        let mut optimizer = self.optimizer()?;
        optimizer.read_state(&tensors)?;
        Ok(optimizer)
    }
}

pub enum DetectorTrainer {
    YoloxS(crate::yolox::YoloxS),
    Dense(DenseBBox),
    Anchors {
        model: ScreenBbox,
        variables: Vec<Var>,
    },
}

impl Parameters for DetectorTrainer {
    fn parameters(&self) -> Vec<&Var> {
        match self {
            Self::Dense(m) => m.parameters(),
            Self::YoloxS(m) => m.parameters(),
            Self::Anchors { variables, .. } => variables.iter().collect(),
        }
    }
}

impl DetectorTrainer {
    pub fn initialize(
        device: &Device,
        seed: u64,
        anchor_checkpoint: Option<&Path>,
    ) -> Result<Self> {
        match anchor_checkpoint {
            Some(file) => Self::load(file, device, true),
            None => Ok(Self::Dense(DenseBBox::new(device, seed)?)),
        }
    }
    pub fn load(path: &Path, device: &Device, anchors: bool) -> Result<Self> {
        if anchors {
            let (model, variables) = ScreenBbox::load_trainable(path, device)?;
            Ok(Self::Anchors { model, variables })
        } else if crate::yolox::is_yolox_checkpoint(&crate::tensor_file::TensorFile::open(path)?) {
            Ok(Self::YoloxS(crate::yolox::YoloxS::load(path, device)?))
        } else {
            Ok(Self::Dense(DenseBBox::load(path, device)?))
        }
    }
    pub fn save(&self, path: &Path) -> Result<()> {
        match self {
            Self::Dense(m) => m.save(path),
            Self::YoloxS(m) => m.save(path),
            Self::Anchors { model, .. } => model.save(path),
        }
    }
    pub fn loss(
        &self,
        data: &Dataset,
        index: usize,
        propose: impl FnOnce(&DynamicImage) -> Vec<NormalizedBBox>,
    ) -> Result<Option<ScreenLoss>> {
        self.training_loss(
            data,
            index,
            crate::bbox_augmentation::Augmentation {
                enabled: false,
                ..Default::default()
            }
            .sample(0, index),
            propose,
        )
    }
    pub fn training_loss(
        &self,
        data: &Dataset,
        index: usize,
        t: crate::bbox_augmentation::Transform,
        propose: impl FnOnce(&DynamicImage) -> Vec<NormalizedBBox>,
    ) -> Result<Option<ScreenLoss>> {
        data.training_loss(index, self, t, propose)
    }
}

/// An epoch permutation is derivable from the order seed and cursor alone.
pub fn epoch_order(seed: u64, epoch: usize, count: usize) -> Vec<usize> {
    use sha2::{Digest, Sha256};
    let mut order: Vec<_> = (0..count).collect();
    order.sort_by_cached_key(|index| Sha256::digest(format!("{seed}/{epoch}/{index}").as_bytes()));
    order
}

#[cfg(test)]
mod micro_batch_tests {
    use super::*;
    struct Scalar(Var);
    impl Parameters for Scalar {
        fn parameters(&self) -> Vec<&Var> {
            vec![&self.0]
        }
    }

    #[test]
    fn micro_batch_weights_only_valid_samples() -> Result<()> {
        let model = Scalar(Var::new(1f32, &Device::Cpu)?);
        let mut optimizer = model.optimizer()?;
        let mut grads = AccumulatedGradients::default();
        grads.add_batch(&model, &[])?;
        assert_eq!(grads.apply(&model, &mut optimizer, 0.01)?, None);
        grads.add_batch(
            &model,
            &[(model.0.as_tensor() * 1.)?, (model.0.as_tensor() * 2.)?],
        )?;
        grads.add_batch(&model, &[])?;
        grads.add_batch(&model, &[(model.0.as_tensor() * 9.)?])?;
        assert_eq!(grads.apply(&model, &mut optimizer, 0.01)?, Some(4.0));
        assert_eq!(optimizer.steps(), 1);
        Ok(())
    }
}
