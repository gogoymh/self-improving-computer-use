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

pub struct ScreenLoss {
    pub total: Tensor,
    pub classification: f32,
    pub regression: f32,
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
        self.count += 1;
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
pub trait Parameters {
    fn parameters(&self) -> Vec<&Var>;
    fn device_bytes(&self) -> Option<u64> {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if let Device::Metal(metal) = self.parameters()[0].device() {
            return Some(metal.device().current_allocated_size() as u64);
        }
        None
    }
    fn optimizer(&self) -> Result<crate::Optimizer> {
        crate::Optimizer::new(crate::OptimizerConfig::default().kind(), &self.parameters())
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
        } else {
            Ok(Self::Dense(DenseBBox::load(path, device)?))
        }
    }
    pub fn save(&self, path: &Path) -> Result<()> {
        match self {
            Self::Dense(m) => m.save(path),
            Self::Anchors { model, .. } => model.save(path),
        }
    }
    pub fn loss(
        &self,
        data: &Dataset,
        index: usize,
        propose: impl FnOnce(&DynamicImage) -> Vec<NormalizedBBox>,
    ) -> Result<Option<ScreenLoss>> {
        match self {
            Self::Dense(m) => data.dense_loss(index, m),
            Self::Anchors { model, .. } => data.anchor_loss(index, model, propose),
        }
    }
}

/// An epoch permutation is derivable from the order seed and cursor alone.
pub fn epoch_order(seed: u64, epoch: usize, count: usize) -> Vec<usize> {
    use sha2::{Digest, Sha256};
    let mut order: Vec<_> = (0..count).collect();
    order.sort_by_cached_key(|index| Sha256::digest(format!("{seed}/{epoch}/{index}").as_bytes()));
    order
}
