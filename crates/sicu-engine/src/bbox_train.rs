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

pub trait Parameters {
    fn parameters(&self) -> Vec<&Var>;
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
    ) -> Result<Option<Tensor>> {
        match self {
            Self::Dense(m) => data.dense_loss(index, m),
            Self::Anchors { model, .. } => data.anchor_loss(index, model, propose),
        }
    }
}
