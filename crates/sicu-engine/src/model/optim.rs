//! The optimizers of the training path and their per-parameter state.
//!
//! [`OptimizerKind::Muon`] is for matrices: any other parameter (a bias, a norm) is updated by AdamW
//! with the same learning rate, weight decay and clipping. Every LoRA factor is a matrix.

use super::muon::{self, MuonConfig, MuonParam};
use super::train::AdamWConfig;
use anyhow::{Context, Result};
use candle_core::{DType, Tensor, Var};
use serde::{Deserialize, Serialize};

/// Which optimizer trains the adapters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OptimizerKind {
    #[default]
    AdamW,
    Muon,
}

impl OptimizerKind {
    pub const ALL: [Self; 2] = [Self::AdamW, Self::Muon];
    /// The names of [`Self::ALL`], for command lines and schemas.
    pub const NAMES: [&'static str; 2] = ["adamw", "muon"];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::AdamW => "adamw",
            Self::Muon => "muon",
        }
    }

    pub fn from_str_name(s: &str) -> Result<Self> {
        let s = s.trim().to_ascii_lowercase();
        Self::ALL
            .into_iter()
            .find(|k| k.as_str() == s)
            .ok_or_else(|| anyhow::anyhow!("unknown optimizer '{s}' (expected adamw or muon)"))
    }

    /// F32 tensors of a matrix's size kept between steps: two moments, or one momentum.
    pub fn state_tensors(self) -> u64 {
        match self {
            Self::AdamW => 2,
            Self::Muon => 1,
        }
    }

    /// This optimizer's default settings.
    pub fn config(self) -> OptimizerConfig {
        match self {
            Self::AdamW => OptimizerConfig::AdamW(AdamWConfig::default()),
            Self::Muon => OptimizerConfig::Muon(MuonConfig::default()),
        }
    }
}

/// An optimizer with its settings; `{"name": "muon", "lr": ...}` in reports.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "name")]
pub enum OptimizerConfig {
    #[serde(rename = "adamw")]
    AdamW(AdamWConfig),
    #[serde(rename = "muon")]
    Muon(MuonConfig),
}

impl Default for OptimizerConfig {
    fn default() -> Self {
        OptimizerKind::default().config()
    }
}

impl OptimizerConfig {
    pub fn kind(&self) -> OptimizerKind {
        match self {
            Self::AdamW(_) => OptimizerKind::AdamW,
            Self::Muon(_) => OptimizerKind::Muon,
        }
    }

    pub fn lr(&self) -> f64 {
        match self {
            Self::AdamW(c) => c.lr,
            Self::Muon(c) => c.lr,
        }
    }

    /// The same settings at another learning rate (a step of a schedule).
    pub fn with_lr(mut self, lr: f64) -> Self {
        match &mut self {
            Self::AdamW(c) => c.lr = lr,
            Self::Muon(c) => c.lr = lr,
        }
        self
    }

    pub fn validate(&self) -> Result<()> {
        match self {
            Self::AdamW(_) => Ok(()),
            Self::Muon(c) => c.validate(),
        }
    }

    fn max_grad_norm(&self) -> f64 {
        match self {
            Self::AdamW(c) => c.max_grad_norm,
            Self::Muon(c) => c.max_grad_norm,
        }
    }

    /// The AdamW settings, or for Muon those of the parameters that are not matrices.
    fn adamw(&self) -> AdamWConfig {
        match self {
            Self::AdamW(c) => *c,
            Self::Muon(c) => AdamWConfig {
                lr: c.lr,
                weight_decay: c.weight_decay,
                max_grad_norm: c.max_grad_norm,
                ..AdamWConfig::default()
            },
        }
    }
}

/// One English line for the log.
impl std::fmt::Display for OptimizerConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::AdamW(c) => write!(
                f,
                "adamw lr {:e} beta1 {} beta2 {} eps {:e} weight_decay {} max_grad_norm {}",
                c.lr, c.beta1, c.beta2, c.eps, c.weight_decay, c.max_grad_norm
            ),
            Self::Muon(c) => write!(
                f,
                "muon lr {:e} momentum {} nesterov {} ns_steps {} weight_decay {} eps {:e} \
                 update_rms {} max_grad_norm {}",
                c.lr,
                c.momentum,
                c.nesterov,
                c.ns_steps,
                c.weight_decay,
                c.eps,
                c.update_rms,
                c.max_grad_norm
            ),
        }
    }
}

enum ParamState {
    AdamW {
        m: Var,
        v: Var,
    },
    /// Allocated once and written in place (see [`super::train::LoraGrads`] for why).
    Muon {
        momentum: Var,
    },
}

/// The state of a list of parameters. Every call takes the same list in the same order.
pub struct Optimizer {
    kind: OptimizerKind,
    states: Vec<ParamState>,
    steps: u64,
}

impl Optimizer {
    pub fn new(kind: OptimizerKind, params: &[&Var]) -> Result<Self> {
        let states = params
            .iter()
            .map(|p| {
                Ok(if kind == OptimizerKind::Muon && p.rank() == 2 {
                    ParamState::Muon {
                        momentum: Var::zeros(p.shape(), DType::F32, p.device())?,
                    }
                } else {
                    ParamState::AdamW {
                        m: Var::zeros(p.shape(), DType::F32, p.device())?,
                        v: Var::zeros(p.shape(), DType::F32, p.device())?,
                    }
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            kind,
            states,
            steps: 0,
        })
    }

    pub fn kind(&self) -> OptimizerKind {
        self.kind
    }

    /// Completed optimizer updates.
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// Bytes of the state kept between steps.
    pub fn state_bytes(&self) -> usize {
        let bytes = |t: &Tensor| t.elem_count() * t.dtype().size_in_bytes();
        self.states
            .iter()
            .map(|s| match s {
                ParamState::AdamW { m, v } => bytes(m) + bytes(v),
                ParamState::Muon { momentum } => bytes(momentum),
            })
            .sum()
    }

    /// One step with the gradients of `params` (`None` leaves a parameter and its state alone).
    /// Returns the global gradient norm before clipping.
    pub fn step(
        &mut self,
        params: &[&Var],
        grads: &[Option<&Tensor>],
        cfg: &OptimizerConfig,
    ) -> Result<f32> {
        anyhow::ensure!(
            cfg.kind() == self.kind,
            "a {} step on {} state",
            cfg.kind().as_str(),
            self.kind.as_str()
        );
        anyhow::ensure!(
            params.len() == self.states.len() && grads.len() == params.len(),
            "{} parameters and {} gradients for {} states",
            params.len(),
            grads.len(),
            self.states.len()
        );
        let mut sum: Option<Tensor> = None;
        for grad in grads.iter().flatten() {
            let squared = grad.detach().sqr()?.sum_all()?;
            sum = Some(match sum {
                Some(previous) => (previous + squared)?,
                None => squared,
            });
        }
        let norm = f64::from(sum.map(|s| s.to_scalar::<f32>()).transpose()?.unwrap_or(0.)).sqrt();
        anyhow::ensure!(norm.is_finite(), "gradient norm is {norm}");
        let max = cfg.max_grad_norm();
        let clip = if max > 0.0 && norm > max {
            max / norm
        } else {
            1.0
        };
        self.steps += 1;
        let t = self.steps as i32;
        let adamw = cfg.adamw();
        let (bc1, bc2) = (1.0 - adamw.beta1.powi(t), 1.0 - adamw.beta2.powi(t));
        let mut matrices = Vec::new();
        for ((var, state), g) in params.iter().zip(&mut self.states).zip(grads) {
            let Some(g) = *g else { continue };
            let (m, v) = match state {
                ParamState::Muon { momentum } => {
                    matrices.push(MuonParam {
                        var,
                        momentum,
                        grad: g,
                    });
                    continue;
                }
                ParamState::AdamW { m, v } => (m, v),
            };
            // The sums are variables; detached so the moments do not record the update graph.
            let g = (g.detach() * clip)?;
            m.set(&((m.detach() * adamw.beta1)? + (&g * (1.0 - adamw.beta1))?)?)?;
            v.set(&((v.detach() * adamw.beta2)? + (g.sqr()? * (1.0 - adamw.beta2))?)?)?;
            let update = ((m.detach() / bc1)? / ((v.detach() / bc2)?.sqrt()? + adamw.eps)?)?;
            let mut next = var.as_tensor().clone();
            if adamw.weight_decay > 0.0 {
                next = (&next * (1.0 - adamw.lr * adamw.weight_decay))?;
            }
            var.set(&(next - (update * adamw.lr)?)?)?;
        }
        if let OptimizerConfig::Muon(cfg) = cfg {
            crate::with_autorelease_pool(|| muon::step(&matrices, cfg, clip))?;
        }
        Ok(norm as f32)
    }

    /// Adapters are saved by the caller. This adds the step counter and one state tensor per
    /// moment: `k.m` and `k.v` for AdamW, `k.mom` for Muon.
    pub fn write_state(
        &self,
        tensors: &mut std::collections::HashMap<String, Tensor>,
    ) -> Result<()> {
        tensors.insert(
            "steps".into(),
            Tensor::new(&[self.steps as i64], &candle_core::Device::Cpu)?,
        );
        for (k, state) in self.states.iter().enumerate() {
            match state {
                ParamState::AdamW { m, v } => {
                    tensors.insert(format!("{k}.m"), m.detach());
                    tensors.insert(format!("{k}.v"), v.detach());
                }
                ParamState::Muon { momentum } => {
                    tensors.insert(format!("{k}.mom"), momentum.as_tensor().clone());
                }
            }
        }
        Ok(())
    }

    /// Restore [`Self::write_state`] into state that was created for the same optimizer and the
    /// same parameters.
    pub fn read_state(
        &mut self,
        tensors: &std::collections::HashMap<String, Tensor>,
    ) -> Result<()> {
        let get = |name: &str| {
            tensors
                .get(name)
                .with_context(|| format!("optimizer state has no {name}"))
        };
        for (k, state) in self.states.iter_mut().enumerate() {
            match state {
                ParamState::AdamW { m, v } => {
                    let (nm, nv) = (get(&format!("{k}.m"))?, get(&format!("{k}.v"))?);
                    anyhow::ensure!(
                        nm.shape() == m.shape() && nv.shape() == v.shape(),
                        "optimizer state {k} has another shape"
                    );
                    m.set(nm)?;
                    v.set(nv)?;
                }
                ParamState::Muon { momentum } => {
                    let saved = get(&format!("{k}.mom"))?;
                    anyhow::ensure!(
                        saved.shape() == momentum.shape(),
                        "optimizer state {k} has another shape"
                    );
                    momentum.set(saved)?;
                }
            }
        }
        let steps = get("steps")?.to_device(&candle_core::Device::Cpu)?;
        self.steps = steps.to_vec1::<i64>()?.first().copied().unwrap_or(0) as u64;
        Ok(())
    }
}
