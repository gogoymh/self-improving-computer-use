//! Muon: momentum, orthogonalized by a Newton-Schulz iteration, as the update of a matrix.
//!
//! Written from the published formulas (Jordan et al., "Muon: An optimizer for hidden layers in
//! neural networks", 2024; Liu et al., "Muon is Scalable for LLM Training", arXiv 2502.16982); no
//! code was copied. For a matrix `W` with gradient `G`:
//!
//! ```text
//! V <- mu V + G                       momentum
//! M  = G + mu V   (Nesterov)   or V
//! O  = NewtonSchulz(M)                near U V^T of M = U S V^T: every direction the same size
//! W <- (1 - lr wd) W - lr c O         decoupled weight decay, c from `update_scale`
//! ```
//!
//! # Orthogonalizing through the Gram matrix
//!
//! The iteration `X <- a X + b (X X^T) X + c (X X^T)^2 X` only ever multiplies `X` from its short
//! side by a polynomial of `P = X X^T`. A LoRA factor is `rank x in` or `out x rank` with rank 16,
//! so the iteration runs on `rank x rank` matrices: `H = a I + b P + c P^2`, `Q <- H Q`,
//! `P <- H P H`, and the long matrix is multiplied twice in all, once for `P` and once for `Q X`.
//! The `rank x rank` work of all parameters is one batch, so 150 adapters cost as many GPU
//! dispatches as one.
//!
//! # Zero, tiny and rank-deficient gradients
//!
//! `B` starts at zero, so the first gradient of every `A` is exactly zero, and plain Muon would
//! divide by its norm. It would also turn rounding noise into a full-size update, because the
//! result does not depend on the size of its input. One rule covers these cases: `M` is divided by
//!
//! ```text
//! s = sqrt(|M|_F^2 + floor^2),   floor = gain * eps * sqrt(max(rows, cols))
//! ```
//!
//! where `gain` is the most the iteration can amplify a direction ([`max_gain`]). A direction with
//! singular value `sigma` then comes out no larger than `gain * sigma / s`:
//! - zero stays exactly zero;
//! - a gradient whose elements are below `eps` gives an update proportional to itself, as AdamW's
//!   `eps` does, instead of a full-size one;
//! - a direction a rank-deficient gradient does not have holds only rounding noise (about `1e-7`
//!   of `|M|_F`) and stays below `1e-4`;
//! - an ordinary gradient, far above `eps`, is not affected.

use crate::accel::{self, Op};
use anyhow::Result;
use candle_core::{DType, Device, Tensor, Var};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Coefficients of the published quintic iteration. Its slope at zero (the first one) is as large
/// as stability allows, so small singular values grow fast; they settle between about 0.7 and 1.2
/// instead of converging to exactly 1, which the authors found to make no difference in training.
const NS_A: f64 = 3.4445;
const NS_B: f64 = -4.7750;
const NS_C: f64 = 2.0315;

/// Muon settings.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MuonConfig {
    pub lr: f64,
    pub momentum: f64,
    pub nesterov: bool,
    /// Newton-Schulz iterations.
    pub ns_steps: usize,
    /// Decoupled: `W` shrinks by `lr * weight_decay`, the momentum never sees it.
    pub weight_decay: f64,
    /// Gradient size (root mean square of its elements) below which updates shrink with the
    /// gradient; the same meaning and value as AdamW's `eps`.
    pub eps: f64,
    /// Root mean square of one update's elements in units of `lr` (see [`update_scale`]).
    pub update_rms: f64,
    /// Clip the global gradient norm to this value (0 disables), as for AdamW.
    pub max_grad_norm: f64,
}

impl Default for MuonConfig {
    fn default() -> Self {
        Self {
            lr: 1e-4,
            momentum: 0.95,
            nesterov: true,
            ns_steps: 5,
            weight_decay: 0.0,
            eps: 1e-8,
            update_rms: 0.2,
            max_grad_norm: 1.0,
        }
    }
}

impl MuonConfig {
    pub fn validate(&self) -> Result<()> {
        anyhow::ensure!(
            (0.0..1.0).contains(&self.momentum),
            "muon momentum {} is not in [0, 1)",
            self.momentum
        );
        anyhow::ensure!(
            (1..=10).contains(&self.ns_steps),
            "muon takes 1 to 10 Newton-Schulz steps, not {}",
            self.ns_steps
        );
        anyhow::ensure!(
            self.weight_decay >= 0.0 && self.weight_decay.is_finite(),
            "muon weight decay {} is negative or not finite",
            self.weight_decay
        );
        anyhow::ensure!(
            self.eps > 0.0 && self.update_rms > 0.0,
            "muon eps and update_rms must be positive"
        );
        Ok(())
    }
}

/// What the orthogonalized matrix is multiplied with, next to the learning rate.
///
/// An orthogonalized `rows x cols` matrix has `min(rows, cols)` singular values near 1, so its
/// squared Frobenius norm is about `min(rows, cols)` and the root mean square of its elements about
/// `1 / sqrt(max(rows, cols))`. Multiplying by `update_rms * sqrt(max(rows, cols))` makes that root
/// mean square `update_rms` for every shape. This matters for LoRA: the long side of `A` is the
/// input width and that of `B` the output width, and without the factor the two would move at
/// speeds that depend on the projection. It is also what makes a learning rate and its schedule
/// mean the same as for AdamW, whose elements move by at most about `lr` per step. The default of
/// 0.2 is from arXiv 2502.16982, which reports 0.2 to 0.4 for AdamW in practice and uses
/// `0.2 * sqrt(max(rows, cols))`. It has not been tuned on this project's models.
pub fn update_scale(rows: usize, cols: usize, update_rms: f64) -> f64 {
    update_rms * (rows.max(cols) as f64).sqrt()
}

/// Added to the diagonal of the normalized Gram matrix, whose trace is at most 1. Rounding leaves
/// its zero eigenvalues slightly negative (down to -2.0e-7 over 300 random rank-deficient 16-row
/// matrices); a negative one has no square root, and without this the iteration reached infinity on
/// them within 10 steps. The price: a direction below about 1% of the norm comes out a few percent
/// off what the plain iteration gives.
const RIDGE: f64 = 4.0 * f32::EPSILON as f64;

/// Upper bound of the factor between a singular value of the normalized input and of the output:
/// the slope at zero of `steps` iterations, or what the ridge allows if that is less.
fn max_gain(steps: usize) -> f64 {
    NS_A.powi(steps as i32).min(1.0 / RIDGE.sqrt())
}

/// `M M^T` for a wide matrix, `M^T M` for a tall one: the Gram matrix of the short side.
fn gram(m: &Tensor) -> Result<Tensor> {
    let (rows, cols) = m.dims2()?;
    let t = m.t()?;
    Ok(if rows <= cols {
        accel::matmul(Op::Lora, m, &t)?
    } else {
        accel::matmul(Op::Lora, &t, m)?
    })
}

/// `Q` of shape `[n, r, r]` such that `Q_i M_i` (wide) or `M_i Q_i` (tall) is the orthogonalized
/// `M_i`, from the Gram matrices `[n, r, r]` and the squared floors `[n, 1, 1]`.
fn orthogonalizers(grams: &Tensor, floor_sq: &Tensor, steps: usize) -> Result<Tensor> {
    let (_, r, _) = grams.dims3()?;
    let eye = Tensor::eye(r, DType::F32, grams.device())?.unsqueeze(0)?;
    // The trace of the Gram matrix is the squared Frobenius norm.
    let norm_sq = grams.broadcast_mul(&eye)?.sum_keepdim((1, 2))?;
    let s_sq = (norm_sq + floor_sq)?;
    let mut p = grams
        .broadcast_div(&s_sq)?
        .broadcast_add(&(&eye * RIDGE)?)?;
    let mut q: Option<Tensor> = None;
    let mm = |a: &Tensor, b: &Tensor| accel::matmul(Op::MuonGram, a, b);
    for step in 0..steps {
        let h = ((&p * NS_B)? + (mm(&p, &p)? * NS_C)?)?.broadcast_add(&(&eye * NS_A)?)?;
        if step + 1 < steps {
            p = mm(&mm(&h, &p)?, &h)?;
        }
        q = Some(match q {
            Some(q) => mm(&h, &q)?,
            None => h,
        });
    }
    let q = q.ok_or_else(|| anyhow::anyhow!("muon needs at least one Newton-Schulz step"))?;
    Ok(q.broadcast_div(&s_sq.sqrt()?)?)
}

fn floor_sq(rows: usize, cols: usize, eps: f64, steps: usize) -> f64 {
    let floor = max_gain(steps) * eps * (rows.max(cols) as f64).sqrt();
    floor * floor
}

fn apply(q: &Tensor, m: &Tensor) -> Result<Tensor> {
    let (rows, cols) = m.dims2()?;
    Ok(if rows <= cols {
        accel::matmul(Op::Lora, q, m)?
    } else {
        accel::matmul(Op::Lora, m, q)?
    })
}

/// `m` with its singular values brought near 1, in F32 (see the module docs for small ones).
pub fn orthogonalize(m: &Tensor, steps: usize, eps: f64) -> Result<Tensor> {
    let m = m.detach().to_dtype(DType::F32)?;
    let (rows, cols) = m.dims2()?;
    let floor = Tensor::from_slice(
        &[floor_sq(rows, cols, eps, steps) as f32],
        (1, 1, 1),
        m.device(),
    )?;
    let q = orthogonalizers(&gram(&m)?.unsqueeze(0)?, &floor, steps)?;
    apply(&q.squeeze(0)?, &m)
}

/// One matrix to update.
pub(super) struct MuonParam<'a> {
    pub var: &'a Var,
    /// `V`, updated in place.
    pub momentum: &'a Var,
    pub grad: &'a Tensor,
}

/// One Muon step on `params` after multiplying their gradients by `clip`.
///
/// The momentum buffers are written in place and nothing made here outlives the call. On a GPU the
/// queue is drained between the two passes, so the first one's buffers return to candle's pool.
pub(super) fn step(params: &[MuonParam<'_>], cfg: &MuonConfig, clip: f64) -> Result<()> {
    cfg.validate()?;
    let grad =
        |p: &MuonParam| -> Result<Tensor> { Ok((p.grad.detach().to_dtype(DType::F32)? * clip)?) };
    let direction = |p: &MuonParam| -> Result<Tensor> {
        let v = p.momentum.as_tensor().detach();
        Ok(if cfg.nesterov {
            (grad(p)? + (v * cfg.momentum)?)?
        } else {
            v
        })
    };
    // By short side: every LoRA factor of one run usually has the same one, the rank.
    let mut groups: BTreeMap<usize, Vec<&MuonParam>> = BTreeMap::new();
    for p in params {
        let (rows, cols) = p.var.dims2()?;
        groups.entry(rows.min(cols)).or_default().push(p);
    }
    for group in groups.values() {
        let device: &Device = group[0].var.device();
        let mut grams = Vec::with_capacity(group.len());
        let mut floors = Vec::with_capacity(group.len());
        for p in group {
            let v = ((p.momentum.as_tensor().detach() * cfg.momentum)? + grad(p)?)?;
            p.momentum.set(&v)?;
            grams.push(gram(&direction(p)?)?);
            let (rows, cols) = p.var.dims2()?;
            floors.push(floor_sq(rows, cols, cfg.eps, cfg.ns_steps) as f32);
        }
        let n = group.len();
        let q = orthogonalizers(
            &Tensor::stack(&grams, 0)?,
            &Tensor::from_vec(floors, (n, 1, 1), device)?,
            cfg.ns_steps,
        )?;
        drop(grams);
        if !device.is_cpu() {
            device.synchronize()?;
        }
        for (i, p) in group.iter().enumerate() {
            let (rows, cols) = p.var.dims2()?;
            let update = apply(&q.get(i)?, &direction(p)?)?;
            let update = (update * (cfg.lr * update_scale(rows, cols, cfg.update_rms)))?;
            let mut w = p.var.as_tensor().detach();
            if cfg.weight_decay > 0.0 {
                w = (w * (1.0 - cfg.lr * cfg.weight_decay))?;
            }
            p.var.set(&(w - update)?)?;
        }
    }
    Ok(())
}
