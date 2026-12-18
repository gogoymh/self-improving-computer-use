//! Matrix multiplication on the M5 GPU's Neural Accelerators.
//!
//! Apple's M5 GPU has a matrix unit in every core. Metal 4 exposes it to compute kernels through
//! MetalPerformancePrimitives (`mpp::tensor_ops::matmul2d`). This module detects the unit at run
//! time, compiles one small kernel family from source on first use, and offers [`matmul`], a drop-in
//! for `Tensor::matmul` / `broadcast_matmul` that inference and training share: its backward pass
//! is two more calls of the same kernel.
//!
//! There are two paths only: the accelerator path, or candle's existing Metal (or CPU) matmul.
//! The accelerator path is used when
//! - the build has the `metal` feature on macOS,
//! - the device is in GPU family Apple10 (M5 or later) and supports Metal 4,
//! - a test kernel with `matmul2d` compiles and gives the right answer,
//! - `SICU_NEURAL_ACCEL` is not `off`,
//! - and [`Op`]'s table says the accelerator measured faster for that kind of product on this
//!   machine (see `reports/m5-neural-accel-bench.json`).
//!
//! Inputs are BF16, F16 or F32; products accumulate in F32 and are written in the input type.

use candle_core::{Result, Tensor};

/// The kinds of products in the model. Each has its own row in [`prefers_accel`], filled from
/// measurements on an M5 Max (`reports/m5-neural-accel-bench.json`): only kinds the accelerator
/// made faster use it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Op {
    /// Text layer projections `x W^T`, forward and the input gradient `dY W`.
    TextLinear,
    /// LoRA products `x A^T`, `(x A^T) B^T` and their gradients `dA`, `dB`.
    Lora,
    /// `rank x rank` products of Muon's Newton-Schulz iteration, one batch for all adapters.
    MuonGram,
    /// Merging LoRA into the base weight: `W + s B A`.
    LoraMerge,
    /// Products inside the Gated DeltaNet chunk scan.
    GdnChunk,
    /// Full attention `Q K^T` and `P V`.
    Attention,
    /// Vision encoder projections (inference).
    VisionLinear,
}

impl Op {
    pub const ALL: [Op; 7] = [
        Op::TextLinear,
        Op::Lora,
        Op::MuonGram,
        Op::LoraMerge,
        Op::GdnChunk,
        Op::Attention,
        Op::VisionLinear,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Op::TextLinear => "text_linear",
            Op::Lora => "lora",
            Op::MuonGram => "muon_gram",
            Op::LoraMerge => "lora_merge",
            Op::GdnChunk => "gdn_chunk",
            Op::Attention => "attention",
            Op::VisionLinear => "vision_linear",
        }
    }
}

/// Whether the accelerator kernel is faster than candle's Metal matmul for `op`, from the M5 Max
/// measurements in `reports/m5-neural-accel-bench.json` (`matmul.per_op_table`). The BF16
/// products run 1.3x to 3.1x faster there; the F32 ones (LoRA, the merge, the GDN chunk products)
/// showed no consistent gain (0.73x to 1.05x over three runs), so they stay on the existing path.
/// Muon's `rank x rank` products (`MuonGram`) were measured once on the same machine, 300 matrices
/// of 16x16: 0.036 ms on the accelerators, 0.024 ms on the standard path. They stay off too.
/// Re-measure when this changes.
pub fn prefers_accel(op: Op) -> bool {
    match op {
        Op::TextLinear | Op::Attention | Op::VisionLinear => true,
        Op::Lora | Op::MuonGram | Op::LoraMerge | Op::GdnChunk => false,
    }
}

/// Whether training runs the Gated DeltaNet scan in chunked matrix form
/// ([`crate::gdn_chunked`]) for `t`: on whenever the accelerator path is, since its backward pass
/// measured faster than the sequential kernel's (`gdn_scan` in the report). Its products follow
/// [`prefers_accel`] like every other op.
pub fn chunked_gdn_scan(t: &Tensor) -> bool {
    t.device().is_metal() && OVERRIDE.with(|o| o.get()) != Some(false) && status().on
}

/// Result of the run-time check, logged once.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AccelStatus {
    pub on: bool,
    /// One English line, e.g. `neural accelerators on (Apple M5 Max)`.
    pub reason: String,
}

impl AccelStatus {
    /// `"neural_accel"` or `"metal"`/`"cpu"` style label of the matmul path, for status lines.
    pub fn path(&self) -> &'static str {
        if self.on {
            "neural-accelerator"
        } else {
            "standard"
        }
    }
}

/// `SICU_NEURAL_ACCEL=off` (or `0`, `false`, `no`) turns the accelerator path off.
pub fn disabled_by_env() -> bool {
    std::env::var("SICU_NEURAL_ACCEL")
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "off" | "0" | "false" | "no"
            )
        })
        .unwrap_or(false)
}

/// Whether the accelerator path is on in this process, detecting it on first call.
pub fn status() -> AccelStatus {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        metal::status()
    }
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    {
        AccelStatus {
            on: false,
            reason: "neural accelerators off (not a metal build on macos)".into(),
        }
    }
}

/// The status line for a device: `cpu` and CUDA never use the accelerator.
pub fn status_for(device: &candle_core::Device) -> AccelStatus {
    if device.is_metal() {
        status()
    } else {
        AccelStatus {
            on: false,
            reason: "neural accelerators off (not on metal)".into(),
        }
    }
}

/// [`status_for`] the device that `choice` will run on, before a model is loaded.
pub fn status_for_choice(choice: crate::DeviceChoice) -> AccelStatus {
    match choice {
        crate::DeviceChoice::Auto | crate::DeviceChoice::Metal => status(),
        _ => status_for(&candle_core::Device::Cpu),
    }
}

thread_local! {
    static OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Run `f` with the accelerator path forced on (when detected) or off on this thread, ignoring
/// the per-op table when on. For tests and benchmarks that compare both paths in one process;
/// candle runs ops on the calling thread, so the setting covers everything `f` computes.
pub fn with_path<T>(on: bool, f: impl FnOnce() -> T) -> T {
    let previous = OVERRIDE.with(|o| o.replace(Some(on)));
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            OVERRIDE.with(|o| o.set(self.0));
        }
    }
    let _restore = Restore(previous);
    f()
}

fn wants(op: Op, a: &Tensor) -> bool {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        if !a.device().is_metal() || !metal::supports_dtype(a.dtype()) {
            return false;
        }
        match OVERRIDE.with(|o| o.get()) {
            Some(false) => false,
            Some(true) => status().on,
            None => prefers_accel(op) && status().on,
        }
    }
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    {
        let _ = (op, a);
        false
    }
}

/// `w += scale * U V^T` for a row-major `w: [rows, cols]`, `u: [rows, rank]`, `v: [cols, rank]`:
/// merging a LoRA delta into a base weight ([`Op::LoraMerge`]). On the accelerator path the
/// product runs on the GPU in F32; otherwise on the CPU threads, as before.
pub fn add_low_rank(
    w: &mut [f32],
    u: &[f32],
    v: &[f32],
    (rows, cols, rank): (usize, usize, usize),
    scale: f32,
) -> Result<()> {
    if w.len() != rows * cols || u.len() != rows * rank || v.len() != cols * rank {
        candle_core::bail!("low-rank merge: sizes do not match {rows}x{cols} rank {rank}");
    }
    #[cfg(all(feature = "metal", target_os = "macos"))]
    if let Some(device) = metal::shared_device() {
        let u_t = Tensor::from_slice(u, (rows, rank), &device)?;
        if wants(Op::LoraMerge, &u_t) {
            let v_t = Tensor::from_slice(v, (cols, rank), &device)?;
            let delta = matmul(Op::LoraMerge, &u_t, &v_t.t()?)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            use rayon::prelude::*;
            w.par_iter_mut()
                .zip(delta.par_iter())
                .for_each(|(w, d)| *w += scale * d);
            return Ok(());
        }
    }
    use rayon::prelude::*;
    w.par_chunks_mut(cols).enumerate().for_each(|(i, row)| {
        let ui = &u[i * rank..(i + 1) * rank];
        for (j, x) in row.iter_mut().enumerate() {
            let vj = &v[j * rank..(j + 1) * rank];
            let dot: f32 = ui.iter().zip(vj).map(|(a, b)| a * b).sum();
            *x += scale * dot;
        }
    });
    Ok(())
}

/// `a` and `b` with their batch dimensions broadcast to one shape (views, no copies).
pub(crate) fn broadcast_batches(a: &Tensor, b: &Tensor) -> Result<(Tensor, Tensor)> {
    let (ra, rb) = (a.rank(), b.rank());
    if ra < 2 || rb < 2 {
        candle_core::bail!(
            "matmul needs two dims, got {:?} and {:?}",
            a.dims(),
            b.dims()
        );
    }
    let (batch_a, batch_b) = (&a.dims()[..ra - 2], &b.dims()[..rb - 2]);
    if batch_a == batch_b {
        return Ok((a.clone(), b.clone()));
    }
    let batch = candle_core::Shape::from(batch_a)
        .broadcast_shape_binary_op(&candle_core::Shape::from(batch_b), "matmul")?;
    let mut sa = batch.dims().to_vec();
    sa.extend_from_slice(&a.dims()[ra - 2..]);
    let mut sb = batch.dims().to_vec();
    sb.extend_from_slice(&b.dims()[rb - 2..]);
    Ok((a.broadcast_as(sa)?, b.broadcast_as(sb)?))
}

/// Whether `op` on `t` takes the accelerator path (detected, not switched off, faster for `op`).
pub fn uses(op: Op, t: &Tensor) -> bool {
    wants(op, t)
}

/// `a @ b` with broadcasting of the batch dimensions, like `Tensor::broadcast_matmul`, on the
/// accelerator when it is on and faster for `op`, else candle's matmul. Differentiable in both.
pub fn matmul(op: Op, a: &Tensor, b: &Tensor) -> Result<Tensor> {
    if a.dtype() == b.dtype() && wants(op, a) {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        return metal::matmul(op, a, b);
    }
    // candle 0.11's Metal matmul takes the stride of the dimension in front of the matrix as the
    // batch stride, which is wrong when that dimension has size 1 and an unrelated stride (as
    // after `stack`). Products of rank 4 and up therefore run as one batch of contiguous 3D ones.
    if a.rank() > 3 || b.rank() > 3 {
        let (a, b) = broadcast_batches(a, b)?;
        let dims = a.dims().to_vec();
        let r = dims.len();
        let batch: usize = dims[..r - 2].iter().product();
        let flat = |t: &Tensor| -> Result<Tensor> {
            let (rows, cols) = (t.dim(r - 2)?, t.dim(r - 1)?);
            t.contiguous()?.reshape((batch, rows, cols))
        };
        let y = flat(&a)?.matmul(&flat(&b)?)?;
        let mut out = dims[..r - 1].to_vec();
        out.push(b.dim(r - 1)?);
        return y.reshape(out);
    }
    a.broadcast_matmul(b)
}

/// `a @ b` like [`matmul`], with the product in F32 whatever the input type: on the accelerator
/// the F32 accumulator is written as it is, otherwise the standard product is converted.
pub fn matmul_f32(op: Op, a: &Tensor, b: &Tensor) -> Result<Tensor> {
    if a.dtype() == b.dtype() && wants(op, a) {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        return metal::matmul_out(op, a, b, Some(candle_core::DType::F32));
    }
    matmul(op, a, b)?.to_dtype(candle_core::DType::F32)
}

/// `x W^T` for `x: [.., in]` and `W: [out, in]`, like `candle_nn::Linear::forward` without bias.
pub fn linear(op: Op, x: &Tensor, w: &Tensor) -> Result<Tensor> {
    if x.dtype() == w.dtype() && wants(op, x) {
        // One 2D product over all rows fills the tiles better than a batch of small ones.
        if x.rank() > 2 && x.is_contiguous() {
            let mut dims = x.dims().to_vec();
            let inp = dims.pop().unwrap_or(1);
            let rows: usize = dims.iter().product();
            let y = matmul(op, &x.reshape((rows, inp))?, &w.t()?)?;
            dims.push(w.dim(0)?);
            return y.reshape(dims);
        }
        return matmul(op, x, &w.t()?);
    }
    candle_nn::Module::forward(&candle_nn::Linear::new(w.clone(), None), x)
}

/// A projection with an optional bias that runs on the accelerator when [`matmul`] would.
/// Otherwise it is exactly `candle_nn::Linear`.
#[derive(Debug, Clone)]
pub struct Linear {
    inner: candle_nn::Linear,
    op: Op,
}

impl Linear {
    pub fn new(inner: candle_nn::Linear, op: Op) -> Self {
        Self { inner, op }
    }

    pub fn weight(&self) -> &Tensor {
        self.inner.weight()
    }

    pub fn bias(&self) -> Option<&Tensor> {
        self.inner.bias()
    }

    pub fn op(&self) -> Op {
        self.op
    }
}

impl candle_nn::Module for Linear {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if !(x.dtype() == self.weight().dtype() && wants(self.op, x)) {
            return self.inner.forward(x);
        }
        let y = linear(self.op, x, self.weight())?;
        match self.bias() {
            Some(b) => y.broadcast_add(b),
            None => Ok(y),
        }
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
pub mod metal;

pub mod bench;
