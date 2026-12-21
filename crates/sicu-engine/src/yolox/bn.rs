//! Affine batch normalization. The saved statistics have one entry per channel.
use candle_core::{CpuStorage, CustomOp3, Layout, Result, Shape, Tensor};

pub(super) struct BatchNorm {
    pub mean: Tensor,
    pub inv: Tensor,
    pub per_sample: bool,
}

impl CustomOp3 for BatchNorm {
    fn name(&self) -> &'static str {
        "yolox-batch-norm"
    }

    fn cpu_fwd(
        &self,
        x: &CpuStorage,
        l: &Layout,
        w: &CpuStorage,
        lw: &Layout,
        b: &CpuStorage,
        lb: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        let mean = self.mean.flatten_all()?.to_vec1::<f32>()?;
        let inv = self.inv.flatten_all()?.to_vec1::<f32>()?;
        let stat_planes = mean.len();
        let x = &x.as_slice::<f32>()?[l.start_offset()..][..l.shape().elem_count()];
        let w = &w.as_slice::<f32>()?[lw.start_offset()..];
        let b = &b.as_slice::<f32>()?[lb.start_offset()..];
        let (_, c, h, width) = l.shape().dims4()?;
        let mut out = Vec::with_capacity(x.len());
        for (plane, values) in x.chunks_exact(h * width).enumerate() {
            let k = plane % c;
            let s = plane % stat_planes;
            out.extend(values.iter().map(|v| (v - mean[s]) * inv[s] * w[k] + b[k]));
        }
        Ok((CpuStorage::F32(out), l.shape().clone()))
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    fn metal_fwd(
        &self,
        x: &candle_core::MetalStorage,
        l: &Layout,
        w: &candle_core::MetalStorage,
        lw: &Layout,
        b: &candle_core::MetalStorage,
        lb: &Layout,
    ) -> Result<(candle_core::MetalStorage, Shape)> {
        use candle_core::{backend::BackendStorage, DType, Storage};
        use candle_metal_kernels::metal::ComputePipeline;
        use objc2_metal::MTLSize;
        use std::{
            collections::HashMap,
            sync::{Mutex, OnceLock},
        };
        static CACHE: OnceLock<Mutex<HashMap<u64, ComputePipeline>>> = OnceLock::new();
        let device = x.device();
        let mut cache = CACHE.get_or_init(Default::default).lock().unwrap();
        let key = device.device().registry_id();
        let pipeline = match cache.entry(key) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => {
                let err =
                    |e| candle_core::Error::Msg(format!("BatchNorm Metal compilation: {e:?}"));
                let lib = device
                    .device()
                    .new_library_with_source(include_str!("bn.metal"), None)
                    .map_err(err)?;
                let f = lib.get_function("batch_norm", None).map_err(err)?;
                e.insert(
                    device
                        .device()
                        .new_compute_pipeline_state_with_function(&f)
                        .map_err(err)?,
                )
            }
        };
        let len = l.shape().elem_count();
        let (_, c, h, width) = l.shape().dims4()?;
        let out = device.new_buffer(len, DType::F32, "batch-norm")?;
        let (ms, ml) = self.mean.storage_and_layout();
        let (vs, vl) = self.inv.storage_and_layout();
        let (Storage::Metal(m), Storage::Metal(v)) = (&*ms, &*vs) else {
            candle_core::bail!("BatchNorm statistics device mismatch")
        };
        let guard = device.command_encoder()?;
        let enc = guard.as_ref();
        enc.set_compute_pipeline_state(pipeline);
        for (i, (storage, layout)) in [(x, l), (w, lw), (b, lb), (m, ml), (v, vl)]
            .into_iter()
            .enumerate()
        {
            enc.set_input_buffer(i, Some(storage.buffer()), layout.start_offset() * 4);
        }
        enc.set_output_buffer(5, Some(&out), 0);
        enc.set_bytes(6, &(c as u32));
        enc.set_bytes(7, &((h * width) as u32));
        enc.set_bytes(8, &(self.mean.elem_count() as u32));
        let size = |width| MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        enc.dispatch_threads(
            size(len),
            size(
                len.min(pipeline.max_total_threads_per_threadgroup())
                    .min(256),
            ),
        );
        Ok((
            candle_core::MetalStorage::new(out, device.clone(), len, DType::F32),
            l.shape().clone(),
        ))
    }

    fn bwd(
        &self,
        x: &Tensor,
        w: &Tensor,
        b: &Tensor,
        _: &Tensor,
        g: &Tensor,
    ) -> Result<(Option<Tensor>, Option<Tensor>, Option<Tensor>)> {
        let normalized = x.broadcast_sub(&self.mean)?.broadcast_mul(&self.inv)?;
        if self.per_sample {
            let dw_plane = (g * &normalized)?.sum_keepdim((2, 3))?;
            let db_plane = g.sum_keepdim((2, 3))?;
            let count = (x.dim(2)? * x.dim(3)?) as f64;
            let centered = g.broadcast_sub(&(&db_plane / count)?)?;
            let dx = (centered - normalized.broadcast_mul(&(&dw_plane / count)?)?)?
                .broadcast_mul(&self.inv.broadcast_mul(&w.reshape((1, (), 1, 1))?)?)?;
            let dw = dw_plane.sum_keepdim(0)?;
            let db = db_plane.sum_keepdim(0)?;
            Ok((
                Some(dx),
                Some(dw.reshape(w.shape())?),
                Some(db.reshape(b.shape())?),
            ))
        } else {
            let axes = (0, 2, 3);
            let dw = (g * &normalized)?.sum_keepdim(axes)?;
            let db = g.sum_keepdim(axes)?;
            let count = (x.elem_count() / x.dim(1)?) as f64;
            let centered = g.broadcast_sub(&(&db / count)?)?;
            let dx = (centered - normalized.broadcast_mul(&(&dw / count)?)?)?
                .broadcast_mul(&(&self.inv * w.reshape((1, (), 1, 1))?)?)?;
            Ok((
                Some(dx),
                Some(dw.reshape(w.shape())?),
                Some(db.reshape(b.shape())?),
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{Device, Var};

    fn check(device: Device) -> Result<()> {
        let data = vec![-1., 0.2, 1.3, -2., 0.4, 1.1, 2.5, 0.3f32];
        let weights = vec![1.4, -0.7];
        let bias = vec![0.2, -0.3];
        let upstream = Tensor::from_slice(
            &[0.3, -1., 0.5, 1.3, -0.6, 0.2, 0.9, -0.1f32],
            (2, 2, 1, 2),
            &device,
        )?;
        let run =
            |data: &[f32], weights: &[f32], bias: &[f32], fused: bool, per_sample: bool| -> Result<_> {
                let x = Var::from_slice(data, (2, 2, 1, 2), &device)?;
                let w = Var::from_slice(weights, 2, &device)?;
                let b = Var::from_slice(bias, 2, &device)?;
                let mean = if per_sample {
                    x.mean_keepdim((2, 3))?
                } else {
                    x.mean_keepdim((0, 2, 3))?
                };
                let centered = x.broadcast_sub(&mean)?;
                let var = if per_sample {
                    centered.sqr()?.mean_keepdim((2, 3))?
                } else {
                    centered.sqr()?.mean_keepdim((0, 2, 3))?
                };
                let inv = (var + 0.001)?.sqrt()?.recip()?;
                let y = if fused {
                    x.apply_op3(
                        &w,
                        &b,
                        BatchNorm {
                            mean: mean.detach(),
                            inv: inv.detach(),
                            per_sample,
                        },
                    )?
                } else {
                    centered
                        .broadcast_mul(&inv)?
                        .broadcast_mul(&w.reshape((1, 2, 1, 1))?)?
                        .broadcast_add(&b.reshape((1, 2, 1, 1))?)?
                };
                let loss = (&y * &upstream)?.sum_all()?;
                Ok((y, loss, [x, w, b]))
            };
        for per_sample in [false, true] {
            let (y, loss, vars) = run(&data, &weights, &bias, true, per_sample)?;
            let (reference, rloss, rvars) = run(&data, &weights, &bias, false, per_sample)?;
            let max_diff = |a: &Tensor, b: &Tensor| {
                (a - b)?.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()
            };
            assert!(max_diff(&y, &reference)? < 1e-5);
            let grads = loss.backward()?;
            let rgrads = rloss.backward()?;
            for j in 0..3 {
                let grad = grads.get(&vars[j]).unwrap();
                assert!(max_diff(grad, rgrads.get(&rvars[j]).unwrap())? < 1e-5);
                for (i, g) in grad
                    .flatten_all()?
                    .to_vec1::<f32>()?
                    .into_iter()
                    .enumerate()
                {
                    let eval = |delta| {
                        let mut args = [data.clone(), weights.clone(), bias.clone()];
                        args[j][i] += delta;
                        run(&args[0], &args[1], &args[2], false, per_sample)?
                            .1
                            .to_scalar::<f32>()
                    };
                    let numerical = (eval(0.002)? - eval(-0.002)?) / 0.004;
                    assert!(
                        (g - numerical).abs() < 3e-4,
                        "per_sample={per_sample} {j}:{i} {g} vs {numerical}"
                    );
                }
            }
        }
        Ok(())
    }
    #[test]
    fn yolox_batch_norm_cpu() -> Result<()> {
        check(Device::Cpu)
    }
    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn yolox_batch_norm_metal() -> Result<()> {
        check(Device::new_metal(0)?)
    }
}
