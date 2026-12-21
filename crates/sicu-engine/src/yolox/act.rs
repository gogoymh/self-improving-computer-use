//! Fused Squared ReLU (`f(x) = max(x, 0)^2`) with single-buffer forward and backward kernels.
//!
//! Candle's `x.relu()?.sqr()?` stores both `relu(x)` and `relu(x)^2` in the autograd graph,
//! increasing N=8 YOLOX-S forward memory by ~0.89 GiB over unary `silu`, while `silu`'s backward
//! creates multiple temporary buffers for `exp` and `recip`. Implementing Squared ReLU as a
//! `CustomOp1` + `CustomOp2` pair keeps only `x` in the forward graph and computes
//! `dx = x > 0 ? 2 * x * grad : 0` in one kernel without intermediate buffers.

use candle_core::backend::BackendStorage;
use candle_core::{CpuStorage, CustomOp1, CustomOp2, Layout, Result, Shape, Tensor};
use half::{bf16, f16};
use rayon::prelude::*;
use std::sync::{Arc, OnceLock};

const PARALLEL_THRESHOLD: usize = 16_384;
const UI_V2_ACTIVATION_CAP: f32 = 8.0;

/// Compute `max(x, 0)^2` with a fused forward/backward custom op on CPU and Metal,
/// falling back to `x.relu()?.sqr()` on other backends (such as CUDA).
pub fn squared_relu(x: &Tensor) -> Result<Tensor> {
    if supports_fused_device(x.device()) {
        let x = x.contiguous()?;
        x.apply_op1_arc(fwd_op())
    } else {
        x.relu()?.sqr()
    }
}

/// Compute `clamp(x, 0, 8)^2` in a single buffer for `yolox_s_ui_v2` so training and
/// inference share the exact same outlier bound without allocating clamp intermediates.
pub fn squared_relu_bounded(x: &Tensor) -> Result<Tensor> {
    if supports_fused_device(x.device()) {
        let x = x.contiguous()?;
        x.apply_op1_arc(bounded_fwd_op())
    } else {
        x.clamp(0.0, f64::from(UI_V2_ACTIVATION_CAP))?.sqr()
    }
}

fn supports_fused_device(device: &candle_core::Device) -> bool {
    if device.is_cpu() {
        return true;
    }
    #[cfg(all(feature = "metal", target_os = "macos"))]
    if device.is_metal() {
        return true;
    }
    false
}

fn fwd_op() -> Arc<Box<dyn CustomOp1 + Send + Sync>> {
    static OP: OnceLock<Arc<Box<dyn CustomOp1 + Send + Sync>>> = OnceLock::new();
    OP.get_or_init(|| Arc::new(Box::new(SquaredReluFwd(None))))
        .clone()
}

fn bounded_fwd_op() -> Arc<Box<dyn CustomOp1 + Send + Sync>> {
    static OP: OnceLock<Arc<Box<dyn CustomOp1 + Send + Sync>>> = OnceLock::new();
    OP.get_or_init(|| Arc::new(Box::new(SquaredReluFwd(Some(UI_V2_ACTIVATION_CAP)))))
        .clone()
}

#[inline(always)]
fn fwd_f32(x: f32, cap: Option<f32>) -> f32 {
    if x.is_nan() {
        f32::NAN
    } else if x > 0.0 {
        let v = match cap {
            Some(c) => x.min(c),
            None => x,
        };
        v * v
    } else {
        0.0
    }
}

#[inline(always)]
fn fwd_f64(x: f64, cap: Option<f32>) -> f64 {
    if x.is_nan() {
        f64::NAN
    } else if x > 0.0 {
        let v = match cap {
            Some(c) => x.min(f64::from(c)),
            None => x,
        };
        v * v
    } else {
        0.0
    }
}

#[inline(always)]
fn bwd_f32(x: f32, g: f32, cap: Option<f32>) -> f32 {
    if x.is_nan() || g.is_nan() {
        f32::NAN
    } else if x > 0.0 && cap.is_none_or(|c| x < c) {
        2.0 * x * g
    } else {
        0.0
    }
}

#[inline(always)]
fn bwd_f64(x: f64, g: f64, cap: Option<f32>) -> f64 {
    if x.is_nan() || g.is_nan() {
        f64::NAN
    } else if x > 0.0 && cap.is_none_or(|c| x < f64::from(c)) {
        2.0 * x * g
    } else {
        0.0
    }
}

fn map_unary<T, F>(src: &[T], f: F) -> Vec<T>
where
    T: Copy + Send + Sync,
    F: Fn(T) -> T + Sync,
{
    if src.len() >= PARALLEL_THRESHOLD {
        src.par_iter().map(|&x| f(x)).collect()
    } else {
        src.iter().map(|&x| f(x)).collect()
    }
}

fn map_binary<T, F>(xs: &[T], gs: &[T], f: F) -> Vec<T>
where
    T: Copy + Send + Sync,
    F: Fn(T, T) -> T + Sync,
{
    if xs.len() >= PARALLEL_THRESHOLD {
        xs.par_iter()
            .zip(gs.par_iter())
            .map(|(&x, &g)| f(x, g))
            .collect()
    } else {
        xs.iter().zip(gs.iter()).map(|(&x, &g)| f(x, g)).collect()
    }
}

struct SquaredReluFwd(Option<f32>);

impl CustomOp1 for SquaredReluFwd {
    fn name(&self) -> &'static str {
        if self.0.is_some() {
            "squared-relu-bounded"
        } else {
            "squared-relu"
        }
    }

    fn cpu_fwd(&self, storage: &CpuStorage, layout: &Layout) -> Result<(CpuStorage, Shape)> {
        if !layout.is_contiguous() {
            candle_core::bail!("squared-relu: input must be contiguous");
        }
        let start = layout.start_offset();
        let len = layout.shape().elem_count();
        let end = start + len;
        let cap = self.0;
        let out = match storage {
            CpuStorage::F32(v) => CpuStorage::F32(map_unary(&v[start..end], |x| fwd_f32(x, cap))),
            CpuStorage::F64(v) => CpuStorage::F64(map_unary(&v[start..end], |x| fwd_f64(x, cap))),
            CpuStorage::F16(v) => CpuStorage::F16(map_unary(&v[start..end], |x| {
                f16::from_f32(fwd_f32(x.to_f32(), cap))
            })),
            CpuStorage::BF16(v) => CpuStorage::BF16(map_unary(&v[start..end], |x| {
                bf16::from_f32(fwd_f32(x.to_f32(), cap))
            })),
            _ => candle_core::bail!("squared-relu: unsupported dtype {:?}", storage.dtype()),
        };
        Ok((out, layout.shape().clone()))
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    fn metal_fwd(
        &self,
        storage: &candle_core::MetalStorage,
        layout: &Layout,
    ) -> Result<(candle_core::MetalStorage, Shape)> {
        metal::forward(storage, layout, self.0)
    }

    fn bwd(&self, arg: &Tensor, _res: &Tensor, grad_res: &Tensor) -> Result<Option<Tensor>> {
        let arg = arg.contiguous()?;
        let grad = grad_res.contiguous()?;
        Ok(Some(arg.apply_op2_no_bwd(&grad, &SquaredReluBwd(self.0))?))
    }
}

struct SquaredReluBwd(Option<f32>);

impl CustomOp2 for SquaredReluBwd {
    fn name(&self) -> &'static str {
        if self.0.is_some() {
            "squared-relu-bounded-bwd"
        } else {
            "squared-relu-bwd"
        }
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        if !l1.is_contiguous() || !l2.is_contiguous() {
            candle_core::bail!("squared-relu-bwd: inputs must be contiguous");
        }
        if l1.dims() != l2.dims() {
            candle_core::bail!(
                "squared-relu-bwd: shape mismatch {:?} vs {:?}",
                l1.dims(),
                l2.dims()
            );
        }
        let len = l1.shape().elem_count();
        let (o1, o2) = (l1.start_offset(), l2.start_offset());
        let cap = self.0;
        let out = match (s1, s2) {
            (CpuStorage::F32(x), CpuStorage::F32(g)) => CpuStorage::F32(map_binary(
                &x[o1..o1 + len],
                &g[o2..o2 + len],
                |xv, gv| bwd_f32(xv, gv, cap),
            )),
            (CpuStorage::F64(x), CpuStorage::F64(g)) => CpuStorage::F64(map_binary(
                &x[o1..o1 + len],
                &g[o2..o2 + len],
                |xv, gv| bwd_f64(xv, gv, cap),
            )),
            (CpuStorage::F16(x), CpuStorage::F16(g)) => {
                CpuStorage::F16(map_binary(&x[o1..o1 + len], &g[o2..o2 + len], |xv, gv| {
                    f16::from_f32(bwd_f32(xv.to_f32(), gv.to_f32(), cap))
                }))
            }
            (CpuStorage::BF16(x), CpuStorage::BF16(g)) => {
                CpuStorage::BF16(map_binary(&x[o1..o1 + len], &g[o2..o2 + len], |xv, gv| {
                    bf16::from_f32(bwd_f32(xv.to_f32(), gv.to_f32(), cap))
                }))
            }
            _ => candle_core::bail!(
                "squared-relu-bwd: unsupported or mismatched dtypes {:?} and {:?}",
                s1.dtype(),
                s2.dtype()
            ),
        };
        Ok((out, l1.shape().clone()))
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    fn metal_fwd(
        &self,
        s1: &candle_core::MetalStorage,
        l1: &Layout,
        s2: &candle_core::MetalStorage,
        l2: &Layout,
    ) -> Result<(candle_core::MetalStorage, Shape)> {
        metal::backward(s1, l1, s2, l2, self.0)
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
mod metal {
    use candle_core::backend::BackendStorage;
    use candle_core::{DType, Layout, MetalDevice, MetalStorage, Result, Shape};
    use candle_metal_kernels::metal::{ComputeCommandEncoder, ComputePipeline};
    use objc2_metal::MTLSize;
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, OnceLock};

    const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

inline bool is_nan_bits(float v) {
    return (as_type<uint>(v) & 0x7fffffffu) > 0x7f800000u;
}

kernel void squared_relu_fwd(
    device const T* x [[buffer(0)]],
    device T* y [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    constant uint& has_cap [[buffer(3)]],
    constant float& cap [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= n) return;
    const float v = float(x[gid]);
    const float c = (has_cap != 0u && v > cap) ? cap : v;
    const float out = is_nan_bits(v) ? as_type<float>(0x7fc00000u) : (v > 0.0f ? c * c : 0.0f);
    y[gid] = T(out);
}

kernel void squared_relu_bwd(
    device const T* x [[buffer(0)]],
    device const T* g [[buffer(1)]],
    device T* dx [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    constant uint& has_cap [[buffer(4)]],
    constant float& cap [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= n) return;
    const float xv = float(x[gid]);
    const float gv = float(g[gid]);
    const bool active = xv > 0.0f && (has_cap == 0u || xv < cap);
    const float out = (is_nan_bits(xv) || is_nan_bits(gv))
        ? as_type<float>(0x7fc00000u)
        : (active ? 2.0f * xv * gv : 0.0f);
    dx[gid] = T(out);
}
"#;

    struct Kernels {
        forward: ComputePipeline,
        backward: ComputePipeline,
    }

    type Key = (u64, DType);

    fn elem_name(dtype: DType) -> Result<&'static str> {
        match dtype {
            DType::F32 => Ok("float"),
            DType::F16 => Ok("half"),
            DType::BF16 => Ok("bfloat"),
            _ => candle_core::bail!("squared-relu: unsupported Metal dtype {dtype:?}"),
        }
    }

    fn kernels(device: &MetalDevice, dtype: DType) -> Result<Arc<Kernels>> {
        static CACHE: OnceLock<Mutex<HashMap<Key, Arc<Kernels>>>> = OnceLock::new();
        let key = (device.device().registry_id(), dtype);
        let cache = CACHE.get_or_init(Default::default);
        if let Some(k) = cache.lock().unwrap().get(&key) {
            return Ok(k.clone());
        }
        let elem = elem_name(dtype)?;
        let source = format!("#define T {elem}\n{SOURCE}");
        let err = |e: String| candle_core::Error::Metal(e.into());
        let library = device
            .device()
            .new_library_with_source(&source, None)
            .map_err(|e| err(format!("squared-relu kernels ({dtype:?}): {e:?}")))?;
        let pipeline = |name: &str| -> Result<ComputePipeline> {
            let function = library
                .get_function(name, None)
                .map_err(|e| err(format!("squared-relu kernel {name}: {e:?}")))?;
            device
                .device()
                .new_compute_pipeline_state_with_function(&function)
                .map_err(|e| err(format!("squared-relu pipeline {name}: {e:?}")))
        };
        let compiled = Arc::new(Kernels {
            forward: pipeline("squared_relu_fwd")?,
            backward: pipeline("squared_relu_bwd")?,
        });
        cache.lock().unwrap().insert(key, compiled.clone());
        Ok(compiled)
    }

    fn check_len(len: usize) -> Result<u32> {
        u32::try_from(len).map_err(|_| {
            candle_core::Error::Msg(format!(
                "squared-relu: tensor length {len} exceeds u32::MAX"
            ))
        })
    }

    pub(super) fn forward(
        src: &MetalStorage,
        layout: &Layout,
        cap: Option<f32>,
    ) -> Result<(MetalStorage, Shape)> {
        if !layout.is_contiguous() {
            candle_core::bail!("squared-relu: Metal input must be contiguous");
        }
        let dtype = src.dtype();
        let device = src.device();
        let k = kernels(device, dtype)?;
        let len = layout.shape().elem_count();
        let n = check_len(len)?;
        let has_cap = u32::from(cap.is_some());
        let cap_val = cap.unwrap_or(0.0);
        let out = device.new_buffer(len.max(1), dtype, "squared-relu-fwd")?;
        if len > 0 {
            let elem_bytes = dtype.size_in_bytes();
            let guard = device.command_encoder()?;
            let enc: &ComputeCommandEncoder = guard.as_ref();
            enc.set_label("squared-relu-fwd");
            enc.set_compute_pipeline_state(&k.forward);
            enc.set_input_buffer(0, Some(src.buffer()), layout.start_offset() * elem_bytes);
            enc.set_output_buffer(1, Some(&out), 0);
            enc.set_bytes(2, &n);
            enc.set_bytes(3, &has_cap);
            enc.set_bytes(4, &cap_val);
            let group = k
                .forward
                .max_total_threads_per_threadgroup()
                .min(256)
                .min(len);
            enc.dispatch_threads(
                MTLSize {
                    width: len,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: group,
                    height: 1,
                    depth: 1,
                },
            );
        }
        Ok((
            MetalStorage::new(out, device.clone(), len, dtype),
            layout.shape().clone(),
        ))
    }

    pub(super) fn backward(
        x: &MetalStorage,
        lx: &Layout,
        g: &MetalStorage,
        lg: &Layout,
        cap: Option<f32>,
    ) -> Result<(MetalStorage, Shape)> {
        if !lx.is_contiguous() || !lg.is_contiguous() {
            candle_core::bail!("squared-relu-bwd: Metal inputs must be contiguous");
        }
        if lx.dims() != lg.dims() {
            candle_core::bail!(
                "squared-relu-bwd: Metal shape mismatch {:?} vs {:?}",
                lx.dims(),
                lg.dims()
            );
        }
        let dtype = x.dtype();
        if dtype != g.dtype() {
            candle_core::bail!(
                "squared-relu-bwd: Metal dtype mismatch {:?} vs {:?}",
                dtype,
                g.dtype()
            );
        }
        let device = x.device();
        let k = kernels(device, dtype)?;
        let len = lx.shape().elem_count();
        let n = check_len(len)?;
        let has_cap = u32::from(cap.is_some());
        let cap_val = cap.unwrap_or(0.0);
        let out = device.new_buffer(len.max(1), dtype, "squared-relu-bwd")?;
        if len > 0 {
            let elem_bytes = dtype.size_in_bytes();
            let guard = device.command_encoder()?;
            let enc: &ComputeCommandEncoder = guard.as_ref();
            enc.set_label("squared-relu-bwd");
            enc.set_compute_pipeline_state(&k.backward);
            enc.set_input_buffer(0, Some(x.buffer()), lx.start_offset() * elem_bytes);
            enc.set_input_buffer(1, Some(g.buffer()), lg.start_offset() * elem_bytes);
            enc.set_output_buffer(2, Some(&out), 0);
            enc.set_bytes(3, &n);
            enc.set_bytes(4, &has_cap);
            enc.set_bytes(5, &cap_val);
            let group = k
                .backward
                .max_total_threads_per_threadgroup()
                .min(256)
                .min(len);
            enc.dispatch_threads(
                MTLSize {
                    width: len,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: group,
                    height: 1,
                    depth: 1,
                },
            );
        }
        Ok((
            MetalStorage::new(out, device.clone(), len, dtype),
            lx.shape().clone(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::squared_relu;
    use candle_core::{DType, Device, Tensor, Var};

    fn test_devices() -> Vec<Device> {
        #[allow(unused_mut)]
        let mut devices = vec![Device::Cpu];
        #[cfg(all(feature = "metal", target_os = "macos"))]
        {
            devices.push(
                Device::new_metal(0)
                    .expect("Metal device required when feature `metal` is enabled"),
            );
        }
        devices
    }

    #[test]
    fn forward_and_analytical_backward_match_boundary_literals() -> anyhow::Result<()> {
        let inputs = [-3.5f32, -1e-4, -0.0, 0.0, 0.5, 2.0, 4.5];
        let upstream = [1.5f32, -2.0, 3.0, 4.0, 2.0, -1.5, 0.5];
        let expected_fwd = [0.0f32, 0.0, 0.0, 0.0, 0.25, 4.0, 20.25];
        let expected_bwd = [0.0f32, 0.0, 0.0, 0.0, 2.0, -6.0, 4.5];

        for dev in test_devices() {
            let x = Var::from_slice(&inputs, inputs.len(), &dev)?;
            let w = Tensor::from_slice(&upstream, upstream.len(), &dev)?;
            let y = squared_relu(x.as_tensor())?;
            let got_fwd = y.to_vec1::<f32>()?;
            for (got, want) in got_fwd.iter().zip(&expected_fwd) {
                assert!(
                    (got - want).abs() <= 1e-6,
                    "fwd mismatch on {dev:?}: got {got}, want {want}"
                );
                if *want == 0.0 {
                    assert!(!got.is_sign_negative(), "unexpected -0.0 on {dev:?}");
                }
            }
            let loss = (&y * &w)?.sum_all()?;
            let grads = loss.backward()?;
            let dx = grads
                .get(x.as_tensor())
                .expect("missing input gradient")
                .to_vec1::<f32>()?;
            for (got, want) in dx.iter().zip(&expected_bwd) {
                assert!(
                    (got - want).abs() <= 1e-6,
                    "bwd mismatch on {dev:?}: got {got}, want {want}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn backward_matches_central_finite_difference_on_4d_batch() -> anyhow::Result<()> {
        let shape = (2, 3, 4, 5);
        let n = 2 * 3 * 4 * 5;
        let xs: Vec<f32> = (0..n)
            .map(|i| {
                let raw = ((i as i32 * 17) % 41 - 20) as f32 * 0.13;
                if raw.abs() < 0.05 {
                    0.25
                } else {
                    raw
                }
            })
            .collect();
        let ws: Vec<f32> = (0..n)
            .map(|i| ((i as i32 * 11) % 19 - 9) as f32 * 0.17)
            .collect();

        let eps = 1e-3f64;
        let eval_loss_f64 = |vals: &[f64]| -> f64 {
            vals.iter()
                .zip(&ws)
                .map(|(&v, &w)| {
                    let y = if v > 0.0 { v * v } else { 0.0 };
                    y * (w as f64)
                })
                .sum()
        };
        let mut numeric = vec![0.0f32; n];
        let base_f64: Vec<f64> = xs.iter().map(|&v| v as f64).collect();
        for i in 0..n {
            let mut plus = base_f64.clone();
            let mut minus = base_f64.clone();
            plus[i] += eps;
            minus[i] -= eps;
            numeric[i] = ((eval_loss_f64(&plus) - eval_loss_f64(&minus)) / (2.0 * eps)) as f32;
        }

        for dev in test_devices() {
            let x = Var::from_slice(&xs, shape, &dev)?;
            let w = Tensor::from_slice(&ws, shape, &dev)?;
            let y = squared_relu(x.as_tensor())?;
            assert_eq!(y.dims(), &[2, 3, 4, 5]);
            let grads = (&y * &w)?.sum_all()?.backward()?;
            let dx = grads
                .get(x.as_tensor())
                .expect("missing 4D gradient")
                .flatten_all()?
                .to_vec1::<f32>()?;
            for (i, (&got, &want)) in dx.iter().zip(&numeric).enumerate() {
                assert!(
                    (got - want).abs() < 1e-3,
                    "finite-diff mismatch at {i} on {dev:?}: got {got}, want {want}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn handles_non_contiguous_views_and_nonzero_offsets() -> anyhow::Result<()> {
        let n = 2 * 4 * 5 * 3;
        let data: Vec<f32> = (0..n).map(|i| (i as f32 - 55.0) * 0.07).collect();
        let weight_data: Vec<f32> = (0..n)
            .map(|i| ((i as i32 * 7) % 13 - 6) as f32 * 0.2)
            .collect();

        for dev in test_devices() {
            let base = Var::from_slice(&data, (2, 4, 5, 3), &dev)?;
            let view = base.as_tensor().permute((0, 3, 1, 2))?.narrow(2, 1, 2)?;
            assert!(!view.is_contiguous());

            let w_view = Tensor::from_slice(&weight_data, (2, 4, 5, 3), &dev)?
                .permute((0, 3, 1, 2))?
                .narrow(2, 1, 2)?;
            assert!(!w_view.is_contiguous());

            let out = squared_relu(&view)?;
            let view_vals = view.contiguous()?.flatten_all()?.to_vec1::<f32>()?;
            let out_vals = out.flatten_all()?.to_vec1::<f32>()?;
            for (&x, &y) in view_vals.iter().zip(&out_vals) {
                let want = if x > 0.0 { x * x } else { 0.0 };
                assert!(
                    (y - want).abs() < 1e-5,
                    "non-contiguous fwd mismatch on {dev:?}"
                );
            }

            let grads = (&out * &w_view)?.sum_all()?.backward()?;
            let got_grad = grads
                .get(base.as_tensor())
                .expect("missing base grad")
                .flatten_all()?
                .to_vec1::<f32>()?;

            // Compare against an independent contiguous reference built from standard arithmetic
            // away from custom non-contiguous view handling.
            let ref_base = Var::from_slice(&data, (2, 4, 5, 3), &Device::Cpu)?;
            let ref_view = ref_base
                .as_tensor()
                .permute((0, 3, 1, 2))?
                .narrow(2, 1, 2)?
                .contiguous()?;
            let ref_w = Tensor::from_slice(&weight_data, (2, 4, 5, 3), &Device::Cpu)?
                .permute((0, 3, 1, 2))?
                .narrow(2, 1, 2)?
                .contiguous()?;
            let ref_out = ref_view.relu()?.sqr()?;
            let ref_grads = (&ref_out * &ref_w)?.sum_all()?.backward()?;
            let want_grad = ref_grads
                .get(ref_base.as_tensor())
                .expect("missing ref grad")
                .flatten_all()?
                .to_vec1::<f32>()?;

            for (idx, (&g, &w)) in got_grad.iter().zip(&want_grad).enumerate() {
                assert!(
                    (g - w).abs() < 1e-5,
                    "non-contiguous grad mismatch at {idx} on {dev:?}: {g} vs {w}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn propagates_nan_inf_and_validates_dtypes() -> anyhow::Result<()> {
        let special = [f32::NAN, f32::NEG_INFINITY, f32::INFINITY, -2.0, 3.0];
        for dev in test_devices() {
            let x = Var::from_slice(&special, special.len(), &dev)?;
            let y = squared_relu(x.as_tensor())?;
            let yf = y.to_vec1::<f32>()?;
            assert!(yf[0].is_nan(), "NaN must propagate in forward on {dev:?}");
            assert_eq!(yf[1], 0.0, "-Inf must clamp to 0 on {dev:?}");
            assert!(
                yf[2].is_infinite() && yf[2].is_sign_positive(),
                "+Inf must remain +Inf on {dev:?}"
            );
            assert_eq!(yf[3], 0.0);
            assert_eq!(yf[4], 9.0);

            let grads = y.sum_all()?.backward()?;
            let dxf = grads
                .get(x.as_tensor())
                .expect("missing special grad")
                .to_vec1::<f32>()?;
            assert!(dxf[0].is_nan(), "NaN input must yield NaN grad on {dev:?}");
            assert_eq!(dxf[1], 0.0, "-Inf input must yield 0 grad on {dev:?}");
            assert!(
                dxf[2].is_infinite() && dxf[2].is_sign_positive(),
                "+Inf input must yield +Inf grad on {dev:?}"
            );
            assert_eq!(dxf[3], 0.0);
            assert_eq!(dxf[4], 6.0);

            // Upstream NaN gradient must propagate even where x <= 0.
            let x2 = Var::from_slice(&[-2.0f32, 3.0], 2, &dev)?;
            let nan_w = Tensor::from_slice(&[f32::NAN, 1.0], 2, &dev)?;
            let g2 = (squared_relu(x2.as_tensor())? * nan_w)?
                .sum_all()?
                .backward()?;
            let dx2 = g2.get(x2.as_tensor()).unwrap().to_vec1::<f32>()?;
            assert!(
                dx2[0].is_nan(),
                "upstream NaN grad must not be masked at x <= 0 on {dev:?}"
            );
            assert_eq!(dx2[1], 6.0);

            for dtype in [DType::F16, DType::BF16] {
                let xh = Var::from_tensor(
                    &Tensor::from_slice(&[-2.0f32, 0.0, 1.5, 4.0], 4, &dev)?.to_dtype(dtype)?,
                )?;
                let yh = squared_relu(xh.as_tensor())?;
                assert_eq!(yh.dtype(), dtype);
                let yv = yh.to_dtype(DType::F32)?.to_vec1::<f32>()?;
                for (got, want) in yv.iter().zip([0.0f32, 0.0, 2.25, 16.0]) {
                    assert!(
                        (got - want).abs() <= 0.15,
                        "{dtype:?} fwd on {dev:?}: {got} vs {want}"
                    );
                }
                let gh = yh.sum_all()?.backward()?;
                let dxv = gh
                    .get(xh.as_tensor())
                    .unwrap()
                    .to_dtype(DType::F32)?
                    .to_vec1::<f32>()?;
                for (got, want) in dxv.iter().zip([0.0f32, 0.0, 3.0, 8.0]) {
                    assert!(
                        (got - want).abs() <= 0.15,
                        "{dtype:?} bwd on {dev:?}: {got} vs {want}"
                    );
                }
            }

            let bad = Tensor::from_slice(&[1u32, 2, 3], 3, &dev)?;
            assert!(
                squared_relu(&bad).is_err(),
                "integer tensor should fail cleanly on {dev:?}"
            );

            let xb = Var::from_slice(&[-2.0f32, 0.5, 4.0, 9.5, f32::INFINITY], 5, &dev)?;
            let yb = super::squared_relu_bounded(xb.as_tensor())?;
            assert_eq!(yb.to_vec1::<f32>()?, [0.0, 0.25, 16.0, 64.0, 64.0]);
            let gb = yb.sum_all()?.backward()?;
            assert_eq!(
                gb.get(xb.as_tensor()).unwrap().to_vec1::<f32>()?,
                [0.0, 1.0, 8.0, 0.0, 0.0]
            );
        }
        Ok(())
    }
}
