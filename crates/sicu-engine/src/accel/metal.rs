//! The Metal side of [`crate::accel`]: detection, the `matmul2d` kernel and its candle op.

use super::{AccelStatus, Op};
use candle_core::backend::BackendStorage;
use candle_core::{
    CpuStorage, CustomOp2, DType, Device, Layout, MetalDevice, MetalStorage, Result, Shape, Tensor,
    D,
};
use candle_metal_kernels::metal::{ComputeCommandEncoder, ComputePipeline};
use objc2_metal::{MTLCompileOptions, MTLDevice, MTLGPUFamily, MTLLanguageVersion, MTLSize};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

/// One kernel, specialised by defines: `ELEM` (input type), `OUT` (output type), `TA`/`TB` (whether the
/// left/right operand is stored transposed), and the output tile `BM` x `BN` computed by `SG`
/// SIMD groups. Accumulation is F32 in the cooperative destination tensor.
const SOURCE: &str = r#"
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct Params {
    int m; int n; int k;
    int lda; int ldb;
    uint batch_a; uint batch_b;
};

using Ext = dextents<int32_t, 2>;
using Tens = tensor<device ELEM, Ext, tensor_inline>;
using MatMul = matmul2d<matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), TA, TB, false),
                        execution_simdgroups<SG>>;

template <typename L, typename R>
static void tile_product(thread L& ta, thread R& tb, device OUT* c, constant Params& p, int row0, int col0) {
    MatMul op;
    auto acc = op.template get_destination_cooperative_tensor<L, R, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }
    op.run(ta, tb, acc);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            const int r = row0 + idx[1], col = col0 + idx[0];
            if (r < p.m && col < p.n) c[r * p.n + col] = OUT(acc[i]);
        }
    }
}

kernel void accel_matmul(
    device ELEM* a [[buffer(0)]],
    device ELEM* b [[buffer(1)]],
    device OUT* c [[buffer(2)]],
    constant Params& p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]]) {
    a += ulong(tg.z) * p.batch_a;
    b += ulong(tg.z) * p.batch_b;
    c += ulong(tg.z) * ulong(p.m) * ulong(p.n);
    const int row0 = int(tg.y) * BM, col0 = int(tg.x) * BN;
    // Tensor extents are innermost first: a row-major M x K matrix has extents (K, M).
#if TA
    Tens A(a, Ext(p.m, p.k), array<int, 2>{1, p.lda});
#else
    Tens A(a, Ext(p.k, p.m), array<int, 2>{1, p.lda});
#endif
#if TB
    Tens B(b, Ext(p.k, p.n), array<int, 2>{1, p.ldb});
#else
    Tens B(b, Ext(p.n, p.k), array<int, 2>{1, p.ldb});
#endif
    if (row0 + BM <= p.m && col0 + BN <= p.n) {
        // A whole tile: static extents, so the product needs no bounds checks in M and N.
#if TA
        auto ta = A.template slice<BM, dynamic_extent>(row0, 0);
#else
        auto ta = A.template slice<dynamic_extent, BM>(0, row0);
#endif
#if TB
        auto tb = B.template slice<dynamic_extent, BN>(0, col0);
#else
        auto tb = B.template slice<BN, dynamic_extent>(col0, 0);
#endif
        tile_product(ta, tb, c, p, row0, col0);
    } else {
#if TA
        auto ta = A.slice(row0, 0);
#else
        auto ta = A.slice(0, row0);
#endif
#if TB
        auto tb = B.slice(0, col0);
#else
        auto tb = B.slice(col0, 0);
#endif
        tile_product(ta, tb, c, p, row0, col0);
    }
}
"#;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Params {
    m: i32,
    n: i32,
    k: i32,
    lda: i32,
    ldb: i32,
    batch_a: u32,
    batch_b: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Tile {
    bm: usize,
    bn: usize,
    simdgroups: usize,
}

const TILE: Tile = Tile {
    bm: 128,
    bn: 64,
    simdgroups: 4,
};

type Key = (u64, DType, DType, bool, bool, Tile);

fn elem_name(dtype: DType) -> Option<&'static str> {
    match dtype {
        DType::BF16 => Some("bfloat"),
        DType::F16 => Some("half"),
        DType::F32 => Some("float"),
        _ => None,
    }
}

pub(super) fn supports_dtype(dtype: DType) -> bool {
    elem_name(dtype).is_some()
}

fn compile_options() -> objc2::rc::Retained<MTLCompileOptions> {
    let options = MTLCompileOptions::new();
    options.setLanguageVersion(MTLLanguageVersion::Version4_0);
    options
}

fn pipeline(
    device: &MetalDevice,
    dtype: DType,
    out_dtype: DType,
    ta: bool,
    tb: bool,
    tile: Tile,
) -> Result<ComputePipeline> {
    static CACHE: OnceLock<Mutex<HashMap<Key, ComputePipeline>>> = OnceLock::new();
    let key = (
        device.device().registry_id(),
        dtype,
        out_dtype,
        ta,
        tb,
        tile,
    );
    let cache = CACHE.get_or_init(Default::default);
    if let Some(p) = cache.lock().unwrap().get(&key) {
        return Ok(p.clone());
    }
    let elem = elem_name(dtype)
        .ok_or_else(|| candle_core::Error::Msg(format!("accel matmul: no kernel for {dtype:?}")))?;
    let out = elem_name(out_dtype).ok_or_else(|| {
        candle_core::Error::Msg(format!("accel matmul: no kernel for {out_dtype:?}"))
    })?;
    let source = format!(
        "#define ELEM {elem}\n#define OUT {out}\n#define TA {}\n#define TB {}\n#define BM {}\n#define BN {}\n#define SG {}\n{SOURCE}",
        u8::from(ta),
        u8::from(tb),
        tile.bm,
        tile.bn,
        tile.simdgroups
    );
    let err = |e: String| candle_core::Error::Metal(e.into());
    let started = std::time::Instant::now();
    let library = device
        .device()
        .new_library_with_source(&source, Some(&compile_options()))
        .map_err(|e| err(format!("accel matmul kernels: {e:?}")))?;
    let function = library
        .get_function("accel_matmul", None)
        .map_err(|e| err(format!("accel matmul function: {e:?}")))?;
    let compiled = device
        .device()
        .new_compute_pipeline_state_with_function(&function)
        .map_err(|e| err(format!("accel matmul pipeline: {e:?}")))?;
    tracing::debug!(
        "accel: compiled matmul2d kernel {dtype:?} ta={ta} tb={tb} tile={}x{}x{} in {:?}",
        tile.bm,
        tile.bn,
        tile.simdgroups,
        started.elapsed()
    );
    cache.lock().unwrap().insert(key, compiled.clone());
    Ok(compiled)
}

/// How one operand sits in memory: `transposed` when its rows are strided and its columns are
/// not, `ld` the stride between the rows (or columns) of the stored matrix, `batch` between the
/// matrices of the batch.
#[derive(Debug, Clone, Copy)]
struct Operand {
    transposed: bool,
    ld: usize,
    batch: usize,
    offset: usize,
}

/// The operand layout of a `[batch.., rows, cols]` view, or `None` when it needs a copy.
fn operand(layout: &Layout, batch: usize) -> Option<Operand> {
    let dims = layout.dims();
    let strides = layout.stride();
    let r = dims.len();
    if r < 2 {
        return None;
    }
    let (rows, cols) = (dims[r - 2], dims[r - 1]);
    let (rs, cs) = (strides[r - 2], strides[r - 1]);
    let (transposed, ld) = if cs == 1 || cols == 1 {
        (false, if rows == 1 { cols } else { rs })
    } else if rs == 1 || rows == 1 {
        (true, if cols == 1 { rows } else { cs })
    } else {
        return None;
    };
    if ld == 0 || ld > i32::MAX as usize {
        return None;
    }
    // The batch dimensions must collapse to one stride.
    let mut batch_stride = None;
    let mut expected = None;
    for i in (0..r - 2).rev() {
        if dims[i] == 1 {
            continue;
        }
        match expected {
            None => {
                batch_stride = Some(strides[i]);
                expected = Some(strides[i] * dims[i]);
            }
            Some(e) => {
                if strides[i] != e {
                    return None;
                }
                expected = Some(e * dims[i]);
            }
        }
    }
    let batch_stride = if batch > 1 {
        batch_stride.unwrap_or(0)
    } else {
        0
    };
    if batch_stride > u32::MAX as usize {
        return None;
    }
    Some(Operand {
        transposed,
        ld,
        batch: batch_stride,
        offset: layout.start_offset(),
    })
}

/// Encode `c[batch, m, n] = a[batch, m, k] @ b[batch, k, n]` into a fresh buffer.
#[allow(clippy::too_many_arguments)]
fn encode(
    device: &MetalDevice,
    dtype: DType,
    out_dtype: DType,
    a: &MetalStorage,
    oa: Operand,
    b: &MetalStorage,
    ob: Operand,
    (batch, m, n, k): (usize, usize, usize, usize),
    tile: Tile,
) -> Result<MetalStorage> {
    let len = batch * m * n;
    let out = device.new_buffer(len.max(1), out_dtype, "accel-matmul")?;
    if len > 0 {
        let params = Params {
            m: m as i32,
            n: n as i32,
            k: k as i32,
            lda: oa.ld as i32,
            ldb: ob.ld as i32,
            batch_a: oa.batch as u32,
            batch_b: ob.batch as u32,
        };
        let pipeline = pipeline(device, dtype, out_dtype, oa.transposed, ob.transposed, tile)?;
        let size = dtype.size_in_bytes();
        let guard = device.command_encoder()?;
        let enc: &ComputeCommandEncoder = guard.as_ref();
        enc.set_label("accel-matmul");
        enc.set_compute_pipeline_state(&pipeline);
        enc.set_input_buffer(0, Some(a.buffer()), oa.offset * size);
        enc.set_input_buffer(1, Some(b.buffer()), ob.offset * size);
        enc.set_output_buffer(2, Some(&out), 0);
        enc.set_bytes(3, &params);
        // Apple GPUs run 32-wide SIMD groups.
        let width = 32;
        enc.dispatch_thread_groups(
            MTLSize {
                width: n.div_ceil(tile.bn),
                height: m.div_ceil(tile.bm),
                depth: batch,
            },
            MTLSize {
                width: width * tile.simdgroups,
                height: 1,
                depth: 1,
            },
        );
    }
    Ok(MetalStorage::new(out, device.clone(), len, out_dtype))
}

struct MatMul {
    op: Op,
    /// Output type; `None` for the input type.
    out: Option<DType>,
}

impl CustomOp2 for MatMul {
    fn name(&self) -> &'static str {
        "accel-matmul"
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("accel matmul runs on metal only")
    }

    fn metal_fwd(
        &self,
        a: &MetalStorage,
        la: &Layout,
        b: &MetalStorage,
        lb: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        let (da, db) = (la.dims(), lb.dims());
        let r = da.len();
        if r < 2 || db.len() != r || da[..r - 2] != db[..r - 2] || da[r - 1] != db[r - 2] {
            candle_core::bail!("accel matmul: shapes {da:?} and {db:?} do not fit");
        }
        if a.dtype() != b.dtype() {
            candle_core::bail!("accel matmul: {:?} and {:?}", a.dtype(), b.dtype());
        }
        let batch: usize = da[..r - 2].iter().product();
        let (m, k, n) = (da[r - 2], da[r - 1], db[r - 1]);
        let (Some(oa), Some(ob)) = (operand(la, batch), operand(lb, batch)) else {
            candle_core::bail!(
                "accel matmul: operands must be contiguous in one of their last two dims"
            );
        };
        let tile = TILE;
        let out_dtype = self.out.unwrap_or(a.dtype());
        let out = encode(
            a.device(),
            a.dtype(),
            out_dtype,
            a,
            oa,
            b,
            ob,
            (batch, m, n, k),
            tile,
        )?;
        let mut shape = da[..r - 1].to_vec();
        shape.push(n);
        let _ = self.op;
        Ok((out, shape.into()))
    }

    fn bwd(
        &self,
        a: &Tensor,
        b: &Tensor,
        _res: &Tensor,
        grad: &Tensor,
    ) -> Result<(Option<Tensor>, Option<Tensor>)> {
        let grad = &grad.to_dtype(a.dtype())?;
        let ga = if a.track_op() {
            Some(matmul(self.op, grad, &b.transpose(D::Minus2, D::Minus1)?)?)
        } else {
            None
        };
        let gb = if b.track_op() {
            Some(matmul(self.op, &a.transpose(D::Minus2, D::Minus1)?, grad)?)
        } else {
            None
        };
        Ok((ga, gb))
    }
}

/// Make the view usable by the kernel, copying only when its last two dims are both strided.
fn usable(t: &Tensor) -> Result<Tensor> {
    let batch: usize = t.dims()[..t.rank() - 2].iter().product();
    let (storage, layout) = t.storage_and_layout();
    let ok =
        matches!(&*storage, candle_core::Storage::Metal(_)) && operand(layout, batch).is_some();
    drop(storage);
    if ok {
        Ok(t.clone())
    } else {
        t.contiguous()
    }
}

/// `a @ b` on the accelerator, broadcasting batch dimensions like `broadcast_matmul`.
pub(super) fn matmul(op: Op, a: &Tensor, b: &Tensor) -> Result<Tensor> {
    matmul_out(op, a, b, None)
}

/// [`matmul`] with the product written as `out` (F32 keeps the accumulator unrounded).
pub(super) fn matmul_out(op: Op, a: &Tensor, b: &Tensor, out: Option<DType>) -> Result<Tensor> {
    if a.rank() < 2 || b.rank() < 2 {
        return a.broadcast_matmul(b);
    }
    let (a, b) = super::broadcast_batches(a, b)?;
    let (a, b) = (usable(&a)?, usable(&b)?);
    a.apply_op2_arc(&b, Arc::new(Box::new(MatMul { op, out })))
}

/// The accelerator check, once per process.
pub(super) fn status() -> AccelStatus {
    static STATUS: OnceLock<AccelStatus> = OnceLock::new();
    STATUS
        .get_or_init(|| {
            let status = detect();
            let level = if status.on { "on" } else { "off" };
            tracing::info!("metal: {} ({level})", status.reason);
            status
        })
        .clone()
}

fn detect() -> AccelStatus {
    let off = |why: String| AccelStatus {
        on: false,
        reason: format!("neural accelerators off ({why})"),
    };
    if super::disabled_by_env() {
        return off("SICU_NEURAL_ACCEL=off".into());
    }
    if cfg!(not(target_arch = "aarch64")) {
        return off("intel mac".into());
    }
    let device = match std::panic::catch_unwind(|| Device::new_metal(0)) {
        Ok(Ok(d)) => d,
        Ok(Err(e)) => return off(format!("no metal device: {e}")),
        Err(_) => return off("no metal device".into()),
    };
    let Device::Metal(metal) = &device else {
        return off("no metal device".into());
    };
    let raw: &objc2::runtime::ProtocolObject<dyn MTLDevice> = metal.device().as_ref();
    let name = raw.name().to_string();
    if !raw.supportsFamily(MTLGPUFamily::Apple10) {
        return off(format!("gpu family < apple10 on {name}"));
    }
    if !raw.supportsFamily(MTLGPUFamily::Metal4) {
        return off(format!("no metal 4 on {name}; needs macos 26"));
    }
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self_test(&device))) {
        Ok(Ok(())) => AccelStatus {
            on: true,
            reason: format!("neural accelerators on ({name})"),
        },
        Ok(Err(e)) => off(format!("matmul2d self-test failed on {name}: {e}")),
        Err(_) => off(format!("matmul2d self-test panicked on {name}")),
    }
}

/// Compile the kernel and check one odd-sized product against the CPU.
fn self_test(device: &Device) -> Result<()> {
    let (m, k, n) = (37, 70, 45);
    let a: Vec<f32> = (0..m * k)
        .map(|i| ((i * 7 % 13) as f32 - 6.0) / 8.0)
        .collect();
    let b: Vec<f32> = (0..k * n)
        .map(|i| ((i * 5 % 11) as f32 - 5.0) / 8.0)
        .collect();
    let ca = Tensor::from_vec(a, (m, k), &Device::Cpu)?;
    let cb = Tensor::from_vec(b, (k, n), &Device::Cpu)?;
    let want = ca.matmul(&cb)?;
    for dtype in [DType::F32, DType::BF16] {
        let got = matmul(
            Op::TextLinear,
            &ca.to_device(device)?.to_dtype(dtype)?,
            &cb.to_device(device)?.to_dtype(dtype)?,
        )?
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?;
        let err = (got - &want)?.abs()?.max_all()?.to_scalar::<f32>()?;
        // Inputs are exact in BF16; only the BF16 output rounding remains.
        let tol = if dtype == DType::F32 { 1e-4 } else { 0.1 };
        if !(err <= tol) {
            candle_core::bail!("{dtype:?} max error {err}");
        }
    }
    Ok(())
}

/// One Metal device for work that starts on the CPU (merging LoRA into weights), when the
/// accelerators are on.
pub fn shared_device() -> Option<candle_core::Device> {
    static DEVICE: OnceLock<Option<candle_core::Device>> = OnceLock::new();
    DEVICE
        .get_or_init(|| {
            if !status().on {
                return None;
            }
            candle_core::Device::new_metal(0)
                .map_err(|e| tracing::warn!("metal: no device for merges: {e}"))
                .ok()
        })
        .clone()
}
