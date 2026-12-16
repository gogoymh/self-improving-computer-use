//! The fused scan as a Metal compute kernel.
//!
//! Same algorithm as [`crate::scan::fused_scan`]: every state column is independent, so each GPU
//! thread carries one column through the whole sequence. Running it on the GPU also removes the two
//! copies per layer between GPU and CPU, each of which had to wait for the GPU to go idle.

use crate::scan::ScanWeights;
use anyhow::Result;
use candle_core::backend::BackendStorage;
use candle_core::{
    CpuStorage, CustomOp2, DType, Device, Layout, MetalDevice, MetalStorage, Shape, Tensor,
};
use candle_metal_kernels::metal::{ComputeCommandEncoder, ComputePipeline};
use objc2_metal::MTLSize;
use std::sync::Arc;

const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct Dims { uint seq_len; };
constant uint QKV = NH * (2 * DK + DV);
constant uint HISTORY = TAPS - 1;
// Values per head and token in the scratch buffer: key, query, value, gates.
constant uint ROW = 2 * DK + DV + 3;

static float conv_silu(device const float* rows, device const float* taps, uint t, uint c) {
    float v = 0.0f;
    for (uint tap = 0; tap < TAPS; tap++) {
        v += rows[(t + tap) * QKV + c] * taps[tap * QKV + c];
    }
    return v / (1.0f + precise::exp(-v));
}

// One thread per token and head: convolution, SiLU, normalization and the scalar gates.
kernel void scan_prepare(
    device const float* input [[buffer(0)]],
    device const float* constants [[buffer(1)]],
    device float* scratch [[buffer(2)]],
    constant Dims& dims [[buffer(3)]],
    uint2 pos [[thread_position_in_grid]]) {
    const uint h = pos.x, t = pos.y, len = dims.seq_len;
    device const float* gate_a = input + (HISTORY + len) * QKV;
    device const float* gate_b = gate_a + len * NH;
    device const float* neg_exp_a = constants + TAPS * QKV;
    device const float* dt_bias = neg_exp_a + NH;
    device float* row = scratch + (h * len + t) * ROW;

    float q[DK], k[DK];
    float q_sq = 0.0f, k_sq = 0.0f;
    for (uint i = 0; i < DK; i++) {
        q[i] = conv_silu(input, constants, t, h * DK + i);
        k[i] = conv_silu(input, constants, t, (NH + h) * DK + i);
        q_sq += q[i] * q[i];
        k_sq += k[i] * k[i];
    }
    const float inv_q = precise::sqrt(1.0f / float(DK)) / precise::sqrt(q_sq + 1e-6f);
    const float inv_k = 1.0f / precise::sqrt(k_sq + 1e-6f);
    float k_dot_q = 0.0f;
    for (uint i = 0; i < DK; i++) {
        const float kn = k[i] * inv_k, qn = q[i] * inv_q;
        row[i] = kn;
        row[DK + i] = qn;
        k_dot_q += kn * qn;
    }
    for (uint j = 0; j < DV; j++) {
        row[2 * DK + j] = conv_silu(input, constants, t, 2 * NH * DK + h * DV + j);
    }
    const float x = gate_a[t * NH + h] + dt_bias[h];
    const float softplus = x > 20.0f ? x : precise::log(1.0f + precise::exp(x));
    row[2 * DK + DV] = precise::exp(neg_exp_a[h] * softplus);
    row[2 * DK + DV + 1] = 1.0f / (1.0f + precise::exp(-gate_b[t * NH + h]));
    row[2 * DK + DV + 2] = k_dot_q;
}

// One thread per state column and head, through all tokens.
kernel void scan_columns(
    device const float* input [[buffer(0)]],
    device const float* scratch [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant Dims& dims [[buffer(3)]],
    uint2 pos [[thread_position_in_grid]]) {
    const uint j = pos.x, h = pos.y, len = dims.seq_len;
    device const float* state_in =
        input + (HISTORY + len) * QKV + 2 * len * NH + (h * DV + j) * DK;
    device float* state_out = output + len * NH * DV + (h * DV + j) * DK;
    device const float* row = scratch + h * len * ROW;

    float s[DK], pending_key[DK];
    for (uint i = 0; i < DK; i++) {
        s[i] = state_in[i];
        pending_key[i] = 0.0f;
    }
    float pending = 0.0f;
    for (uint t = 0; t < len; t++, row += ROW) {
        const float decay = row[2 * DK + DV], beta = row[2 * DK + DV + 1];
        float predicted = 0.0f, read = 0.0f;
        for (uint i = 0; i < DK; i++) {
            const float k = row[i];
            const float v = fma(pending_key[i], pending, s[i]) * decay;
            s[i] = v;
            predicted = fma(v, k, predicted);
            read = fma(v, row[DK + i], read);
            pending_key[i] = k;
        }
        pending = beta * (row[2 * DK + j] - predicted);
        output[(t * NH + h) * DV + j] = fma(row[2 * DK + DV + 2], pending, read);
    }
    for (uint i = 0; i < DK; i++) {
        state_out[i] = fma(pending_key[i], pending, s[i]);
    }
}
"#;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Dims {
    nh: usize,
    dk: usize,
    dv: usize,
    taps: usize,
}

impl Dims {
    fn qkv(&self) -> usize {
        self.nh * (2 * self.dk + self.dv)
    }

    fn state_len(&self) -> usize {
        self.nh * self.dv * self.dk
    }
}

/// Compiled kernels for one set of layer dimensions.
pub struct MetalScanKernels {
    dims: Dims,
    prepare: ComputePipeline,
    columns: ComputePipeline,
}

impl MetalScanKernels {
    pub fn compile(device: &MetalDevice, w: &ScanWeights) -> Result<Arc<Self>> {
        let dims = Dims {
            nh: w.num_heads,
            dk: w.head_k_dim,
            dv: w.head_v_dim,
            taps: w.conv_kernel,
        };
        let source = format!(
            "#define NH {}u\n#define DK {}u\n#define DV {}u\n#define TAPS {}u\n{SOURCE}",
            dims.nh, dims.dk, dims.dv, dims.taps
        );
        let library = device.device().new_library_with_source(&source, None)?;
        let pipeline = |name: &str| -> Result<ComputePipeline> {
            let function = library.get_function(name, None)?;
            Ok(device
                .device()
                .new_compute_pipeline_state_with_function(&function)?)
        };
        Ok(Arc::new(Self {
            dims,
            prepare: pipeline("scan_prepare")?,
            columns: pipeline("scan_columns")?,
        }))
    }

    pub fn matches(&self, w: &ScanWeights) -> bool {
        let d = self.dims;
        (d.nh, d.dk, d.dv, d.taps) == (w.num_heads, w.head_k_dim, w.head_v_dim, w.conv_kernel)
    }
}

/// State of one layer after a run of tokens, on the GPU.
#[derive(Debug, Clone)]
pub struct MetalScanState {
    conv_tail: Tensor,
    columns: Tensor,
}

impl MetalScanState {
    pub fn size_bytes(&self) -> usize {
        (self.conv_tail.elem_count() + self.columns.elem_count()) * 4
    }
}

/// Scan of one layer.
pub struct MetalScan {
    kernels: Arc<MetalScanKernels>,
    /// Convolution weights `[taps, qkv]`, then `-exp(A_log)` and `dt_bias`.
    constants: Tensor,
}

impl MetalScan {
    pub fn new(kernels: Arc<MetalScanKernels>, w: &ScanWeights, device: &Device) -> Result<Self> {
        anyhow::ensure!(kernels.matches(w), "scan kernels for another layer shape");
        let mut constants = w.conv_by_tap().to_vec();
        constants.extend(w.a_log().iter().map(|a| -a.exp()));
        constants.extend_from_slice(w.dt_bias());
        let len = constants.len();
        Ok(Self {
            kernels,
            constants: Tensor::from_vec(constants, len, device)?,
        })
    }

    pub fn empty_state(&self) -> Result<MetalScanState> {
        let d = self.kernels.dims;
        let zeros = |n: usize| Tensor::zeros(n, DType::F32, self.constants.device());
        Ok(MetalScanState {
            conv_tail: zeros((d.taps - 1) * d.qkv())?,
            columns: zeros(d.state_len())?,
        })
    }

    /// `qkv: [L * qkv]`, `a` and `b`: `[L * heads]`, all flat. Returns `[L * heads * dv]` in F32.
    pub fn forward(
        &self,
        qkv: &Tensor,
        a: &Tensor,
        b: &Tensor,
        state: &mut MetalScanState,
    ) -> Result<Tensor> {
        let d = self.kernels.dims;
        let seq_len = qkv.elem_count() / d.qkv();
        let f32 = |t: &Tensor| t.to_dtype(DType::F32);
        let input = Tensor::cat(
            &[
                &state.conv_tail,
                &f32(qkv)?,
                &f32(a)?,
                &f32(b)?,
                &state.columns,
            ],
            0,
        )?;
        let op = ScanOp {
            kernels: &self.kernels,
            seq_len,
        };
        let output = input.apply_op2_no_bwd(&self.constants, &op)?;
        let out_len = seq_len * d.nh * d.dv;
        // Copies, so that a cached state does not keep the much larger buffers alive.
        state.conv_tail = input
            .narrow(0, seq_len * d.qkv(), (d.taps - 1) * d.qkv())?
            .copy()?;
        state.columns = output.narrow(0, out_len, d.state_len())?.copy()?;
        Ok(output.narrow(0, 0, out_len)?)
    }
}

struct ScanOp<'a> {
    kernels: &'a MetalScanKernels,
    seq_len: usize,
}

impl CustomOp2 for ScanOp<'_> {
    fn name(&self) -> &'static str {
        "gated-delta-scan"
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        candle_core::bail!("the CPU path uses scan::fused_scan")
    }

    fn metal_fwd(
        &self,
        input: &MetalStorage,
        input_layout: &Layout,
        constants: &MetalStorage,
        constants_layout: &Layout,
    ) -> candle_core::Result<(MetalStorage, Shape)> {
        let d = self.kernels.dims;
        let expected =
            (d.taps - 1 + self.seq_len) * d.qkv() + 2 * self.seq_len * d.nh + d.state_len();
        if input_layout.dims() != [expected] || input.dtype() != DType::F32 {
            candle_core::bail!("scan input has the wrong shape or type");
        }
        if !input_layout.is_contiguous() || !constants_layout.is_contiguous() {
            candle_core::bail!("scan inputs must be contiguous");
        }
        let device = input.device();
        let out_len = self.seq_len * d.nh * d.dv + d.state_len();
        let scratch_len = d.nh * self.seq_len * (2 * d.dk + d.dv + 3);
        let buffer = |len: usize, label: &str| {
            device
                .new_buffer_builder()
                .with_size_for(len, DType::F32)
                .with_label(label)
                .build()
        };
        let scratch = buffer(scratch_len, "scan-scratch")?;
        let output = buffer(out_len, "scan-output")?;
        let size = |width: usize, height: usize| MTLSize {
            width,
            height,
            depth: 1,
        };
        let seq_len = self.seq_len as u32;
        let (input_at, constants_at) = (
            input_layout.start_offset() * 4,
            constants_layout.start_offset() * 4,
        );

        let guard = device.command_encoder()?;
        let encoder: &ComputeCommandEncoder = guard.as_ref();
        encoder.set_label("gated-delta-scan");
        encoder.set_compute_pipeline_state(&self.kernels.prepare);
        encoder.set_input_buffer(0, Some(input.buffer()), input_at);
        encoder.set_input_buffer(1, Some(constants.buffer()), constants_at);
        encoder.set_output_buffer(2, Some(&scratch), 0);
        encoder.set_bytes(3, &seq_len);
        let limit = self.kernels.prepare.max_total_threads_per_threadgroup();
        encoder.dispatch_threads(
            size(d.nh, self.seq_len),
            size(d.nh.min(limit), (64 / d.nh).clamp(1, self.seq_len)),
        );

        encoder.set_compute_pipeline_state(&self.kernels.columns);
        encoder.set_input_buffer(0, Some(input.buffer()), input_at);
        encoder.set_input_buffer(1, Some(&scratch), 0);
        encoder.set_output_buffer(2, Some(&output), 0);
        encoder.set_bytes(3, &seq_len);
        let limit = self.kernels.columns.max_total_threads_per_threadgroup();
        encoder.dispatch_threads(size(d.dv, d.nh), size(d.dv.min(32).min(limit), 1));
        drop(guard);

        let storage = MetalStorage::new(output, device.clone(), out_len, DType::F32);
        Ok((storage, out_len.into()))
    }
}
