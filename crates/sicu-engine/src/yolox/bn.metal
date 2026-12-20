#include <metal_stdlib>
using namespace metal;

kernel void batch_norm(device const float* x, device const float* weight,
                       device const float* bias, device const float* mean,
                       device const float* inv, device float* output,
                       constant uint& channels, constant uint& spatial,
                       uint i [[thread_position_in_grid]]) {
    uint c = i / spatial % channels;
    output[i] = (x[i] - mean[c]) * inv[c] * weight[c] + bias[c];
}
