#include <metal_stdlib>
using namespace metal;

kernel void batch_norm(device const float* x, device const float* weight,
                       device const float* bias, device const float* mean,
                       device const float* inv, device float* output,
                       constant uint& channels, constant uint& spatial,
                       constant uint& stat_planes,
                       uint i [[thread_position_in_grid]]) {
    uint plane = i / spatial;
    uint c = plane % channels;
    uint s = plane % stat_planes;
    output[i] = (x[i] - mean[s]) * inv[s] * weight[c] + bias[c];
}
