#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct StemParameters {
    uint area;
    uint points;
    uint inputChannels;
    uint outputChannels;
    uint globalChannels;
};

kernel void projectStemGlobal(
    device const float* features [[buffer(0)]],
    device const float4* weights [[buffer(1)]],
    device float4* bias [[buffer(2)]],
    constant StemParameters& p [[buffer(3)]],
    uint2 id [[thread_position_in_grid]]) {
    const uint vectors = p.outputChannels / 4;
    const uint channel = id.x;
    if (channel >= vectors) return;
    float4 sum = 0;
    for (uint input = 0; input < p.globalChannels; ++input) {
        const float feature = features[id.y * p.globalChannels + input];
        sum = fma(feature, weights[input * vectors + channel], sum);
    }
    bias[id.y * vectors + channel] = sum;
}

// Each 3x3 neighborhood occupies a row of the subsequent normalization workspace.
// Keep the same spatial planes as the model, including auxiliary features.

kernel void packStem(
    device const float* spatial [[buffer(0)]],
    device const int* stencil [[buffer(1)]],
    device const uint* playable [[buffer(2)]],
    device float* mask [[buffer(3)]],
    device half* patches [[buffer(4)]],
    device const uint* geometry [[buffer(5)]],
    constant StemParameters& p [[buffer(6)]],
    uint2 id [[thread_position_in_grid]]) {
    uint point = id.x / STEM_DEPTH;
    uint column = id.x % STEM_DEPTH;
    uint base = id.y * p.inputChannels * p.area;
    uint row = id.y * p.points + point;
    half x = 0;
#if STEM_DEPTH == 32
    // Bent-Y uses a pointwise convolution and a separate gather map for each geometry.
    uint location = playable[geometry[id.y] * p.points + point];
    if (column < p.inputChannels && location < p.area)
        x = half(spatial[base + column * p.area + location]);
    if (column == 0) mask[row] = float(x);
#else
    if (column == 0) mask[row] = spatial[base + playable[point]];
    if (column < 9 * p.inputChannels) {
        int neighbor = stencil[point * 9 + column / p.inputChannels];
        if (neighbor >= 0) x = half(spatial[base + (column % p.inputChannels) * p.area + neighbor]);
    }
#endif
    patches[row * STEM_DEPTH + column] = x;
}

kernel void stemProduct(device half* x [[buffer(0)]], device half* weights [[buffer(1)]],
                        device const float* bias [[buffer(2)]], device float* trunk [[buffer(3)]],
                        constant StemParameters& p [[buffer(4)]], constant uint& rows [[buffer(5)]],
                        uint2 grid [[threadgroup_position_in_grid]]) {
    const int r = 32 * grid.y, c = 32 * grid.x, m = min(32, int(rows) - r);
    const int channels = int(p.outputChannels);
    auto a = tensor(x + r * STEM_DEPTH, dextents<int, 2>{int(STEM_DEPTH), m}, array<int, 2>{1, int(STEM_DEPTH)});
    auto w = tensor(weights + c, dextents<int, 2>{32, int(STEM_DEPTH)}, array<int, 2>{1, channels});
    auto d = tensor(trunk + r * channels + c, dextents<int, 2>{32, m}, array<int, 2>{1, channels});
    constexpr auto desc = matmul2d_descriptor(32, 32, STEM_DEPTH);
    matmul2d<desc, execution_simdgroup> op;
    auto y = op.template get_destination_cooperative_tensor<decltype(a), decltype(w), float>();
    op.run(a, w, y);
    for (uint i = 0; i < y.get_capacity(); ++i) {
        if (!y.is_valid_element(i)) continue;
        auto index = y.get_multidimensional_index(i);
        if (index[1] < m)
            y[i] += bias[((r + index[1]) / p.points) * channels + c + index[0]];
    }
    y.store(d);
}
