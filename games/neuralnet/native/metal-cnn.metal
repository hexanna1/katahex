#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// The regular and pooling branches partition the inner channels.
constant constexpr uint T = OUTER, C = INNER, G = GPOOL, R = INNER - GPOOL;
constant constexpr uint M = TM, N = TN;

struct Geometry {
    uint width;
    uint stride;
    uint paddedArea;
    uint rows;
    uint strips;
    uint stripRows;
    uint stripsPerBoard;
    uint inputPitch;
};

template<class V> V activate(V x) {
#if MISH
    // tanh(log(1 + exp(x))) = 1 - 2 / (1 + (1 + exp(x))^2).
    const V e = 1.0f + exp(min(x, V(20.0f)));
    return x * (1.0f - 2.0f / (1.0f + e * e));
#else
    return max(x, V(0.0f));
#endif
}

// The outer halo protects the first and last row. Interior boards share one
// zero column and one zero row so a convolution cannot read the next board.
kernel void cnnInput(device const float* source [[buffer(0)]],
                     device half* normalized [[buffer(1)]],
                     device float* mask [[buffer(2)]],
                     constant Geometry& g [[buffer(3)]],
                     uint i [[thread_position_in_grid]]) {
    uint row = i / 32 - (g.stride + 1), channel = i % 32;
    if (row >= g.rows) {
        normalized[i] = 0;
        return;
    }
    uint p = row % g.paddedArea, x = p % g.stride, y = p / g.stride;
    uint area = g.width * g.width;
    bool inside = x < g.width && y < g.width && channel < 22;
    float v = inside ? source[(row / g.paddedArea * 22 + channel) * area + y * g.width + x] : 0;
    normalized[i] = half(v);
    if (channel == 0) mask[row] = v;
}

kernel void cnnGlobal(device const float* globals [[buffer(0)]],
                      device const float4* weights [[buffer(1)]],
                      device float4* bias [[buffer(2)]],
                      uint i [[thread_position_in_grid]]) {
    float4 sum = 0;
    for (uint k = 0; k < 19; k++)
        sum = fma(globals[i / (T / 4) * 19 + k], weights[k * T / 4 + i % (T / 4)], sum);
    bias[i] = sum;
}

kernel void cnnStemBias(device float4* trunk [[buffer(0)]],
                        device const float4* bias [[buffer(1)]],
                        constant Geometry& g [[buffer(2)]],
                        uint i [[thread_position_in_grid]]) {
    trunk[i] += bias[i / (T / 4) / g.paddedArea * (T / 4) + i % (T / 4)];
}

kernel void cnnAffine(device const float4* source [[buffer(0)]],
                      device const float4* affine [[buffer(1)]],
                      device const float* mask [[buffer(2)]],
                      device half4* out [[buffer(3)]],
                      constant Geometry& g [[buffer(4)]],
                      constant uint& channels [[buffer(5)]],
                      uint i [[thread_position_in_grid]]) {
    const uint vectors = channels / 4, c = i % vectors;
    out[i] = mask[i / vectors] == 0 ? half4(0) : half4(activate(fma(source[i], affine[c], affine[vectors + c])));
}

// The regular and pooling filters share the first convolution of a global block.
kernel void cnnPool(device const float* source [[buffer(0)]],
                    device const float* affine [[buffer(1)]],
                    device const float* mask [[buffer(2)]],
                    device float* pooled [[buffer(3)]],
                    constant Geometry& g [[buffer(4)]],
                    uint2 group [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]]) {
    const uint channel = group.x, base = group.y * g.paddedArea;
    float sum = 0, peak = -INFINITY, count = 0;
    // Assign each column to the same lane regardless of canvas padding.
    for (uint col = lane; col < g.width; col += 32)
    for (uint p = col; p < g.paddedArea; p += g.stride) {
        if (mask[base + p] == 0) continue;
        float x = source[(base + p) * C + R + channel];
        float z = activate(fma(x, affine[channel], affine[G + channel]));
        sum += z;
        peak = max(peak, z);
        count += 1;
    }
    float scaled = simd_sum(count);
    float avg = simd_sum(sum) / scaled;
    peak = simd_max(peak);
    if (lane == 0) {
        const uint i = group.y * 3 * G + channel;
        pooled[i] = avg;
        pooled[i + G] = avg * ((sqrt(scaled) - 14.0f) * 0.1f);
        pooled[i + 2 * G] = peak;
    }
}

kernel void cnnBias(device const float* pooled [[buffer(0)]],
                    device const float4* weights [[buffer(1)]],
                    device float4* bias [[buffer(2)]],
                    uint i [[thread_position_in_grid]]) {
    float4 result = 0;
    for (uint k = 0; k < 3 * G; k++)
        result = fma(pooled[i / (R / 4) * 3 * G + k], weights[k * (R / 4) + i % (R / 4)], result);
    bias[i] = result;
}

// The 3×3 stem is three products. A row in the left matrix spans three
// adjacent points, but it advances by one point. No im2col copy is needed.
template<int I, int O, bool Spatial, bool Residual>
void project(device half* input, device half* weights, device float* output,
             constant Geometry& g, uint2 group) {
    const int row = group.y * M, col = group.x * N;
    const int count = min(int(M), int(g.rows) - row);
    constexpr int K = Spatial ? 3 * I : I;
    constexpr int taps = Spatial ? 3 : 1;
    const int width = min(int(N), O - col);
    auto x = tensor(input + row * I, dextents<int, 2>{K, count}, array<int, 2>{1, I});
    auto w = tensor(weights + col, dextents<int, 2>{width, K}, array<int, 2>{1, O});
    auto z = tensor(output + row * O + col, dextents<int, 2>{width, count}, array<int, 2>{1, O});
    constexpr auto descriptor = matmul2d_descriptor(M, N, K, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<TG>> op;
    auto result = op.template get_destination_cooperative_tensor<decltype(x), decltype(w), float>();
    if (Residual) {
        result.load(z);
    } else {
        for (uint i = 0; i < result.get_capacity(); ++i) result[i] = 0;
    }
    #pragma clang loop unroll(full)
    for (int y = 0; y < taps; ++y) {
        auto a = tensor(input + (row + y * g.stride) * I, dextents<int, 2>{K, count}, array<int, 2>{1, I});
        auto b = tensor(weights + col + y * K * O, dextents<int, 2>{width, K}, array<int, 2>{1, O});
        op.run(a, b, result);
    }
    result.store(z);
}

#define PROJECT(NAME, I, O, SPATIAL, RESIDUAL) \
kernel void NAME(device half* x [[buffer(0)]], device half* w [[buffer(1)]], device float* out [[buffer(2)]], \
                 constant Geometry& g [[buffer(3)]], uint2 group [[threadgroup_position_in_grid]]) { \
    project<I, O, SPATIAL, RESIDUAL>(x, w, out, g, group); \
}
PROJECT(cnnPre, T, C, false, false)
PROJECT(cnnPost, C, T, false, true)
PROJECT(cnnStem, 32, T, true, false)
constant constexpr uint headColumns = 2 * POLICY + VALUE;
PROJECT(cnnHead, T, headColumns, false, false)

// F(4,3) along the vertical axis. A strip is one column of four outputs.
// Transform six inputs at 0, ±1/√2, ±√2 and infinity. X stays contiguous,
// so all three horizontal taps fit into one overlapping matrix product.
constant constexpr float invRootTwo = 0.7071067811865476f;

template<uint I>
void transform(device const float4* source, device const float4* norm,
               device const float* mask, device const float4* bias,
               device half4* out, constant Geometry& g, uint i) {
    constexpr uint vectors = I / 4;
    const uint strip = i / vectors - 1, channel = i % vectors;
    const uint pitch = g.inputPitch * vectors;
    // Two end sentinels protect the outermost strips. An extra zero column
    // separates adjacent groups of four rows, including across boards.
    if (strip >= g.strips || strip % g.stride == g.width) {
        for (uint j = 0; j < 6; ++j) out[i + j * pitch] = 0;
        return;
    }
    const uint batch = strip / g.stripsPerBoard;
    const uint first = strip / g.stride % g.stripRows * 4;
    const uint offset = batch * g.paddedArea + strip % g.stride;
    const float4 b = I == R ? bias[batch * vectors + channel] : float4(0);
    const float4 scale = norm[channel], shift = norm[vectors + channel];
    float4 x[6];
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 6; ++j) {
        const uint y = first + j - 1;
        const uint row = offset + y * g.stride;
        x[j] = y < g.width && mask[row] != 0
            ? activate(fma(source[row * (C / 4) + channel] + b, scale, shift)) : float4(0);
    }
    const float4 a = invRootTwo * (x[3] - 2.0f * x[1]), d = x[4] - 2.0f * x[2];
    const float4 e = invRootTwo * (2.0f * x[3] - x[1]), f = x[4] - 0.5f * x[2];
    out[i]             = half4(x[0] - 2.5f * x[2] + x[4]);
    out[i + pitch]     = half4(d + a);
    out[i + 2 * pitch] = half4(d - a);
    out[i + 3 * pitch] = half4(f + e);
    out[i + 4 * pitch] = half4(f - e);
    out[i + 5 * pitch] = half4(x[1] - 2.5f * x[3] + x[5]);
}

template<int I>
void stripProducts(device half* x, device half* w, device half* output, constant Geometry& g, uint3 group) {
    constexpr int K = 3 * I;
    const int row = group.y * M, col = group.x * N;
    const int count = min(int(M), int(g.strips) - row);
    const int width = min(int(N), int(C) - col);
    auto a = tensor(x + (group.z * g.inputPitch + row) * I, dextents<int, 2>{K, count}, array<int, 2>{1, I});
    auto b = tensor(w + group.z * K * C + col, dextents<int, 2>{width, K}, array<int, 2>{1, int(C)});
    auto d = tensor(output + (group.z * g.strips + row) * C + col, dextents<int, 2>{width, count}, array<int, 2>{1, int(C)});
    constexpr auto descriptor = matmul2d_descriptor(M, N, K);
    matmul2d<descriptor, execution_simdgroups<TG>> op;
    op.run(a, b, d);
}

#define STRIPS(SUFFIX, I) \
kernel void cnnTransform##SUFFIX( \
    device const float4* src [[buffer(0)]], device const float4* norm [[buffer(1)]], \
    device const float* mask [[buffer(2)]], device const float4* bias [[buffer(3)]], \
    device half4* dst [[buffer(4)]], constant Geometry& g [[buffer(5)]], \
    uint i [[thread_position_in_grid]]) { \
    transform<I>(src, norm, mask, bias, dst, g, i); \
} \
kernel void cnnProducts##SUFFIX( \
    device half* x [[buffer(0)]], device half* w [[buffer(1)]], device half* dst [[buffer(2)]], \
    constant Geometry& g [[buffer(3)]], uint3 group [[threadgroup_position_in_grid]]) { \
    stripProducts<I>(x, w, dst, g, group); \
}
STRIPS(Full, C)
STRIPS(Reduced, R)

kernel void cnnRecover(device const half4* source [[buffer(0)]],
                       device float4* output [[buffer(1)]],
                       constant Geometry& g [[buffer(2)]],
                       constant uint& residual [[buffer(3)]],
                       uint i [[thread_position_in_grid]]) {
    const uint strip = i / (C / 4), channel = i % (C / 4);
    const uint batch = strip / g.stripsPerBoard;
    const uint first = strip / g.stride % g.stripRows * 4;
    const uint offset = batch * g.paddedArea + strip % g.stride;
    const uint pitch = g.strips * (C / 4);
    float4 v[6];
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 6; ++j) v[j] = float4(source[i + j * pitch]);
    const float4 a = v[1] + v[2], b = v[1] - v[2], d = v[3] + v[4], e = v[3] - v[4];
    const float4 y[4] = {
        v[0] + a + d,
        invRootTwo * (b + 2.0f * e),
        0.5f * a + 2.0f * d,
        v[5] + 0.5f * invRootTwo * (b + 8.0f * e)
    };
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) {
        const uint at = (offset + (first + j) * g.stride) * (C / 4) + channel;
        if (first + j < g.width) output[at] = residual ? y[j] + output[at] : y[j];
    }
}

constant constexpr uint P = POLICY, V = VALUE, H = HIDDEN;
struct Head {
    float policy[P * 2];
    float global[P * 2];
    float value[V * 2];
    float output[P];
    float shift[3 * P][P];
    float pass[3 * P];
    float hidden[3 * V][H];
    float hiddenBias[H];
    float valueOut[H][3];
    float scoreOut[H][6];
    float valueBias[3];
    float scoreBias[6];
};

kernel void cnnHeadPool(device const float* source [[buffer(0)]],
                        device const Head* w [[buffer(1)]],
                        device const float* mask [[buffer(2)]],
                        device float* pools [[buffer(3)]],
                        constant Geometry& g [[buffer(4)]],
                        uint2 group [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    const uint c = group.x, base = group.y * g.paddedArea;
    bool policy = c < P;
    uint ch = policy ? c : c - P;
    device const float* scale = policy ? w->global : w->value;
    float sum = 0, peak = -1, count = 0;
    // Assign each column to the same lane regardless of canvas padding.
    for (uint col = lane; col < g.width; col += 32)
    for (uint p = col; p < g.paddedArea; p += g.stride) {
        if (mask[base + p] == 0) continue;
        float x = source[(base + p) * headColumns + P + c];
        float y = activate(fma(x, scale[ch], scale[ch + (policy ? P : V)]));
        sum += y;
        peak = max(peak, y);
        count++;
    }
    count = simd_sum(count);
    float mean = simd_sum(sum) / count;
    peak = simd_max(peak);
    if (lane == 0) {
        const float ratio = (sqrt(count) - 14.0f) * 0.1f;
        uint i = group.y * 3 * (P + V) + (policy ? 0 : 3 * P) + ch;
        uint channels = policy ? P : V;
        pools[i] = mean;
        pools[i + channels] = mean * ratio;
        pools[i + 2 * channels] = policy ? peak : mean * (ratio * ratio - 0.1f);
    }
}

kernel void cnnReadout(device const float* pools [[buffer(0)]],
                       device const Head* w [[buffer(1)]],
                       device float* bias [[buffer(2)]],
                       device float* dst [[buffer(3)]],
                       constant Geometry& g [[buffer(4)]],
                       uint b [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]],
                       uint c [[simdgroup_index_in_threadgroup]]) {
    threadgroup float hidden[H];
    device const float* source = pools + b * 3 * (P + V);
    const uint area = g.width * g.width;
    device float* scalars = dst + b * (area + 6) + area;
    // Six SIMD groups produce the six scalar outputs. Large heads also
    // use the first lanes for any channels beyond the first 192.
    for (uint t = 32 * c + lane; t < P + H; t += 192) {
        if (t < P) {
            float sum = 0;
            for (uint i = 0; i < 3 * P; i++) sum = fma(source[i], w->shift[i][t], sum);
            bias[b * P + t] = sum;
        } else {
            float sum = 0;
            for (uint i = 0; i < 3 * V; i++) sum = fma(source[3 * P + i], w->hidden[i][t - P], sum);
            hidden[t - P] = activate(sum + w->hiddenBias[t - P]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // The six scalar columns follow the spatial policy in bridge.h order.
    float sum = 0;
    if (c == 0) {
        for (uint i = lane; i < 3 * P; i += 32) sum = fma(source[i], w->pass[i], sum);
    } else {
        for (uint i = lane; i < H; i += 32)
            sum = fma(hidden[i], c <= 3 ? w->valueOut[i][c - 1] : w->scoreOut[i][c - 1], sum);
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        if (c == 0) scalars[c] = sum;
        else scalars[c] = sum + (c <= 3 ? w->valueBias[c - 1] : w->scoreBias[c - 1]);
    }
}

kernel void cnnPolicy(device const float* source [[buffer(0)]],
                      device const Head* w [[buffer(1)]],
                      device const float* bias [[buffer(2)]],
                      device const float* mask [[buffer(3)]],
                      device float* dst [[buffer(4)]],
                      constant Geometry& g [[buffer(5)]],
                      uint i [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
    const uint area = g.width * g.width, b = i / area;
    const uint r = b * g.paddedArea + i % area / g.width * g.stride + i % g.width;
    float sum = 0;
    for (uint c = lane; c < P; c += 32) {
        float x = source[r * headColumns + c] + bias[b * P + c];
        float y = activate(fma(x, w->policy[c], w->policy[c + P]));
        sum = fma(float(half(y)), w->output[c], sum);
    }
    sum = simd_sum(sum);
    if (lane == 0) dst[i + b * 6] = mask[r] == 0 ? 0 : sum;
}
