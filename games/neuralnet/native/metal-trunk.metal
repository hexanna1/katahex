#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

kernel void affineSilu(device const float4* src [[buffer(0)]],
                       device const float4* affine [[buffer(1)]],
                       device const float* mask [[buffer(2)]],
                       device half4* dst [[buffer(3)]],
                       constant uint& channels [[buffer(4)]],
                       uint i [[thread_position_in_grid]]) {
    uint c = i % channels;
    float4 x = src[i] * affine[c] + affine[channels + c];
    dst[i] = mask[i / channels] == 0 ? half4(0) : half4(x / (1.0f + exp(-x)));
}

kernel void rmsNorm(device const float* src [[buffer(0)]],
                    device const float* weights [[buffer(1)]],
                    device const float* mask [[buffer(2)]],
                    device half* dst [[buffer(3)]],
                    constant float& epsilon [[buffer(4)]],
                    uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint columnsPerLane = INNER_CHANNELS / 32;
    const uint i = row * INNER_CHANNELS + lane;
    float x[columnsPerLane];
    float sum = 0;
    #pragma clang loop unroll(full)
    for (uint c = 0; c < columnsPerLane; ++c) {
        x[c] = src[i + 32*c];
        sum += x[c] * x[c];
    }
    const float gain = mask[row] == 0 ? 0 : rsqrt(simd_sum(sum) * (1.0f / INNER_CHANNELS) + epsilon);
    #pragma clang loop unroll(full)
    for (uint c = 0; c < columnsPerLane; ++c)
        dst[i + 32*c] = half(x[c] * gain * weights[lane + 32*c]);
}

kernel void graphMaskRows(device const float* mask [[buffer(0)]],
                          device const uint* geometryPoints [[buffer(1)]],
                          device uint* geometry [[buffer(2)]],
                          constant uint& points [[buffer(3)]], constant uint& geometries [[buffer(4)]],
                          constant uint& stride [[buffer(5)]],
                          uint batch [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint valid = 0;
    for (uint i = lane; i < points; i += 32) valid += uint(mask[batch*stride+i] != 0);
    const uint count = simd_sum(valid);
    if (lane == 0) {
        uint selected = geometries - 1;
        for (uint j = 0; j + 1 < geometries; ++j) {
            if (count == geometryPoints[j]) selected = j;
        }
        geometry[batch] = selected;
    }
}

constant bool rotateQK [[function_constant(0)]];

// All trunk projections use the same 64-by-64 tile and four SIMD groups.
constant constexpr int projectionTile = PROJECTION_TILE;

kernel void up(device half* x [[buffer(0)]], device half* w [[buffer(1)]],
               device half* hidden [[buffer(2)]], constant uint& rows [[buffer(3)]],
               uint2 group [[threadgroup_position_in_grid]]) {
    const int r = int(group.y) * projectionTile, c = int(group.x) * projectionTile;
    const int m = min(projectionTile, int(rows) - r);
    const int n = min(projectionTile, FFN_CHANNELS - c);
    auto a = tensor(x + r * INNER_CHANNELS, dextents<int, 2>{INNER_CHANNELS, m}, array<int, 2>{1, INNER_CHANNELS});
    auto b = tensor(w + c, dextents<int, 2>{n, INNER_CHANNELS}, array<int, 2>{1, 2 * FFN_CHANNELS});
    auto g = tensor(w + c + FFN_CHANNELS, dextents<int, 2>{n, INNER_CHANNELS}, array<int, 2>{1, 2 * FFN_CHANNELS});
    auto d = tensor(hidden + r * FFN_CHANNELS + c, dextents<int, 2>{n, m}, array<int, 2>{1, FFN_CHANNELS});
    constexpr auto descriptor = matmul2d_descriptor(projectionTile, projectionTile);
    matmul2d<descriptor, execution_simdgroups<4>> op;
    auto values = op.get_destination_cooperative_tensor<decltype(a), decltype(b), half>();
    auto gate = op.get_destination_cooperative_tensor<decltype(a), decltype(g), half>();
    op.run(a, b, values);
    op.run(a, g, gate);
    for (uint i = 0; i < values.get_capacity(); ++i) {
        if (!values.is_valid_element(i)) continue;
        float u = float(values[i]);
        values[i] = half(u * (1.0f / (1.0f + exp(-u))) * float(gate[i]));
    }
    values.store(d);
}

// One projection covers the bottleneck input and the three residual updates.
// Each threadgroup owns a disjoint output tile. Accumulate into the FP32
// residual directly. Masked inputs are zero before a residual projection.
template<int Inputs, int Columns, bool Residual>
void project_linear(device half* x, device half* weights, device float* dst, uint rows, uint2 group) {
    const int r = int(group.y) * projectionTile, c = int(group.x) * projectionTile;
    const int m = min(projectionTile, int(rows) - r), n = min(projectionTile, Columns - c);
    auto a = tensor(x + r * Inputs, dextents<int, 2>{Inputs, m}, array<int, 2>{1, Inputs});
    auto w = tensor(weights + c, dextents<int, 2>{n, Inputs}, array<int, 2>{1, Columns});
    auto d = tensor(dst + r * Columns + c, dextents<int, 2>{n, m}, array<int, 2>{1, Columns});
    constexpr auto desc = matmul2d_descriptor(projectionTile, projectionTile, Inputs, false, false, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto result = op.template get_destination_cooperative_tensor<decltype(a), decltype(w), float>();
    if (Residual) result.load(d);
    else for (uint i = 0; i < result.get_capacity(); ++i) result[i] = 0;
    op.run(a, w, result);
    result.store(d);
}

#define LINEAR_KERNEL(NAME, INPUTS, OUTPUTS, RESIDUAL) \
kernel void NAME(device half* x [[buffer(0)]], device half* w [[buffer(1)]], \
    device float* dst [[buffer(2)]], constant uint& rows [[buffer(3)]], uint2 group [[threadgroup_position_in_grid]]) { \
    project_linear<INPUTS, OUTPUTS, RESIDUAL>(x, w, dst, rows, group); \
}

LINEAR_KERNEL(pre, TRUNK_CHANNELS, INNER_CHANNELS, false)
LINEAR_KERNEL(attentionProjection, INNER_CHANNELS, INNER_CHANNELS, true)
LINEAR_KERNEL(down, FFN_CHANNELS, INNER_CHANNELS, true)
LINEAR_KERNEL(blockProjection, INNER_CHANNELS, TRUNK_CHANNELS, true)

kernel void qkv(device half* input [[buffer(0)]], device half* weight [[buffer(1)]],
                device const float2* phases [[buffer(2)]], device half2* query [[buffer(3)]],
                device half2* key [[buffer(4)]], device half2* value [[buffer(5)]],
                constant uint& points [[buffer(6)]], constant uint& rows [[buffer(7)]],
                uint2 group [[threadgroup_position_in_grid]]) {
    constexpr int pairs = INNER_CHANNELS / 2;
    constexpr int tilesPerProjection = (pairs + projectionTile - 1) / projectionTile;
    const int firstRow = int(group.y) * projectionTile;
    const int projection = int(group.x) / tilesPerProjection;
    const int firstPair = int(group.x) % tilesPerProjection * projectionTile;
    const int firstColumn = projection * pairs + firstPair;
    const int rowCount = min(projectionTile, int(rows) - firstRow);
    const int columnCount = min(projectionTile, pairs - firstPair);
    auto a = tensor(input + firstRow * INNER_CHANNELS, dextents<int, 2>{INNER_CHANNELS, rowCount},
                    array<int, 2>{1, INNER_CHANNELS});
    auto even = tensor(weight + firstColumn, dextents<int, 2>{columnCount, INNER_CHANNELS},
                       array<int, 2>{1, 3 * INNER_CHANNELS});
    auto odd = tensor(weight + firstColumn + 3 * pairs, dextents<int, 2>{columnCount, INNER_CHANNELS},
                      array<int, 2>{1, 3 * INNER_CHANNELS});
    constexpr auto descriptor = matmul2d_descriptor(projectionTile, projectionTile);
    matmul2d<descriptor, execution_simdgroups<4>> op;
    auto evenResult = op.get_destination_cooperative_tensor<decltype(a), decltype(even), half>();
    auto oddResult = op.get_destination_cooperative_tensor<decltype(a), decltype(odd), half>();
    op.run(a, even, evenResult);
    op.run(a, odd, oddResult);
    device half2* output = projection == 0 ? query : projection == 1 ? key : value;
    for (uint i = 0; i < evenResult.get_capacity(); ++i) {
        if (!evenResult.is_valid_element(i)) continue;
        const auto index = evenResult.get_multidimensional_index(i);
        if (index[0] >= columnCount || index[1] >= rowCount) continue;
        const uint row = firstRow + index[1];
        const uint pair = firstPair + index[0];
        const uint point = row % points;
        const uint dest = row * pairs + pair;
        const half2 result = half2(evenResult[i], oddResult[i]);
        if (projection == 2 || !rotateQK) {
            output[dest] = result;
        } else {
            const float2 x = float2(result);
            const float2 phase = phases[point * pairs + pair];
            output[dest] = half2(x * phase.x + float2(-x.y, x.x) * phase.y);
        }
    }
}

// Each lane contributes one active bit for a 16-point attention tile.
inline uint attentionMaskBits(device const float* mask, int count, uint lane) {
    const bool active = lane < uint(count) && mask[lane] != 0;
    return simd_sum(active ? (1u << lane) : 0u);
}

// Streaming attention over packed board points. A SIMD group owns a tile of
// queries and walks the keys. Each update rescales both the normalizer and
// the accumulated value before adding the next tile.
kernel void packedAttention(device half* query [[buffer(0)]],
                            device half* key [[buffer(1)]],
                            device half* value [[buffer(2)]],
                            device const float* mask [[buffer(3)]],
                            device half* output [[buffer(4)]],
                            device const uint* geometry [[buffer(5)]],
                            device const half* bias [[buffer(6)]],
                            constant uint& points [[buffer(7)]],
                            uint3 group [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    constexpr int rows = 16, cols = 16, depth = HEAD_SIZE, heads = INNER_CHANNELS / depth;
    constexpr auto dot = matmul2d_descriptor(rows, cols, depth, false, true);
    constexpr auto add = matmul2d_descriptor(rows, depth, cols, false, false, false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dot, execution_simdgroup> score;
    matmul2d<add, execution_simdgroup> update;
    const int p = int(points), first = int(group.x) * rows;
    const int batch = int(group.z), head = int(group.y);
    const int base = batch * p * INNER_CHANNELS + head * depth;
    const int m = min(p - first, rows);
    const uint queries = attentionMaskBits(mask + batch * p + first, m, lane);
    if (queries == 0) {
        for (int row = first; row < first + m; ++row)
            output[base + row * INNER_CHANNELS + lane] = half(0);
        return;
    }
    const int biasBase = rotateQK ? 0 : (int(geometry[batch]) * heads + head) * p * p;
    auto q = tensor(query + base + first * INNER_CHANNELS, dextents<int, 2>{depth, m}, array<int, 2>{1, INNER_CHANNELS});
    auto qBlock = score.get_left_input_cooperative_tensor<half, half, float>();
    qBlock.load(q);
    auto weights = update.get_left_input_cooperative_tensor<half, half, float>();
    auto logits = score.get_destination_cooperative_tensor<decltype(qBlock), decltype(q), float>();
    auto result = update.get_destination_cooperative_tensor<decltype(weights), decltype(q), float>();
    // The score and value products may use different cooperative tensor layouts.
    threadgroup half tile[rows * cols];
    auto probs = tensor(tile, extents<int, cols, rows>{}, array<int, 2>{1, cols});
    auto high = score.get_row_reduction_destination_cooperative_tensor<decltype(qBlock), decltype(q), float>();
    auto sums = high, correction = high, temp = high;
    // Only transfer the probabilities directly when every lane owns the
    // same cells in both products. Otherwise use the shared 16x16 tile.
    bool matching = logits.get_capacity() == weights.get_capacity();
    for (uint i = 0; i < min(logits.get_capacity(), weights.get_capacity()); ++i) {
        if (!logits.is_valid_element(i) || !weights.is_valid_element(i)) {
            matching = false;
            break;
        }
        auto a = logits.get_multidimensional_index(i);
        auto b = weights.get_multidimensional_index(i);
        matching = matching && (a[0] == b[0]) && (a[1] == b[1]);
    }
    matching = simd_all(matching);
    for (uint i = 0; i < result.get_capacity(); ++i) result[i] = 0;
    for (uint i = 0; i < high.get_capacity(); ++i) {
        high[i] = -1e30f;
        sums[i] = 0;
    }
    constexpr float scale = M_LOG2E_F / 5.65685424949f;
    for (int step = 0; step < p; step += cols) {
        const int n = min(p - step, cols);
        const uint keys = attentionMaskBits(mask + batch * p + step, n, lane);
        if (keys == 0) continue;
        auto k = tensor(key + base + step * INNER_CHANNELS, dextents<int, 2>{depth, n}, array<int, 2>{1, INNER_CHANNELS});
        auto v = tensor(value + base + step * INNER_CHANNELS, dextents<int, 2>{depth, n}, array<int, 2>{1, INNER_CHANNELS});
        score.run(qBlock, k, logits);
        if (rotateQK && keys == (1u << cols) - 1u) {
            for (auto it = logits.begin(); it != logits.end(); ++it)
                *it = fma(*it, scale, 0.0f);
        } else {
            for (uint i = 0; i < logits.get_capacity(); ++i) {
                if (!logits.is_valid_element(i)) continue;
                auto index = logits.get_multidimensional_index(i);
                int col = step + index[0], row = first + index[1];
                bool valid = (keys & (1u << index[0])) != 0;
                float offset = rotateQK || row >= p || !valid ? 0 : float(bias[biasBase + row * p + col]) * M_LOG2E_F;
                logits[i] = valid ? fma(logits[i], scale, offset) : -INFINITY;
            }
        }
        reduce_rows(logits, temp, reduction_operation::max, -1e30f);
        for (uint i = 0; i < high.get_capacity(); ++i) {
            float next = max(high[i], temp[i]);
            correction[i] = fast::exp2(high[i] - next);
            high[i] = next;
        }
        for (auto it = logits.begin(); it != logits.end(); ++it)
            *it = fast::exp2(*it - *high.map_iterator(it));
        reduce_rows(logits, temp);
        for (uint i = 0; i < sums.get_capacity(); ++i)
            sums[i] = fma(sums[i], correction[i], temp[i]);
        for (auto it = result.begin(); it != result.end(); ++it)
            *it *= *correction.map_iterator(it);
        if (matching) {
            for (uint i = 0; i < weights.get_capacity(); ++i)
                weights[i] = half(logits[i]);
        } else {
            for (uint i = 0; i < logits.get_capacity(); ++i) {
                if (!logits.is_valid_element(i)) continue;
                auto index = logits.get_multidimensional_index(i);
                tile[index[1] * cols + index[0]] = half(logits[i]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            weights.load(probs);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        update.run(weights, v, result);
    }
    for (auto it = result.begin(); it != result.end(); ++it)
        *it *= fast::divide(1.0f, *sums.map_iterator(it));
    for (uint i = 0; i < result.get_capacity(); ++i) {
        if (!result.is_valid_element(i)) continue;
        auto index = result.get_multidimensional_index(i);
        const int row = first + index[1];
        if (row < p)
            output[(batch * p + row) * INNER_CHANNELS + head * depth + index[0]] =
                (queries & (1u << index[1])) == 0 ? 0 : half(result[i]);
    }
}

// The trunk tip uses a single RMS over the unpadded points of a board.
struct ReadoutWeights {
    float gamma[TRUNK_CHANNELS];
    float beta[TRUNK_CHANNELS];
    float global[64];
    float value[64];
    float policy[64];
    float finalPolicy[64];
    float pooled[96][144];
    float passBias[32];
    float valueBias[80];
    float passOut[32][2];
    float valueOut[80][3];
    float scoreOut[80][6];
    float valueOutputBias[3];
    float scoreOutputBias[6];
    float epsilon;
};

inline float activate(float x) { return x * (1.0f / (1.0f + exp(-x))); }

kernel void tipStats(device const float* src [[buffer(0)]],
                     device const float* mask [[buffer(1)]],
                     device const ReadoutWeights* w [[buffer(2)]],
                     device float4* stats [[buffer(3)]],
                     constant uint& points [[buffer(4)]],
                     uint b [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]],
                     uint group [[simdgroup_index_in_threadgroup]]) {
    const uint t = 32 * group + lane;
    threadgroup float2 tmp[4];
    float count = 0, squares = 0;
    const uint first = b * points;
    for (uint i = t; i < points; i += 128) count += mask[first + i];
    const device float4* x = reinterpret_cast<const device float4*>(src) + first * (TRUNK_CHANNELS / 4);
    for (uint i = t; i < points * (TRUNK_CHANNELS / 4); i += 128) {
        float4 v = x[i];
        squares += dot(v, v) * mask[first + i / (TRUNK_CHANNELS / 4)];
    }
    float2 value = simd_sum(float2(count, squares));
    if (lane == 0) tmp[group] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        float2 total = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
        float scale = rsqrt(total.y / (total.x * TRUNK_CHANNELS) + w->epsilon);
        float z = (sqrt(total.x) - 14.0f) * 0.1f;
        stats[b] = float4(scale, 1.0f / total.x, z, z*z - 0.1f);
    }
}

kernel void tipNormalize(device const float* src [[buffer(0)]],
                         device const float* mask [[buffer(1)]],
                         device const ReadoutWeights* w [[buffer(2)]],
                         device const float4* stats [[buffer(3)]],
                         device half* dst [[buffer(4)]],
                         constant uint& points [[buffer(5)]],
                         uint i [[thread_position_in_grid]]) {
    uint c = i % TRUNK_CHANNELS;
    uint row = i / TRUNK_CHANNELS;
    float x = (src[i] * stats[row / points].x) * w->gamma[c] + w->beta[c];
    dst[i] = mask[row] == 0 ? half(0) : half(activate(x));
}

kernel void headProducts(device half* x [[buffer(0)]], device half* w [[buffer(1)]],
                         device float* dst [[buffer(2)]], constant uint& rows [[buffer(3)]],
                         uint2 group [[threadgroup_position_in_grid]]) {
    int r = int(group.y) * 32, c = int(group.x) * 32;
    int m = min(32, int(rows) - r);
    auto a = tensor(x + r * TRUNK_CHANNELS, dextents<int, 2>{TRUNK_CHANNELS, m}, array<int, 2>{1, TRUNK_CHANNELS});
    auto b = tensor(w + c, dextents<int, 2>{32, TRUNK_CHANNELS}, array<int, 2>{1, 96});
    auto d = tensor(dst + r * 96 + c, dextents<int, 2>{32, m}, array<int, 2>{1, 96});
    constexpr auto desc = matmul2d_descriptor(32, 32, TRUNK_CHANNELS);
    matmul2d<desc, execution_simdgroup> op;
    auto p = op.get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    op.run(a, b, p);
    p.store(d);
}

kernel void headPool(device const float* src [[buffer(0)]],
                     device const float* mask [[buffer(1)]],
                     device const ReadoutWeights* w [[buffer(2)]],
                     device const float4* stats [[buffer(3)]],
                     device float* pools [[buffer(4)]],
                     constant uint& points [[buffer(5)]],
                     uint group [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
    uint b = group / 32, c = group % 32;
    float p = 0, v = 0, peak = -1;
    for (uint i = lane; i < points; i += 32) {
        uint row = b * points + i;
        if (mask[row] == 0) continue;
        float glob = activate(src[row * 96 + c + 32] * w->global[c] + w->global[32 + c]);
        p += glob;
        peak = max(peak, glob);
        v += activate(src[row * 96 + c + 64] * w->value[c] + w->value[32 + c]);
    }
    float4 coef = stats[b];
    p = simd_sum(p) * coef.y;
    v = simd_sum(v) * coef.y;
    peak = simd_max(peak);
    if (lane == 0) {
        device float* out = pools + b * 192 + c;
        out[0] = p; out[32] = p * coef.z; out[64] = peak;
        out[96] = v; out[128] = v * coef.z; out[160] = v * coef.w;
    }
}

kernel void headReadout(device const float* pools [[buffer(0)]],
                        device const ReadoutWeights* w [[buffer(1)]],
                        device float* bias [[buffer(2)]],
                        device float* dst [[buffer(3)]],
                        constant uint& area [[buffer(4)]],
                        uint b [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint group [[simdgroup_index_in_threadgroup]]) {
    const uint t = 32 * group + lane;
    threadgroup float hidden[112];
    if (t < 144) {
        const device float* in = pools + b * 192 + (t < 64 ? 0 : 96);
        float sum = 0;
        for (uint i = 0; i < 96; ++i) sum += in[i] * w->pooled[i][t];
        if (t < 32) bias[32*b+t] = sum;
        else if (t < 64) hidden[t-32] = sum + w->passBias[t-32];
        else hidden[t-32] = activate(sum + w->valueBias[t-64]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // bridge.h uses one policy channel followed by pass, three outcome logits,
    // time left and short-term error. The last two are score-head columns 3 and 4.
    device float* scalars = dst + b * (area + 6) + area;
    for (uint c = group; c < 6; c += 5) {
        float sum = 0;
        if (c == 0) sum = hidden[lane] * w->passOut[lane][0];
        else for (uint i = lane; i < 80; i += 32)
            sum += hidden[32+i] * (c <= 3 ? w->valueOut[i][c-1] : w->scoreOut[i][c-1]);
        sum = simd_sum(sum);
        if (lane == 0) {
            if (c == 0) scalars[c] = sum;
            else scalars[c] = sum + (c <= 3 ? w->valueOutputBias[c-1] : w->scoreOutputBias[c-1]);
        }
    }
}

kernel void headPolicy(device const float* src [[buffer(0)]],
                       device const float* mask [[buffer(1)]],
                       device const ReadoutWeights* w [[buffer(2)]],
                       device const float* bias [[buffer(3)]],
                       device const uint* playable [[buffer(4)]],
                       device float* dst [[buffer(5)]],
                       device const uint* geometry [[buffer(6)]],
                       constant uint& points [[buffer(7)]],
                       constant uint& area [[buffer(8)]],
                       uint row [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    uint b = row / points;
    float p = src[row * 96 + lane] + bias[b * 32 + lane];
    float x = mask[row] == 0 ? 0 : float(half(activate(p * w->policy[lane] + w->policy[32 + lane])));
    float out = simd_sum(x * w->finalPolicy[lane]);
    if (lane == 0) {
        uint start = rotateQK ? 0 : geometry[b] * points;
        uint location = playable[start + row % points];
        if (location < area) dst[b * (area + 6) + location] = out;
    }
}
