#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
// DIMENSIONS

// Q, K, V, O and their gradients are [batch, point, head, 32].
// Key mask is [batch, point]. Each row statistic is [batch, head, point].
#define ROW_STRIDE (HEADS * 32)
#define SCALE (1.0f / 5.65685424949f)
#define LOG_SCALE (M_LOG2E_F * SCALE)

inline auto rows16(device bfloat* x, int base, int point) {
    return tensor(x + base + point * ROW_STRIDE, extents<int, 32, 16>{}, array<int, 2>{1, ROW_STRIDE});
}

kernel void attention_forward(device bfloat* q [[buffer(0)]],
                              device bfloat* k [[buffer(1)]],
                              device bfloat* v [[buffer(2)]],
                              device const bool* mask [[buffer(3)]],
                              device bfloat* y [[buffer(4)]],
                              device float* lse [[buffer(5)]],
                              device float* full [[buffer(6)]],
                              uint3 group [[threadgroup_position_in_grid]]) {
    constexpr auto dot = matmul2d_descriptor(16, 16, 32, false, true);
    constexpr auto add =
        matmul2d_descriptor(16, 32, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dot, execution_simdgroup> score;
    matmul2d<add, execution_simdgroup> update;
    const int first = int(group.x) * 16;
    const int h = int(group.y), b = int(group.z);
    const int base = b * POINTS * ROW_STRIDE + h * 32, stats = (b * HEADS + h) * POINTS;
    // Slide the last tile back into bounds. Ignore overlapping keys in
    // the softmax and write only rows belonging to this workgroup.
    const int q0 = min(first, POINTS - 16);
    auto x = rows16(q, base, q0);
    auto left = score.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    left.load(x);
    auto weights = update.get_left_input_cooperative_tensor<float, bfloat, float>();
    auto logits = score.get_destination_cooperative_tensor<decltype(left), decltype(x), float>();
    auto result = update.get_destination_cooperative_tensor<decltype(weights), decltype(x), float>();
    threadgroup float tile[16 * 16];
    // Move FP32 probabilities between the score and output tensor layouts.
    auto probs = tensor(tile, extents<int, 16, 16>{}, array<int, 2>{1, 16});
    auto high = score.get_row_reduction_destination_cooperative_tensor<decltype(left), decltype(x), float>();
    auto sums = high, correction = high, temp = high;
    for (uint i = 0; i < result.get_capacity(); ++i) result[i] = 0;
    for (uint i = 0; i < high.get_capacity(); ++i) {
        high[i] = -1e30f;
        sums[i] = 0;
    }
// Each tile can raise the row maximum. Rescale the running numerator
// and denominator before adding its contributions in the new units.
#pragma clang loop unroll(disable)
    for (int step = 0; step < POINTS; step += 16) {
        const int k0 = min(step, POINTS - 16);
        auto key = rows16(k, base, k0), value = rows16(v, base, k0);
        score.run(left, key, logits);
        for (uint i = 0; i < logits.get_capacity(); ++i) {
            if (!logits.is_valid_element(i)) continue;
            int col = k0 + logits.get_multidimensional_index(i)[0];
            logits[i] = col >= step && mask[b * POINTS + col] ? logits[i] * LOG_SCALE : -INFINITY;
        }
        reduce_rows(logits, temp, reduction_operation::max, -1e30f);
        for (uint i = 0; i < high.get_capacity(); ++i) {
            float next = max(high[i], temp[i]);
            correction[i] = fast::exp2(high[i] - next);
            high[i] = next;
        }
        for (auto it = logits.begin(); it != logits.end(); ++it) *it = fast::exp2(*it - *high.map_iterator(it));
        reduce_rows(logits, temp);
        for (uint i = 0; i < sums.get_capacity(); ++i) sums[i] = fma(sums[i], correction[i], temp[i]);
        for (auto it = result.begin(); it != result.end(); ++it) *it *= *correction.map_iterator(it);
        for (uint i = 0; i < logits.get_capacity(); ++i) {
            if (!logits.is_valid_element(i)) continue;
            auto index = logits.get_multidimensional_index(i);
            tile[index[1] * 16 + index[0]] = float(logits[i]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        weights.load(probs);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        update.run(weights, value, result);
    }
    for (auto it = result.begin(); it != result.end(); ++it)
        *it *= fast::divide(1.0f, max(*sums.map_iterator(it), 1.0f));
    for (uint i = 0; i < result.get_capacity(); ++i) {
        if (!result.is_valid_element(i)) continue;
        auto index = result.get_multidimensional_index(i);
        const int row = q0 + index[1];
        if (row >= first) {
            y[base + row * ROW_STRIDE + index[0]] = bfloat(result[i]);
            full[base + row * ROW_STRIDE + index[0]] = result[i];
        }
    }
    // Broadcast row log partition functions to the tile, write only column zero.
    for (auto it = logits.begin(); it != logits.end(); ++it)
        *it = *high.map_iterator(it) + fast::log2(max(*sums.map_iterator(it), 1.0f));
    for (uint i = 0; i < logits.get_capacity(); ++i) {
        if (!logits.is_valid_element(i)) continue;
        auto index = logits.get_multidimensional_index(i);
        const int row = q0 + index[1];
        if (index[0] == 0 && row >= first) lse[stats + row] = logits[i];
    }
}

// The softmax correction for one row is dot(dY, Y) using unrounded Y.
kernel void center_rows(device const bfloat* dy [[buffer(0)]],
                        device const float* y [[buffer(1)]],
                        device float* dot [[buffer(2)]],
                        uint i [[thread_position_in_grid]]) {
    float center = simd_sum(float(dy[i]) * float(y[i]));
    if (i % 32 == 0) {
        uint k = i / 32;
        uint batch = k / (POINTS * HEADS), head = k % HEADS, point = k / HEADS % POINTS;
        dot[(batch * HEADS + head) * POINTS + point] = center;
    }
}

// Query pass uses [query, key]. The K/V pass uses its transpose so every
// output tile has a single writer. Recompute P directly from the saved LSE.
template <bool kv>
inline void differentiate(device bfloat* q,
                          device bfloat* k,
                          device bfloat* v,
                          device const bool* mask,
                          device bfloat* dy,
                          device const float* lse,
                          device const float* center,
                          device bfloat* grad,
                          device bfloat* dv,
                          threadgroup float* tile,
                          uint3 group) {
    constexpr auto dot = matmul2d_descriptor(16, 16, 32, false, true);
    constexpr auto add =
        matmul2d_descriptor(16, 32, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dot, execution_simdgroup> score;
    matmul2d<add, execution_simdgroup> update;
    const int first = int(group.x) * 16, start = min(first, POINTS - 16);
    const int h = int(group.y), b = int(group.z);
    const int base = b * POINTS * ROW_STRIDE + h * 32, stats = (b * HEADS + h) * POINTS;
    auto x = rows16(kv ? k : q, base, start);
    auto z = rows16(kv ? v : dy, base, start);
    auto left = score.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto deriv = left;
    left.load(x);
    deriv.load(z);
    auto weights = update.get_left_input_cooperative_tensor<float, bfloat, float>();
    auto p = score.get_destination_cooperative_tensor<decltype(left), decltype(x), float>();
    auto dp = p;
    auto dqk = update.get_destination_cooperative_tensor<decltype(weights), decltype(x), float>();
    auto dvalue = dqk;
    auto probs = tensor(tile, extents<int, 16, 16>{}, array<int, 2>{1, 16});
    for (uint i = 0; i < dqk.get_capacity(); ++i) {
        dqk[i] = 0;
        if constexpr (kv) dvalue[i] = 0;
    }
#pragma clang loop unroll(disable)
    for (int step = 0; step < POINTS; step += 16) {
        const int k0 = min(step, POINTS - 16);
        auto other = rows16(kv ? q : k, base, k0);
        auto dz = rows16(kv ? dy : v, base, k0);
        score.run(left, other, p);
        score.run(deriv, dz, dp);
        for (uint i = 0; i < p.get_capacity(); ++i) {
            if (!p.is_valid_element(i)) continue;
            auto index = p.get_multidimensional_index(i);
            int row = start + index[1], col = k0 + index[0];
            int query = kv ? col : row, key = kv ? row : col;
            float prob = col >= step && mask[b * POINTS + key]
                             ? fast::exp2(fma(p[i], LOG_SCALE, -lse[stats + query]))
                             : 0;
            // Convert dP to dScore. Only the value derivative also needs P.
            p[i] = prob * (dp[i] - center[stats + query]);
            if constexpr (kv) tile[index[1] * 16 + index[0]] = float(prob);
        }
        if constexpr (kv) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            weights.load(probs);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            update.run(weights, dz, dvalue);
        }
        for (uint i = 0; i < p.get_capacity(); ++i) {
            if (!p.is_valid_element(i)) continue;
            auto index = p.get_multidimensional_index(i);
            tile[index[1] * 16 + index[0]] = float(p[i]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        weights.load(probs);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        update.run(weights, other, dqk);
    }
    for (uint i = 0; i < dqk.get_capacity(); ++i) {
        if (!dqk.is_valid_element(i)) continue;
        auto index = dqk.get_multidimensional_index(i);
        int row = start + index[1], dst = base + row * ROW_STRIDE + index[0];
        if (row >= first) {
            grad[dst] = bfloat(dqk[i] * SCALE);
            if constexpr (kv) dv[dst] = bfloat(dvalue[i]);
        }
    }
}

kernel void query_grad(device bfloat* q [[buffer(0)]],
                       device bfloat* k [[buffer(1)]],
                       device bfloat* v [[buffer(2)]],
                       device const bool* mask [[buffer(3)]],
                       device bfloat* dy [[buffer(4)]],
                       device const float* lse [[buffer(5)]],
                       device const float* center [[buffer(6)]],
                       device bfloat* dq [[buffer(7)]],
                       uint3 group [[threadgroup_position_in_grid]]) {
    threadgroup float tile[16 * 16];
    differentiate<false>(q, k, v, mask, dy, lse, center, dq, dq, tile, group);
}

kernel void key_value_grad(device bfloat* q [[buffer(0)]],
                           device bfloat* k [[buffer(1)]],
                           device bfloat* v [[buffer(2)]],
                           device const bool* mask [[buffer(3)]],
                           device bfloat* dy [[buffer(4)]],
                           device const float* lse [[buffer(5)]],
                           device const float* center [[buffer(6)]],
                           device bfloat* dk [[buffer(7)]],
                           device bfloat* dv [[buffer(8)]],
                           uint3 group [[threadgroup_position_in_grid]]) {
    threadgroup float tile[16 * 16];
    differentiate<true>(q, k, v, mask, dy, lse, center, dk, dv, tile, group);
}
