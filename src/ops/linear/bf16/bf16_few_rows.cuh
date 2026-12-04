#pragma once

// Contiguous BF16 x BF16 SIMT projection for a compiled output of at most a few rows and a large
// contraction (for example [4,8192]). A tensor-core row tile would be mostly padding there, and
// grouping rows by CTA would leave one CTA for the whole matrix. Each CTA instead owns
// TokensPerCta tokens; KWarps warps cooperate on every token by splitting K, each lane holds all
// Rows accumulators, and the weight rows stream through the cache shared by the CTAs.

#include "ops/linear/bf16/bf16_gemv.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

template <int KWarps, int TokensPerCta>
struct Bf16FewRowsSchedule {
    static_assert(KWarps > 0 && TokensPerCta > 0);
    static_assert(KWarps * TokensPerCta <= 32);

    static constexpr int kKWarps       = KWarps;
    static constexpr int kTokensPerCta = TokensPerCta;
    static constexpr int kThreads      = KWarps * TokensPerCta * 32;
    static constexpr int kValues       = 8;
    static constexpr int kChains       = 2;
};

template <class Geometry, class Schedule>
__global__ __launch_bounds__(Schedule::kThreads) void bf16_few_rows_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out, std::int32_t tokens) {
    constexpr int R              = Geometry::kOutputRows;
    constexpr int K              = Geometry::kInputRows;
    constexpr int KW             = Schedule::kKWarps;
    constexpr int V              = Schedule::kValues;
    constexpr int kValuesPerWarp = kWarpSize * V;
    static_assert(R <= 8);
    static_assert((K % (KW * kValuesPerWarp)) == 0);
    constexpr int kPhases = K / (KW * kValuesPerWarp);
    using Pack            = Bf16GemvPack<V>;

    __shared__ float partials[Schedule::kTokensPerCta][R][KW];

    const int lane      = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
    const int warp      = static_cast<int>(threadIdx.x) / kWarpSize;
    const int local     = warp / KW;
    const int split     = warp - local * KW;
    const int token     = static_cast<int>(blockIdx.x) * Schedule::kTokensPerCta + local;
    const bool live     = token < tokens;
    const auto* x_token = x + static_cast<std::int64_t>(live ? token : 0) * K;

    float accumulators[R][Schedule::kChains] = {};
#pragma unroll 4
    for (int phase = 0; phase < kPhases; ++phase) {
        const int offset = (phase * KW + split) * kValuesPerWarp + lane * V;
        const Pack x_values = load_bf16_pack<V>(x_token + offset);
#pragma unroll
        for (int row = 0; row < R; ++row) {
            const Pack w_values =
                load_bf16_pack<V>(weight + static_cast<std::int64_t>(row) * K + offset);
            accumulate_bf16_packs(w_values, x_values, accumulators[row]);
        }
    }

    float totals[R];
#pragma unroll
    for (int row = 0; row < R; ++row) {
        float sum = 0.0F;
#pragma unroll
        for (int chain = 0; chain < Schedule::kChains; ++chain) { sum += accumulators[row][chain]; }
        totals[row] = warp_reduce_sum(sum);
    }

    if constexpr (KW == 1) {
        if (lane == 0 && live) {
#pragma unroll
            for (int row = 0; row < R; ++row) {
                out[static_cast<std::int64_t>(token) * R + row] = __float2bfloat16_rn(totals[row]);
            }
        }
    } else {
        if (lane == 0) {
#pragma unroll
            for (int row = 0; row < R; ++row) { partials[local][row][split] = totals[row]; }
        }
        __syncthreads();
        if (split == 0) {
#pragma unroll
            for (int row = 0; row < R; ++row) {
                const float partial = lane < KW ? partials[local][row][lane] : 0.0F;
                const float total   = warp_reduce_sum(partial);
                if (lane == 0 && live) {
                    out[static_cast<std::int64_t>(token) * R + row] = __float2bfloat16_rn(total);
                }
            }
        }
    }
}

} // namespace ninfer::ops::detail
