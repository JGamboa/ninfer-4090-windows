#pragma once

// Q8G32 RowSplit GEMV for narrow projections with a handful of live columns (T <= TMax), where a
// 16-row tensor-core tile or a 32-row SIMT block would leave most of the GPU idle: the
// hyper-connection mixer projections [256,8192] and [8192,256] move 2-4 MB of weights per call.
//
// A CTA owns RowGroups * RowsPerWarp output rows. KWarps warps cooperate on each row group by
// splitting K; each lane streams ValuesPerLane consecutive codes per phase for every row it owns
// (all loads of a phase are issued before any arithmetic), applies the FP16 group scale once per
// lane segment and accumulates TMax columns in FP32. Warp shuffles and a small shared reduction
// combine the partial sums; the output is one BF16 rounding of the FP32 total.

#include "core/tensor.h"
#include "core/weight.h"
#include "ops/common/memory.cuh"
#include "ops/common/warp.cuh"

#include "core/device.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace ninfer::ops::detail {

template <int ValuesPerLane, int KWarps, int RowGroups, int RowsPerWarp, int TMax>
struct Q8FewRowsSchedule {
    static_assert(ValuesPerLane == 8 || ValuesPerLane == 16);
    static_assert(KWarps > 0 && RowGroups > 0 && RowsPerWarp > 0 && TMax > 0);
    static_assert(KWarps * RowGroups <= 32);

    static constexpr int kValuesPerLane = ValuesPerLane;
    static constexpr int kKWarps        = KWarps;
    static constexpr int kRowGroups     = RowGroups;
    static constexpr int kRowsPerWarp   = RowsPerWarp;
    static constexpr int kTMax          = TMax;
    static constexpr int kThreads       = KWarps * RowGroups * 32;
    static constexpr int kRowsPerCta    = RowGroups * RowsPerWarp;
};

template <class Geometry, class Schedule>
__global__ __launch_bounds__(Schedule::kThreads) void q8_few_rows_gemv_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, __nv_bfloat16* __restrict__ out,
    std::int32_t tokens) {
    constexpr int N   = Geometry::kOutputRows;
    constexpr int K   = Geometry::kInputRows;
    constexpr int V   = Schedule::kValuesPerLane;
    constexpr int KW  = Schedule::kKWarps;
    constexpr int RG  = Schedule::kRowGroups;
    constexpr int R   = Schedule::kRowsPerWarp;
    constexpr int T   = Schedule::kTMax;
    constexpr int kPerWarp = 32 * V;
    static_assert((K % (KW * kPerWarp)) == 0, "K must tile into whole warp phases");
    static_assert((N % Schedule::kRowsPerCta) == 0);
    constexpr int kPhases = K / (KW * kPerWarp);
    using Codes           = std::conditional_t<V == 16, uint4, uint2>;

    __shared__ float partials[KW > 1 ? RG : 1][KW > 1 ? KW : 1][R * T];

    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int group = warp / KW;
    const int split = warp - group * KW;
    const int row0  = (static_cast<int>(blockIdx.x) * RG + group) * R;

    float acc[R][T];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) { acc[r][t] = 0.0F; }
    }

#pragma unroll
    for (int phase = 0; phase < kPhases; ++phase) {
        const int k0 = (phase * KW + split) * kPerWarp + lane * V;

        Codes packed[R];
        float scale[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const std::int64_t row = row0 + r;
            packed[r] = __ldg(reinterpret_cast<const Codes*>(codes + row * K + k0));
            const std::uint16_t bits = __ldg(reinterpret_cast<const std::uint16_t*>(
                scales + (row * (K / 32) + (k0 >> 5)) * 2));
            scale[r] = __half2float(__ushort_as_half(bits));
        }

#pragma unroll
        for (int t = 0; t < T; ++t) {
            // Columns beyond the live extent re-read column 0 and are never stored.
            const int column = t < tokens ? t : 0;
            const __nv_bfloat16* xp = x + static_cast<std::int64_t>(column) * K + k0;
            float xv[V];
#pragma unroll
            for (int v = 0; v < V; v += 8) {
                const uint4 raw = __ldg(reinterpret_cast<const uint4*>(xp + v));
                const std::uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    xv[v + 2 * w]     = __uint_as_float(words[w] << 16);
                    xv[v + 2 * w + 1] = __uint_as_float(words[w] & 0xffff0000u);
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const std::uint32_t* word = reinterpret_cast<const std::uint32_t*>(&packed[r]);
                float partial             = 0.0F;
#pragma unroll
                for (int i = 0; i < V; ++i) {
                    const auto code = static_cast<std::int8_t>(word[i >> 2] >> ((i & 3) * 8));
                    partial = fmaf(static_cast<float>(code), xv[i], partial);
                }
                acc[r][t] = fmaf(partial, scale[r], acc[r][t]);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) { acc[r][t] = warp_reduce_sum(acc[r][t]); }
    }

    if constexpr (KW == 1) {
        if (lane == 0) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                if (t < tokens) {
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        out[static_cast<std::int64_t>(t) * N + row0 + r] =
                            __float2bfloat16_rn(acc[r][t]);
                    }
                }
            }
        }
    } else {
        if (lane == 0) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int t = 0; t < T; ++t) { partials[group][split][r * T + t] = acc[r][t]; }
            }
        }
        __syncthreads();
        if (split == 0) {
            for (int index = lane; index < R * T; index += 32) {
                const int r = index / T;
                const int t = index - r * T;
                float total = 0.0F;
#pragma unroll
                for (int s = 0; s < KW; ++s) { total += partials[group][s][index]; }
                if (t < tokens) {
                    out[static_cast<std::int64_t>(t) * N + row0 + r] = __float2bfloat16_rn(total);
                }
            }
        }
    }
}

template <class Geometry, class Schedule>
void launch_q8_few_rows_gemv(const Tensor& x, const Weight& weight, Tensor& out,
                             cudaStream_t stream) {
    static_assert(Schedule::kRowsPerCta > 0 && (Geometry::kOutputRows % Schedule::kRowsPerCta) == 0);
    const std::int32_t tokens = x.ne[1];
    if (tokens > Schedule::kTMax) {
        throw std::invalid_argument("q8 few-rows GEMV: T exceeds the compiled column capacity");
    }
    if (weight.padded_shape[1] != Geometry::kInputRows) {
        throw std::invalid_argument("q8 few-rows GEMV: padded K differs from the registered geometry");
    }
    q8_few_rows_gemv_kernel<Geometry, Schedule>
        <<<Geometry::kOutputRows / Schedule::kRowsPerCta, Schedule::kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const std::uint8_t*>(weight.qdata),
            static_cast<const std::uint8_t*>(weight.scales), static_cast<__nv_bfloat16*>(out.data),
            tokens);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
