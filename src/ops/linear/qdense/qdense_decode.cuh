#pragma once

// Q5/Q6 G64 RowSplit x BF16 for one to four activation columns of a K = 256 * n weight: one warp
// per output row reads the row's codes, high plane and scales straight from global memory, 256
// values a phase (128 code bytes, 32 or 64 high bytes, four scales). The Q5/Q6 counterpart of
// q8_decode_kernel; a CTA holds RowsPerCta rows. Lane 0 hands the row's fp32 sums to `store`.

#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/warp.cuh"
#include "ops/linear/q6/q6_rowsplit_storage.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace ninfer::ops::detail {

struct QDenseQ5Codec {
    static constexpr int kHighBytesPerPhase = 32;

    __device__ static __forceinline__ void decode(const std::uint8_t* code_phase,
                                                  const std::uint8_t* high_phase, int lane,
                                                  std::uint32_t scale_bits, float (&w)[8]) {
        const std::uint32_t word =
            *reinterpret_cast<const std::uint32_t*>(code_phase + lane * 4);
        const std::uint32_t hc = static_cast<std::uint32_t>(high_phase[lane]) ^ 0xffu;
        const float scale      = __half2float(__ushort_as_half(scale_bits));
        const __half2 bias     = __half2half2(__ushort_as_half(0x6410)); // 1040.0
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            std::uint32_t bits = ((word >> (4 * p)) & 0x000f000fu) | 0x64006400u;
            bits |= (((hc >> p) & 1u) << 4) | (((hc >> (p + 4)) & 1u) << 20);
            const __half2 h = __hsub2(half2_from_bits(bits), bias);
            const float2 f  = __half22float2(h);
            w[p]            = f.x * scale;
            w[p + 4]        = f.y * scale;
        }
    }
};

struct QDenseQ6Codec {
    static constexpr int kHighBytesPerPhase = 64;

    __device__ static __forceinline__ void decode(const std::uint8_t* code_phase,
                                                  const std::uint8_t* high_phase, int lane,
                                                  std::uint32_t scale_bits, float (&w)[8]) {
        const std::uint32_t word =
            *reinterpret_cast<const std::uint32_t*>(code_phase + lane * 4);
        const std::uint16_t high =
            *reinterpret_cast<const std::uint16_t*>(high_phase + lane * 2);
        Q6SimtDecodeAtom::decode_eight(word, high, static_cast<std::uint16_t>(scale_bits), w);
    }
};

template <class Codec, int K, int Tokens, int RowsPerCta, class Store>
__global__ __launch_bounds__(RowsPerCta * 32, 2) void
qdense_decode_kernel(const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
                     const std::uint8_t* __restrict__ high,
                     const std::uint8_t* __restrict__ scales, std::int32_t rows, Store store) {
    static_assert(K > 0 && (K % 256) == 0 && Tokens >= 1 && RowsPerCta * 32 <= 1024);
    constexpr int kPhases       = K / 256;
    constexpr int kGroupsPerRow = K / 64;

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int row  = static_cast<int>(blockIdx.x) * RowsPerCta + warp;
    if (row >= rows) { return; }
    const std::uint8_t* code_row = codes + static_cast<std::int64_t>(row) * (K / 2);
    const std::uint8_t* high_row =
        high + static_cast<std::int64_t>(row) * kPhases * Codec::kHighBytesPerPhase;
    const std::uint8_t* scale_row = scales + static_cast<std::int64_t>(row) * kGroupsPerRow * 2;

    float acc[Tokens];
#pragma unroll
    for (int i = 0; i < Tokens; ++i) { acc[i] = 0.0f; }

#pragma unroll
    for (int phase = 0; phase < kPhases; ++phase) {
        std::uint32_t scale_bits = 0;
        if (lane < 4) {
            scale_bits = *reinterpret_cast<const std::uint16_t*>(
                scale_row + static_cast<std::int64_t>(phase * 4 + lane) * 2);
        }
        scale_bits = __shfl_sync(0xffffffffu, scale_bits, lane >> 3);
        float w[8];
        Codec::decode(code_row + phase * 128, high_row + phase * Codec::kHighBytesPerPhase, lane,
                      scale_bits, w);
        const std::int64_t xoff = static_cast<std::int64_t>(phase) * 256 + lane * 8;
#pragma unroll
        for (int tt = 0; tt < Tokens; ++tt) {
            const uint4 xv  = load_vec<uint4>(x + static_cast<std::int64_t>(tt) * K + xoff);
            const float2 f0 = bf16x2_bits_to_float2(xv.x);
            const float2 f1 = bf16x2_bits_to_float2(xv.y);
            const float2 f2 = bf16x2_bits_to_float2(xv.z);
            const float2 f3 = bf16x2_bits_to_float2(xv.w);
            acc[tt]         = fmaf(w[0], f0.x, acc[tt]);
            acc[tt]         = fmaf(w[1], f0.y, acc[tt]);
            acc[tt]         = fmaf(w[2], f1.x, acc[tt]);
            acc[tt]         = fmaf(w[3], f1.y, acc[tt]);
            acc[tt]         = fmaf(w[4], f2.x, acc[tt]);
            acc[tt]         = fmaf(w[5], f2.y, acc[tt]);
            acc[tt]         = fmaf(w[6], f3.x, acc[tt]);
            acc[tt]         = fmaf(w[7], f3.y, acc[tt]);
        }
    }

#pragma unroll
    for (int tt = 0; tt < Tokens; ++tt) { acc[tt] = warp_reduce_sum(acc[tt]); }
    if (lane == 0) { store.template store<Tokens>(row, acc); }
}

} // namespace ninfer::ops::detail
