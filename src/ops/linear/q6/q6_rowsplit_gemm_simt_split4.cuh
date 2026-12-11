#pragma once

// Derived from branch `densequant` of this repository (40a1e464..117affe7), unchanged.

// Q6G64 RowSplit x BF16 four-warp split-K SIMT kernel for exact small column counts.
//
// out[N, T] = W[N, K] * x[K, T], T = kTokens, K = kSlabs * 1024 (a compile-time constant).
//
// One CTA (four warps) owns one output row. Each 1024-value slab of K is cut in four 256-value
// chunks, one per warp; lane L of warp c owns the eight consecutive values [256c + 8L, +8) of the
// slab, so a warp's loads cover 128 consecutive code bytes, 64 consecutive high-plane bytes and four
// scales, all straight from global memory. The four warp partials are summed through shared memory
// in a fixed order. This is the Q6 counterpart of q5_rowsplit_gemm_simt_split4_kernel; the decode
// atom is the one the SIMT GEMM uses, so both routes produce the same per-product weights.

#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/warp.cuh"
#include "ops/linear/q6/q6_rowsplit_storage.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace ninfer::ops::detail {

// Default output mapping: out[token * out_ld + row].
struct Q6Split4StoreEpilogue {
    template <int Tokens>
    __device__ __forceinline__ void operator()(__nv_bfloat16* out, std::int32_t out_ld,
                                               std::int32_t row,
                                               const float (&values)[Tokens]) const {
#pragma unroll
        for (int token = 0; token < Tokens; ++token) {
            out[static_cast<std::int64_t>(token) * out_ld + row] =
                __float2bfloat16_rn(values[token]);
        }
    }
};

template <int kTokens, int kSlabs, int kStride, class Epilogue = Q6Split4StoreEpilogue>
__launch_bounds__(128, 8) __global__
    void q6_rowsplit_gemm_simt_split4_kernel(const __nv_bfloat16* __restrict__ x,
                                             const std::uint8_t* __restrict__ codes,
                                             const std::uint8_t* __restrict__ high,
                                             const std::uint8_t* __restrict__ scales,
                                             __nv_bfloat16* __restrict__ out, std::int32_t rows,
                                             std::int32_t out_ld, std::int32_t padded_k,
                                             Epilogue epilogue = {}) {
    static_assert(kTokens > 0 && kSlabs > 0 && kStride >= kSlabs * 1024);

    __shared__ float s_part[4][kTokens];

    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int chunk = static_cast<int>(threadIdx.x) >> 5;
    const int row   = static_cast<int>(blockIdx.x);
    if (row >= rows) { return; }

    const int groups_padded      = padded_k / Q6RowSplitStorage::kGroupK;
    const std::uint8_t* code_row = codes + static_cast<std::int64_t>(row) * groups_padded *
                                               Q6RowSplitStorage::kCodeBytesPerGroup;
    const std::uint8_t* high_row = high + static_cast<std::int64_t>(row) * groups_padded *
                                              Q6RowSplitStorage::kHighBytesPerGroup;
    const std::uint8_t* scale_row = scales + static_cast<std::int64_t>(row) * groups_padded *
                                                 Q6RowSplitStorage::kScaleBytesPerGroup;

    float acc[kTokens];
#pragma unroll
    for (int i = 0; i < kTokens; ++i) { acc[i] = 0.0f; }

#pragma unroll
    for (int s = 0; s < kSlabs; ++s) {
        const std::uint32_t word = *reinterpret_cast<const std::uint32_t*>(
            code_row + static_cast<std::int64_t>(s) * 512 + chunk * 128 + lane * 4);
        const std::uint16_t high_bits = *reinterpret_cast<const std::uint16_t*>(
            high_row + static_cast<std::int64_t>(s) * 256 + chunk * 64 + lane * 2);
        const int group_in_slab = chunk * 4 + (lane >> 3);
        const std::uint16_t scale_bits = *reinterpret_cast<const std::uint16_t*>(
            scale_row + (static_cast<std::int64_t>(s) * 16 + group_in_slab) * 2);

        float w[8];
        Q6SimtDecodeAtom::decode_eight(word, high_bits, scale_bits, w);

        const std::int64_t xoff = static_cast<std::int64_t>(s) * 1024 + chunk * 256 + lane * 8;
#pragma unroll
        for (int tt = 0; tt < kTokens; ++tt) {
            const uint4 xv  = load_vec<uint4>(x + static_cast<std::int64_t>(tt) * kStride + xoff);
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
    for (int tt = 0; tt < kTokens; ++tt) {
        const float reduced = warp_reduce_sum(acc[tt]);
        if (lane == 0) { s_part[chunk][tt] = reduced; }
    }
    __syncthreads();

    if (chunk == 0 && lane < kTokens) {
        float sum = 0.0f;
#pragma unroll
        for (int p = 0; p < 4; ++p) { sum += s_part[p][lane]; }
        s_part[0][lane] = sum;
    }
    __syncthreads();
    if (chunk == 0 && lane == 0) { epilogue(out, out_ld, row, s_part[0]); }
}

} // namespace ninfer::ops::detail
