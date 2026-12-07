#pragma once

// Q8G32 RowSplit x int8 activation (A8G32) tensor-core GEMM for prefill widths.
//
// Semantics. The activation arrives quantized by a8_g32_quantize (per token and 32-column group
// g: s = amax / 127, q = rint(x * (127 / amax)) in [-127, 127]), aligned with the weight's 32-value
// groups. The weight codes are int8 operands as stored. For every output, each group's integer
// dot product d_g = sum c q is exact in int32 (one m16n8k32 s8 MMA), and the output is
// sum_g (w_scale_g * s_g) * d_g in FP32, one fused multiply-add per group in K order, before the
// BF16 store.
//
// Structure. A CTA of eight warps owns 128 weight rows and BN tokens and walks K in 64-value
// steps (two groups) through a cp.async pipeline of STAGES stages; codes and activation codes
// are copied to shared memory unchanged (no decode work) in rows of 64 bytes whose 16-byte chunks
// are XORed with (row >> 1) & 3, which makes the ldmatrix reads conflict-free. Every group's
// int32 sums start at kFloatMagic, so d_g is one exact FADD away from the sum's bits. The outputs
// go through a Q8 output functor (contiguous or split), as in q8_rowsplit_gemm_mma.cuh.

#include "core/device.h"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/linear/q8/q8_rowsplit_output.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail {

constexpr int kQ8A8Rows    = 128;
constexpr int kQ8A8Threads = 256;
constexpr int kQ8A8StepK   = 64;
// 1.5 * 2^23 as FP32 bits: kFloatMagic + d reinterpreted as a float is 12582912 + d exactly for
// |d| < 2^22 (a group's |d| <= 32 * 127 * 127).
constexpr int kQ8A8FloatMagic        = 0x4B400000;
constexpr float kQ8A8FloatMagicValue = 12582912.0f;

template <int BN_, int STAGES_>
struct Q8A8Schedule {
    static_assert(BN_ == 128 || BN_ == 64);
    static constexpr int BN        = BN_;
    static constexpr int STAGES    = STAGES_;
    static constexpr int kWarpsN   = BN / 32;
    static constexpr int kWarpsM   = 8 / kWarpsN;
    static constexpr int kWarpRows = kQ8A8Rows / kWarpsM;
    static constexpr int MT        = kWarpRows / 16;

    static constexpr int kWBytes     = kQ8A8Rows * kQ8A8StepK;
    static constexpr int kXBytes     = BN * kQ8A8StepK;
    static constexpr int kWsBytes    = kQ8A8Rows * 2 * 2; // two FP16 group scales per row
    static constexpr int kXsBytes    = 2 * BN * 4;        // two FP32 group scales per token
    static constexpr int kStageBytes = kWBytes + kXBytes + kWsBytes + kXsBytes;
    static constexpr std::size_t kSharedBytes = static_cast<std::size_t>(STAGES) * kStageBytes;
};

__device__ __forceinline__ unsigned q8a8_swizzled(int row, int chunk) {
    return static_cast<unsigned>(row * kQ8A8StepK + ((chunk ^ ((row >> 1) & 3)) << 4));
}

// `qx` [T, K] int8 token-major, `x_scale` [K / 32, T] FP32, `codes` the Q8 weight codes
// [rows, K] and `scales` its FP16 group scales [rows, K / 32]. K is a multiple of 64; the grid is
// (rows / 128, ceil(T / BN)).
template <class Cfg, class Output>
__global__ void __launch_bounds__(kQ8A8Threads, 1)
    q8_a8_gemm_mma_kernel(const std::int8_t* __restrict__ qx, const float* __restrict__ x_scale,
                          const std::uint8_t* __restrict__ codes,
                          const std::uint8_t* __restrict__ scales, Output output,
                          std::int32_t k, std::int32_t tokens) {
    constexpr int BN     = Cfg::BN;
    constexpr int STAGES = Cfg::STAGES;
    constexpr int MT     = Cfg::MT;
    extern __shared__ __align__(128) std::uint8_t q8a8_smem[];

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int lid  = lane & 3;
    const int wm   = warp % Cfg::kWarpsM;
    const int wn   = warp / Cfg::kWarpsM;

    const int m0     = output.row_begin(static_cast<int>(blockIdx.x), kQ8A8Rows);
    const int token0 = static_cast<int>(blockIdx.y) * BN;
    const int live   = min(BN, tokens - token0);
    const auto tile  = output.tile(m0);
    const int kg     = k / 32;
    const int steps  = k / kQ8A8StepK;

    const auto stage_base = [&](int stage) {
        return q8a8_smem + static_cast<std::size_t>(stage) * Cfg::kStageBytes;
    };

    // Copy items: 16-byte chunk (tid & 3) of row/token (tid >> 2) + 64 i.
    const auto issue = [&](int step, int stage) {
        std::uint8_t* base = stage_base(stage);
        const int k0       = step * kQ8A8StepK;
#pragma unroll
        for (int i = 0; i < kQ8A8Rows * 4 / kQ8A8Threads; ++i) {
            const int item  = tid + i * kQ8A8Threads;
            const int row   = item >> 2;
            const int chunk = item & 3;
            cp_async<16, Cache::cg>(
                base + q8a8_swizzled(row, chunk),
                codes + static_cast<std::int64_t>(m0 + row) * k + k0 + chunk * 16);
        }
#pragma unroll
        for (int i = 0; i < (BN * 4 + kQ8A8Threads - 1) / kQ8A8Threads; ++i) {
            const int item  = tid + i * kQ8A8Threads;
            const int token = item >> 2;
            const int chunk = item & 3;
            const bool ok   = token < live;
            cp_async_zfill<16, Cache::cg>(
                base + Cfg::kWBytes + q8a8_swizzled(token, chunk),
                qx + static_cast<std::int64_t>(ok ? token0 + token : token0) * k + k0 + chunk * 16,
                ok ? 16 : 0);
        }
        if (tid < kQ8A8Rows) {
            cp_async<4, Cache::ca>(base + Cfg::kWBytes + Cfg::kXBytes + tid * 4,
                                   scales + (static_cast<std::int64_t>(m0 + tid) * kg + 2 * step) * 2);
        }
#pragma unroll
        for (int i = 0; i < (2 * BN + kQ8A8Threads - 1) / kQ8A8Threads; ++i) {
            const int item = tid + i * kQ8A8Threads; // group-major over tokens
            if (item >= 2 * BN) { break; }
            const int group = item / BN;
            const int token = item % BN;
            const bool ok   = token < live;
            cp_async_zfill<4, Cache::ca>(
                base + Cfg::kWBytes + Cfg::kXBytes + Cfg::kWsBytes + item * 4,
                x_scale + static_cast<std::int64_t>(2 * step + group) * tokens +
                    (ok ? token0 + token : token0),
                ok ? 4 : 0);
        }
    };

    // Fragment byte offsets of slice 0; slice s sits at the chunk pair (2 s, 2 s + 1), i.e. the
    // slice-0 offset with the chunk index XOR (2 s) (the swizzle value (row >> 1) & 3 is the same
    // for every tile of 16 rows).
    const int a_row = wm * Cfg::kWarpRows + (lane & 7) + ((lane >> 3) & 1) * 8;
    const int a_chk = lane >> 4;
    const int b_tok = wn * 32 + (lane >> 4) * 8 + (lane & 7);
    const int b_chk = (lane >> 3) & 1;

    float acc[MT][4][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[mt][nt][e] = 0.0f;

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < steps) { issue(s, s); }
        cp_commit();
    }

    for (int step = 0; step < steps; ++step) {
        cp_wait<STAGES - 2>();
        __syncthreads();
        {
            const int next = step + STAGES - 1;
            if (next < steps) { issue(next, next % STAGES); }
            cp_commit();
        }
        std::uint8_t* base = stage_base(step % STAGES);
        const unsigned sw  = smem_addr(base);
        const unsigned sx  = sw + Cfg::kWBytes;
        const __half* ws   = reinterpret_cast<const __half*>(base + Cfg::kWBytes + Cfg::kXBytes);
        const float* xs =
            reinterpret_cast<const float*>(base + Cfg::kWBytes + Cfg::kXBytes + Cfg::kWsBytes);
#pragma unroll
        for (int slice = 0; slice < 2; ++slice) {
            unsigned b[4][2];
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                ldmatrix_x4(b[2 * np][0], b[2 * np][1], b[2 * np + 1][0], b[2 * np + 1][1],
                            sx + q8a8_swizzled(b_tok + np * 16, 2 * slice + b_chk));
            }
            int g[MT][4][4];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                unsigned a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3,
                            sw + q8a8_swizzled(a_row + mt * 16, 2 * slice + a_chk));
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    mma_s8_from(g[mt][nt][0], g[mt][nt][1], g[mt][nt][2], g[mt][nt][3], a0, a1,
                                a2, a3, b[nt][0], b[nt][1], kQ8A8FloatMagic, kQ8A8FloatMagic,
                                kQ8A8FloatMagic, kQ8A8FloatMagic);
                }
            }
            float rs[MT][2];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    rs[mt][h] = __half2float(ws[(wm * Cfg::kWarpRows + mt * 16 + gid + h * 8) * 2 +
                                                slice]);
                }
            }
            float ts[4][2];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    ts[nt][h] = xs[slice * BN + wn * 32 + nt * 8 + 2 * lid + h];
                }
            }
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float unit = rs[mt][e >> 1] * ts[nt][e & 1];
                        acc[mt][nt][e]   = fmaf(unit,
                                                __int_as_float(g[mt][nt][e]) - kQ8A8FloatMagicValue,
                                                acc[mt][nt][e]);
                    }
                }
            }
        }
    }
    cp_wait<0>();

#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int r0 = m0 + wm * Cfg::kWarpRows + mt * 16 + gid;
        const int r1 = r0 + 8;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c0 = token0 + wn * 32 + nt * 8 + 2 * lid;
            const int c1 = c0 + 1;
            if (c0 < tokens) {
                *tile.at(r0, c0) = __float2bfloat16_rn(acc[mt][nt][0]);
                *tile.at(r1, c0) = __float2bfloat16_rn(acc[mt][nt][2]);
            }
            if (c1 < tokens) {
                *tile.at(r0, c1) = __float2bfloat16_rn(acc[mt][nt][1]);
                *tile.at(r1, c1) = __float2bfloat16_rn(acc[mt][nt][3]);
            }
        }
    }
}

template <class Cfg, class Output>
void launch_q8_a8_gemm(const std::int8_t* qx, const float* x_scale, const std::uint8_t* codes,
                       const std::uint8_t* scales, Output output, std::int32_t rows,
                       std::int32_t k, std::int32_t tokens, cudaStream_t stream) {
    static const bool opted_in = [] {
        CUDA_CHECK(cudaFuncSetAttribute(q8_a8_gemm_mma_kernel<Cfg, Output>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(Cfg::kSharedBytes)));
        return true;
    }();
    (void)opted_in;
    const dim3 grid(static_cast<unsigned>(rows / kQ8A8Rows),
                    static_cast<unsigned>((tokens + Cfg::BN - 1) / Cfg::BN), 1u);
    q8_a8_gemm_mma_kernel<Cfg, Output>
        <<<grid, kQ8A8Threads, Cfg::kSharedBytes, stream>>>(qx, x_scale, codes, scales, output, k,
                                                            tokens);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
