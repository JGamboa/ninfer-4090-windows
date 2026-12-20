#include "ops/linear_fq4/fq4_launch.h"

#include "core/device.h"
#include "ops/common/mma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

// Fractional-Q4 weight x INT8 activation GEMM on INT8 tensor cores (mma.m16n8k32.s8).
//
// Weight rows are the MMA M axis, tokens the N axis. The K order inside every 128-weight chunk is
// permuted identically in A and B (the dot product is order independent): quad member t of the
// MMA lane layout owns weights [32t, 32t+32) of the chunk, loaded as one 16-byte vector per row.
// Word j (8 weights) of that vector feeds MMA step j: the low nibbles (even weights) form the
// a0/a1 registers, the high nibbles (odd weights) the a2/a3 registers. The activation is stored
// as e0,e2,e4,e6,e1,e3,e5,e7 per 8-element unit so that its two 32-bit words are exactly b0/b1.
//
// Per 256-weight group the integer accumulator starts at zero and is folded into the FP32 result
// with the group scale and the fractional zero point:
//     f += scale * (acc + offset * group_sum)

namespace ninfer::ops::detail {
namespace {

__device__ __forceinline__ uint4 ld_stream(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ unsigned lo_nibbles(unsigned w) { return w & 0x0f0f0f0fu; }
__device__ __forceinline__ unsigned hi_nibbles(unsigned w) { return (w >> 4) & 0x0f0f0f0fu; }

// Everything one warp needs for one 256-weight group: two 128-weight chunks of A and B plus the
// group scale/offset and the group sums.
template <int MT, int NT>
struct GroupFrag {
    uint4 a[2][MT][2]; // [chunk][m-tile][row g / row g+8]
    uint4 b[2][NT][2]; // [chunk][n-tile][bytes 0..15 / 16..31]
    uint32_t so[MT][2];
    int2 gs[NT];
};

template <int MT, int NT, int WM, int WN, int WK, bool PREFETCH>
__global__ void __launch_bounds__(32 * WM * WN * WK)
    fq4_gemm_kernel(Fq4GemmArgs args) {
    constexpr int kWarps       = WM * WN * WK;
    constexpr int kRowsPerCta  = 16 * MT * WM;
    constexpr int kTokPerCta   = 8 * NT * WN;
    constexpr int kFragFloats  = MT * NT * 4 * 32;

    extern __shared__ float smem_red[];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wk   = warp % WK;
    const int wn   = (warp / WK) % WN;
    const int wm   = warp / (WK * WN);
    const int gq   = lane >> 2;
    const int tq   = lane & 3;

    const int n      = args.n;
    const int k      = args.k;
    const int tokens = args.tokens;
    const int groups = k >> 8;

    const int row_block = blockIdx.y * kRowsPerCta;
    const int tok_block = blockIdx.x * kTokPerCta;

    const std::uint8_t* a_ptr[MT][2];
    const std::uint32_t* so_ptr[MT][2];
    bool m_valid[MT];
    int m_row0[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int row0  = row_block + (wm * MT + mt) * 16;
        m_valid[mt]     = row0 < n;
        m_row0[mt]      = row0;
        const int rload = min(row0, n - 16);
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const std::size_t row = static_cast<std::size_t>(rload + gq + 8 * r);
            a_ptr[mt][r]  = args.codes + row * (k >> 1) + 16 * tq;
            so_ptr[mt][r] = args.scale_offset + row * groups;
        }
    }
    const std::int8_t* b_ptr[NT];
    const std::int32_t* gs_ptr[NT];
    int tok_c[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int tile_tok = tok_block + (wn * NT + nt) * 8;
        const int tok_b    = min(tile_tok + gq, tokens - 1);
        b_ptr[nt]          = args.xq + static_cast<std::size_t>(tok_b) * k + 32 * tq;
        tok_c[nt]          = tile_tok + 2 * tq;
        gs_ptr[nt]         = args.group_sum + static_cast<std::size_t>(min(tok_c[nt], tokens - 1)) * groups;
    }

    float f[MT][NT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) f[mt][nt][e] = 0.0F;

    // Group gi of this warp is group wk + gi*WK.
    const int my_groups = (groups > wk) ? (groups - wk + WK - 1) / WK : 0;

    auto load_group = [&](GroupFrag<MT, NT>& fr, int gi) {
        const int grp = wk + gi * WK;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int chunk = 2 * grp + c;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    fr.a[c][mt][r] = ld_stream(a_ptr[mt][r] + static_cast<std::size_t>(chunk) * 64);
                }
            }
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const std::int8_t* p = b_ptr[nt] + static_cast<std::size_t>(chunk) * 128;
                fr.b[c][nt][0]       = __ldg(reinterpret_cast<const uint4*>(p));
                fr.b[c][nt][1]       = __ldg(reinterpret_cast<const uint4*>(p + 16));
            }
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
            for (int r = 0; r < 2; ++r) { fr.so[mt][r] = __ldg(so_ptr[mt][r] + grp); }
        }
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int t1 = min(tok_c[nt] + 1, tokens - 1);
            fr.gs[nt].x  = __ldg(gs_ptr[nt] + grp);
            fr.gs[nt].y  = __ldg(args.group_sum + static_cast<std::size_t>(t1) * groups + grp);
        }
    };

    auto compute_group = [&](const GroupFrag<MT, NT>& fr) {
        int acc[MT][NT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[mt][nt][e] = 0;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const unsigned w0 = reinterpret_cast<const unsigned*>(&fr.a[c][mt][0])[j];
                    const unsigned w1 = reinterpret_cast<const unsigned*>(&fr.a[c][mt][1])[j];
                    const unsigned a0 = lo_nibbles(w0);
                    const unsigned a1 = lo_nibbles(w1);
                    const unsigned a2 = hi_nibbles(w0);
                    const unsigned a3 = hi_nibbles(w1);
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        const unsigned* bw = reinterpret_cast<const unsigned*>(&fr.b[c][nt][j >> 1]);
                        mma_s8(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3], a0,
                               a1, a2, a3, bw[(j & 1) * 2], bw[(j & 1) * 2 + 1]);
                    }
                }
            }
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const float s0 = __half2float(__ushort_as_half(static_cast<unsigned short>(fr.so[mt][0] & 0xffffu)));
            const float o0 = __half2float(__ushort_as_half(static_cast<unsigned short>(fr.so[mt][0] >> 16)));
            const float s1 = __half2float(__ushort_as_half(static_cast<unsigned short>(fr.so[mt][1] & 0xffffu)));
            const float o1 = __half2float(__ushort_as_half(static_cast<unsigned short>(fr.so[mt][1] >> 16)));
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const float g0 = static_cast<float>(fr.gs[nt].x);
                const float g1 = static_cast<float>(fr.gs[nt].y);
                f[mt][nt][0] += s0 * (static_cast<float>(acc[mt][nt][0]) + o0 * g0);
                f[mt][nt][1] += s0 * (static_cast<float>(acc[mt][nt][1]) + o0 * g1);
                f[mt][nt][2] += s1 * (static_cast<float>(acc[mt][nt][2]) + o1 * g0);
                f[mt][nt][3] += s1 * (static_cast<float>(acc[mt][nt][3]) + o1 * g1);
            }
        }
    };

    GroupFrag<MT, NT> fa;
    GroupFrag<MT, NT> fb;
    if constexpr (PREFETCH) {
        if (my_groups > 0) { load_group(fa, 0); }
        for (int gi = 0; gi < my_groups; gi += 2) {
            const bool has_b = gi + 1 < my_groups;
            if (has_b) { load_group(fb, gi + 1); }
            compute_group(fa);
            if (has_b) {
                if (gi + 2 < my_groups) { load_group(fa, gi + 2); }
                compute_group(fb);
            }
        }
    } else {
        for (int gi = 0; gi < my_groups; ++gi) {
            load_group(fa, gi);
            compute_group(fa);
        }
    }

    // Reduce the WK K-slices of every (wm, wn) tile into the wk == 0 warp.
    if constexpr (WK > 1) {
        if (wk != 0) {
            float* dst = smem_red + static_cast<std::size_t>(warp) * kFragFloats;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                    for (int e = 0; e < 4; ++e) dst[((mt * NT + nt) * 4 + e) * 32 + lane] = f[mt][nt][e];
        }
        __syncthreads();
        if (wk != 0) { return; }
#pragma unroll
        for (int w = 1; w < WK; ++w) {
            const float* src = smem_red + static_cast<std::size_t>(warp + w) * kFragFloats;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                    for (int e = 0; e < 4; ++e) f[mt][nt][e] += src[((mt * NT + nt) * 4 + e) * 32 + lane];
        }
    }

    __nv_bfloat16* out = static_cast<__nv_bfloat16*>(args.out);
    const __half* xs   = static_cast<const __half*>(args.x_scale);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int tok = tok_c[nt] + c;
            if (tok >= tokens) { continue; }
            const float sa = __half2float(xs[tok]);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                if (!m_valid[mt]) { continue; }
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const int row = m_row0[mt] + gq + 8 * r;
                    out[static_cast<std::size_t>(tok) * n + row] =
                        __float2bfloat16_rn(f[mt][nt][2 * r + c] * sa);
                }
            }
        }
    }
}

template <int MT, int NT, int WM, int WN, int WK, bool PREFETCH = true>
void launch(const Fq4GemmArgs& args, cudaStream_t stream) {
    constexpr int kRows    = 16 * MT * WM;
    constexpr int kTok     = 8 * NT * WN;
    constexpr int kThreads = 32 * WM * WN * WK;
    constexpr std::size_t kSmem =
        WK > 1 ? static_cast<std::size_t>(WM * WN * WK) * MT * NT * 4 * 32 * sizeof(float) : 0;
    if constexpr (kSmem > 48 * 1024) {
        CUDA_CHECK(cudaFuncSetAttribute(fq4_gemm_kernel<MT, NT, WM, WN, WK, PREFETCH>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(kSmem)));
    }
    const dim3 grid(static_cast<unsigned>((args.tokens + kTok - 1) / kTok),
                    static_cast<unsigned>((args.n + kRows - 1) / kRows));
    fq4_gemm_kernel<MT, NT, WM, WN, WK, PREFETCH><<<grid, kThreads, kSmem, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void launch_fq4_gemm(Fq4Route route, const Fq4GemmArgs& args, cudaStream_t stream) {
    switch (route) {
    case Fq4Route::Decode1: launch<1, 1, 1, 1, 8>(args, stream); return;
    case Fq4Route::Decode2: launch<1, 2, 1, 1, 8>(args, stream); return;
    case Fq4Route::Decode4: launch<1, 4, 1, 1, 4>(args, stream); return;
    case Fq4Route::Decode8: launch<1, 8, 1, 1, 4, false>(args, stream); return;
    case Fq4Route::Prefill: launch<2, 4, 4, 2, 1, false>(args, stream); return;
    }
}

} // namespace ninfer::ops::detail
