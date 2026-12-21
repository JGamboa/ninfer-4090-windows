#include "ops/linear_fq4/fq4_launch.h"

#include "core/device.h"
#include "ops/common/mma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <stdexcept>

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

    // Output part of each 16-row tile (a tile never straddles a part boundary).
    __nv_bfloat16* m_out[MT];
    int m_rows[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        __nv_bfloat16* base = static_cast<__nv_bfloat16*>(args.out);
        int begin           = 0;
        int end             = args.parts > 1 ? args.part_end[0] : n;
#pragma unroll
        for (int p = 1; p < kFq4MaxParts; ++p) {
            if (p < args.parts && m_row0[mt] >= args.part_end[p - 1]) {
                base  = static_cast<__nv_bfloat16*>(args.part_out[p - 1]);
                begin = args.part_end[p - 1];
                end   = (p + 1 < args.parts) ? args.part_end[min(p, kFq4MaxParts - 2)] : n;
            }
        }
        m_out[mt]  = base - begin;
        m_rows[mt] = end - begin;
    }
    const __half* xs = static_cast<const __half*>(args.x_scale);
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
                    m_out[mt][static_cast<std::size_t>(tok) * m_rows[mt] + row] =
                        __float2bfloat16_rn(f[mt][nt][2 * r + c] * sa);
                }
            }
        }
    }
}

// Prefill GEMM: the CTA stages a (16*MT*WM) x 128-weight tile of A and a (8*NT*WN) x 128-element
// tile of B in shared memory through a cp.async pipeline of STAGES chunks, so every operand byte is
// fetched from L2 once per CTA instead of once per warp. A fragments are read straight from the
// staged 64-byte row segments (quad member tq reads its own 16-byte vector, conflict free); B rows
// are 128 bytes with the 16-byte unit index XOR-ed with the row parity so the two token rows of a
// quarter-warp land in complementary bank groups. Group scale folding is identical to the decode
// kernel above (per 256-weight group: f += scale * (acc + offset * group_sum)).
template <int MT, int NT, int WM, int WN, int STAGES>
__global__ void __launch_bounds__(32 * WM * WN, 1)
    fq4_gemm_tiled_kernel(Fq4GemmArgs args) {
    constexpr int kThreads    = 32 * WM * WN;
    constexpr int kRowsPerCta = 16 * MT * WM;
    constexpr int kTokPerCta  = 8 * NT * WN;
    // A stage is one 256-weight group: 128 bytes of A per row and 256 bytes of B per token.
    constexpr int kAStage     = kRowsPerCta * 128;
    constexpr int kBStage     = kTokPerCta * 256;
    constexpr int kStageBytes  = kAStage + kBStage;
    constexpr int kSgWords     = kRowsPerCta + kTokPerCta;
    constexpr int kSgSlotBytes = 4 * kSgWords; // scale/offset words of the rows, then group sums
    constexpr int kSgSlots     = 2;
    constexpr int kSgCopies    = (kSgWords + kThreads - 1) / kThreads;
    constexpr int kACopies     = (kRowsPerCta * 8 + kThreads - 1) / kThreads;
    constexpr int kBCopies     = (kTokPerCta * 16 + kThreads - 1) / kThreads;
    static_assert(STAGES == 2, "the group pipeline is a double buffer");

    extern __shared__ __align__(16) std::uint8_t smem_raw[];
    const unsigned smem_base = smem_addr(smem_raw);

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wn   = warp % WN;
    const int wm   = warp / WN;
    const int gq   = lane >> 2;
    const int tq   = lane & 3;

    const int n      = args.n;
    const int k      = args.k;
    const int tokens = args.tokens;
    const int groups = k >> 8;
    const int chunks = k >> 7;

    const int row_block = blockIdx.y * kRowsPerCta;
    const int tok_block = blockIdx.x * kTokPerCta;

    // cp.async sources (rows/tokens past the extent re-read the last valid one; their results are
    // never stored).
    // A rows: 8 16-byte units; the unit index is XOR-ed with 4 on odd rows so the two rows of a
    // quarter-warp read complementary halves of the bank space. B tokens: 16 units XOR-ed with 1
    // on odd rows.
    const std::uint8_t* a_src[kACopies];
    unsigned a_dst[kACopies];
#pragma unroll
    for (int i = 0; i < kACopies; ++i) {
        const int idx = tid + i * kThreads;
        const int row = idx >> 3;
        const int u   = idx & 7;
        const int g   = min(row_block + row, n - 1);
        a_src[i]      = args.codes + static_cast<std::size_t>(g) * (k >> 1) + 16 * u;
        a_dst[i]      = static_cast<unsigned>(row * 128 + 16 * (u ^ ((row & 1) << 2)));
    }
    const std::int8_t* b_src[kBCopies];
    unsigned b_dst[kBCopies];
#pragma unroll
    for (int i = 0; i < kBCopies; ++i) {
        const int idx  = tid + i * kThreads;
        const int trow = idx >> 4;
        const int u    = idx & 15;
        const int t    = min(tok_block + trow, tokens - 1);
        b_src[i]       = args.xq + static_cast<std::size_t>(t) * k + 16 * u;
        b_dst[i]       = static_cast<unsigned>(kAStage + trow * 256 + 16 * (u ^ (trow & 1)));
    }

    // Scale/offset words (rows) and group sums (tokens) of one 256-weight group are staged with
    // the first chunk of the group and read by the group fold.
    const unsigned sg_base = smem_base + static_cast<unsigned>(STAGES * kStageBytes);
    const std::int32_t* sg_src[kSgCopies];
    unsigned sg_dst[kSgCopies];
#pragma unroll
    for (int i = 0; i < kSgCopies; ++i) {
        const int idx = tid + i * kThreads;
        if (idx < kRowsPerCta) {
            const int row = min(row_block + idx, n - 1);
            sg_src[i] = reinterpret_cast<const std::int32_t*>(args.scale_offset) +
                        static_cast<std::size_t>(row) * groups;
        } else {
            const int t = min(tok_block + idx - kRowsPerCta, tokens - 1);
            sg_src[i]   = args.group_sum + static_cast<std::size_t>(t) * groups;
        }
        sg_dst[i] = static_cast<unsigned>(4 * idx);
    }

    auto issue_group = [&](int grp, int slot) {
        const unsigned base = smem_base + static_cast<unsigned>(slot * kStageBytes);
        const unsigned sg   = sg_base + static_cast<unsigned>(slot * kSgSlotBytes);
#pragma unroll
        for (int i = 0; i < kSgCopies; ++i) {
            if (kSgWords % kThreads == 0 || tid + i * kThreads < kSgWords) {
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n"
                             :
                             : "r"(sg + sg_dst[i]), "l"(sg_src[i] + grp));
            }
        }
#pragma unroll
        for (int i = 0; i < kACopies; ++i) {
            if (kRowsPerCta * 8 % kThreads == 0 || tid + i * kThreads < kRowsPerCta * 8) {
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                             :
                             : "r"(base + a_dst[i]), "l"(a_src[i] + static_cast<std::size_t>(grp) * 128));
            }
        }
#pragma unroll
        for (int i = 0; i < kBCopies; ++i) {
            if (kTokPerCta * 16 % kThreads == 0 || tid + i * kThreads < kTokPerCta * 16) {
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                             :
                             : "r"(base + b_dst[i]), "l"(b_src[i] + static_cast<std::size_t>(grp) * 256));
            }
        }
    };

    // Per-thread fragment addressing inside a stage (chunk 0; chunk 1 is a_frag ^ 64 / b_frag + 128).
    unsigned a_frag[MT][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int r = 0; r < 2; ++r)
            a_frag[mt][r] = static_cast<unsigned>(((wm * MT + mt) * 16 + gq + 8 * r) * 128 +
                                                  16 * (tq ^ ((gq & 1) << 2)));
    unsigned b_frag[NT][2];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int trow = (wn * NT + nt) * 8 + gq; // trow & 1 == gq & 1
#pragma unroll
        for (int h = 0; h < 2; ++h)
            b_frag[nt][h] = static_cast<unsigned>(kAStage + trow * 256 + 16 * ((2 * tq + h) ^ (gq & 1)));
    }

    int tok_c[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) { tok_c[nt] = tok_block + (wn * NT + nt) * 8 + 2 * tq; }

    float f[MT][NT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) f[mt][nt][e] = 0.0F;

    issue_group(0, 0);
    cp_commit();

    for (int g = 0; g < groups; ++g) {
        cp_wait<0>();
        __syncthreads();
        if (g + 1 < groups) { issue_group(g + 1, (g + 1) & 1); }
        cp_commit();
        const unsigned base = smem_base + static_cast<unsigned>((g & 1) * kStageBytes);

        // The group sum is bounded by 256 * 15 * 127 < 2^22, so seeding the integer accumulators with
        // the bit pattern of 1.5 * 2^23 makes each of them the exact float 1.5 * 2^23 + sum: the
        // fold needs no int->float conversion (a quarter-rate instruction) and only one FADD.
        constexpr int kMagicBits = 0x4B400000;
        constexpr float kMagic   = 12582912.0F;
        int acc[MT][NT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[mt][nt][e] = kMagicBits;

#pragma unroll 1
        for (int c = 0; c < 2; ++c) {
            uint4 av[MT][2];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(av[mt][r].x), "=r"(av[mt][r].y), "=r"(av[mt][r].z), "=r"(av[mt][r].w)
                                 : "r"(base + (a_frag[mt][r] ^ (c * 64))));
                }
#pragma unroll
            for (int jp = 0; jp < 2; ++jp) {
                uint4 bv[NT];
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(bv[nt].x), "=r"(bv[nt].y), "=r"(bv[nt].z), "=r"(bv[nt].w)
                                 : "r"(base + b_frag[nt][jp] + c * 128));
                }
#pragma unroll
                for (int jj = 0; jj < 2; ++jj) {
                    const int j = 2 * jp + jj;
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        const unsigned w0 = reinterpret_cast<const unsigned*>(&av[mt][0])[j];
                        const unsigned w1 = reinterpret_cast<const unsigned*>(&av[mt][1])[j];
                        const unsigned a0 = lo_nibbles(w0);
                        const unsigned a1 = lo_nibbles(w1);
                        const unsigned a2 = hi_nibbles(w0);
                        const unsigned a3 = hi_nibbles(w1);
#pragma unroll
                        for (int nt = 0; nt < NT; ++nt) {
                            const unsigned* bw = reinterpret_cast<const unsigned*>(&bv[nt]);
                            mma_s8(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3], a0,
                                   a1, a2, a3, bw[jj * 2], bw[jj * 2 + 1]);
                        }
                    }
                }
            }
        }

        const std::uint8_t* sgs = smem_raw + STAGES * kStageBytes + (g & 1) * kSgSlotBytes;
        float gf[NT][2];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int2 gsv = *reinterpret_cast<const int2*>(
                sgs + 4 * kRowsPerCta + 4 * ((wn * NT + nt) * 8 + 2 * tq));
            gf[nt][0] = static_cast<float>(gsv.x);
            gf[nt][1] = static_cast<float>(gsv.y);
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const std::uint32_t so0 =
                *reinterpret_cast<const std::uint32_t*>(sgs + 4 * ((wm * MT + mt) * 16 + gq));
            const std::uint32_t so1 =
                *reinterpret_cast<const std::uint32_t*>(sgs + 4 * ((wm * MT + mt) * 16 + gq + 8));
            const float s0 = __half2float(__ushort_as_half(static_cast<unsigned short>(so0 & 0xffffu)));
            const float o0 = __half2float(__ushort_as_half(static_cast<unsigned short>(so0 >> 16)));
            const float s1 = __half2float(__ushort_as_half(static_cast<unsigned short>(so1 & 0xffffu)));
            const float o1 = __half2float(__ushort_as_half(static_cast<unsigned short>(so1 >> 16)));
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const float g0 = gf[nt][0];
                const float g1 = gf[nt][1];
                f[mt][nt][0] += s0 * (__int_as_float(acc[mt][nt][0]) - kMagic + o0 * g0);
                f[mt][nt][1] += s0 * (__int_as_float(acc[mt][nt][1]) - kMagic + o0 * g1);
                f[mt][nt][2] += s1 * (__int_as_float(acc[mt][nt][2]) - kMagic + o1 * g0);
                f[mt][nt][3] += s1 * (__int_as_float(acc[mt][nt][3]) - kMagic + o1 * g1);
            }
        }
    }
    cp_wait<0>();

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
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const int row = row_block + (wm * MT + mt) * 16 + gq + 8 * r;
                    if (row >= n) { continue; }
                    out[static_cast<std::size_t>(tok) * args.out_stride + row] =
                        __float2bfloat16_rn(f[mt][nt][2 * r + c] * sa);
                }
            }
        }
    }
}

template <int MT, int NT, int WM, int WN, int STAGES>
void launch_tiled(const Fq4GemmArgs& args, cudaStream_t stream) {
    constexpr int kRows    = 16 * MT * WM;
    constexpr int kTok     = 8 * NT * WN;
    constexpr int kThreads = 32 * WM * WN;
    constexpr std::size_t kSmem = static_cast<std::size_t>(STAGES) * (kRows * 128 + kTok * 256) +
                                  2 * 4 * (kRows + kTok);
    static bool configured = false;
    if (!configured) {
        CUDA_CHECK(cudaFuncSetAttribute(fq4_gemm_tiled_kernel<MT, NT, WM, WN, STAGES>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(kSmem)));
        configured = true;
    }
    const dim3 grid(static_cast<unsigned>((args.tokens + kTok - 1) / kTok),
                    static_cast<unsigned>((args.n + kRows - 1) / kRows));
    fq4_gemm_tiled_kernel<MT, NT, WM, WN, STAGES><<<grid, kThreads, kSmem, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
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
    case Fq4Route::MidNarrow: launch<1, 4, 4, 1, 1>(args, stream); return;
    case Fq4Route::Mid: launch<1, 4, 8, 1, 1>(args, stream); return;
    case Fq4Route::Prefill: {
        if (args.parts > 1) { throw std::logic_error("fq4 prefill route has one output"); }
        // A 128x128 tile runs one CTA per SM. When its grid covers at most half of the SMs
        // (k/v projections, short chunks) the 64x64 tile, two CTAs per SM, quadruples the CTA
        // count; it moves twice the operand bytes per MAC, so the large tile wins beyond that.
        const std::int64_t large_ctas =
            static_cast<std::int64_t>((args.n + 127) / 128) * ((args.tokens + 127) / 128);
        Fq4GemmArgs a = args;
        a.out_stride  = args.n;
        const int sms = device_sm_count();
        if (2 * large_ctas <= sms) {
            launch_tiled<2, 2, 2, 4, 2>(a, stream);
            return;
        }
        // A last wave that fills at most half of the SMs (6656 rows at T=2048: 832 CTAs, 6.5
        // waves) leaves the other half idle for a whole tile time. Those row tiles run as a
        // second launch of 64x64 tiles instead, which occupies every SM for about 0.6 of it.
        const std::int64_t token_tiles = (args.tokens + 127) / 128;
        const std::int64_t tail_ctas   = large_ctas % sms;
        if (large_ctas > sms && tail_ctas != 0 && 2 * tail_ctas <= sms && tail_ctas % token_tiles == 0) {
            const std::int32_t head_rows =
                static_cast<std::int32_t>((args.n + 127) / 128 - tail_ctas / token_tiles) * 128;
            a.n = head_rows;
            launch_tiled<4, 4, 2, 4, 2>(a, stream);
            a.codes        = args.codes + static_cast<std::size_t>(head_rows) * (args.k >> 1);
            a.scale_offset = args.scale_offset + static_cast<std::size_t>(head_rows) * (args.k >> 8);
            a.out          = static_cast<__nv_bfloat16*>(args.out) + head_rows;
            a.n            = args.n - head_rows;
            launch_tiled<2, 2, 2, 4, 2>(a, stream);
            return;
        }
        launch_tiled<4, 4, 2, 4, 2>(a, stream);
        return;
    }
    }
}

} // namespace ninfer::ops::detail
