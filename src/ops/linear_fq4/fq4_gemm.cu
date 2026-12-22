#include "ops/linear_fq4/fq4_launch.h"

#include "core/device.h"
#include "ops/common/mma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstddef>

// Fractional-Q4 weight x INT8 activation GEMM on INT8 tensor cores (mma.m16n8k32.s8).
//
// Weight rows are the MMA M axis, tokens the N axis. The K order inside every 128-weight chunk is
// permuted identically in A and B (the dot product is order independent): quad member t of the
// MMA lane layout owns weights [32t, 32t+32) of the chunk, loaded as one 16-byte vector per row.
// Word j (8 weights) of that vector feeds MMA step j: the low nibbles (even weights) form the
// a0/a1 registers, the high nibbles (odd weights) the a2/a3 registers. The activation is stored
// as e0,e2,e4,e6,e1,e3,e5,e7 per 8-element unit so that its two 32-bit words are exactly b0/b1.
//
// Per 256-weight group the integer accumulator restarts and is folded into the FP32 result with
// the group scale and the fractional zero point:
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

__device__ __forceinline__ uint4 ld_shared(unsigned addr) {
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "r"(addr));
    return v;
}

// Prefill GEMM: the CTA stages one 256-weight group of a (16*MT*WM)-row tile of A and of a
// (8*NT*WN)-token tile of B in shared memory through a cp.async double buffer, so every operand
// byte is fetched from L2 once per CTA instead of once per warp. A fragments are read straight
// from the staged 64-byte row segments (quad member tq reads its own 16-byte vector, conflict
// free); B rows are 128 bytes with the 16-byte unit index XOR-ed with the row parity so the two
// token rows of a quarter-warp land in complementary bank groups.
//
// A warp walks a group as 2*MT passes: one 16-row tile over one 128-weight chunk, 4*NT MMAs fed
// from registers. The A vectors of the next pass and the B vectors of the next chunk are loaded
// behind the MMAs of the current pass, so the tensor pipe never waits for shared memory. The only
// barrier of a group stands before its last pass, when every warp has read the whole stage: it
// waits for the next group, whose first vectors that pass prefetches, and frees the stage for the
// group after it. Those copies are issued one per MMA step during the first chunk of the next
// group (see kHead / kPerPass), instead of as one burst that would hold the warp back.
//
// The integer accumulators of a group are folded into the FP32 result during the first chunk of
// the next group, each one right before the MMA that restarts it:
//     f += scale * (acc + offset * group_sum)
//
// The kernel covers parent rows [row_begin, row_end). A partial last tile is shifted back inside
// the extent and stores only its own rows / tokens, so row_end - row_begin >= 16*MT*WM and
// tokens >= 8*NT*WN are required. Operand addresses are 32-bit byte offsets (one register each).
template <int MT, int NT, int WM, int WN>
__global__ void __launch_bounds__(32 * WM * WN, 1)
    fq4_gemm_tiled_kernel(Fq4GemmArgs args) {
    constexpr int kThreads     = 32 * WM * WN;
    constexpr int kRows        = 16 * MT * WM;
    constexpr int kTok         = 8 * NT * WN;
    constexpr int kAStage      = kRows * 128; // 128 bytes of A per row
    constexpr int kBStage      = kTok * 256;  // 256 bytes of B per token
    constexpr int kStageBytes  = kAStage + kBStage;
    constexpr int kSgWords     = kRows + kTok; // scale/offset words of the rows, then group sums
    constexpr int kSgSlotBytes = 4 * kSgWords;
    constexpr int kACopies     = kRows * 8 / kThreads;
    constexpr int kBCopies     = kTok * 16 / kThreads;
    constexpr int kCopies      = kACopies + kBCopies;
    static_assert(kRows * 8 % kThreads == 0 && kTok * 16 % kThreads == 0 && kSgWords <= kThreads);
    // A copy keeps the row parity of its thread (the bank swizzle below depends on it).
    static_assert((kThreads / 8) % 2 == 0 && (kThreads / 16) % 2 == 0);
    // Copy schedule: the 64 x 64 tile issues copies 0..3 of group g + 2 in the last pass of group g,
    // right after its barrier, and the rest during the first chunk of group g + 1, four per pass.
    // The 128 x 128 tile issues none behind the barrier, where every warp of the CTA reloads its
    // operands from shared memory at once (measured +2..4% on the layer shapes): all of group g + 1
    // go out during the first chunk of group g, three per pass, after MMA steps 0..2.
    constexpr int kHead    = MT == 2 ? 4 : 0;
    constexpr int kPerPass = MT == 2 ? 4 : 3;
    static_assert(kHead <= kPerPass);
    static_assert(kCopies <= kHead + kPerPass * MT);

    extern __shared__ __align__(16) std::uint8_t smem_raw[];
    const unsigned smem_base = smem_addr(smem_raw);

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wn   = warp % WN;
    const int wm   = warp / WN;
    const int gq   = lane >> 2;
    const int tq   = lane & 3;

    const int k      = args.k;
    const int tokens = args.tokens;
    const int groups = k >> 8;

    const int row_nominal = args.row_begin + blockIdx.y * kRows;
    const int tok_nominal = blockIdx.x * kTok;
    const int row_block   = min(row_nominal, args.row_end - kRows);
    const int tok_block   = min(tok_nominal, tokens - kTok);

    // cp.async plan. A rows: 8 16-byte units per chunk pair; the unit index is XOR-ed with 4 on
    // odd rows so the two rows of a quarter-warp read complementary halves of the bank space.
    // B tokens: 16 units XOR-ed with 1 on odd rows.
    const int a_row       = tid >> 3;
    const int a_u         = tid & 7;
    const unsigned a_off  = static_cast<unsigned>(row_block + a_row) * static_cast<unsigned>(k >> 1) + 16u * a_u;
    const unsigned a_step = static_cast<unsigned>(kThreads / 8) * static_cast<unsigned>(k >> 1);
    const unsigned a_dst  = static_cast<unsigned>(a_row * 128 + 16 * (a_u ^ ((a_row & 1) << 2)));
    const int b_row       = tid >> 4;
    const int b_u         = tid & 15;
    const unsigned b_off  = static_cast<unsigned>(tok_block + b_row) * static_cast<unsigned>(k) + 16u * b_u;
    const unsigned b_step = static_cast<unsigned>(kThreads / 16) * static_cast<unsigned>(k);
    const unsigned b_dst  = static_cast<unsigned>(kAStage + b_row * 256 + 16 * (b_u ^ (b_row & 1)));
    const bool sg_is_row  = tid < kRows;
    const unsigned sg_off = sg_is_row ? static_cast<unsigned>(row_block + tid) * static_cast<unsigned>(groups)
                                      : static_cast<unsigned>(tok_block + tid - kRows) * static_cast<unsigned>(groups);
    const std::int32_t* sg_plane =
        sg_is_row ? reinterpret_cast<const std::int32_t*>(args.scale_offset) : args.group_sum;
    const unsigned sg_base = smem_base + static_cast<unsigned>(2 * kStageBytes);

    // Scale/offset words and group sums of group `grp` into scale slot grp & 1.
    auto issue_scales = [&](int grp) {
        if (kSgWords == kThreads || tid < kSgWords) {
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n"
                         :
                         : "r"(sg_base + static_cast<unsigned>((grp & 1) * kSgSlotBytes + 4 * tid)),
                           "l"(sg_plane + (sg_off + static_cast<unsigned>(grp))));
        }
    };
    // Operand copy `idx` of group `grp` into stage grp & 1. `tie` is zero at run time; it makes
    // the copy depend on an MMA result so that it is scheduled after that MMA, not hoisted into
    // one burst.
    auto issue_copy = [&](int idx, int grp, unsigned tie) {
        const unsigned stage = smem_base + static_cast<unsigned>((grp & 1) * kStageBytes);
        if (idx < kACopies) {
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                         :
                         : "r"(stage + a_dst + static_cast<unsigned>(idx * (kThreads / 8) * 128) + tie),
                           "l"(args.codes + (a_off + idx * a_step + static_cast<unsigned>(grp) * 128u)));
        } else {
            const int i = idx - kACopies;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                         :
                         : "r"(stage + b_dst + static_cast<unsigned>(i * (kThreads / 16) * 256) + tie),
                           "l"(args.xq + (b_off + i * b_step + static_cast<unsigned>(grp) * 256u)));
        }
    };

    // Per-thread fragment addressing inside a stage (chunk 0; chunk 1 is a_frag ^ 64, b_frag + 128).
    const unsigned a_frag =
        static_cast<unsigned>(((wm * MT) * 16 + gq) * 128 + 16 * (tq ^ ((gq & 1) << 2)));
    const unsigned b_frag0 =
        static_cast<unsigned>(kAStage + ((wn * NT) * 8 + gq) * 256 + 16 * ((2 * tq) ^ (gq & 1)));
    const unsigned b_frag1 =
        static_cast<unsigned>(kAStage + ((wn * NT) * 8 + gq) * 256 + 16 * ((2 * tq + 1) ^ (gq & 1)));

    uint4 a_cur[2];    // rows gq, gq + 8 of the current 16-row tile
    uint4 a_nxt[2];    // the same for the next pass
    uint4 bv[NT][2];   // bytes 0..15 / 16..31 of every token tile, current chunk
    auto load_b = [&](int v, unsigned addr) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) { bv[nt][v] = ld_shared(addr + static_cast<unsigned>(nt * 8 * 256)); }
    };

    // The integer accumulators restart from zero; the fold converts each with I2FP (exact: the
    // group sum is bounded by 256 * 15 * 127 < 2^24). On sm_89 every FP32 instruction (FFMA, FADD,
    // FMUL) and IMAD takes issue time from the INT8 MMAs, while I2FP and the integer ALU barely do,
    // so the fold is two FFMAs per accumulator (no FADD removing a magic-number bias).
    float f[MT][NT][4];
    int acc[MT][NT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                f[mt][nt][e]   = 0.0F;
                acc[mt][nt][e] = 0;
            }

    // Group 0 also runs the fold of its (absent) predecessor, on scale slot 1: zero words make
    // it add exactly zero. The words of group 1 are copied there after the barrier of group 0.
    if (kSgWords == kThreads || tid < kSgWords) {
        *reinterpret_cast<std::uint32_t*>(smem_raw + 2 * kStageBytes + kSgSlotBytes + 4 * tid) = 0u;
    }
    issue_scales(0);
#pragma unroll
    for (int idx = 0; idx < kCopies; ++idx) { issue_copy(idx, 0, 0u); }
    cp_commit();
    if (groups > 1) {
        // Group 1 starts like every later group: its head copies now, the rest during group 0.
#pragma unroll
        for (int idx = 0; idx < kCopies && idx < kHead; ++idx) { issue_copy(idx, 1, 0u); }
    }
    cp_commit();
    cp_wait<1>();
    __syncthreads();
    a_cur[0] = ld_shared(smem_base + a_frag);
    a_cur[1] = ld_shared(smem_base + a_frag + 8 * 128);
    load_b(0, smem_base + b_frag0);
    load_b(1, smem_base + b_frag1);

    auto fold_tile = [&](int mt, int nt, float s0, float o0, float s1, float o1, float g0, float g1) {
        f[mt][nt][0] += s0 * (static_cast<float>(acc[mt][nt][0]) + o0 * g0);
        f[mt][nt][1] += s0 * (static_cast<float>(acc[mt][nt][1]) + o0 * g1);
        f[mt][nt][2] += s1 * (static_cast<float>(acc[mt][nt][2]) + o1 * g0);
        f[mt][nt][3] += s1 * (static_cast<float>(acc[mt][nt][3]) + o1 * g1);
    };
    struct RowScale {
        float s0, o0, s1, o1;
    };
    auto row_scale = [&](const std::uint8_t* sg, int mt) {
        const std::uint32_t so0 =
            *reinterpret_cast<const std::uint32_t*>(sg + 4 * ((wm * MT + mt) * 16 + gq));
        const std::uint32_t so1 =
            *reinterpret_cast<const std::uint32_t*>(sg + 4 * ((wm * MT + mt) * 16 + gq + 8));
        RowScale r;
        r.s0 = __half2float(__ushort_as_half(static_cast<unsigned short>(so0 & 0xffffu)));
        r.o0 = __half2float(__ushort_as_half(static_cast<unsigned short>(so0 >> 16)));
        r.s1 = __half2float(__ushort_as_half(static_cast<unsigned short>(so1 & 0xffffu)));
        r.o1 = __half2float(__ushort_as_half(static_cast<unsigned short>(so1 >> 16)));
        return r;
    };
    float gf[NT][2];
    auto load_group_sums = [&](const std::uint8_t* sg) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int2 gsv =
                *reinterpret_cast<const int2*>(sg + 4 * kRows + 4 * ((wn * NT + nt) * 8 + 2 * tq));
            gf[nt][0] = static_cast<float>(gsv.x);
            gf[nt][1] = static_cast<float>(gsv.y);
        }
    };

    // Zero at run time (K is a multiple of 256), opaque to the compiler: it expresses the
    // scheduling constraints below as data dependencies.
    const int opaque_zero = k & 1;

    // One pass. `fold` (with the scale slot `fold_sg` of the previous group) folds each
    // accumulator of the tile before the MMA that restarts it. `a_next` / `b_next` address the A
    // vectors of the next pass and, in the last pass of a chunk, the stage of the next chunk.
    // After MMA step j, copy `issue_step0 + j` of group `issue_grp` is issued (none if negative).
    // Every flag is a compile-time constant at each call.
    auto pass = [&](const int mt, const bool fold, const std::uint8_t* fold_sg, unsigned a_next,
                    unsigned b_next, const int issue_step0, const int issue_grp) {
        a_nxt[0] = ld_shared(a_next);
        a_nxt[1] = ld_shared(a_next + 8 * 128);
        RowScale rs{};
        if (fold) {
            if (mt == 0) { load_group_sums(fold_sg); }
            rs = row_scale(fold_sg, mt);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned w0 = reinterpret_cast<const unsigned*>(&a_cur[0])[j];
            const unsigned w1 = reinterpret_cast<const unsigned*>(&a_cur[1])[j];
            const unsigned a0 = lo_nibbles(w0);
            const unsigned a1 = lo_nibbles(w1);
            const unsigned a2 = hi_nibbles(w0);
            const unsigned a3 = hi_nibbles(w1);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const unsigned* bw = reinterpret_cast<const unsigned*>(&bv[nt][j >> 1]);
                const unsigned b0  = bw[(j & 1) * 2];
                const unsigned b1  = bw[(j & 1) * 2 + 1];
                if (fold && j == 0) {
                    fold_tile(mt, nt, rs.s0, rs.o0, rs.s1, rs.o1, gf[nt][0], gf[nt][1]);
                    // The zero seed depends on the folded value, so the whole fold is scheduled
                    // before the MMA that overwrites its accumulator; otherwise both accumulator
                    // generations stay live and the kernel spills registers (a constant seed, or a
                    // seed taken from the converted sum or from the offset-adjusted sum, spills).
                    const int c0 = __float_as_int(f[mt][nt][0]) & opaque_zero;
                    const int c1 = __float_as_int(f[mt][nt][1]) & opaque_zero;
                    const int c2 = __float_as_int(f[mt][nt][2]) & opaque_zero;
                    const int c3 = __float_as_int(f[mt][nt][3]) & opaque_zero;
                    mma_s8_from(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3], a0, a1,
                                a2, a3, b0, b1, c0, c1, c2, c3);
                } else {
                    mma_s8(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3], a0, a1, a2,
                           a3, b0, b1);
                }
            }
            // The B registers are refilled as soon as their last use has been issued.
            if (mt == MT - 1 && j == 1) { load_b(0, b_next + b_frag0); }
            if (mt == MT - 1 && j == 3) { load_b(1, b_next + b_frag1); }
            if (issue_step0 >= 0 && j < kPerPass && issue_step0 + j < kCopies) {
                issue_copy(issue_step0 + j, issue_grp,
                           static_cast<unsigned>(acc[mt][NT - 1][0] & opaque_zero));
            }
        }
        a_cur[0] = a_nxt[0];
        a_cur[1] = a_nxt[1];
    };

    // One group. `next` says that group g + 1 exists, `next2` that group g + 2 does.
    auto group = [&](const int g, const bool next, const bool next2) {
        const unsigned stage = smem_base + static_cast<unsigned>((g & 1) * kStageBytes);
        const unsigned other = smem_base + static_cast<unsigned>(((g & 1) ^ 1) * kStageBytes);
        // Chunk 0: folds group g - 1, whose scale words are in the other slot, and issues the
        // remaining copies of group g + 1.
        const std::uint8_t* sg_prev = smem_raw + 2 * kStageBytes + ((g & 1) ^ 1) * kSgSlotBytes;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const unsigned a_next = mt + 1 < MT ? stage + a_frag + static_cast<unsigned>((mt + 1) * 16 * 128)
                                                : stage + (a_frag ^ 64u);
            const int copy0 = kHead + kPerPass * mt;
            pass(mt, true, sg_prev, a_next, stage + 128u, next && copy0 < kCopies ? copy0 : -1, g + 1);
        }
        // Chunk 1.
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const bool last = mt == MT - 1;
            if (last && next) {
                cp_commit();
                cp_wait<0>();
                __syncthreads();
                // Every warp has folded group g - 1: the scale words of group g + 1 may replace
                // it. They are read after the next barrier.
                issue_scales(g + 1);
            }
            const unsigned a_next =
                !last ? stage + (a_frag ^ 64u) + static_cast<unsigned>((mt + 1) * 16 * 128) : other + a_frag;
            pass(mt, false, nullptr, a_next, other, last && next2 && kHead > 0 ? 0 : -1, g + 2);
        }
    };
    // The loop body has no data-dependent branch, so each group is one basic block up to its
    // barrier.
    for (int g = 0; g + 2 < groups; ++g) { group(g, true, true); }
    if (groups >= 2) { group(groups - 2, true, false); }
    group(groups - 1, false, false);
    if (groups >= 2) {
        // The scale words of the last group were issued after the last barrier.
        cp_commit();
        cp_wait<0>();
        __syncthreads();
    }
    {
        const std::uint8_t* sg = smem_raw + 2 * kStageBytes + ((groups - 1) & 1) * kSgSlotBytes;
        load_group_sums(sg);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const RowScale rs = row_scale(sg, mt);
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                fold_tile(mt, nt, rs.s0, rs.o0, rs.s1, rs.o1, gf[nt][0], gf[nt][1]);
            }
        }
    }

    // Output part of this row tile (part boundaries are multiples of the tile height).
    __nv_bfloat16* out = static_cast<__nv_bfloat16*>(args.out);
    int part_begin     = 0;
    int part_end       = args.parts > 1 ? args.part_end[0] : args.n;
#pragma unroll
    for (int p = 1; p < kFq4MaxParts; ++p) {
        if (p < args.parts && row_nominal >= args.part_end[p - 1]) {
            out        = static_cast<__nv_bfloat16*>(args.part_out[p - 1]);
            part_begin = args.part_end[p - 1];
            part_end   = (p + 1 < args.parts) ? args.part_end[min(p, kFq4MaxParts - 2)] : args.n;
        }
    }
    const int part_rows = part_end - part_begin;
    const __half* xs    = static_cast<const __half*>(args.x_scale);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int tok = tok_block + (wn * NT + nt) * 8 + 2 * tq + c;
            if (tok < tok_nominal) { continue; }
            const float sa = __half2float(xs[tok]);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const int row = row_block + (wm * MT + mt) * 16 + gq + 8 * r;
                    if (row < row_nominal) { continue; }
                    out[static_cast<std::size_t>(tok) * part_rows + (row - part_begin)] =
                        __float2bfloat16_rn(f[mt][nt][2 * r + c] * sa);
                }
            }
        }
    }
}

template <int MT, int NT, int WM, int WN>
void launch_tiled(Fq4GemmArgs args, std::int32_t row_begin, std::int32_t row_end, cudaStream_t stream) {
    constexpr int kRows    = 16 * MT * WM;
    constexpr int kTok     = 8 * NT * WN;
    constexpr int kThreads = 32 * WM * WN;
    constexpr std::size_t kSmem =
        2 * static_cast<std::size_t>(kRows * 128 + kTok * 256) + 2 * 4 * (kRows + kTok);
    static bool configured = false;
    if (!configured) {
        CUDA_CHECK(cudaFuncSetAttribute(fq4_gemm_tiled_kernel<MT, NT, WM, WN>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(kSmem)));
        configured = true;
    }
    args.row_begin = row_begin;
    args.row_end   = row_end;
    const dim3 grid(static_cast<unsigned>((args.tokens + kTok - 1) / kTok),
                    static_cast<unsigned>((row_end - row_begin + kRows - 1) / kRows));
    fq4_gemm_tiled_kernel<MT, NT, WM, WN><<<grid, kThreads, kSmem, stream>>>(args);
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
        // The tiled kernel needs one full tile in each direction and 32-bit operand offsets;
        // anything else runs on the register route, which has no such limit.
        constexpr std::int64_t kOffsetLimit = std::int64_t{1} << 32;
        const bool addressable =
            static_cast<std::int64_t>(args.n) * (args.k >> 1) <= kOffsetLimit &&
            static_cast<std::int64_t>(args.tokens) * args.k <= kOffsetLimit;
        if (args.n < 64 || args.tokens < 128 || !addressable) {
            if (args.n >= kFq4MidMinRows) {
                launch<1, 4, 8, 1, 1>(args, stream);
            } else {
                launch<1, 4, 4, 1, 1>(args, stream);
            }
            return;
        }
        // A 128x128 tile runs one CTA per SM. When its grid covers at most half of the SMs
        // (few rows, short chunks) the 64x64 tile, two CTAs per SM, quadruples the CTA count;
        // it moves twice the operand bytes per MAC, so the large tile wins beyond that.
        const std::int64_t row_tiles   = (args.n + 127) / 128;
        const std::int64_t token_tiles = (args.tokens + 127) / 128;
        const std::int64_t large_ctas  = row_tiles * token_tiles;
        const int sms                  = device_sm_count();
        if (args.n < 128 || 2 * large_ctas <= sms) {
            launch_tiled<2, 2, 2, 4>(args, 0, args.n, stream);
            return;
        }
        // A last wave that fills at most half of the SMs (6656 rows at T=2048: 832 CTAs, 6.5
        // waves) leaves the other half idle for a whole tile time. Those row tiles run as a
        // second launch of 64x64 tiles instead, which occupies every SM for about 0.6 of it.
        const std::int64_t tail_ctas = large_ctas % sms;
        if (large_ctas > sms && tail_ctas != 0 && 2 * tail_ctas <= sms && tail_ctas % token_tiles == 0) {
            const std::int32_t head_rows =
                static_cast<std::int32_t>(row_tiles - tail_ctas / token_tiles) * 128;
            if (args.n - head_rows >= 64) {
                launch_tiled<4, 4, 2, 4>(args, 0, head_rows, stream);
                launch_tiled<2, 2, 2, 4>(args, head_rows, args.n, stream);
                return;
            }
        }
        launch_tiled<4, 4, 2, 4>(args, 0, args.n, stream);
        return;
    }
    }
}

} // namespace ninfer::ops::detail
