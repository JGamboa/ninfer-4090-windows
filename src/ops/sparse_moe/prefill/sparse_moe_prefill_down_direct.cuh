#pragma once

// Routed Q4/Q5/Q6 down for a grouped prefill slice, A16 and A8.
//
// A CTA owns 128 hidden rows of one expert times one tile of BN = 8 NT of that expert's packed
// tokens; a warp owns one m16 tile of rows against all NT token tiles. K is the 512-wide
// intermediate, eight 64-wide groups, so the whole token tile is staged once per work item and the
// weights stream through a pipeline private to the warp: a warp stages, waits for and reads only
// its own 16 rows of codes, high bits and scales, and builds its A fragments in registers. Nothing
// a warp reads inside the k loop is produced by another warp, so the CTA has two barriers per work
// item (tokens staged; tokens free) and none per k tile.
//
// A launch covers the row blocks row_block0 .. row_block0 + row_blocks - 1 of every route job and
// writes `output` as [8 T, 128 row_blocks]: the caller walks the hidden rows in slabs and reduces
// each slab before the next one overwrites the buffer.
//
// A row of codes is 256 bytes, two 128-byte lines, and a k tile stages 32 bytes of it; the high
// plane is 8 or 16 bytes a k tile out of 64 or 128. With `line_read_ahead` the warp asks for the
// lines of its rows, all four sectors from adjacent lanes of one instruction
// (`prefill_line_read_ahead`'s note), ahead of the k tiles that stage them.

#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/rowsplit_mma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace ninfer::ops::detail {

inline constexpr int kDownDirectHidden       = 2048;
inline constexpr int kDownDirectIntermediate = 512;
inline constexpr int kDownDirectKTiles       = kDownDirectIntermediate / 64;
inline constexpr int kDownDirectWarps        = 8;
inline constexpr int kDownDirectTileRows     = kDownDirectWarps * 16;
inline constexpr int kDownDirectFloatMagic        = 0x4B400000;
inline constexpr float kDownDirectFloatMagicValue = 12582912.0f;

template <int Bits>
inline constexpr int kDownDirectHighBytes = Bits == 4 ? 0 : (Bits == 5 ? 8 : 16);

// The warp's weight pipeline: codes, high bits and scales of its 16 rows.
template <int Bits, int Stages>
struct DownDirectWarpStage {
    static constexpr int HighBytes = kDownDirectHighBytes<Bits>;
    static constexpr int RowBytes  = kDownDirectKTiles * 32;
    static constexpr int HighRow   = kDownDirectKTiles * HighBytes;

    // A 32-byte code row is two 16-byte chunks; rows with bit 2 set keep them swapped so the
    // eight rows one warp load touches fall in eight different banks.
    __device__ static __forceinline__ int code_offset(int row, int half) {
        return row * 32 + ((half ^ ((row >> 2) & 1)) << 4);
    }

    // Part 0 is the first line of every row (k tiles 0..3) and the whole high plane, part 1 the
    // second line. 16 rows are 64 sectors a part: two per lane, a line per four adjacent lanes.
    __device__ static __forceinline__ void read_ahead(std::uint8_t* pad, const std::uint8_t* codes,
                                                      const std::uint8_t* high, int lane,
                                                      int part) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int item = lane + i * 32;
            cp_async<4>(pad + (lane & 3) * 16,
                        codes + (item >> 2) * RowBytes + part * 128 + (item & 3) * 32);
        }
        if constexpr (HighBytes > 0) {
            if (part == 0) {
#pragma unroll
                for (int i = 0; i < 16 * HighRow / (32 * 32); ++i) {
                    const int item = lane + i * 32;
                    cp_async<4>(pad + (lane & 3) * 16, high + item * 32);
                }
            }
        }
    }

    __device__ static __forceinline__ void stage_scales(std::uint8_t* sr,
                                                        const std::uint8_t* scales, int lane) {
        if (lane < 16) { cp_async<16, Cache::cg>(sr + lane * 16, scales + lane * 16); }
    }

    __device__ static __forceinline__ void stage(std::uint8_t* cr, std::uint8_t* hr,
                                                 const std::uint8_t* codes,
                                                 const std::uint8_t* high, int kt, int lane) {
        const int row  = lane >> 1;
        const int half = lane & 1;
        cp_async<16, Cache::cg>(cr + code_offset(row, half),
                                codes + row * RowBytes + kt * 32 + half * 16);
        if constexpr (HighBytes == 8) {
            if (lane < 16) { cp_async<8>(hr + lane * 8, high + lane * HighRow + kt * 8); }
        } else if constexpr (HighBytes == 16) {
            if (lane < 16) {
                cp_async<16, Cache::cg>(hr + lane * 16, high + lane * HighRow + kt * 16);
            }
        }
    }
};

// Four int8 codes, in weight order, from two packed bytes and their high bits.
template <int Bits>
__device__ __forceinline__ unsigned down_direct_s8x4(unsigned nibbles, unsigned high) {
    unsigned x = (nibbles | (nibbles << 8)) & 0x00ff00ffu;
    x          = (x | (x << 4)) & 0x0f0f0f0fu;
    if constexpr (Bits == 4) {
        return x | (((x >> 3) & 0x01010101u) * 0xf0u);
    } else if constexpr (Bits == 5) {
        // Bit j of the four high bits to bit 0 of byte j.
        const unsigned m = (high * 0x00204081u) & 0x01010101u;
        return x | (m * 0xf0u);
    } else {
        unsigned t = (high | (high << 12)) & 0x000f000fu;
        t          = (t | (t << 6)) & 0x03030303u;
        return x | (t << 4) | (((t >> 1) & 0x01010101u) * 0xc0u);
    }
}

// Routed down, A8. `qa` [8 T, 512] int8 with `a_scale` [8, 8 T]. Per (row, token) the group sums
// are the exact int32 the decoded-tile kernel formed and they enter the FP32 accumulator through
// the same FMA in the same k order, so the output is bitwise that kernel's.
template <int Bits, int JobBN, int NT, int Stages, int MinBlocks>
__global__ __launch_bounds__(256, MinBlocks) void sparse_moe_prefill_down_a8_direct_kernel(
    const std::int8_t* __restrict__ qa, const float* __restrict__ a_scale,
    std::int32_t assignments, const int* __restrict__ expert_offsets,
    const int* __restrict__ route_job_experts, const int* __restrict__ route_job_columns,
    const int* __restrict__ route_job_count, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ high, const std::uint8_t* __restrict__ scales,
    __nv_bfloat16* __restrict__ output, int row_block0, int row_blocks, bool line_read_ahead) {
    using Stage                = DownDirectWarpStage<Bits, Stages>;
    constexpr int Hidden       = kDownDirectHidden;
    constexpr int Intermediate = kDownDirectIntermediate;
    constexpr int KTiles       = kDownDirectKTiles;
    constexpr int Warps        = kDownDirectWarps;
    constexpr int Threads      = Warps * 32;
    constexpr int BN           = NT * 8;
    constexpr int ColumnTiles  = JobBN / BN;
    constexpr int HighBytes    = Stage::HighBytes;
    static_assert(JobBN % BN == 0 && (NT == 4 || NT == 8));
    static_assert(Stages >= 2 && Stages <= 8);
    __shared__ __align__(16) std::uint8_t Bs[KTiles][BN * 64];
    __shared__ __align__(16) float Xs[KTiles][BN];
    __shared__ __align__(16) std::uint8_t Cr[Warps][Stages][16 * 32];
    __shared__ __align__(16) std::uint8_t Hr[Warps][Stages][16 * (HighBytes > 0 ? HighBytes : 1)];
    __shared__ __align__(16) std::uint8_t Sr[Warps][16 * KTiles * 2];
    __shared__ __align__(16) std::uint8_t Pad[64];

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int lid  = lane & 3;

    // ldmatrix.x4 over B: matrices 0/1 are the two 16-byte k halves of token tile ni, 2/3 those
    // of ni + 1. 16-byte chunk c of token row r sits at c ^ ((r >> 1) & 3).
    const int b_mat  = lane >> 3;
    const int b_rin  = lane & 7;
    const int b_noff = (b_mat >> 1) << 3;
    const int b_half = b_mat & 1;
    auto b_offset    = [](int row, int chunk) { return row * 64 + ((chunk ^ ((row >> 1) & 3)) << 4); };

    const int a_row0 = gid;
    const int a_row1 = gid + 8;

    const int work_per_job = ColumnTiles * row_blocks;
    const int out_stride   = row_blocks * kDownDirectTileRows;
    const int total_work   = *route_job_count * work_per_job;
    for (int work = static_cast<int>(blockIdx.x); work < total_work;
         work += static_cast<int>(gridDim.x)) {
        const int route_job   = work / work_per_job;
        const int in_job      = work - route_job * work_per_job;
        const int column_tile = in_job / row_blocks;
        const int row_block   = in_job - column_tile * row_blocks;
        const int expert      = route_job_experts[route_job];
        const int begin       = expert_offsets[expert];
        const int count       = expert_offsets[expert + 1] - begin;
        const int column_base = route_job_columns[route_job] + column_tile * BN;
        if (column_base >= count) { continue; }
        const int cols = count - column_base < BN ? count - column_base : BN;
        const int row0 = (row_block0 + row_block) * kDownDirectTileRows + warp * 16;

        const std::int64_t first_row = static_cast<std::int64_t>(expert) * Hidden + row0;
        const std::uint8_t* const w_codes  = codes + first_row * Stage::RowBytes;
        const std::uint8_t* const w_high   = high + first_row * Stage::HighRow;
        const std::uint8_t* const w_scales = scales + first_row * (KTiles * 2);

        // Only the first column tile of an expert meets its weights cold.
        const bool read_ahead = line_read_ahead && column_base == 0;
        if (read_ahead) {
            Stage::read_ahead(Pad, w_codes, w_high, lane, 0);
        }
        Stage::stage_scales(Sr[warp], w_scales, lane);
        // The token tile, every k tile of it: BN * 32 chunks of 16 int8 and BN * 8 scales.
#pragma unroll
        for (int i = 0; i < BN * 32 / Threads; ++i) {
            const int item  = tid + i * Threads;
            const int col   = item >> 5;
            const int chunk = item & 31;
            const int kt    = chunk >> 2;
            cp_async_zfill<16, Cache::cg>(
                &Bs[kt][b_offset(col, chunk & 3)],
                qa + static_cast<std::int64_t>(col < cols ? begin + column_base + col : begin) *
                         Intermediate +
                    chunk * 16,
                col < cols ? 16 : 0);
        }
#pragma unroll
        for (int i = 0; i < BN * KTiles / Threads; ++i) {
            const int item = tid + i * Threads;
            const int col  = item & (BN - 1);
            const int kt   = item / BN;
            cp_async_zfill<4, Cache::ca>(
                &Xs[kt][col],
                a_scale + static_cast<std::int64_t>(kt) * assignments +
                    (col < cols ? begin + column_base + col : begin),
                col < cols ? 4 : 0);
        }
#pragma unroll
        for (int stage = 0; stage < Stages - 1; ++stage) {
            Stage::stage(Cr[warp][stage], Hr[warp][stage], w_codes, w_high, stage, lane);
            if (stage == Stages - 2 && read_ahead) {
                Stage::read_ahead(Pad, w_codes, w_high, lane, 1);
            }
            cp_commit();
        }

        float acc[NT][4] = {};
#pragma unroll 1
        for (int kt = 0; kt < KTiles; ++kt) {
            const int stage = kt % Stages;
            cp_wait<Stages - 2>();
            // The tokens were staged by the whole CTA with the first group.
            if (kt == 0) { __syncthreads(); }
            // This warp is past tile kt - 1 and nobody else reads its stages.
            const int next = kt + Stages - 1;
            if (next < KTiles) {
                Stage::stage(Cr[warp][next % Stages], Hr[warp][next % Stages], w_codes, w_high,
                             next, lane);
            }
            cp_commit();

            int g[NT][4];
#pragma unroll
            for (int slice = 0; slice < 2; ++slice) {
                // k bytes 32 slice + 4 lid .. + 3 are packed bytes 16 slice + 2 lid, + 1; the
                // second k half of the step is eight packed bytes further.
                const std::uint8_t* const c0 =
                    &Cr[warp][stage][Stage::code_offset(a_row0, slice) + 2 * lid];
                const std::uint8_t* const c1 =
                    &Cr[warp][stage][Stage::code_offset(a_row1, slice) + 2 * lid];
                unsigned h00 = 0, h01 = 0, h10 = 0, h11 = 0;
                if constexpr (HighBytes == 8) {
                    const int off = 4 * slice + (lid >> 1);
                    const int sh  = (lid & 1) * 4;
                    h00 = (Hr[warp][stage][a_row0 * 8 + off] >> sh) & 0xfu;
                    h01 = (Hr[warp][stage][a_row0 * 8 + off + 2] >> sh) & 0xfu;
                    h10 = (Hr[warp][stage][a_row1 * 8 + off] >> sh) & 0xfu;
                    h11 = (Hr[warp][stage][a_row1 * 8 + off + 2] >> sh) & 0xfu;
                } else if constexpr (HighBytes == 16) {
                    const int off = 8 * slice + lid;
                    h00 = Hr[warp][stage][a_row0 * 16 + off];
                    h01 = Hr[warp][stage][a_row0 * 16 + off + 4];
                    h10 = Hr[warp][stage][a_row1 * 16 + off];
                    h11 = Hr[warp][stage][a_row1 * 16 + off + 4];
                }
                const unsigned a0 =
                    down_direct_s8x4<Bits>(*reinterpret_cast<const std::uint16_t*>(c0), h00);
                const unsigned a1 =
                    down_direct_s8x4<Bits>(*reinterpret_cast<const std::uint16_t*>(c1), h10);
                const unsigned a2 =
                    down_direct_s8x4<Bits>(*reinterpret_cast<const std::uint16_t*>(c0 + 8), h01);
                const unsigned a3 =
                    down_direct_s8x4<Bits>(*reinterpret_cast<const std::uint16_t*>(c1 + 8), h11);
#pragma unroll
                for (int ni = 0; ni < NT; ni += 2) {
                    if (ni * 8 < cols) {
                        unsigned b[4];
                        const int brow = ni * 8 + b_noff + b_rin;
                        ldmatrix_x4(b[0], b[1], b[2], b[3],
                                    smem_addr(&Bs[kt][b_offset(brow, 2 * slice + b_half)]));
#pragma unroll
                        for (int n = 0; n < 2; ++n) {
                            if ((ni + n) * 8 < cols) {
                                if (slice == 0) {
                                    mma_s8_from(g[ni + n][0], g[ni + n][1], g[ni + n][2],
                                                g[ni + n][3], a0, a1, a2, a3, b[2 * n],
                                                b[2 * n + 1], kDownDirectFloatMagic,
                                                kDownDirectFloatMagic, kDownDirectFloatMagic,
                                                kDownDirectFloatMagic);
                                } else {
                                    mma_s8(g[ni + n][0], g[ni + n][1], g[ni + n][2], g[ni + n][3],
                                           a0, a1, a2, a3, b[2 * n], b[2 * n + 1]);
                                }
                            }
                        }
                    }
                }
            }
            const float s0 = __half2float(__ushort_as_half(
                *reinterpret_cast<const std::uint16_t*>(&Sr[warp][(a_row0 * KTiles + kt) * 2])));
            const float s1 = __half2float(__ushort_as_half(
                *reinterpret_cast<const std::uint16_t*>(&Sr[warp][(a_row1 * KTiles + kt) * 2])));
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                if (ni * 8 < cols) {
                    const float2 t = load_vec<float2>(&Xs[kt][ni * 8 + 2 * lid]);
                    acc[ni][0] = fmaf(s0 * t.x, __int_as_float(g[ni][0]) - kDownDirectFloatMagicValue,
                                      acc[ni][0]);
                    acc[ni][1] = fmaf(s0 * t.y, __int_as_float(g[ni][1]) - kDownDirectFloatMagicValue,
                                      acc[ni][1]);
                    acc[ni][2] = fmaf(s1 * t.x, __int_as_float(g[ni][2]) - kDownDirectFloatMagicValue,
                                      acc[ni][2]);
                    acc[ni][3] = fmaf(s1 * t.y, __int_as_float(g[ni][3]) - kDownDirectFloatMagicValue,
                                      acc[ni][3]);
                }
            }
        }
        cp_wait<0>();

        const int out_row = row_block * kDownDirectTileRows + warp * 16 + gid;
#pragma unroll
        for (int ni = 0; ni < NT; ++ni) {
            const int local_col0    = ni * 8 + 2 * lid;
            const int local_col1    = local_col0 + 1;
            const std::int64_t col0 = begin + column_base + local_col0;
            if (local_col0 < cols) {
                output[col0 * out_stride + out_row]     = __float2bfloat16_rn(acc[ni][0]);
                output[col0 * out_stride + out_row + 8] = __float2bfloat16_rn(acc[ni][2]);
            }
            if (local_col1 < cols) {
                output[(col0 + 1) * out_stride + out_row]     = __float2bfloat16_rn(acc[ni][1]);
                output[(col0 + 1) * out_stride + out_row + 8] = __float2bfloat16_rn(acc[ni][3]);
            }
        }
        // The next work item restages the token tile; every warp must be done reading it.
        __syncthreads();
    }
}

// Two bf16 integers (weight codes k, k + 1) from one packed byte and its high bits: a code c of
// Bits bits is the integer (c ^ sign) - sign, formed exactly in bf16 as (128 + (c ^ sign)) -
// (128 + sign).
template <int Bits>
__device__ __forceinline__ unsigned down_direct_bf16x2(unsigned byte, unsigned high) {
    constexpr unsigned Sign = 1u << (Bits - 1);
    constexpr unsigned Bias = (0x4300u | Sign) * 0x00010001u;
    unsigned c0             = byte & 0x0fu;
    unsigned c1             = (byte >> 4) & 0x0fu;
    if constexpr (Bits == 5) {
        c0 |= (high & 1u) << 4;
        c1 |= (high & 2u) << 3;
    } else if constexpr (Bits == 6) {
        c0 |= (high & 3u) << 4;
        c1 |= (high & 12u) << 2;
    }
    const unsigned bits        = 0x43004300u | (c0 ^ Sign) | ((c1 ^ Sign) << 16);
    const __nv_bfloat162 value = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&bits),
                                         *reinterpret_cast<const __nv_bfloat162*>(&Bias));
    return *reinterpret_cast<const unsigned*>(&value);
}

// Routed down, A16. Per (row, token) a 64-wide group is four k16 MMAs over the integer codes in
// FP32, then one FMA with the group scale: the scale multiplies the group sum instead of being
// rounded into a bf16 weight first.
template <int Bits, int JobBN, int NT, int Stages, int MinBlocks>
__global__ __launch_bounds__(256, MinBlocks) void sparse_moe_prefill_down_a16_direct_kernel(
    const __nv_bfloat16* __restrict__ activation, const int* __restrict__ expert_offsets,
    const int* __restrict__ route_job_experts, const int* __restrict__ route_job_columns,
    const int* __restrict__ route_job_count, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ high, const std::uint8_t* __restrict__ scales,
    __nv_bfloat16* __restrict__ output, int row_block0, int row_blocks, bool line_read_ahead) {
    using Stage                = DownDirectWarpStage<Bits, Stages>;
    constexpr int Hidden       = kDownDirectHidden;
    constexpr int Intermediate = kDownDirectIntermediate;
    constexpr int KTiles       = kDownDirectKTiles;
    constexpr int Warps        = kDownDirectWarps;
    constexpr int Threads      = Warps * 32;
    constexpr int BN           = NT * 8;
    constexpr int BK           = 64;
    constexpr int ColumnTiles  = JobBN / BN;
    constexpr int HighBytes    = Stage::HighBytes;
    static_assert(JobBN % BN == 0 && (NT == 4 || NT == 8));
    static_assert(Stages >= 2 && Stages <= 8);
    __shared__ __align__(16) __nv_bfloat16 Bs[KTiles][BN * BK];
    __shared__ __align__(16) std::uint8_t Cr[Warps][Stages][16 * 32];
    __shared__ __align__(16) std::uint8_t Hr[Warps][Stages][16 * (HighBytes > 0 ? HighBytes : 1)];
    __shared__ __align__(16) std::uint8_t Sr[Warps][16 * KTiles * 2];
    __shared__ __align__(16) std::uint8_t Pad[64];

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int lid  = lane & 3;

    const int b_mat  = lane >> 3;
    const int b_rin  = lane & 7;
    const int b_noff = (b_mat >> 1) << 3;
    const int b_koff = (b_mat & 1) << 3;

    const int a_row0  = gid;
    const int a_row1  = gid + 8;
    const int a_swap  = (gid >> 2) & 1;
    const int a_shift = lid * 8;

    const int work_per_job = ColumnTiles * row_blocks;
    const int out_stride   = row_blocks * kDownDirectTileRows;
    const int total_work   = *route_job_count * work_per_job;
    for (int work = static_cast<int>(blockIdx.x); work < total_work;
         work += static_cast<int>(gridDim.x)) {
        const int route_job   = work / work_per_job;
        const int in_job      = work - route_job * work_per_job;
        const int column_tile = in_job / row_blocks;
        const int row_block   = in_job - column_tile * row_blocks;
        const int expert      = route_job_experts[route_job];
        const int begin       = expert_offsets[expert];
        const int count       = expert_offsets[expert + 1] - begin;
        const int column_base = route_job_columns[route_job] + column_tile * BN;
        if (column_base >= count) { continue; }
        const int cols = count - column_base < BN ? count - column_base : BN;
        const int row0 = (row_block0 + row_block) * kDownDirectTileRows + warp * 16;

        const std::int64_t first_row = static_cast<std::int64_t>(expert) * Hidden + row0;
        const std::uint8_t* const w_codes  = codes + first_row * Stage::RowBytes;
        const std::uint8_t* const w_high   = high + first_row * Stage::HighRow;
        const std::uint8_t* const w_scales = scales + first_row * (KTiles * 2);

        const bool read_ahead = line_read_ahead && column_base == 0;
        if (read_ahead) {
            Stage::read_ahead(Pad, w_codes, w_high, lane, 0);
        }
        Stage::stage_scales(Sr[warp], w_scales, lane);
        // The token tile, every k tile of it: BN * 64 chunks of eight bf16.
#pragma unroll
        for (int i = 0; i < BN * 64 / Threads; ++i) {
            const int item = tid + i * Threads;
            const int col  = item >> 6;
            const int k8   = item & 63;
            const int kt   = k8 >> 3;
            cp_async_zfill<16, Cache::cg>(
                &Bs[kt][col * BK + gemm_swz64(col, (k8 & 7) * 8)],
                activation +
                    static_cast<std::int64_t>(col < cols ? begin + column_base + col : begin) *
                        Intermediate +
                    k8 * 8,
                col < cols ? 16 : 0);
        }
#pragma unroll
        for (int stage = 0; stage < Stages - 1; ++stage) {
            Stage::stage(Cr[warp][stage], Hr[warp][stage], w_codes, w_high, stage, lane);
            if (stage == Stages - 2 && read_ahead) {
                Stage::read_ahead(Pad, w_codes, w_high, lane, 1);
            }
            cp_commit();
        }

        float acc[NT][4] = {};
#pragma unroll 1
        for (int kt = 0; kt < KTiles; ++kt) {
            const int stage = kt % Stages;
            cp_wait<Stages - 2>();
            if (kt == 0) { __syncthreads(); }
            const int next = kt + Stages - 1;
            if (next < KTiles) {
                Stage::stage(Cr[warp][next % Stages], Hr[warp][next % Stages], w_codes, w_high,
                             next, lane);
            }
            cp_commit();

            float partial[NT][4] = {};
#pragma unroll
            for (int ki = 0; ki < BK / 16; ++ki) {
                // Packed bytes 8 ki .. 8 ki + 7 of both rows; this thread's two k pairs of the
                // k16 step are byte lid of each four-byte half.
                const int a_off = (((ki >> 1) ^ a_swap) << 4) + ((ki & 1) << 3);
                const uint2 w0  = load_vec<uint2>(&Cr[warp][stage][a_row0 * 32 + a_off]);
                const uint2 w1  = load_vec<uint2>(&Cr[warp][stage][a_row1 * 32 + a_off]);
                unsigned h00 = 0, h01 = 0, h10 = 0, h11 = 0;
                if constexpr (HighBytes == 8) {
                    const unsigned h0 = *reinterpret_cast<const std::uint16_t*>(
                        &Hr[warp][stage][a_row0 * 8 + 2 * ki]);
                    const unsigned h1 = *reinterpret_cast<const std::uint16_t*>(
                        &Hr[warp][stage][a_row1 * 8 + 2 * ki]);
                    h00 = h0 >> (2 * lid);
                    h01 = h0 >> (8 + 2 * lid);
                    h10 = h1 >> (2 * lid);
                    h11 = h1 >> (8 + 2 * lid);
                } else if constexpr (HighBytes == 16) {
                    const unsigned h0 = *reinterpret_cast<const std::uint32_t*>(
                        &Hr[warp][stage][a_row0 * 16 + 4 * ki]);
                    const unsigned h1 = *reinterpret_cast<const std::uint32_t*>(
                        &Hr[warp][stage][a_row1 * 16 + 4 * ki]);
                    h00 = h0 >> (4 * lid);
                    h01 = h0 >> (16 + 4 * lid);
                    h10 = h1 >> (4 * lid);
                    h11 = h1 >> (16 + 4 * lid);
                }
                const unsigned a0 = down_direct_bf16x2<Bits>(w0.x >> a_shift, h00);
                const unsigned a1 = down_direct_bf16x2<Bits>(w1.x >> a_shift, h10);
                const unsigned a2 = down_direct_bf16x2<Bits>(w0.y >> a_shift, h01);
                const unsigned a3 = down_direct_bf16x2<Bits>(w1.y >> a_shift, h11);
#pragma unroll
                for (int ni = 0; ni < NT; ni += 2) {
                    if (ni * 8 < cols) {
                        unsigned b[4];
                        const int brow = ni * 8 + b_noff + b_rin;
                        const int bcol = ki * 16 + b_koff;
                        ldmatrix_x4(b[0], b[1], b[2], b[3],
                                    smem_addr(&Bs[kt][brow * BK + gemm_swz64(brow, bcol)]));
                        mma_bf16(partial[ni][0], partial[ni][1], partial[ni][2], partial[ni][3],
                                 a0, a1, a2, a3, b[0], b[1]);
                        if ((ni + 1) * 8 < cols) {
                            mma_bf16(partial[ni + 1][0], partial[ni + 1][1], partial[ni + 1][2],
                                     partial[ni + 1][3], a0, a1, a2, a3, b[2], b[3]);
                        }
                    }
                }
            }
            const float s0 = __half2float(__ushort_as_half(
                *reinterpret_cast<const std::uint16_t*>(&Sr[warp][(a_row0 * KTiles + kt) * 2])));
            const float s1 = __half2float(__ushort_as_half(
                *reinterpret_cast<const std::uint16_t*>(&Sr[warp][(a_row1 * KTiles + kt) * 2])));
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                acc[ni][0] = fmaf(partial[ni][0], s0, acc[ni][0]);
                acc[ni][1] = fmaf(partial[ni][1], s0, acc[ni][1]);
                acc[ni][2] = fmaf(partial[ni][2], s1, acc[ni][2]);
                acc[ni][3] = fmaf(partial[ni][3], s1, acc[ni][3]);
            }
        }
        cp_wait<0>();

        const int out_row = row_block * kDownDirectTileRows + warp * 16 + gid;
#pragma unroll
        for (int ni = 0; ni < NT; ++ni) {
            const int local_col0    = ni * 8 + 2 * lid;
            const int local_col1    = local_col0 + 1;
            const std::int64_t col0 = begin + column_base + local_col0;
            if (local_col0 < cols) {
                output[col0 * out_stride + out_row]     = __float2bfloat16_rn(acc[ni][0]);
                output[col0 * out_stride + out_row + 8] = __float2bfloat16_rn(acc[ni][2]);
            }
            if (local_col1 < cols) {
                output[(col0 + 1) * out_stride + out_row]     = __float2bfloat16_rn(acc[ni][1]);
                output[(col0 + 1) * out_stride + out_row + 8] = __float2bfloat16_rn(acc[ni][3]);
            }
        }
        __syncthreads();
    }
}

} // namespace ninfer::ops::detail
