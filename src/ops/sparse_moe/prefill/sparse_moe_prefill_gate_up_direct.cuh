#pragma once

// Routed Q4 gate/up for a grouped prefill slice, A16.
//
// A CTA owns 128 rows of one expert (64 gate rows and the 64 up rows of the same index) times one
// 32-column tile of that expert's packed tokens. Each warp owns one m16 tile whose rows 0..7 are
// gate rows and 8..15 the matching up rows, and builds its A fragments in registers straight from
// the staged Q4 codes. There is no decoded tile in shared memory, so nothing is produced by one
// warp for another inside a k tile and the CTA needs one barrier per k tile, the one that frees
// the oldest stage for the next cp.async group.
//
// The accumulation is the one the decoded-tile kernel performed: per (row, column) the same four
// k16 MMAs per 64-wide group in the same order, then one FMA with the group scale. A fragment
// position inside the MMA does not enter the result, so the two kernels are bitwise equal.

#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/rowsplit_mma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace ninfer::ops::detail {

// DRAM answers a miss per 128-byte line and takes about as long for one 32-byte sector as for
// the whole line. A k tile stages 32 bytes of codes per row, so staging alone asks for every
// line four times a k tile apart and the bank streams at about 300 GB/s on an RTX 4090 whatever
// the pipeline depth; asking for the four sectors of a line from one warp instruction makes it
// one request and the same bank streams at about 930 GB/s. The four-byte copies land in a pad
// nobody reads: what matters is that the line is in L2, or on its way, when the k tiles that
// stage it come round.
//
// `lines` 128-byte lines starting at `base`, which should be line aligned; `tid`/`threads`
// spread them over the CTA so that the four lanes lane & ~3 .. lane | 3 take one line.
__device__ __forceinline__ void prefill_line_read_ahead(std::uint8_t* pad,
                                                        const std::uint8_t* base, int lines,
                                                        int tid, int threads) {
    for (int item = tid; item < lines * 4; item += threads) {
        cp_async<4>(pad + (item & 3) * 16, base + static_cast<std::int64_t>(item) * 32);
    }
}

inline constexpr int kPrefillReadAheadPadBytes = 64;

// JobBN is the column width of the route jobs the scan emitted (32 or 64); a 64-column job is
// walked as two 32-column tiles, the second of which may be empty.
//
// Four stages (41 024 B of shared memory, two CTAs per SM on sm_89) against three (32 832 B,
// three CTAs): Qwen4-35B-A3B prefill on an RTX 4090 at chunk 1024 is 11.1-11.2k against
// 10.2-10.7k tok/s, the old decoded-tile kernel 9.9-10.1k. Sixteen warps of this kernel already
// throttle on the tensor pipe, so the third CTA buys no MMA rate and costs a stage of lead.
inline constexpr int kPrefillGateUpDirectStages = 4;

template <int JobBN>
__global__ __launch_bounds__(256, 2) void sparse_moe_prefill_q4_gate_up_direct_kernel(
    const __nv_bfloat16* __restrict__ x, const int* __restrict__ packed_token,
    const int* __restrict__ expert_offsets, const int* __restrict__ route_job_experts,
    const int* __restrict__ route_job_columns, const int* __restrict__ route_job_count,
    const std::uint8_t* __restrict__ codes, const std::uint8_t* __restrict__ scales,
    __nv_bfloat16* __restrict__ activation) {
    constexpr int Stages       = kPrefillGateUpDirectStages;
    constexpr int Hidden       = 2048;
    constexpr int Intermediate = 512;
    constexpr int Warps        = 8;
    constexpr int Threads      = Warps * 32;
    constexpr int NT           = 4;
    constexpr int BN           = NT * 8;
    constexpr int BK           = 64;
    constexpr int TileRows     = Warps * 16;
    constexpr int GroupsPerRow = Hidden / 64;
    constexpr int RowBytes     = GroupsPerRow * 32;
    constexpr int KTiles       = Hidden / BK;
    constexpr int ColumnTiles  = JobBN / BN;
    constexpr int RowBlocks    = Intermediate / (TileRows / 2);
    // Read-ahead distance, in k tiles, ahead of the staging that consumes the line.
    constexpr int ReadAheadLead = 2;
    static_assert(JobBN == 32 || JobBN == 64);
    static_assert(Stages >= 3 && Stages <= 8);
    static_assert(BN * (BK / 8) == Threads && TileRows * 2 == Threads,
                  "one activation chunk and one code chunk per thread per k tile");
    __shared__ __align__(16) __nv_bfloat16 Bs[Stages][BN * BK];
    __shared__ __align__(16) std::uint8_t Cr[Stages][TileRows * 32];
    __shared__ __align__(16) std::uint8_t Sr[TileRows * GroupsPerRow * 2];
    __shared__ __align__(16) std::uint8_t Pad[kPrefillReadAheadPadBytes];

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int lid  = lane & 3;

    // ldmatrix.x4 over B: matrices 0/1 are the two k halves of n tile ni, 2/3 those of ni + 1.
    const int b_mat  = lane >> 3;
    const int b_rin  = lane & 7;
    const int b_noff = (b_mat >> 1) << 3;
    const int b_koff = (b_mat & 1) << 3;

    // This thread's two rows of the warp's m16 tile. A 32-byte code row is two 16-byte chunks;
    // rows with bit 2 set keep them swapped so the eight rows one warp load touches fall in
    // eight different banks.
    const int a_row0  = warp * 16 + gid;
    const int a_row1  = a_row0 + 8;
    const int a_swap  = (gid >> 2) & 1;
    const int a_shift = lid * 8;

    // The thread's code chunk and activation chunk of every k tile.
    const int c_row  = tid >> 1;
    const int c_half = tid & 1;
    const int c_dst  = c_row * 32 + ((c_half ^ ((c_row >> 2) & 1)) << 4);
    const int b_col  = tid >> 3;
    const int b_k8   = tid & 7;
    const int b_dst  = b_col * BK + gemm_swz64(b_col, b_k8 * 8);

    const int work_per_job = ColumnTiles * RowBlocks;
    const int total_work   = *route_job_count * work_per_job;
    for (int work = static_cast<int>(blockIdx.x); work < total_work;
         work += static_cast<int>(gridDim.x)) {
        const int route_job   = work / work_per_job;
        const int in_job      = work - route_job * work_per_job;
        const int column_tile = in_job / RowBlocks;
        const int row_block   = in_job - column_tile * RowBlocks;
        const int expert      = route_job_experts[route_job];
        const int begin       = expert_offsets[expert];
        const int count       = expert_offsets[expert + 1] - begin;
        const int column_base = route_job_columns[route_job] + column_tile * BN;
        if (column_base >= count) { continue; }
        const int cols     = count - column_base < BN ? count - column_base : BN;
        const int logical0 = row_block * (TileRows / 2);

        // Local row lr = warp * 16 + r: r < 8 is gate row logical0 + warp * 8 + r, r >= 8 the up
        // row of the same index.
        auto global_row = [&](int lr) {
            return expert * 1024 + logical0 + (lr >> 4) * 8 + (lr & 7) +
                   ((lr & 8) != 0 ? Intermediate : 0);
        };

        // A column past the tile is clamped onto a live one and then zero-filled.
        const __nv_bfloat16* const b_src =
            x + static_cast<std::int64_t>(
                    packed_token[b_col < cols ? begin + column_base + b_col : begin]) *
                    Hidden +
            b_k8 * 8;
        const std::uint8_t* const c_src =
            codes + static_cast<std::int64_t>(global_row(c_row)) * RowBytes + c_half * 16;

        // Only the first column tile of an expert meets its codes cold; the tiles after it
        // re-read them from L2, where a second request per line buys nothing.
        const bool read_ahead = column_base == 0;
        auto read_ahead_line  = [&](int line) {
#pragma unroll
            for (int i = 0; i < TileRows * 4 / Threads; ++i) {
                const int item = tid + i * Threads;
                cp_async<4>(&Pad[(item & 3) * 16],
                            codes + static_cast<std::int64_t>(global_row(item >> 2)) * RowBytes +
                                line * 128 + (item & 3) * 32);
            }
        };

        auto stage_scales = [&] {
            constexpr int ScaleBytesPerRow = GroupsPerRow * 2;
            constexpr int ChunksPerRow     = ScaleBytesPerRow / 16;
#pragma unroll
            for (int i = 0; i < TileRows * ChunksPerRow / Threads; ++i) {
                const int item  = tid + i * Threads;
                const int row   = item / ChunksPerRow;
                const int chunk = item - row * ChunksPerRow;
                cp_async<16, Cache::cg>(&Sr[row * ScaleBytesPerRow + chunk * 16],
                                        scales +
                                            static_cast<std::int64_t>(global_row(row)) *
                                                ScaleBytesPerRow +
                                            chunk * 16);
            }
        };

        auto stage_inputs = [&](int stage, int kt) {
            cp_async_zfill<16, Cache::cg>(&Bs[stage][b_dst], b_src + kt * BK,
                                          b_col < cols ? 16 : 0);
            cp_async<16, Cache::cg>(&Cr[stage][c_dst], c_src + kt * 32);
        };

        if (read_ahead) {
#pragma unroll
            for (int line = 0; line <= (Stages - 2 + ReadAheadLead) / 4; ++line) {
                read_ahead_line(line);
            }
        }
        stage_scales();
#pragma unroll
        for (int stage = 0; stage < Stages - 1; ++stage) {
            stage_inputs(stage, stage);
            cp_commit();
        }

        float acc[NT][4] = {};
#pragma unroll 1
        for (int kt = 0; kt < KTiles; ++kt) {
            const int stage = kt % Stages;
            cp_wait<Stages - 2>();
            __syncthreads();
            // Every thread is past tile kt - 1, so its stage is free for tile kt + Stages - 1.
            const int next = kt + Stages - 1;
            if (next < KTiles) { stage_inputs(next % Stages, next); }
            const int ahead = next + ReadAheadLead;
            if (read_ahead && (ahead & 3) == 0 && ahead < KTiles) { read_ahead_line(ahead >> 2); }
            cp_commit();

            float partial[NT][4] = {};
#pragma unroll
            for (int ki = 0; ki < BK / 16; ++ki) {
                // Bytes 8 ki .. 8 ki + 7 of both rows; this thread's two k pairs of the k16
                // step are byte lid of each four-byte half. A nibble n is the integer
                // (n ^ 8) - 8, formed exactly in bf16 as (128 + (n ^ 8)) - 136.
                const int a_off = (((ki >> 1) ^ a_swap) << 4) + ((ki & 1) << 3);
                const uint2 w0  = load_vec<uint2>(&Cr[stage][a_row0 * 32 + a_off]);
                const uint2 w1  = load_vec<uint2>(&Cr[stage][a_row1 * 32 + a_off]);
                const unsigned kBias = 0x43084308u; // bf16 136.0 in both halves
                auto decode          = [&](unsigned word) {
                    const unsigned c    = (word >> a_shift) ^ 0x88u;
                    const unsigned bits = 0x43004300u | (c & 0x0fu) | ((c & 0xf0u) << 12);
                    const __nv_bfloat162 value =
                        __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&bits),
                                *reinterpret_cast<const __nv_bfloat162*>(&kBias));
                    return *reinterpret_cast<const unsigned*>(&value);
                };
                const unsigned a0 = decode(w0.x);
                const unsigned a1 = decode(w1.x);
                const unsigned a2 = decode(w0.y);
                const unsigned a3 = decode(w1.y);
#pragma unroll
                for (int ni = 0; ni < NT; ni += 2) {
                    if (ni * 8 < cols) {
                        unsigned b[4];
                        const int brow = ni * 8 + b_noff + b_rin;
                        const int bcol = ki * 16 + b_koff;
                        ldmatrix_x4(b[0], b[1], b[2], b[3],
                                    smem_addr(&Bs[stage][brow * BK + gemm_swz64(brow, bcol)]));
                        mma_bf16(partial[ni][0], partial[ni][1], partial[ni][2], partial[ni][3],
                                 a0, a1, a2, a3, b[0], b[1]);
                        if ((ni + 1) * 8 < cols) {
                            mma_bf16(partial[ni + 1][0], partial[ni + 1][1], partial[ni + 1][2],
                                     partial[ni + 1][3], a0, a1, a2, a3, b[2], b[3]);
                        }
                    }
                }
            }
            const float scale0 = __half2float(__ushort_as_half(
                *reinterpret_cast<const std::uint16_t*>(&Sr[(a_row0 * GroupsPerRow + kt) * 2])));
            const float scale1 = __half2float(__ushort_as_half(
                *reinterpret_cast<const std::uint16_t*>(&Sr[(a_row1 * GroupsPerRow + kt) * 2])));
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                acc[ni][0] = fmaf(partial[ni][0], scale0, acc[ni][0]);
                acc[ni][1] = fmaf(partial[ni][1], scale0, acc[ni][1]);
                acc[ni][2] = fmaf(partial[ni][2], scale1, acc[ni][2]);
                acc[ni][3] = fmaf(partial[ni][3], scale1, acc[ni][3]);
            }
        }
        cp_wait<0>();

        const int out_row = logical0 + warp * 8 + gid;
#pragma unroll
        for (int ni = 0; ni < NT; ++ni) {
            const int local_col0 = ni * 8 + 2 * lid;
            const int local_col1 = local_col0 + 1;
            const std::int64_t col0 = begin + column_base + local_col0;
            if (local_col0 < cols) {
                activation[col0 * Intermediate + out_row] =
                    __float2bfloat16_rn(silu(acc[ni][0]) * acc[ni][2]);
            }
            if (local_col1 < cols) {
                activation[(col0 + 1) * Intermediate + out_row] =
                    __float2bfloat16_rn(silu(acc[ni][1]) * acc[ni][3]);
            }
        }
        // The next work item restages every buffer; all threads must be done reading first.
        __syncthreads();
    }
}

} // namespace ninfer::ops::detail
