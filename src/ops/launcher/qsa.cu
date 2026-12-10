// Derived from sybrix ninfer-flash-next@a2fd69b (Apache-2.0): src/ops/launcher/qsa.cu.
// Changes: pooled-key plane maintained incrementally by index append (pool_update_kernel), select reads it; sm_89 qualification; score kernel rewritten as a BF16 tensor-core GEMM (m16n8k16, FP32 accumulation, ReLU and head sum in the epilogue, pooled keys staged by cp.async) that writes only the blocks a column sees; sparse attention gains token-range splits + log-sum-exp merge kernel (decode 255->17 us) with a caller workspace, warp-parallel online softmax, V^T fragments built in registers from lane-loaded rows with a two-deep FP8 load pipeline (no K/V staging; prefill 1170->560 us per 1024 columns on sm_89, bit-identical); select requires Di%32==0 (<=128) and heads in {1,2,4}. Sparse attention uses 14 KB of static smem, the score kernel 35 KB static.
// Implements: include/ninfer/ops/qsa.h
//
// Phase-2 QSA route. Pooled block keys (query-independent) are maintained incrementally in a
// pooled plane of the paged KV pool: qsa_index_append writes the raw index keys and then re-pools
// every block a live column completes. Select scores the cached pooled keys for every column on
// tensor cores, reduces them to the top block budget by an MSB-first radix select, and emits the
// tokens in ascending order. Sparse attention then streams only the selected K/V rows.
#include "ops/launcher/qsa.h"

#include "core/device.h" // CUDA_CHECK
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"
#include "ops/kv_cache/hadamard_d256.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <mma.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

constexpr int kPage       = kPagedKVPageSize;
constexpr int kMaxIndexD  = 128;
constexpr int kSelectThreads = 512;
constexpr int kAttnTile      = 32;
constexpr int kAttnHeadDim   = 256;
constexpr int kMaxGroup      = 16;
constexpr int kPositionSlots = 4; // three RoPE axes, padded

__device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// HF Qwen4Exp: inv_freq in FP32, cos/sin rounded to the activation dtype, BF16 elementwise RoPE.
__device__ __forceinline__ void rope_coefficients(int pair, int rotary_dim, float theta,
                                                  std::int64_t position, float& c, float& s) {
    const float inv_freq = 1.0f / powf(theta, static_cast<float>(2 * pair) / rotary_dim);
    const float angle    = static_cast<float>(position) * inv_freq;
    c                    = bf(cosf(angle));
    s                    = bf(sinf(angle));
}

// Text MRoPE positions of one token: pair i rotates with axis i%3 (Qwen3.5/Qwen4Exp interleaved
// sections [11,11,10] over 32 pairs). Text tokens carry three equal axes, which is 1-D RoPE.
struct AxisPositions {
    std::int64_t axis[3];
};

__device__ __forceinline__ AxisPositions uniform_axes(std::int64_t position) {
    return {{position, position, position}};
}

// Rope positions are I32 [T] (one axis) or [T,3] axis-major (element (t,a) at a*T+t).
__device__ __forceinline__ AxisPositions token_axes(const std::int32_t* rope, int axes,
                                                    int tokens, int t) {
    if (axes == 1) return uniform_axes(rope[t]);
    return {{rope[t], rope[tokens + t], rope[2 * tokens + t]}};
}

// Normalizes and rotates one Di-vector held in shared memory `v` (FP32, already BF16-valued).
// Called by one warp; writes BF16 results to `out`.
__device__ void norm_rope_vector(float* v, int di, const __nv_bfloat16* weight, float eps,
                                 AxisPositions position, int rotary_dim, float theta,
                                 __nv_bfloat16* out) {
    const int lane = threadIdx.x & 31;
    float sum      = 0.0f;
    for (int d = lane; d < di; d += 32) sum += v[d] * v[d];
    sum = warp_reduce_sum(sum);
    sum = __shfl_sync(0xffffffffu, sum, 0);
    const float inv = rsqrtf(sum / di + eps);
    __syncwarp();
    for (int d = lane; d < di; d += 32) v[d] = bf(v[d] * inv * (1.0f + __bfloat162float(weight[d])));
    __syncwarp();
    const int half = rotary_dim / 2;
    for (int d = lane; d < di; d += 32) {
        float result = v[d];
        if (d < rotary_dim) {
            const int pair = d < half ? d : d - half;
            float c, s;
            rope_coefficients(pair, rotary_dim, theta, position.axis[pair % 3], c, s);
            const float rotated = d < half ? -v[d + half] : v[d - half];
            result              = bf(bf(v[d] * c) + bf(rotated * s));
        }
        out[d] = __float2bfloat16_rn(result);
    }
}

__global__ void prepare_query_kernel(const __nv_bfloat16* __restrict__ q,
                                     const __nv_bfloat16* __restrict__ weight,
                                     const std::int32_t* __restrict__ positions, int axes,
                                     int di, int heads, int vectors, int rotary_dim, float theta,
                                     float eps, __nv_bfloat16* __restrict__ out) {
    __shared__ float stage[8][kMaxIndexD];
    const int warp   = threadIdx.x >> 5;
    const int vector = blockIdx.x * 8 + warp;
    if (vector >= vectors) return;
    const int column = vector / heads;
    float* v         = stage[warp];
    for (int d = threadIdx.x & 31; d < di; d += 32) v[d] = __bfloat162float(q[vector * di + d]);
    __syncwarp();
    norm_rope_vector(v, di, weight, eps, token_axes(positions, axes, vectors / heads, column),
                     rotary_dim, theta, out + vector * di);
}

__device__ __forceinline__ std::int64_t index_slot(const std::int32_t* block_tables,
                                                   int logical_pages, int row, std::int64_t pos) {
    const std::int32_t page = block_tables[static_cast<std::int64_t>(row) * logical_pages + pos / kPage];
    return static_cast<std::int64_t>(page) * kPage + pos % kPage;
}

__global__ void index_append_kernel(const __nv_bfloat16* __restrict__ keys,
                                    const std::int32_t* __restrict__ positions,
                                    const std::int32_t* __restrict__ valid_columns,
                                    const std::int32_t* __restrict__ rows,
                                    const std::int32_t* __restrict__ block_tables,
                                    int logical_pages, int di, int width,
                                    __nv_bfloat16* __restrict__ pages,
                                    const std::int32_t* __restrict__ rope, int axes, int tokens,
                                    std::int32_t* __restrict__ position_pages) {
    const int column = blockIdx.x;
    const int sequence = column / width;
    if (valid_columns != nullptr && column % width >= valid_columns[sequence]) { return; }
    const int row = rows[sequence];
    const std::int64_t slot =
        index_slot(block_tables, logical_pages, row, positions[column]);
    for (int d = threadIdx.x; d < di; d += blockDim.x) {
        pages[slot * di + d] = keys[static_cast<std::int64_t>(column) * di + d];
    }
    if (position_pages != nullptr && threadIdx.x < kPositionSlots) {
        const AxisPositions p = token_axes(rope, axes, tokens, column);
        position_pages[slot * kPositionSlots + threadIdx.x] =
            threadIdx.x < 3 ? static_cast<std::int32_t>(p.axis[threadIdx.x]) : 0;
    }
}

// Pooled block `block` of a sequence from its `ratio` raw index keys, written to the pooled plane
// (BF16 [di, 64/ratio] per page, the same block-table row as the raw keys). One warp; `v` is the
// warp's [di] float scratch in shared memory. A pooled block rotates with the RoPE position of
// its first token.
__device__ void pool_block(const __nv_bfloat16* __restrict__ pages,
                           __nv_bfloat16* __restrict__ pooled_pages,
                           const std::int32_t* __restrict__ block_tables, int logical_pages, int row,
                           int block, const __nv_bfloat16* __restrict__ key_norm, int di, int ratio,
                           int rotary_dim, float theta, float eps,
                           const std::int32_t* __restrict__ position_pages, float* v) {
    for (int d = threadIdx.x & 31; d < di; d += 32) {
        float sum = 0.0f;
        for (int j = 0; j < ratio; ++j) {
            const std::int64_t slot =
                index_slot(block_tables, logical_pages, row, static_cast<std::int64_t>(block) * ratio + j);
            sum += __bfloat162float(pages[slot * di + d]);
        }
        v[d] = bf(sum / ratio);
    }
    __syncwarp();
    AxisPositions start = uniform_axes(static_cast<std::int64_t>(block) * ratio);
    if (position_pages != nullptr) {
        const std::int64_t slot = index_slot(block_tables, logical_pages, row,
                                             static_cast<std::int64_t>(block) * ratio);
        start = {{position_pages[slot * kPositionSlots], position_pages[slot * kPositionSlots + 1],
                  position_pages[slot * kPositionSlots + 2]}};
    }
    const int blocks_per_page = kPage / ratio;
    const std::int32_t page   = block_tables[static_cast<std::int64_t>(row) * logical_pages +
                                           block / blocks_per_page];
    norm_rope_vector(v, di, key_norm, eps, start, rotary_dim, theta,
                     pooled_pages + (static_cast<std::int64_t>(page) * blocks_per_page +
                                     block % blocks_per_page) * di);
}

// Runs after index_append_kernel: a live column whose token completes a block (p % ratio ==
// ratio - 1) re-pools that block from the raw keys now in the pages, so the pooled plane is a pure
// function of the raw keys of tokens [0, floor((p + 1) / ratio) * ratio). A rejected speculative
// token that completed a block is repaired the same way when the live token takes its slot.
// One warp per column.
__global__ void pool_update_kernel(const std::int32_t* __restrict__ positions,
                                   const std::int32_t* __restrict__ valid_columns,
                                   const std::int32_t* __restrict__ rows,
                                   const std::int32_t* __restrict__ block_tables,
                                   int logical_pages, int width, int columns,
                                   const __nv_bfloat16* __restrict__ pages,
                                   __nv_bfloat16* __restrict__ pooled_pages,
                                   const __nv_bfloat16* __restrict__ key_norm, int di, int ratio,
                                   int rotary_dim, float theta, float eps,
                                   const std::int32_t* __restrict__ position_pages) {
    __shared__ float stage[8][kMaxIndexD];
    const int warp   = threadIdx.x >> 5;
    const int column = blockIdx.x * 8 + warp;
    if (column >= columns) return;
    const int sequence = column / width;
    if (valid_columns != nullptr && column % width >= valid_columns[sequence]) return;
    const std::int64_t position = positions[column];
    if ((position + 1) % ratio != 0) return;
    pool_block(pages, pooled_pages, block_tables, logical_pages, rows[sequence],
               static_cast<int>(position / ratio), key_norm, di, ratio, rotary_dim, theta, eps,
               position_pages, stage[warp]);
}

// scores: FP32 [nb_cap, W, B] (row stride nb_cap). Entry (column, block) is written for the blocks
// the column sees (block < (position + 1) / ratio) and left untouched otherwise; select reads
// nothing else.
//
// Tensor-core formulation. For every column the heads are consecutive rows of the prepared query
// ([Di, H, W, B] is a row-major [column * H + head, Di] matrix), so a 16-row MMA tile is
// 16 / H columns. With A = queries and B = pooled keys,
//     score[c, b] = (1 / sqrt(Di)) * sum_h relu(sum_d A[c * H + h, d] * K[b, d])
// is a BF16 m16n8k16 GEMM (exact products, FP32 accumulation) whose epilogue applies the ReLU and
// sums the H consecutive accumulator rows with shuffles. The A fragments of a warp stay in
// registers for the whole key walk; pooled-key tiles of kScoreTileBlocks blocks are staged through
// shared memory with a two-stage cp.async pipeline and read as B fragments with ldmatrix. A CTA
// has kScoreWarps warps arranged as `warps_m` groups over column tiles times kScoreWarps /
// warps_m over the 8-block n-tiles of every key tile, and walks `tiles_per_cta` consecutive key
// tiles (key tiles wholly beyond the CTA's last visible block are skipped). Requires
// Di % 32 == 0, Di <= 128 and H in {1, 2, 4}.
constexpr int kScoreWarps      = 8;
constexpr int kScoreThreads    = kScoreWarps * 32;
constexpr int kScoreTileBlocks = 64;  // pooled blocks per staged key tile
constexpr int kScoreMaxKSteps  = kMaxIndexD / 16;
constexpr int kScoreLd         = kMaxIndexD + 8;  // halves; 272 B rows keep ldmatrix conflict free

template <int Heads, int MTiles>
__global__ void __launch_bounds__(kScoreThreads)
    score_kernel(const __nv_bfloat16* __restrict__ query,
                 const __nv_bfloat16* __restrict__ pooled_pages,
                 const std::int32_t* __restrict__ positions, const std::int32_t* __restrict__ rows,
                 const std::int32_t* __restrict__ block_tables, int logical_pages, int di,
                 int ratio, int width, int nb_cap, int warps_m, int tiles_per_cta,
                 float inv_sqrt_di, float* __restrict__ scores) {
    constexpr int cols_per_mtile = 16 / Heads;
    __shared__ __align__(16) __nv_bfloat16 keys[2][kScoreTileBlocks][kScoreLd];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, lid = lane & 3;
    const int warps_n = kScoreWarps / warps_m;
    const int wm = warp / warps_n, wn = warp % warps_n;
    const int seq = blockIdx.z;
    const int column0 = blockIdx.y * warps_m * MTiles * cols_per_mtile; // CTA's first column
    const int ksteps = di / 16;
    const int row = rows[seq];
    const int blocks_per_page = kPage / ratio;
    const int nb_seq = static_cast<int>((positions[seq * width + width - 1] + 1) / ratio);

    // Visible-block extent of the CTA's last column bounds the key walk.
    const int last_column = min(width, column0 + warps_m * MTiles * cols_per_mtile) - 1;
    const int nb_hi = min(nb_seq, static_cast<int>((positions[seq * width + last_column] + 1) / ratio));
    const int tiles_total = (nb_hi + kScoreTileBlocks - 1) / kScoreTileBlocks;
    const int tile_begin  = blockIdx.x * tiles_per_cta;
    const int tile_end    = min(tiles_total, tile_begin + tiles_per_cta);
    if (tile_begin >= tile_end) return;

    auto stage_tile = [&](int tile, int buffer) {
        const int chunks = di / 8;
        for (int i = tid; i < kScoreTileBlocks * chunks; i += kScoreThreads) {
            const int b = tile * kScoreTileBlocks + i / chunks, c = i % chunks;
            const __nv_bfloat16* src = pooled_pages;
            int bytes = 0;
            if (b < nb_hi) {
                const std::int32_t page =
                    block_tables[static_cast<std::int64_t>(row) * logical_pages + b / blocks_per_page];
                src = pooled_pages + (static_cast<std::int64_t>(page) * blocks_per_page +
                                      b % blocks_per_page) * di + c * 8;
                bytes = 16;
            }
            cp_async_zfill<16, Cache::cg>(&keys[buffer][i / chunks][c * 8], src, bytes);
        }
        cp_commit();
    };
    stage_tile(tile_begin, 0);

    // A fragments of this warp's MTiles 16-row tiles (zero for rows past the last column).
    unsigned a[MTiles][kScoreMaxKSteps][4];
    int nb_col[MTiles][2];
    int col_of[MTiles][2];
#pragma unroll
    for (int mt = 0; mt < MTiles; ++mt) {
        const int col_base = column0 + (wm * MTiles + mt) * cols_per_mtile;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int col = col_base + (g + 8 * half) / Heads;
            col_of[mt][half] = col;
            nb_col[mt][half] =
                col < width ? static_cast<int>((positions[seq * width + col] + 1) / ratio) : 0;
        }
#pragma unroll
        for (int ks = 0; ks < kScoreMaxKSteps; ++ks) {
#pragma unroll
            for (int r = 0; r < 4; ++r) a[mt][ks][r] = 0;
            if (ks < ksteps) {
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    if (col_of[mt][half] < width) {
                        const __nv_bfloat16* q =
                            query + (static_cast<std::int64_t>(seq) * width + col_base) * Heads * di +
                            (g + 8 * half) * di + ks * 16 + 2 * lid;
                        a[mt][ks][half] = *reinterpret_cast<const unsigned*>(q);
                        a[mt][ks][2 + half] = *reinterpret_cast<const unsigned*>(q + 8);
                    }
                }
            }
        }
    }

    for (int tile = tile_begin; tile < tile_end; ++tile) {
        const int buffer = (tile - tile_begin) & 1;
        if (tile + 1 < tile_end) {
            stage_tile(tile + 1, buffer ^ 1);
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();
        if (wm * MTiles * cols_per_mtile + column0 < width) {
            for (int nt = wn; nt < kScoreTileBlocks / 8; nt += warps_n) {
                unsigned bf[kScoreMaxKSteps][2];
#pragma unroll
                for (int kp = 0; kp < kScoreMaxKSteps / 2; ++kp) {
                    if (2 * kp < ksteps) {
                        ldmatrix_x4(bf[2 * kp][0], bf[2 * kp][1], bf[2 * kp + 1][0],
                                    bf[2 * kp + 1][1],
                                    smem_addr(&keys[buffer][nt * 8 + (lane & 7)][32 * kp + 8 * (lane >> 3)]));
                    }
                }
#pragma unroll
                for (int mt = 0; mt < MTiles; ++mt) {
                    float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#pragma unroll
                    for (int ks = 0; ks < kScoreMaxKSteps; ++ks) {
                        if (ks < ksteps) {
                            mma_bf16(c0, c1, c2, c3, a[mt][ks][0], a[mt][ks][1], a[mt][ks][2],
                                     a[mt][ks][3], bf[ks][0], bf[ks][1]);
                        }
                    }
                    float v[4] = {fmaxf(c0, 0.0f), fmaxf(c1, 0.0f), fmaxf(c2, 0.0f), fmaxf(c3, 0.0f)};
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if constexpr (Heads >= 2) v[i] += __shfl_xor_sync(0xffffffffu, v[i], 4);
                        if constexpr (Heads >= 4) v[i] += __shfl_xor_sync(0xffffffffu, v[i], 8);
                    }
                    if (g % Heads == 0) {
                        const int block = tile * kScoreTileBlocks + nt * 8 + 2 * lid;
#pragma unroll
                        for (int half = 0; half < 2; ++half) {
                            float* out = scores + static_cast<std::int64_t>(seq * width + col_of[mt][half]) * nb_cap;
#pragma unroll
                            for (int j = 0; j < 2; ++j) {
                                if (block + j < nb_col[mt][half]) {
                                    out[block + j] = v[2 * half + j] * inv_sqrt_di;
                                }
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

__device__ int block_exclusive_scan(int value, int* scratch) {
    // kSelectThreads-wide inclusive scan via warp scans, returned exclusive.
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int inclusive = value;
    for (int offset = 1; offset < 32; offset <<= 1) {
        const int n = __shfl_up_sync(0xffffffffu, inclusive, offset);
        if (lane >= offset) inclusive += n;
    }
    __syncthreads();
    if (lane == 31) scratch[warp] = inclusive;
    __syncthreads();
    if (warp == 0) {
        int w = lane < kSelectThreads / 32 ? scratch[lane] : 0;
        for (int offset = 1; offset < 32; offset <<= 1) {
            const int n = __shfl_up_sync(0xffffffffu, w, offset);
            if (lane >= offset) w += n;
        }
        if (lane < kSelectThreads / 32) scratch[lane] = w;
    }
    __syncthreads();
    const int base = warp == 0 ? 0 : scratch[warp - 1];
    const int result = base + inclusive - value;
    __syncthreads();
    return result;
}

// One CTA per column.
__global__ void __launch_bounds__(kSelectThreads)
    select_kernel(const float* __restrict__ scores, const std::int32_t* __restrict__ positions,
                  int ratio, int budget, int nb_cap, int max_selected,
                  std::int32_t* __restrict__ selected, std::int32_t* __restrict__ counts) {
    __shared__ unsigned histogram[256];
    __shared__ int scratch[32];
    __shared__ unsigned prefix_shared, need_shared;
    const int column        = blockIdx.x;
    const std::int64_t pos  = positions[column];
    const int visible       = static_cast<int>(pos + 1);
    const int nb            = visible / ratio;
    std::int32_t* out       = selected + static_cast<std::int64_t>(column) * max_selected;
    if (nb <= budget) {
        for (int t = threadIdx.x; t < visible; t += blockDim.x) out[t] = t;
        if (threadIdx.x == 0) counts[column] = visible;
        return;
    }
    const float* row = scores + static_cast<std::int64_t>(column) * nb_cap;
    // Radix select of the budget-th largest score (non-negative FP32 ordered as uint32).
    unsigned prefix = 0, mask = 0, need = budget;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) histogram[i] = 0;
        __syncthreads();
        for (int b = threadIdx.x; b < nb; b += blockDim.x) {
            const unsigned bits = __float_as_uint(row[b]);
            if ((bits & mask) == prefix) atomicAdd(&histogram[(bits >> shift) & 255], 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            unsigned remaining = need;
            int digit          = 255;
            for (; digit > 0; --digit) {
                if (histogram[digit] >= remaining) break;
                remaining -= histogram[digit];
            }
            prefix_shared = prefix | (static_cast<unsigned>(digit) << shift);
            need_shared   = remaining;
        }
        __syncthreads();
        prefix = prefix_shared;
        need   = need_shared;
        mask |= 255u << shift;
        __syncthreads();
    }
    const unsigned threshold = prefix; // exact bits of the budget-th largest score
    // `need` ties at the threshold are taken in ascending block order.
    const int per = (nb + blockDim.x - 1) / blockDim.x;
    const int begin = min(nb, static_cast<int>(threadIdx.x) * per), end = min(nb, begin + per);
    int greater = 0, equal = 0;
    for (int b = begin; b < end; ++b) {
        const unsigned bits = __float_as_uint(row[b]);
        greater += bits > threshold;
        equal += bits == threshold;
    }
    const int greater_before = block_exclusive_scan(greater, scratch);
    const int equal_before   = block_exclusive_scan(equal, scratch);
    int ties_left            = max(0, static_cast<int>(need) - equal_before);
    int ties_taken_before    = min(static_cast<int>(need), equal_before);
    int slot                 = (greater_before + ties_taken_before) * ratio;
    for (int b = begin; b < end; ++b) {
        const unsigned bits = __float_as_uint(row[b]);
        bool take           = bits > threshold;
        if (!take && bits == threshold && ties_left > 0) {
            take = true;
            --ties_left;
        }
        if (take) {
            for (int j = 0; j < ratio; ++j) out[slot + j] = b * ratio + j;
            slot += ratio;
        }
    }
    const int tail_begin = nb * ratio;
    for (int t = tail_begin + threadIdx.x; t < visible; t += blockDim.x) {
        out[budget * ratio + (t - tail_begin)] = t;
    }
    if (threadIdx.x == 0) counts[column] = budget * ratio + (visible - tail_begin);
}

// Tensor-core sparse attention, transposed formulation. One CTA per (column, KV head, split)
// with kSparseWarps independent warps. Each warp walks 16-token chunks of the selected set with
// its own online-softmax state and combines with its sibling warps once at the end.
//
// The group's query heads (at most 8) are the N operand, so no tensor-core lane is spent on
// padded rows:  S^T[16 tokens x 8 heads] = K[16 x 256] Q^T  (BF16 MMA, K rows loaded straight
// from the paged cache into A fragments; the k axis is permuted identically in Q^T, which is
// free because the sum over d is order independent) and
//               O^T[256 d x 8 heads]    += V^T[256 x 16 tokens] P^T[16 x 8]  (FP16 MMA).
// O^T lives in registers across the whole walk. Row r of O^T tile mt is d = 32 (r & 7) + 2 mt +
// (r >> 3), so the 32 values of d a lane needs of a token are contiguous in its V row and the V^T
// fragments are assembled in registers from rows the lane loads itself: the CTA stages no K or V
// in shared memory (14 KB static, which leaves the SM its L1). Every (d, head) accumulator is the
// FP32 sum of the same products in the same order whichever lane holds it.
constexpr int kSparseWarps   = 4;
constexpr int kSparseThreads = kSparseWarps * 32;
constexpr int kChunk         = 16;
constexpr int kMaxGroup8     = 8;
constexpr int kPLd           = kChunk + 8;        // halves

struct SparseShared {
    __nv_bfloat16 q[kMaxGroup8][kAttnHeadDim + 8];
    float acc[kMaxGroup8][kAttnHeadDim];
    __half p[kSparseWarps][kMaxGroup8][kPLd];
    float ml[kSparseWarps][2][kMaxGroup8]; // [0] running max, [1] thread-reduced running sum
};

__device__ __forceinline__ unsigned pack_bf16x2(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const unsigned*>(&v);
}

// Hot-cache token slots carry this flag; a cache slot index never reaches it.
constexpr int kHotSlotBit = 1 << 30;
constexpr int kHotBlock   = 4;  // tokens per hot-cache block
constexpr int kHotBlocksPerPage = kPage / kHotBlock;

// Two E4M3 codes (low byte first) times their FP16 row scales, rounded to FP16. A code is exact
// in FP16, so the FP16 product is the correctly rounded exact product: the same value as the
// FP32 product (exact, 4 x 11 significant bits) rounded to FP16.
__device__ __forceinline__ unsigned fp8x2_scaled_half2(unsigned codes, __half2 scales) {
    __nv_fp8x2_e4m3 pair;
    pair.__x          = static_cast<unsigned short>(codes);
    const __half2 out = __hmul2(static_cast<__half2>(pair), scales);
    return *reinterpret_cast<const unsigned*>(&out);
}

// Hot = true (FP8 only): a selected token whose 4-token block is resident in the Device block
// cache (hot_slot_of, indexed by physical block = page * 16 + block-in-page) is read from the
// cache planes, any other token from the paged planes; the bytes are identical, so the result is
// bit-identical to Hot = false.
template <bool Fp8, bool Hot>
__global__ void __launch_bounds__(kSparseThreads, 2)
    sparse_attention_kernel(const __nv_bfloat16* __restrict__ q,
                                const std::int32_t* __restrict__ selected,
                                const std::int32_t* __restrict__ counts,
                                const std::int32_t* __restrict__ rows,
                                const std::int32_t* __restrict__ block_tables, int logical_pages,
                                const void* __restrict__ k_pages, const void* __restrict__ v_pages,
                                const __half* __restrict__ k_scales,
                                const __half* __restrict__ v_scales, int kv_heads, int q_heads,
                                int width, int max_selected, float scale, int splits,
                                int max_tiles, int columns_total, float* __restrict__ partial_o,
                                float* __restrict__ partial_ml, __nv_bfloat16* __restrict__ out,
                                const std::int32_t* __restrict__ hot_slot_of,
                                const void* __restrict__ hot_k, const void* __restrict__ hot_v,
                                const __half* __restrict__ hot_ks,
                                const __half* __restrict__ hot_vs) {
    constexpr int D = kAttnHeadDim;
    __shared__ __align__(16) SparseShared sh;
    const int column = blockIdx.x;
    const int kvh    = blockIdx.y;
    const int split  = blockIdx.z; // token range split of the selected set (decode parallelism)
    const int group  = q_heads / kv_heads;
    const int tid    = threadIdx.x;
    const int warp   = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, lid = lane & 3;
    const int row   = rows[column / width];
    const int count = counts[column];
    const std::int32_t* sel = selected + static_cast<std::int64_t>(column) * max_selected;

    // Query rows (FP8 K is Hadamard-prepared, so the same transform applies to q).
    for (int h = warp; h < kMaxGroup8; h += kSparseWarps) {
        float values[8];
        for (int r = 0; r < 8; ++r) {
            values[r] = h < group ? __bfloat162float(q[(static_cast<std::int64_t>(column) * q_heads +
                                                        kvh * group + h) * D + lane + 32 * r])
                                  : 0.0f;
        }
        if constexpr (Fp8) {
            if (h < group) normalized_hadamard_d256_inplace(values, lane);
        }
        for (int r = 0; r < 8; ++r) sh.q[h][lane + 32 * r] = __float2bfloat16_rn(values[r]);
    }
    __syncthreads();

    const int tiles_total = (count + kAttnTile - 1) / kAttnTile;
    const int tiles_per   = (max_tiles + splits - 1) / splits;
    const int tile_begin  = split * tiles_per;
    const int tile_end    = min(tiles_total, tile_begin + tiles_per);
    const int tok_lo      = tile_begin * kAttnTile;
    const int tok_hi      = min(count, tile_end * kAttnTile);

    float o[16][4];
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float m[2]    = {-INFINITY, -INFINITY}; // heads 2 lid, 2 lid + 1
    float lsum[2] = {0.0f, 0.0f};           // per-thread partial, reduced once at the end

    auto slot_of = [&](int index) -> int {
        if (index >= tok_hi) return -1;
        const std::int64_t pos = sel[index];
        const std::int32_t page =
            block_tables[static_cast<std::int64_t>(row) * logical_pages + pos / kPage];
        if constexpr (Hot) {
            const std::int32_t cached =
                hot_slot_of[static_cast<std::int64_t>(page) * kHotBlocksPerPage +
                            (pos % kPage) / kHotBlock];
            if (cached >= 0) {
                return ((cached * kv_heads + kvh) * kHotBlock + (pos % kHotBlock)) | kHotSlotBit;
            }
        }
        return static_cast<int>((static_cast<std::int64_t>(page) * kv_heads + kvh) * kPage +
                                pos % kPage);
    };
    // Base pointers of one slot's K/V rows and scales (cache planes or paged planes).
    auto fp8_row = [&](const void* paged, const void* hot, int slot) -> const __nv_fp8_e4m3* {
        if constexpr (Hot) {
            if (slot & kHotSlotBit) {
                return static_cast<const __nv_fp8_e4m3*>(hot) +
                       static_cast<std::int64_t>(slot & ~kHotSlotBit) * D;
            }
        }
        return static_cast<const __nv_fp8_e4m3*>(paged) + static_cast<std::int64_t>(slot) * D;
    };
    auto scale_of = [&](const __half* paged, const __half* hot, int slot) -> float {
        if constexpr (Hot) {
            if (slot & kHotSlotBit) { return __half2float(hot[slot & ~kHotSlotBit]); }
        }
        return __half2float(paged[slot]);
    };

    const int vtok[4] = {2 * lid, 2 * lid + 1, 2 * lid + 8, 2 * lid + 9};
    constexpr int step = kSparseWarps * kChunk;
    // Lane l resolves token base + (l & 15); K rows are tokens g and g + 8, the V^T fragments
    // need tokens 2 lid, 2 lid + 1, 2 lid + 8 and 2 lid + 9.
    auto resolve = [&](int slot_mine, int& slot_a, int& slot_b, int* vslot) {
        slot_a = __shfl_sync(0xffffffffu, slot_mine, g);
        slot_b = __shfl_sync(0xffffffffu, slot_mine, g + 8);
#pragma unroll
        for (int t = 0; t < 4; ++t) vslot[t] = __shfl_sync(0xffffffffu, slot_mine, vtok[t]);
    };
    // Codes of QK step b of a K row, and one 16-code half of the lane's 32 V codes of a token.
    auto k_codes = [&](int slot, int b) -> uint2 {
        if (slot < 0) return make_uint2(0, 0);
        return *reinterpret_cast<const uint2*>(fp8_row(k_pages, hot_k, slot) + 32 * b + 8 * lid);
    };
    auto v_codes = [&](int slot, int half) -> uint4 {
        if (slot < 0) return make_uint4(0, 0, 0, 0);
        return *reinterpret_cast<const uint4*>(fp8_row(v_pages, hot_v, slot) + 32 * g + 16 * half);
    };
    auto word = [](uint4 v, int i) -> unsigned { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; };

    // S^T: c0 (token g, head 2 lid), c1 (g, 2 lid + 1), c2 (g + 8, 2 lid), c3 (g + 8, 2 lid + 1).
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    auto qk_fp8 = [&](int b, uint2 ra, uint2 rb, float ks_a, float ks_b) {
        const auto* ba = reinterpret_cast<const __nv_fp8_e4m3*>(&ra);
        const auto* bb = reinterpret_cast<const __nv_fp8_e4m3*>(&rb);
        unsigned wa[4], wb[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            wa[j] = pack_bf16x2(static_cast<float>(ba[2 * j]) * ks_a,
                                static_cast<float>(ba[2 * j + 1]) * ks_a);
            wb[j] = pack_bf16x2(static_cast<float>(bb[2 * j]) * ks_b,
                                static_cast<float>(bb[2 * j + 1]) * ks_b);
        }
        const uint2 q0 = *reinterpret_cast<const uint2*>(&sh.q[g][32 * b + 8 * lid]);
        const uint2 q1 = *reinterpret_cast<const uint2*>(&sh.q[g][32 * b + 8 * lid + 4]);
        mma_bf16(s0, s1, s2, s3, wa[0], wb[0], wa[1], wb[1], q0.x, q0.y);
        mma_bf16(s0, s1, s2, s3, wa[2], wb[2], wa[3], wb[3], q1.x, q1.y);
    };

    // Online softmax of the chunk and the B fragments of P^T.
    unsigned pf0 = 0, pf1 = 0;
    auto softmax = [&](int base) {
        const bool valid_a = base + g < tok_hi;
        const bool valid_b = base + g + 8 < tok_hi;
        const float a0 = valid_a ? s0 * scale : -INFINITY;
        const float a1 = valid_a ? s1 * scale : -INFINITY;
        const float b0 = valid_b ? s2 * scale : -INFINITY;
        const float b1 = valid_b ? s3 * scale : -INFINITY;
        float cmax0    = fmaxf(a0, b0);
        float cmax1    = fmaxf(a1, b1);
#pragma unroll
        for (int mask = 4; mask <= 16; mask <<= 1) {
            cmax0 = fmaxf(cmax0, __shfl_xor_sync(0xffffffffu, cmax0, mask));
            cmax1 = fmaxf(cmax1, __shfl_xor_sync(0xffffffffu, cmax1, mask));
        }
        const float mn0 = fmaxf(m[0], cmax0), mn1 = fmaxf(m[1], cmax1);
        const float mu0 = mn0 == -INFINITY ? 0.0f : mn0;
        const float mu1 = mn1 == -INFINITY ? 0.0f : mn1;
        const float al0 = __expf(m[0] - mu0), al1 = __expf(m[1] - mu1);
        const float pa0 = __expf(a0 - mu0), pa1 = __expf(a1 - mu1);
        const float pb0 = __expf(b0 - mu0), pb1 = __expf(b1 - mu1);
        lsum[0] = lsum[0] * al0 + pa0 + pb0;
        lsum[1] = lsum[1] * al1 + pa1 + pb1;
        m[0]    = mn0;
        m[1]    = mn1;
        // A chunk that raises no running maximum of the warp has alpha == 1 in every lane.
        if (__any_sync(0xffffffffu, (al0 != 1.0f) | (al1 != 1.0f))) {
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                o[i][0] *= al0;
                o[i][2] *= al0;
                o[i][1] *= al1;
                o[i][3] *= al1;
            }
        }
        // P^T transposition through shared memory: p[head][token].
        sh.p[warp][2 * lid][g]         = __float2half_rn(pa0);
        sh.p[warp][2 * lid][g + 8]     = __float2half_rn(pb0);
        sh.p[warp][2 * lid + 1][g]     = __float2half_rn(pa1);
        sh.p[warp][2 * lid + 1][g + 8] = __float2half_rn(pb1);
        __syncwarp();
        pf0 = *reinterpret_cast<const unsigned*>(&sh.p[warp][g][2 * lid]);
        pf1 = *reinterpret_cast<const unsigned*>(&sh.p[warp][g][2 * lid + 8]);
    };

    // O^T tile mt: row g is d = 32 g + 2 mt, row g + 8 is d = 32 g + 2 mt + 1. The four words hold
    // codes 4 (mt >> 1) .. + 3 of the lane's 32 of tokens vtok[0..3].
    auto pv_fp8 = [&](int mt, unsigned w0, unsigned w1, unsigned w2, unsigned w3, __half2 vs01,
                      __half2 vs23) {
        const unsigned pick = (mt & 1) ? 0x7362u : 0x5140u;
        const unsigned lo   = __byte_perm(w0, w1, pick);
        const unsigned hi   = __byte_perm(w2, w3, pick);
        mma_f16(o[mt][0], o[mt][1], o[mt][2], o[mt][3], fp8x2_scaled_half2(lo, vs01),
                fp8x2_scaled_half2(lo >> 16, vs01), fp8x2_scaled_half2(hi, vs23),
                fp8x2_scaled_half2(hi >> 16, vs23), pf0, pf1);
    };

    if constexpr (Fp8) {
        // Two-deep load pipeline over the halves of the chunk (K steps 0-3, K steps 4-7, V tiles
        // 0-7, V tiles 8-15): every half is requested while the half before it is consumed, and a
        // lane holds two halves (32 registers) at a time.
        int slot_a, slot_b, vslot[4];
        resolve(slot_of(tok_lo + warp * kChunk + (lane & 15)), slot_a, slot_b, vslot);
        uint2 ka[4], kb[4];
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            ka[b] = k_codes(slot_a, b);
            kb[b] = k_codes(slot_b, b);
        }
        float ks_a = slot_a >= 0 ? scale_of(k_scales, hot_ks, slot_a) : 0.0f;
        float ks_b = slot_b >= 0 ? scale_of(k_scales, hot_ks, slot_b) : 0.0f;
        for (int base = tok_lo + warp * kChunk; base < tok_hi; base += step) {
            __syncwarp(); // previous chunk's P reads are complete
            uint2 ka_hi[4], kb_hi[4];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                ka_hi[b] = k_codes(slot_a, 4 + b);
                kb_hi[b] = k_codes(slot_b, 4 + b);
            }
            s0 = s1 = s2 = s3 = 0.0f;
#pragma unroll
            for (int b = 0; b < 4; ++b) qk_fp8(b, ka[b], kb[b], ks_a, ks_b);
            uint4 v_lo[4];
            float vscale[4];
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                v_lo[t]   = v_codes(vslot[t], 0);
                vscale[t] = vslot[t] >= 0 ? scale_of(v_scales, hot_vs, vslot[t]) : 0.0f;
            }
#pragma unroll
            for (int b = 0; b < 4; ++b) qk_fp8(4 + b, ka_hi[b], kb_hi[b], ks_a, ks_b);
            softmax(base);
            uint4 v_hi[4];
#pragma unroll
            for (int t = 0; t < 4; ++t) v_hi[t] = v_codes(vslot[t], 1);
            const int slot_next = slot_of(base + step + (lane & 15));
            const __half2 vs01  = __floats2half2_rn(vscale[0], vscale[1]);
            const __half2 vs23  = __floats2half2_rn(vscale[2], vscale[3]);
#pragma unroll
            for (int mt = 0; mt < 8; ++mt) {
                pv_fp8(mt, word(v_lo[0], mt >> 1), word(v_lo[1], mt >> 1), word(v_lo[2], mt >> 1),
                       word(v_lo[3], mt >> 1), vs01, vs23);
            }
            resolve(slot_next, slot_a, slot_b, vslot);
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                ka[b] = k_codes(slot_a, b);
                kb[b] = k_codes(slot_b, b);
            }
            ks_a = slot_a >= 0 ? scale_of(k_scales, hot_ks, slot_a) : 0.0f;
            ks_b = slot_b >= 0 ? scale_of(k_scales, hot_ks, slot_b) : 0.0f;
#pragma unroll
            for (int mt = 8; mt < 16; ++mt) {
                pv_fp8(mt, word(v_hi[0], (mt - 8) >> 1), word(v_hi[1], (mt - 8) >> 1),
                       word(v_hi[2], (mt - 8) >> 1), word(v_hi[3], (mt - 8) >> 1), vs01, vs23);
            }
        }
    } else {
        for (int base = tok_lo + warp * kChunk; base < tok_hi; base += step) {
            __syncwarp(); // previous chunk's P reads are complete
            int slot_a, slot_b, vslot[4];
            resolve(slot_of(base + (lane & 15)), slot_a, slot_b, vslot);
            s0 = s1 = s2 = s3 = 0.0f;
            {
                uint4 ka[8], kb[8];
#pragma unroll
                for (int b = 0; b < 8; ++b) {
                    ka[b] = slot_a >= 0 ? *reinterpret_cast<const uint4*>(
                                              static_cast<const __nv_bfloat16*>(k_pages) +
                                              static_cast<std::int64_t>(slot_a) * D + 32 * b + 8 * lid)
                                        : make_uint4(0, 0, 0, 0);
                    kb[b] = slot_b >= 0 ? *reinterpret_cast<const uint4*>(
                                              static_cast<const __nv_bfloat16*>(k_pages) +
                                              static_cast<std::int64_t>(slot_b) * D + 32 * b + 8 * lid)
                                        : make_uint4(0, 0, 0, 0);
                }
                // The lane's 32 FP16 values of each token: word mt holds d = 32 g + 2 mt, + 1.
                uint4 vraw[4][4];
#pragma unroll
                for (int t = 0; t < 4; ++t) {
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        vraw[t][w] = vslot[t] >= 0
                                         ? *reinterpret_cast<const uint4*>(
                                               static_cast<const __half*>(v_pages) +
                                               static_cast<std::int64_t>(vslot[t]) * D + 32 * g + 8 * w)
                                         : make_uint4(0, 0, 0, 0);
                    }
                }
#pragma unroll
                for (int b = 0; b < 8; ++b) {
                    const uint2 q0 = *reinterpret_cast<const uint2*>(&sh.q[g][32 * b + 8 * lid]);
                    const uint2 q1 = *reinterpret_cast<const uint2*>(&sh.q[g][32 * b + 8 * lid + 4]);
                    mma_bf16(s0, s1, s2, s3, ka[b].x, kb[b].x, ka[b].y, kb[b].y, q0.x, q0.y);
                    mma_bf16(s0, s1, s2, s3, ka[b].z, kb[b].z, ka[b].w, kb[b].w, q1.x, q1.y);
                }
                softmax(base);
#pragma unroll
                for (int mt = 0; mt < 16; ++mt) {
                    const unsigned w0 = word(vraw[0][mt >> 2], mt & 3);
                    const unsigned w1 = word(vraw[1][mt >> 2], mt & 3);
                    const unsigned w2 = word(vraw[2][mt >> 2], mt & 3);
                    const unsigned w3 = word(vraw[3][mt >> 2], mt & 3);
                    mma_f16(o[mt][0], o[mt][1], o[mt][2], o[mt][3], (w0 & 0xffffu) | (w1 << 16),
                            (w0 >> 16) | (w1 & 0xffff0000u), (w2 & 0xffffu) | (w3 << 16),
                            (w2 >> 16) | (w3 & 0xffff0000u), pf0, pf1);
                }
            }
        }
    }

    // Combine the warps. Thread-partial sums reduce over the lanes that share a head pair.
#pragma unroll
    for (int mask = 4; mask <= 16; mask <<= 1) {
        lsum[0] += __shfl_xor_sync(0xffffffffu, lsum[0], mask);
        lsum[1] += __shfl_xor_sync(0xffffffffu, lsum[1], mask);
    }
    if (g == 0) {
        sh.ml[warp][0][2 * lid]     = m[0];
        sh.ml[warp][0][2 * lid + 1] = m[1];
        sh.ml[warp][1][2 * lid]     = lsum[0];
        sh.ml[warp][1][2 * lid + 1] = lsum[1];
    }
    __syncthreads();
    // acc[h][d] = sum over the warps, in warp order, of exp(m_w - max) o_w: one warp at a time.
    float big0 = -INFINITY, big1 = -INFINITY;
#pragma unroll
    for (int w = 0; w < kSparseWarps; ++w) {
        big0 = fmaxf(big0, sh.ml[w][0][2 * lid]);
        big1 = fmaxf(big1, sh.ml[w][0][2 * lid + 1]);
    }
    const bool use0 = m[0] != -INFINITY, use1 = m[1] != -INFINITY;
    const float f0 = use0 ? __expf(m[0] - big0) : 0.0f;
    const float f1 = use1 ? __expf(m[1] - big1) : 0.0f;
#pragma unroll
    for (int w = 0; w < kSparseWarps; ++w) {
        if (warp == w) {
#pragma unroll
            for (int mt = 0; mt < 16; ++mt) {
                float* a0 = &sh.acc[2 * lid][32 * g + 2 * mt];
                float* a1 = &sh.acc[2 * lid + 1][32 * g + 2 * mt];
                const float p00 = w == 0 ? 0.0f : a0[0], p01 = w == 0 ? 0.0f : a0[1];
                const float p10 = w == 0 ? 0.0f : a1[0], p11 = w == 0 ? 0.0f : a1[1];
                a0[0] = use0 ? p00 + f0 * o[mt][0] : p00;
                a0[1] = use0 ? p01 + f0 * o[mt][2] : p01;
                a1[0] = use1 ? p10 + f1 * o[mt][1] : p10;
                a1[1] = use1 ? p11 + f1 * o[mt][3] : p11;
            }
        }
        __syncthreads();
    }
    const std::int64_t head_base = static_cast<std::int64_t>(split) * columns_total * q_heads;
    for (int i = tid; i < group * D; i += kSparseThreads) {
        const int h = i / D, d = i % D;
        float big = -INFINITY;
#pragma unroll
        for (int w = 0; w < kSparseWarps; ++w) big = fmaxf(big, sh.ml[w][0][h]);
        const float num = sh.acc[h][d];
        float den       = 0.0f;
        if (big != -INFINITY) {
#pragma unroll
            for (int w = 0; w < kSparseWarps; ++w) {
                const float mw = sh.ml[w][0][h];
                if (mw == -INFINITY) continue;
                const float f = __expf(mw - big);
                den += f * sh.ml[w][1][h];
            }
        }
        if (splits == 1) {
            out[(static_cast<std::int64_t>(column) * q_heads + kvh * group + h) * D + d] =
                __float2bfloat16_rn(den > 0.0f ? num / den : 0.0f);
            continue;
        }
        const std::int64_t idx = (head_base + static_cast<std::int64_t>(column) * q_heads) +
                                 kvh * group + h;
        partial_o[idx * D + d] = num;
        if (d == 0) {
            partial_ml[idx * 2]     = big;
            partial_ml[idx * 2 + 1] = den;
        }
    }
}

// One CTA per (column, query head): log-sum-exp merge of the split partials.
__global__ void __launch_bounds__(kAttnHeadDim)
    sparse_merge_kernel(const float* __restrict__ partial_o, const float* __restrict__ partial_ml,
                        int splits, int heads_total, __nv_bfloat16* __restrict__ out) {
    const int idx = blockIdx.x; // column * q_heads + head
    const int d   = threadIdx.x;
    float m       = -INFINITY;
    for (int s = 0; s < splits; ++s) m = fmaxf(m, partial_ml[(static_cast<std::int64_t>(s) * heads_total + idx) * 2]);
    float denominator = 0.0f, numerator = 0.0f;
    for (int s = 0; s < splits; ++s) {
        const std::int64_t at = static_cast<std::int64_t>(s) * heads_total + idx;
        const float ms        = partial_ml[at * 2];
        if (ms == -INFINITY) continue;
        const float w = __expf(ms - m);
        denominator += partial_ml[at * 2 + 1] * w;
        numerator += partial_o[at * kAttnHeadDim + d] * w;
    }
    out[static_cast<std::int64_t>(idx) * kAttnHeadDim + d] = __float2bfloat16_rn(numerator / denominator);
}

// Token-range splits of the selected set per (column, KV head). Decode has few CTAs otherwise
// (one column x Hkv), so the splits fill the GPU; wide prefill chunks already do and run unsplit.
constexpr int kMaxSplits = 33; // ceil((2048 + 3) / kAttnTile) / 2 tiles per split

int sparse_splits(int columns, int kv_heads) {
    return std::clamp((256 + columns * kv_heads - 1) / (columns * kv_heads), 1, kMaxSplits);
}

// Workspace of select: the FP32 score row of every column.
std::size_t select_scores_bytes(std::int32_t ratio, std::int32_t columns, std::int32_t max_visible) {
    const std::int64_t nb_cap = std::max<std::int32_t>(1, max_visible / ratio);
    return (static_cast<std::size_t>(nb_cap) * columns * sizeof(float) + 255) / 256 * 256;
}


// ---------------------------------------------------------------------------------------------
// Device block cache of a host-resident Main KV (see QsaHotCacheLayer in ops/qsa.h).
//
// A step runs qsa_hot_invalidate (before the K/V write), then after select hot_mark_kernel
// (hit/miss per selected block; misses are de-duplicated through `marker` and listed) and
// hot_fetch_kernel (claims a slot per miss, copies the block from the paged host planes, publishes
// it). Slots are claimed with a CAS on their stamp, so a slot used by this step (hit or already
// claimed) is never replaced; a miss that finds no free slot is left uncached and attention reads
// it from the paged planes. Replacement is a ring over the slots (FIFO among unprotected slots).
// ---------------------------------------------------------------------------------------------
constexpr int kHotCtrlStep   = 0;
constexpr int kHotCtrlMisses = 1;
constexpr int kHotCtrlHand   = 2;
constexpr int kHotCtrlDone   = 3;
constexpr int kHotFetchCtas  = 256;
constexpr int kHotFetchThreads = 128;
constexpr int kHotMarkThreads  = 256;

struct HotStats {
    unsigned long long selected, hits, fetched, dropped;
};

__device__ __forceinline__ HotStats* hot_stats(std::int32_t* control) {
    return reinterpret_cast<HotStats*>(control + 8);
}

__global__ void hot_invalidate_kernel(const std::int32_t* __restrict__ positions,
                                      const std::int32_t* __restrict__ valid,
                                      const std::int32_t* __restrict__ rows,
                                      const std::int32_t* __restrict__ block_tables,
                                      int logical_pages, int width, int tokens,
                                      std::int32_t* __restrict__ slot_of,
                                      std::int32_t* __restrict__ block_of,
                                      std::int32_t* __restrict__ stamp) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= tokens) return;
    const int seq = t / width, w = t % width;
    if (valid != nullptr && w >= valid[seq]) return;
    const int pos = positions[t];
    if (pos < 0) return;
    const std::int32_t page =
        block_tables[static_cast<std::int64_t>(rows[seq]) * logical_pages + pos / kPage];
    if (page < 0) return;
    const std::int64_t pb = static_cast<std::int64_t>(page) * kHotBlocksPerPage +
                            (pos % kPage) / kHotBlock;
    const std::int32_t s = slot_of[pb];
    if (s >= 0) {
        slot_of[pb]  = -1;
        block_of[s]  = -1;
        stamp[s]     = 0;
    }
}

__global__ void __launch_bounds__(kHotMarkThreads)
    hot_mark_kernel(const std::int32_t* __restrict__ selected,
                    const std::int32_t* __restrict__ counts, const std::int32_t* __restrict__ rows,
                    const std::int32_t* __restrict__ block_tables, int logical_pages, int width,
                    int max_selected, const std::int32_t* __restrict__ slot_of,
                    std::int32_t* __restrict__ stamp, std::int32_t* __restrict__ marker,
                    std::int32_t* __restrict__ misses, int capacity,
                    std::int32_t* __restrict__ control) {
    const int column = blockIdx.y;
    const int count  = counts[column];
    const int step   = control[kHotCtrlStep] + 1;
    const int row    = rows[column / width];
    const std::int32_t* sel = selected + static_cast<std::int64_t>(column) * max_selected;
    unsigned long long refs = 0, hits = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        const int token = sel[i];
        if (i > 0 && (sel[i - 1] / kHotBlock) == token / kHotBlock) continue;
        const std::int32_t page =
            block_tables[static_cast<std::int64_t>(row) * logical_pages + token / kPage];
        const std::int64_t pb = static_cast<std::int64_t>(page) * kHotBlocksPerPage +
                                (token % kPage) / kHotBlock;
        ++refs;
        const std::int32_t s = slot_of[pb];
        if (s >= 0) {
            ++hits;
            stamp[s] = step;
        } else if (atomicExch(&marker[pb], step) != step) {
            const int index = atomicAdd(&control[kHotCtrlMisses], 1);
            if (index < capacity) misses[index] = static_cast<std::int32_t>(pb);
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        refs += __shfl_xor_sync(0xffffffffu, refs, offset);
        hits += __shfl_xor_sync(0xffffffffu, hits, offset);
    }
    if ((threadIdx.x & 31) == 0 && refs != 0) {
        HotStats* stats = hot_stats(control);
        atomicAdd(&stats->selected, refs);
        atomicAdd(&stats->hits, hits);
    }
}

__global__ void __launch_bounds__(kHotFetchThreads)
    hot_fetch_kernel(const std::int32_t* __restrict__ misses, int capacity, int slots, int heads,
                     const std::uint8_t* __restrict__ host_k,
                     const std::uint8_t* __restrict__ host_v,
                     const __half* __restrict__ host_ks, const __half* __restrict__ host_vs,
                     std::uint8_t* __restrict__ hot_k, std::uint8_t* __restrict__ hot_v,
                     __half* __restrict__ hot_ks, __half* __restrict__ hot_vs,
                     std::int32_t* __restrict__ slot_of, std::int32_t* __restrict__ block_of,
                     std::int32_t* __restrict__ stamp, std::int32_t* __restrict__ control) {
    constexpr int D = kAttnHeadDim;
    __shared__ int chosen;
    const int step = control[kHotCtrlStep] + 1;
    const int total = control[kHotCtrlMisses];
    const int count = min(total, capacity);
    for (int m = blockIdx.x; m < count; m += gridDim.x) {
        const std::int64_t pb = misses[m];
        if (threadIdx.x == 0) {
            int claimed = -1;
            for (int tries = 0; tries < slots; ++tries) {
                const unsigned hand = atomicAdd(reinterpret_cast<unsigned*>(&control[kHotCtrlHand]), 1u);
                const int s         = static_cast<int>(hand % static_cast<unsigned>(slots));
                const int old       = *reinterpret_cast<volatile std::int32_t*>(&stamp[s]);
                if (old != step && atomicCAS(&stamp[s], old, step) == old) {
                    claimed = s;
                    break;
                }
            }
            chosen = claimed;
            if (claimed >= 0) {
                const int old_block = block_of[claimed];
                if (old_block >= 0) slot_of[old_block] = -1;
            } else {
                atomicAdd(&hot_stats(control)->dropped, 1ULL);
            }
        }
        __syncthreads();
        const int s = chosen;
        if (s >= 0) {
            const std::int64_t page = pb / kHotBlocksPerPage, in_page = pb % kHotBlocksPerPage;
            // K and V rows of the block's 4 tokens are contiguous per head: 1024 B each.
            for (int i = threadIdx.x; i < heads * 128; i += kHotFetchThreads) {
                const int h = i / 128, j = i % 128, plane = j / 64, part = j % 64;
                const std::uint8_t* src = (plane == 0 ? host_k : host_v) +
                    ((page * heads + h) * kPage + in_page * kHotBlock) * D + part * 16;
                std::uint8_t* dst = (plane == 0 ? hot_k : hot_v) +
                    (static_cast<std::int64_t>(s) * heads + h) * kHotBlock * D + part * 16;
                *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
            }
            for (int i = threadIdx.x; i < heads * 2; i += kHotFetchThreads) {
                const int h = i / 2, plane = i % 2;
                const __half* src = (plane == 0 ? host_ks : host_vs) +
                                    (page * heads + h) * kPage + in_page * kHotBlock;
                __half* dst = (plane == 0 ? hot_ks : hot_vs) +
                              (static_cast<std::int64_t>(s) * heads + h) * kHotBlock;
                *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(src);
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                slot_of[pb] = s;
                block_of[s] = static_cast<std::int32_t>(pb);
                atomicAdd(&hot_stats(control)->fetched, 1ULL);
            }
        }
        __syncthreads(); // `chosen` is reused by the next miss
    }
    __threadfence();
    if (threadIdx.x == 0) {
        if (atomicAdd(&control[kHotCtrlDone], 1) == static_cast<int>(gridDim.x) - 1) {
            if (total > capacity) {
                atomicAdd(&hot_stats(control)->dropped,
                          static_cast<unsigned long long>(total - capacity));
            }
            control[kHotCtrlMisses] = 0;
            control[kHotCtrlDone]   = 0;
            control[kHotCtrlStep]   = step; // the next call uses step + 1
            __threadfence();
        }
    }
}

} // namespace

void qsa_prepare_query_launch(const Tensor& q, const Tensor& weight, const Tensor& positions,
                              std::int32_t rotary_dim, float theta, float eps, Tensor& out,
                              cudaStream_t stream) {
    const int di = q.ne[0], heads = q.ne[1];
    const int vectors = static_cast<int>(q.numel() / di);
    const int axes    = positions.numel() == vectors / heads ? 1 : 3;
    prepare_query_kernel<<<(vectors + 7) / 8, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q.data), static_cast<const __nv_bfloat16*>(weight.data),
        static_cast<const std::int32_t*>(positions.data), axes, di, heads, vectors, rotary_dim,
        theta, eps, static_cast<__nv_bfloat16*>(out.data));
    CUDA_CHECK(cudaGetLastError());
}

void qsa_index_append_launch(const Tensor& keys, const Tensor& positions,
                             const Tensor& valid_columns, const Tensor& rows,
                             const Tensor& index_pages, const Tensor& pooled_pages,
                             const Tensor& block_tables, const Tensor& key_norm,
                             std::int32_t ratio, std::int32_t rotary_dim, float theta, float eps,
                             const Tensor& rope_positions, const Tensor& position_pages,
                             cudaStream_t stream) {
    const int di = keys.ne[0], width = keys.ne[1], sequences = keys.ne[2];
    const int tokens = width * sequences;
    const int axes   = rope_positions.data == nullptr || rope_positions.numel() == tokens ? 1 : 3;
    const auto* pos  = static_cast<const std::int32_t*>(positions.data);
    const auto* valid = static_cast<const std::int32_t*>(valid_columns.data);
    const auto* rw   = static_cast<const std::int32_t*>(rows.data);
    const auto* bt   = static_cast<const std::int32_t*>(block_tables.data);
    index_append_kernel<<<tokens, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(keys.data), pos, valid, rw, bt, block_tables.ne[0], di,
        width, static_cast<__nv_bfloat16*>(index_pages.data),
        static_cast<const std::int32_t*>(rope_positions.data), axes, tokens,
        static_cast<std::int32_t*>(position_pages.data));
    CUDA_CHECK(cudaGetLastError());
    pool_update_kernel<<<(tokens + 7) / 8, 256, 0, stream>>>(
        pos, valid, rw, bt, block_tables.ne[0], width, tokens,
        static_cast<const __nv_bfloat16*>(index_pages.data),
        static_cast<__nv_bfloat16*>(pooled_pages.data),
        static_cast<const __nv_bfloat16*>(key_norm.data), di, ratio, rotary_dim, theta, eps,
        static_cast<const std::int32_t*>(position_pages.data));
    CUDA_CHECK(cudaGetLastError());
}

std::size_t qsa_select_workspace_launch_bytes(std::int32_t ratio, std::int32_t columns,
                                              std::int32_t max_visible) {
    return select_scores_bytes(ratio, columns, max_visible);
}

void qsa_select_launch(const Tensor& query, const Tensor& positions, const Tensor& rows,
                       const Tensor& pooled_pages, const Tensor& block_tables, std::int32_t ratio,
                       std::int32_t budget, std::int32_t max_visible, void* workspace,
                       Tensor& selected, Tensor& counts, cudaStream_t stream) {
    const int di = query.ne[0], heads = query.ne[1], width = query.ne[2], sequences = query.ne[3];
    const int nb_cap        = std::max(1, max_visible / ratio);
    auto* scores            = static_cast<float*>(workspace);
    const auto* pos         = static_cast<const std::int32_t*>(positions.data);
    // Narrow calls (decode, verify) spread the key walk of one or two column tiles over all warps;
    // wide calls give every warp its own columns. Few CTAs walk several consecutive key tiles.
    const int cols_per_mtile = 16 / heads;
    const int mtiles         = width <= cols_per_mtile ? 1 : 2;
    int warps_m              = 1;
    while (warps_m < kScoreWarps && warps_m * mtiles * cols_per_mtile < width) warps_m *= 2;
    const int columns_per_cta = warps_m * mtiles * cols_per_mtile;
    const int column_tiles    = (width + columns_per_cta - 1) / columns_per_cta;
    const int tiles_total     = (nb_cap + kScoreTileBlocks - 1) / kScoreTileBlocks;
    const int tiles_per_cta   = std::clamp(tiles_total * column_tiles * sequences / 512, 1, 8);
    const dim3 grid((tiles_total + tiles_per_cta - 1) / tiles_per_cta, column_tiles, sequences);
    const auto launch_score = [&](auto kernel) {
        kernel<<<grid, kScoreThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(query.data),
            static_cast<const __nv_bfloat16*>(pooled_pages.data), pos,
            static_cast<const std::int32_t*>(rows.data),
            static_cast<const std::int32_t*>(block_tables.data), block_tables.ne[0], di, ratio,
            width, nb_cap, warps_m, tiles_per_cta, 1.0f / std::sqrt(static_cast<float>(di)), scores);
    };
    if (heads == 4) {
        mtiles == 1 ? launch_score(score_kernel<4, 1>) : launch_score(score_kernel<4, 2>);
    } else if (heads == 2) {
        mtiles == 1 ? launch_score(score_kernel<2, 1>) : launch_score(score_kernel<2, 2>);
    } else {
        mtiles == 1 ? launch_score(score_kernel<1, 1>) : launch_score(score_kernel<1, 2>);
    }
    CUDA_CHECK(cudaGetLastError());
    select_kernel<<<width * sequences, kSelectThreads, 0, stream>>>(
        scores, pos, ratio, budget, nb_cap, selected.ne[0],
        static_cast<std::int32_t*>(selected.data), static_cast<std::int32_t*>(counts.data));
    CUDA_CHECK(cudaGetLastError());
}

std::size_t qsa_sparse_attention_workspace_launch_bytes(std::int32_t q_heads, std::int32_t kv_heads,
                                                        std::int32_t columns) {
    const int splits = sparse_splits(columns, kv_heads);
    if (splits == 1) return 0;
    const auto align = [](std::size_t n) { return (n + 255) / 256 * 256; };
    const std::size_t heads = static_cast<std::size_t>(splits) * columns * q_heads;
    return align(heads * kAttnHeadDim * sizeof(float)) + align(heads * 2 * sizeof(float));
}

void qsa_sparse_attention_launch(const Tensor& q, const Tensor& selected, const Tensor& counts,
                                 const Tensor& rows, const PagedKVBatchLayerView& cache,
                                 float scale, void* workspace, Tensor& out, cudaStream_t stream,
                                 const QsaHotCacheLayer* hot) {
    const int q_heads = q.ne[1], width = q.ne[2], sequences = q.ne[3];
    const int columns = width * sequences;
    const int splits  = sparse_splits(columns, cache.num_kv_heads);
    const int max_tiles = (selected.ne[0] + kAttnTile - 1) / kAttnTile;
    if (cache.num_kv_heads <= 0 || q_heads % cache.num_kv_heads != 0 ||
        q_heads / cache.num_kv_heads > kMaxGroup8) {
        throw std::invalid_argument("qsa sparse attention requires a query group of at most 8 heads");
    }
    const dim3 grid(columns, cache.num_kv_heads, splits);
    const auto* bt = static_cast<const std::int32_t*>(cache.block_tables.data);
    const int logical_pages = cache.block_tables.ne[0];
    float* partial_o  = nullptr;
    float* partial_ml = nullptr;
    if (splits > 1) {
        const std::size_t heads = static_cast<std::size_t>(splits) * columns * q_heads;
        partial_o  = static_cast<float*>(workspace);
        partial_ml = reinterpret_cast<float*>(static_cast<std::byte*>(workspace) +
                                              (heads * kAttnHeadDim * sizeof(float) + 255) / 256 * 256);
    }
    const auto* qd   = static_cast<const __nv_bfloat16*>(q.data);
    const auto* sel  = static_cast<const std::int32_t*>(selected.data);
    const auto* cnt  = static_cast<const std::int32_t*>(counts.data);
    const auto* rw   = static_cast<const std::int32_t*>(rows.data);
    auto* od         = static_cast<__nv_bfloat16*>(out.data);
    const auto launch = [&](auto kernel, bool fp8, const QsaHotCacheLayer* h) {
        kernel<<<grid, kSparseThreads, 0, stream>>>(
            qd, sel, cnt, rw, bt, logical_pages, cache.k_pages.data, cache.v_pages.data,
            fp8 ? static_cast<const __half*>(cache.k_scale_pages.data) : nullptr,
            fp8 ? static_cast<const __half*>(cache.v_scale_pages.data) : nullptr,
            cache.num_kv_heads, q_heads, width, selected.ne[0], scale, splits, max_tiles, columns,
            partial_o, partial_ml, od,
            h ? static_cast<const std::int32_t*>(h->slot_of.data) : nullptr,
            h ? h->k.data : nullptr, h ? h->v.data : nullptr,
            h ? static_cast<const __half*>(h->k_scale.data) : nullptr,
            h ? static_cast<const __half*>(h->v_scale.data) : nullptr);
    };
    const bool fp8 = cache.storage == KvCacheStorage::Fp8E4M3Row256;
    if (hot != nullptr) launch(sparse_attention_kernel<true, true>, true, hot);
    else if (fp8) launch(sparse_attention_kernel<true, false>, true, nullptr);
    else launch(sparse_attention_kernel<false, false>, false, nullptr);
    CUDA_CHECK(cudaGetLastError());
    if (splits > 1) {
        sparse_merge_kernel<<<columns * q_heads, kAttnHeadDim, 0, stream>>>(
            partial_o, partial_ml, splits, columns * q_heads, od);
        CUDA_CHECK(cudaGetLastError());
    }
}

void qsa_hot_invalidate_launch(const QsaHotCacheLayer& layer, const Tensor& positions,
                               const Tensor& valid_columns, const Tensor& rows,
                               const Tensor& block_tables, cudaStream_t stream) {
    const int width  = positions.ne[0];
    const int tokens = width * positions.ne[1];
    hot_invalidate_kernel<<<(tokens + 127) / 128, 128, 0, stream>>>(
        static_cast<const std::int32_t*>(positions.data),
        static_cast<const std::int32_t*>(valid_columns.data),
        static_cast<const std::int32_t*>(rows.data),
        static_cast<const std::int32_t*>(block_tables.data), block_tables.ne[0], width, tokens,
        static_cast<std::int32_t*>(layer.slot_of.data),
        static_cast<std::int32_t*>(layer.block_of.data),
        static_cast<std::int32_t*>(layer.stamp.data));
    CUDA_CHECK(cudaGetLastError());
}

void qsa_hot_resolve_launch(const QsaHotCacheLayer& layer, const QsaHotCacheScratch& scratch,
                            const Tensor& selected, const Tensor& counts, const Tensor& rows,
                            const PagedKVBatchLayerView& host_cache, cudaStream_t stream) {
    const int max_selected = selected.ne[0];
    const int width        = counts.ne[0];
    const int columns      = width * counts.ne[1];
    const int capacity     = static_cast<int>(scratch.misses.numel());
    const int slots        = layer.k.ne[3];
    const int heads        = host_cache.num_kv_heads;
    auto* control          = static_cast<std::int32_t*>(scratch.control.data);
    hot_mark_kernel<<<dim3((max_selected + kHotMarkThreads - 1) / kHotMarkThreads, columns),
                      kHotMarkThreads, 0, stream>>>(
        static_cast<const std::int32_t*>(selected.data),
        static_cast<const std::int32_t*>(counts.data), static_cast<const std::int32_t*>(rows.data),
        static_cast<const std::int32_t*>(host_cache.block_tables.data),
        host_cache.block_tables.ne[0], width, max_selected,
        static_cast<const std::int32_t*>(layer.slot_of.data),
        static_cast<std::int32_t*>(layer.stamp.data),
        static_cast<std::int32_t*>(scratch.marker.data),
        static_cast<std::int32_t*>(scratch.misses.data), capacity, control);
    CUDA_CHECK(cudaGetLastError());
    hot_fetch_kernel<<<kHotFetchCtas, kHotFetchThreads, 0, stream>>>(
        static_cast<const std::int32_t*>(scratch.misses.data), capacity, slots, heads,
        static_cast<const std::uint8_t*>(host_cache.k_pages.data),
        static_cast<const std::uint8_t*>(host_cache.v_pages.data),
        static_cast<const __half*>(host_cache.k_scale_pages.data),
        static_cast<const __half*>(host_cache.v_scale_pages.data),
        static_cast<std::uint8_t*>(layer.k.data), static_cast<std::uint8_t*>(layer.v.data),
        static_cast<__half*>(layer.k_scale.data), static_cast<__half*>(layer.v_scale.data),
        static_cast<std::int32_t*>(layer.slot_of.data),
        static_cast<std::int32_t*>(layer.block_of.data),
        static_cast<std::int32_t*>(layer.stamp.data), control);
    CUDA_CHECK(cudaGetLastError());
}

void qsa_hot_flush_launch(const QsaHotCacheLayer& layer, cudaStream_t stream) {
    CUDA_CHECK(cudaMemsetAsync(layer.slot_of.data, 0xFF, layer.slot_of.bytes(), stream));
    CUDA_CHECK(cudaMemsetAsync(layer.block_of.data, 0xFF, layer.block_of.bytes(), stream));
    CUDA_CHECK(cudaMemsetAsync(layer.stamp.data, 0, layer.stamp.bytes(), stream));
}

} // namespace ninfer::ops::detail
