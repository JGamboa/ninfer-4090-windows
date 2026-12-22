#pragma once

// Block-sparse global attention kernels (muse_sparse_attention.h): key summaries, block scores,
// top-k selection, and the generic attend kernel (BF16 caches; INT4 with 1-4 query columns per
// CTA). The attend kernel follows the exact kernel of attention_kernel.cuh (query tile of QT
// columns x 16 heads of one KV head, double-buffered key stage, INT4 dequant in registers, FP32
// online softmax) with one more indirection: keys are streamed from a per-tile list of 64-token
// blocks instead of a contiguous range. Tensor-core wrappers, the split epilogue and the reduce
// kernel are the exact kernel's own (attention_kernel.cuh). The 8-column INT4 tile runs the
// integer-code kernel of sparse_int4_kernel.cuh.

#include "ops/muse_attention/attention_kernel.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail::sparse {

struct SparseArgs {
    const __nv_bfloat16* q;
    const __nv_bfloat16* gate;
    const std::int32_t* positions;
    const std::int32_t* rows;
    MuseKvDevice kv;
    const __half* summary; // FP16 [128, R, N, 2]
    int sub_shift;         // log2(R)
    int tokens;
    int tile_columns;
    int top_blocks;
    int sink_blocks;
    int local_blocks;
    int score_splits;
    int max_cand;    // scores stride (blocks)
    int list_stride; // lists stride (blocks)
    int nsplit;      // attend key splits
    float scale_log2;
    float* row_m; // [parts * score_splits * rows]
    float* row_l;
    float* scores;        // [parts * max_cand]
    std::int32_t* lists;  // [parts * list_stride]
    std::int32_t* counts; // [parts]
    // Call shortlist (nullptr: every block of [sink, L) is a candidate): per (batch, kv head) a
    // block list of short_stride entries whose entries [sink_blocks, sink_blocks + m) are the
    // shortlisted blocks in ascending order.
    const std::int32_t* short_list;
    int short_blocks;
    int short_stride;
    float* ws_acc;
    float* ws_m;
    float* ws_l;
    __nv_bfloat16* out;
};

constexpr int kLd    = kMuseLd; // attend: 16-bit elements per shared row (128 + 8 pad)
constexpr int kSumLd = kLd; // score: one mean key per shared row

template <int QT>
struct SpShape {
    static constexpr int kKeyTile = QT == 8 ? 32 : 16;
    static constexpr int kRows    = 16 * QT;
    static constexpr int kWarps   = QT == 1 ? 1 : (QT <= 4 ? 2 : 8);
    static constexpr int kMTiles  = QT / kWarps;
    static constexpr int kThreads = 32 * kWarps;
    static constexpr std::size_t kQBytes     = static_cast<std::size_t>(kRows) * kLd * 2;
    static constexpr std::size_t kStageBytes = 2u * kKeyTile * kLd * 2; // K + V
    static constexpr std::size_t kAttendSmem = kQBytes + 2 * kStageBytes;
};

// Candidate blocks of the tiles of one (batch row, kv head): ordinal j is block sink_blocks + j
// without a shortlist; with one, the first m ordinals are the shortlisted blocks and the rest
// are the blocks [base, L) that left the local window after the call's first position.
struct SpCandMap {
    const std::int32_t* sl; // shortlist entries (nullptr: none)
    int m;
    int base;
    int sink;
};

__device__ __forceinline__ SpCandMap sp_cand_map(const SparseArgs& a, const std::int32_t* pos, int b,
                                                 int h) {
    SpCandMap c{nullptr, 0, 0, a.sink_blocks};
    if (a.short_list != nullptr) {
        const int l0 = max(0, (pos[0] >> 6) - a.local_blocks + 1);
        c.sl   = a.short_list + (static_cast<std::int64_t>(b) * 2 + h) * a.short_stride + a.sink_blocks;
        c.m    = min(a.short_blocks, max(0, l0 - a.sink_blocks));
        c.base = max(l0, a.sink_blocks);
    }
    return c;
}

__device__ __forceinline__ int sp_cand_block(const SpCandMap& c, int j) {
    if (c.sl == nullptr) return c.sink + j;
    return j < c.m ? c.sl[j] : c.base + (j - c.m);
}

// Block ranges of one query tile (muse_sparse_attention.h, "Tiling").
struct SpTile {
    int pfirst;
    int plast;
    int lb;    // first local block
    int sink;  // sink blocks [0, sink)
    int ncand; // candidate blocks
    int k;     // selected candidates
};

__device__ __forceinline__ SpTile sp_tile(const SparseArgs& a, const SpCandMap& map,
                                          const std::int32_t* pos, int c0, int ncols) {
    SpTile t;
    t.pfirst = pos[c0];
    t.plast  = pos[c0 + ncols - 1];
    t.lb     = max(0, (t.pfirst >> 6) - a.local_blocks + 1);
    t.sink   = min(a.sink_blocks, t.lb);
    t.ncand  = map.sl != nullptr ? map.m + max(0, t.lb - map.base) : max(0, t.lb - a.sink_blocks);
    t.k      = min(a.top_blocks, t.ncand);
    return t;
}

// The exact kernel's argument block for its epilogue and reduce kernel (same partial layout).
__host__ __device__ inline MuseAttnArgs sp_exact_args(const SparseArgs& a) {
    MuseAttnArgs e{};
    e.q          = a.q;
    e.gate       = a.gate;
    e.positions  = a.positions;
    e.rows       = a.rows;
    e.kv         = a.kv;
    e.tokens     = a.tokens;
    e.window     = 0;
    e.nsplit     = a.nsplit;
    e.scale_log2 = a.scale_log2;
    e.ws_acc     = a.ws_acc;
    e.ws_m       = a.ws_m;
    e.ws_l       = a.ws_l;
    e.out        = a.out;
    return e;
}

// ================================ key summary update ==========================================
// grid: x = sub-block ordinal of the call, y = batch*2 + kv head; block: 128 threads (one per dim).
struct SummaryArgs {
    const std::int32_t* positions;
    const std::int32_t* rows;
    const std::int32_t* valid_columns; // nullable
    MuseKvDevice kv;
    __half* summary;
    int sub_shift;
    int tokens;
    bool int4;
};

__launch_bounds__(128) __global__ void sp_summary_kernel(SummaryArgs a) {
    const int d     = threadIdx.x;
    const int b     = blockIdx.y >> 1;
    const int h     = blockIdx.y & 1;
    const int T     = a.tokens;
    const int valid = a.valid_columns != nullptr ? min(a.valid_columns[b], T) : T;
    if (valid < 1) return;
    const std::int32_t* pos = a.positions + static_cast<std::int64_t>(T) * b;
    const int p0            = pos[0];
    const int plast         = pos[valid - 1];
    const int gshift        = 6 - a.sub_shift; // log2(tokens per sub-block)
    const int sb            = (p0 >> gshift) + static_cast<int>(blockIdx.x);
    const int start         = sb << gshift;
    if (start > plast) return;
    const int end  = min(start + (1 << gshift) - 1, plast);
    const int row  = a.rows[b];
    const int page = a.kv.block_tables[(start >> 6) + static_cast<std::int64_t>(a.kv.table_stride) * row];
    const std::int64_t page_vec = 64LL * (page + static_cast<std::int64_t>(a.kv.pages) * h);

    float sum = 0.0F;
    for (int p = start; p <= end; ++p) {
        const std::int64_t vec = (p & 63) + page_vec;
        float x;
        if (a.int4) {
            const std::uint8_t byte = static_cast<const std::uint8_t*>(a.kv.k)[vec * 64 + (d >> 1)];
            const float code        = static_cast<float>((d & 1) ? (byte >> 4) : (byte & 0xf));
            const int g             = d >> 5;
            const float scale       = __half2float(a.kv.k_meta[vec * 8 + 2 * g]);
            const float offset      = __half2float(a.kv.k_meta[vec * 8 + 2 * g + 1]);
            x                       = (code + offset) * scale;
        } else {
            x = __bfloat162float(static_cast<const __nv_bfloat16*>(a.kv.k)[vec * 128 + d]);
        }
        sum += x;
    }
    const float mean = sum / static_cast<float>(end - start + 1);
    const int sub    = (start & 63) >> gshift;
    __half* dst      = a.summary + 128LL * (sub + (static_cast<std::int64_t>(page + static_cast<std::int64_t>(a.kv.pages) * h)
                                                    << a.sub_shift));
    dst[d] = __float2half_rn(mean);
}

// ==================================== block scores ============================================
// One CTA scores the rows of one query tile: NW m-tiles (one per warp, 16 rows each), the
// 16 query heads of NW evenly spaced columns of the tile (every column of an attend tile; 16
// columns of the whole call for the shortlist pass, whose "tile" is the call).
template <int NW>
struct SpScoreShape {
    static constexpr int kRows    = 16 * NW;
    static constexpr int kThreads = 32 * NW;
    static constexpr std::size_t kQBytes     = static_cast<std::size_t>(kRows) * kSumLd * 2;
    static constexpr std::size_t kStageBytes = 16u * kSumLd * 2;
    static constexpr std::size_t kSmem =
        kQBytes + 2 * kStageBytes + 2 * kRows * sizeof(float); // lse + per-warp column sums
};

// Query column of m-tile `m` of a score tile (-1: the call has no such column).
template <int NW>
__device__ __forceinline__ int sp_score_column(const SparseArgs& a, int tile, int m) {
    const int col = tile * a.tile_columns + m * (a.tile_columns / NW);
    return col < a.tokens ? col : -1;
}

template <int Threads>
__device__ __forceinline__ void sp_issue_summary(const SparseArgs& a, const SpCandMap& map, int row,
                                                 int head, int key0, int key_end,
                                                 __half* __restrict__ dst, int tid) {
#pragma unroll 4
    for (int task = tid; task < 16 * 16; task += Threads) {
        const int key    = task >> 4;
        const int c      = task & 15;
        const int s      = key0 + key;
        const bool valid = s < key_end;
        const __half* src = a.summary;
        if (valid) {
            const int blk  = sp_cand_block(map, s >> a.sub_shift);
            const int sub  = s & ((1 << a.sub_shift) - 1);
            const int page = a.kv.block_tables[blk + static_cast<std::int64_t>(a.kv.table_stride) * row];
            src = a.summary +
                  128LL * (sub + (static_cast<std::int64_t>(page + static_cast<std::int64_t>(a.kv.pages) * head)
                                  << a.sub_shift)) +
                  c * 8;
        }
        cp_async16(dst + key * kSumLd + c * 8, src, valid ? 16 : 0);
    }
}

// Pass 1 writes per-row (max, sum) partials of exp2(u) over this CTA's candidate range; pass 2
// recomputes u and writes score[candidate] = sum_rows exp2(u - lse_row).
// grid: x = query tile, y = candidate split, z = batch*2 + kv head.
template <int NW, int Pass>
__launch_bounds__(SpScoreShape<NW>::kThreads) __global__ void sp_score_kernel(SparseArgs a) {
    using Shape           = SpScoreShape<NW>;
    constexpr int Rows    = Shape::kRows;
    constexpr int Threads = Shape::kThreads;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto* Qs     = reinterpret_cast<__half*>(smem_raw);
    auto* stage  = reinterpret_cast<__half*>(smem_raw + Shape::kQBytes);
    auto* lse    = reinterpret_cast<float*>(smem_raw + Shape::kQBytes + 2 * Shape::kStageBytes);
    auto* colbuf = lse + Rows;
    (void)lse;
    (void)colbuf;

    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int g     = lane >> 2;
    const int tig   = lane & 3;
    const int tile  = blockIdx.x;
    const int split = blockIdx.y;
    const int b     = blockIdx.z >> 1;
    const int h     = blockIdx.z & 1;
    const int T     = a.tokens;
    const int c0    = tile * a.tile_columns;
    const std::int32_t* pos = a.positions + static_cast<std::int64_t>(T) * b;
    const SpCandMap map     = sp_cand_map(a, pos, b, h);
    const SpTile tr         = sp_tile(a, map, pos, c0, min(a.tile_columns, T - c0));
    if (tr.ncand <= a.top_blocks) return; // every candidate is selected: no scores needed
    const int lane_row      = a.rows[b];
    const std::int64_t part = (static_cast<std::int64_t>(b) * gridDim.x + tile) * 2 + h;
    const int S             = a.score_splits;
    const int nkeys         = tr.ncand << a.sub_shift;
    const int chunk         = ((nkeys + S - 1) / S + 15) / 16 * 16;
    const int range_begin   = split * chunk;
    const int range_end     = min(range_begin + chunk, nkeys);
    const int n_iter        = range_end > range_begin ? (range_end - range_begin + 15) / 16 : 0;
    const bool row_ok       = sp_score_column<NW>(a, tile, warp) >= 0;
    const int my_end        = row_ok ? range_end : 0;

    if constexpr (Pass == 2) {
        if (n_iter == 0) return;
        if (tid < Rows) {
            float m = -CUDART_INF_F;
            for (int s = 0; s < S; ++s) m = fmaxf(m, a.row_m[(part * S + s) * Rows + tid]);
            float l = 0.0F;
            for (int s = 0; s < S; ++s) {
                const float ms = a.row_m[(part * S + s) * Rows + tid];
                if (ms != -CUDART_INF_F) l += a.row_l[(part * S + s) * Rows + tid] * muse_ex2(ms - m);
            }
            lse[tid] = (m == -CUDART_INF_F || !(l > 0.0F)) ? CUDART_INF_F : m + log2f(l);
        }
    }

    // Query rows -> FP16.
    for (int task = tid; task < Rows * 16; task += Threads) {
        const int r   = task >> 4;
        const int cc  = task & 15;
        const int col = sp_score_column<NW>(a, tile, r >> 4);
        uint4 value   = make_uint4(0, 0, 0, 0);
        if (col >= 0) {
            const int head         = h * 16 + (r & 15);
            const std::int64_t idx = (static_cast<std::int64_t>(b) * T + col) * 32 + head;
            const uint4 raw = *reinterpret_cast<const uint4*>(a.q + idx * 128 + cc * 8);
            const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&raw);
            std::uint32_t w[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __bfloat1622float2(hv[i]);
                w[i]           = pack_f16(f.x, f.y);
            }
            value = make_uint4(w[0], w[1], w[2], w[3]);
        }
        *reinterpret_cast<uint4*>(Qs + r * kSumLd + cc * 8) = value;
    }

    float m_run[2] = {-CUDART_INF_F, -CUDART_INF_F};
    float l_run[2] = {0.0F, 0.0F};
    float lse_r[2] = {CUDART_INF_F, CUDART_INF_F};

    if (n_iter > 0) {
        sp_issue_summary<Threads>(a, map, lane_row, h, range_begin, range_end, stage, tid);
        cp_async_commit();
    }

    // The query A fragments are loop invariant: keep them in registers.
    __syncthreads();
    std::uint32_t af[8][4];
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const __half* qrow = Qs + (warp * 16 + g) * kSumLd + ks * 16 + 2 * tig;
        af[ks][0] = *reinterpret_cast<const std::uint32_t*>(qrow);
        af[ks][1] = *reinterpret_cast<const std::uint32_t*>(qrow + 8 * kSumLd);
        af[ks][2] = *reinterpret_cast<const std::uint32_t*>(qrow + 8);
        af[ks][3] = *reinterpret_cast<const std::uint32_t*>(qrow + 8 * kSumLd + 8);
    }
    if constexpr (Pass == 2) {
        lse_r[0] = lse[warp * 16 + g];
        lse_r[1] = lse[warp * 16 + g + 8];
    }

    for (int it = 0; it < n_iter; ++it) {
        const int kb     = range_begin + it * 16;
        const __half* Ks = stage + (it & 1) * 16 * kSumLd;
        cp_async_wait_all();
        __syncthreads();
        if (it + 1 < n_iter) {
            sp_issue_summary<Threads>(a, map, lane_row, h, kb + 16, range_end,
                                      stage + ((it + 1) & 1) * 16 * kSumLd, tid);
            cp_async_commit();
        }

        float s[2][4];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) s[nt][e] = 0.0F;
        if (kb < my_end) {
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const __half* krow = Ks + (nt * 8 + g) * kSumLd + ks * 16 + 2 * tig;
                    const std::uint32_t b0 = *reinterpret_cast<const std::uint32_t*>(krow);
                    const std::uint32_t b1 = *reinterpret_cast<const std::uint32_t*>(krow + 8);
                    mma_16816<true>(s[nt], af[ks], b0, b1);
                }
            }
        }

        float mx[2] = {-CUDART_INF_F, -CUDART_INF_F};
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const bool ok = kb + nt * 8 + 2 * tig + j < my_end;
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const float v       = ok ? s[nt][half * 2 + j] * a.scale_log2 : -CUDART_INF_F;
                    s[nt][half * 2 + j] = v;
                    mx[half]            = fmaxf(mx[half], v);
                }
            }
        if constexpr (Pass == 1) {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                mx[half] = fmaxf(mx[half], __shfl_xor_sync(0xffffffffu, mx[half], 1));
                mx[half] = fmaxf(mx[half], __shfl_xor_sync(0xffffffffu, mx[half], 2));
                const float m_old = m_run[half];
                const float m_new = fmaxf(m_old, mx[half]);
                const float alpha = m_new > m_old ? muse_ex2(m_old - m_new) : 1.0F;
                m_run[half]       = m_new;
                float lsum        = 0.0F;
#pragma unroll
                for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const float v = s[nt][half * 2 + j];
                        lsum += m_new == -CUDART_INF_F ? 0.0F : muse_ex2(v - m_new);
                    }
                l_run[half] = l_run[half] * alpha + lsum;
            }
        } else {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    float v = muse_ex2(s[nt][j] - lse_r[0]) + muse_ex2(s[nt][2 + j] - lse_r[1]);
                    v += __shfl_xor_sync(0xffffffffu, v, 4);
                    v += __shfl_xor_sync(0xffffffffu, v, 8);
                    v += __shfl_xor_sync(0xffffffffu, v, 16);
                    if (g == 0) colbuf[warp * 16 + nt * 8 + 2 * tig + j] = v;
                }
            __syncthreads();
            const int sub = 1 << a.sub_shift;
            if (tid < (16 >> a.sub_shift)) {
                const int key = kb + tid * sub;
                if (key < range_end) {
                    float total = 0.0F;
                    for (int w = 0; w < NW; ++w)
                        for (int k = 0; k < sub; ++k) total += colbuf[w * 16 + tid * sub + k];
                    a.scores[part * a.max_cand + (key >> a.sub_shift)] = total;
                }
            }
        }
    }

    if constexpr (Pass == 1) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            float l = l_run[half];
            l += __shfl_xor_sync(0xffffffffu, l, 1);
            l += __shfl_xor_sync(0xffffffffu, l, 2);
            if (tig == 0) {
                const std::int64_t rl = (part * S + split) * Rows + warp * 16 + g + 8 * half;
                a.row_m[rl] = m_run[half];
                a.row_l[rl] = l;
            }
        }
    }
}

// ================================ top-k and block list ========================================
constexpr int kSelCache = 8; // candidates per thread kept in registers (n <= 2048)

// Exclusive prefix sum of v over a 256-thread block; `total` receives the sum over the block.
// warp_sums: 8 shared ints owned by this call.
__device__ __forceinline__ int sp_block_exclusive_scan(int v, int* warp_sums, int& total) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    int x          = v;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, off);
        if (lane >= off) x += y;
    }
    if (lane == 31) warp_sums[warp] = x;
    __syncthreads();
    int base = 0;
    total    = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int s = warp_sums[i];
        base += i < warp ? s : 0;
        total += s;
    }
    return base + x - v;
}

// grid: x = query tile, y = kv head, z = batch; block: 256 threads.
__launch_bounds__(256) __global__ void sp_select_kernel(SparseArgs a) {
    __shared__ int red[16];
    __shared__ int scan_gt[8];
    __shared__ int scan_eq[8];
    const int tid   = threadIdx.x;
    const int tile  = blockIdx.x;
    const int h     = blockIdx.y;
    const int b     = blockIdx.z;
    const int T     = a.tokens;
    const int QT    = a.tile_columns;
    const int c0    = tile * QT;
    const int ncols = min(QT, T - c0);
    const std::int32_t* pos = a.positions + static_cast<std::int64_t>(T) * b;
    const SpCandMap map     = sp_cand_map(a, pos, b, h);
    const SpTile tr         = sp_tile(a, map, pos, c0, ncols);
    const std::int64_t part = (static_cast<std::int64_t>(b) * gridDim.x + tile) * 2 + h;
    std::int32_t* list      = a.lists + part * a.list_stride;
    const int last_block    = tr.plast >> 6;

    if (tr.ncand <= a.top_blocks) {
        // Every candidate is selected. A shortlist is longer than top_blocks, so here it holds
        // every block of [sink, L): the tile attends every block up to the query's.
        for (int i = tid; i <= last_block; i += 256) list[i] = i;
        if (tid == 0) a.counts[part] = last_block + 1;
        return;
    }

    const int n = tr.ncand;
    const int k = tr.k;
    const std::uint32_t* key = reinterpret_cast<const std::uint32_t*>(a.scores + part * a.max_cand);

    // Up to kSelCache * 256 candidates (every shortlisted tile) stay in registers, strided
    // (coalesced), for the threshold search.
    const bool cached = n <= kSelCache * 256;
    std::uint32_t reg[kSelCache];
#pragma unroll
    for (int j = 0; j < kSelCache; ++j) {
        const int i = tid + 256 * j;
        reg[j]      = cached && i < n ? key[i] & 0x7fffffffu : 0u;
    }

    // Largest threshold t with count(key >= t) >= k (scores are non-negative: bit order = value
    // order). Padding keys are 0 and never reach a threshold >= 1. The warp totals alternate
    // between two buffers, so one barrier per bit suffices.
    std::uint32_t t = 0;
    for (int bit = 30; bit >= 0; --bit) {
        const std::uint32_t cand = t | (1u << bit);
        int cnt = 0;
        if (cached) {
#pragma unroll
            for (int j = 0; j < kSelCache; ++j) cnt += reg[j] >= cand ? 1 : 0;
        } else {
            for (int i = tid; i < n; i += 256) cnt += (key[i] & 0x7fffffffu) >= cand ? 1 : 0;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) cnt += __shfl_xor_sync(0xffffffffu, cnt, off);
        int* buf = red + 8 * (bit & 1);
        if ((tid & 31) == 0) buf[tid >> 5] = cnt;
        __syncthreads();
        int total = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) total += buf[i];
        if (total >= k) t = cand;
    }

    // Ascending compaction: all keys > t, then the lowest-index keys == t. With exclusive
    // prefixes P_gt, P_eq over the segments, a segment takes its first
    // clamp(need - P_eq, 0, eq) equal keys (need = k - total_gt) and writes from
    // P_gt + min(P_eq, need). Thread tid owns the contiguous segment [begin, end).
    const int seg   = (n + 255) / 256;
    const int begin = min(n, tid * seg);
    const int end   = min(n, begin + seg);
    int gt = 0;
    int eq = 0;
    for (int i = begin; i < end; ++i) {
        const std::uint32_t v = key[i] & 0x7fffffffu;
        gt += v > t ? 1 : 0;
        eq += v == t ? 1 : 0;
    }
    int total_gt = 0;
    int total_eq = 0;
    const int pgt  = sp_block_exclusive_scan(gt, scan_gt, total_gt);
    const int peq  = sp_block_exclusive_scan(eq, scan_eq, total_eq);
    const int need = max(0, k - total_gt);
    const int take = min(eq, max(0, need - peq));
    {
        int out   = tr.sink + pgt + min(peq, need);
        int taken = 0;
        for (int i = begin; i < end; ++i) {
            const std::uint32_t v = key[i] & 0x7fffffffu;
            bool pick             = v > t;
            if (v == t && taken < take) {
                pick = true;
                ++taken;
            }
            if (pick) list[out++] = sp_cand_block(map, i);
        }
    }
    for (int i = tid; i < tr.sink; i += 256) list[i] = i;
    const int nlocal = last_block - tr.lb + 1;
    for (int i = tid; i < nlocal; i += 256) list[tr.sink + k + i] = tr.lb + i;
    if (tid == 0) a.counts[part] = tr.sink + k + nlocal;
}

// =================================== attend ===================================================
// One key tile (KT keys) lies inside one listed block: `pos0` is its first key position, `page`
// its physical page. Keys beyond `kmax` (the tile's last query position) or the split are zero.
template <MuseKvStorage Storage, int Threads, int KT>
__device__ __forceinline__ void sp_issue_tile_bf16(const MuseKvDevice& kv, int page, int head,
                                                   int pos0, int nvalid,
                                                   __nv_bfloat16* __restrict__ ks,
                                                   __nv_bfloat16* __restrict__ vs, int tid) {
    const auto* kbase = static_cast<const __nv_bfloat16*>(kv.k);
    const auto* vbase = static_cast<const __nv_bfloat16*>(kv.v);
    const std::int64_t vec0 = (pos0 & 63) + 64LL * (page + static_cast<std::int64_t>(kv.pages) * head);
#pragma unroll 4
    for (int task = tid; task < 2 * KT * 16; task += Threads) {
        const bool is_v  = task >= KT * 16;
        const int t      = task & (KT * 16 - 1);
        const int key    = t >> 4;
        const int c      = t & 15;
        const bool valid = key < nvalid;
        const auto* base = is_v ? vbase : kbase;
        const void* src  = base;
        if (valid) src = base + 128LL * (vec0 + key) + c * 8;
        cp_async16((is_v ? vs : ks) + key * kLd + c * 8, src, valid ? 16 : 0);
    }
}

template <int Threads, int KT>
struct SpInt4Regs {
    static constexpr int kTasks = 2 * KT * 4 / Threads; // K and V, 4 groups per key
    uint4 code[kTasks];
    std::uint32_t meta[kTasks];
    std::uint32_t valid;
};

template <int Threads, int KT>
__device__ __forceinline__ void sp_load_int4_regs(SpInt4Regs<Threads, KT>& r, const MuseKvDevice& kv,
                                                  int page, int head, int pos0, int nvalid, int tid) {
    const auto* kc = static_cast<const std::uint8_t*>(kv.k);
    const auto* vc = static_cast<const std::uint8_t*>(kv.v);
    const std::int64_t vec0 = (pos0 & 63) + 64LL * (page + static_cast<std::int64_t>(kv.pages) * head);
    r.valid = 0;
#pragma unroll
    for (int i = 0; i < SpInt4Regs<Threads, KT>::kTasks; ++i) {
        const int task  = tid + i * Threads;
        const bool is_v = task >= KT * 4;
        const int t     = task & (KT * 4 - 1);
        const int key   = t >> 2;
        const int g     = t & 3;
        r.code[i]       = make_uint4(0, 0, 0, 0);
        r.meta[i]       = 0;
        if (key < nvalid) {
            r.valid |= 1u << i;
            const std::int64_t vec = vec0 + key;
            r.code[i] = *reinterpret_cast<const uint4*>((is_v ? vc : kc) + vec * 64 + g * 16);
            r.meta[i] = *reinterpret_cast<const std::uint32_t*>((is_v ? kv.v_meta : kv.k_meta) +
                                                                  vec * 8 + 2 * g);
        }
    }
}

// (code + offset) * scale as fma(code, scale, offset * scale) in packed FP16, exactly as the
// exact kernel dequantizes.
template <int Threads, int KT>
__device__ __forceinline__ void sp_store_int4_regs(const SpInt4Regs<Threads, KT>& r,
                                                   __half* __restrict__ ks, __half* __restrict__ vs,
                                                   int tid) {
#pragma unroll
    for (int i = 0; i < SpInt4Regs<Threads, KT>::kTasks; ++i) {
        const int task  = tid + i * Threads;
        const bool is_v = task >= KT * 4;
        const int t     = task & (KT * 4 - 1);
        const int key   = t >> 2;
        const int g     = t & 3;
        __half* dst     = (is_v ? vs : ks) + key * kLd + g * 32;
        const __half2 sm     = *reinterpret_cast<const __half2*>(&r.meta[i]);
        const __half2 scale2 = __half2half2(__low2half(sm));
        const __half off     = __high2half(sm);
        const __half2 bias2  = __half2half2(__hmul(off, __low2half(sm)));
        const std::uint32_t words[4] = {r.code[i].x, r.code[i].y, r.code[i].z, r.code[i].w};
        const bool valid             = (r.valid >> i) & 1u;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            std::uint32_t out[4];
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const std::uint32_t byte = (words[w] >> (8 * p)) & 0xffu;
                const std::uint32_t bits = ((byte & 0xfu) | ((byte >> 4) << 16)) | 0x64006400u;
                const __half2 c2 = __hsub2(*reinterpret_cast<const __half2*>(&bits),
                                           __half2half2(__ushort_as_half(0x6400)));
                const __half2 v2 = __hfma2(c2, scale2, bias2);
                out[p]           = valid ? *reinterpret_cast<const std::uint32_t*>(&v2) : 0u;
            }
            *reinterpret_cast<uint4*>(dst + w * 8) = make_uint4(out[0], out[1], out[2], out[3]);
        }
    }
}

// Address of the key tile at virtual index kb of a block list.
struct SpKeyTile {
    int pos0;
    int page;
    int nvalid;
};

template <int KT>
__device__ __forceinline__ SpKeyTile sp_key_tile(const SparseArgs& a, const std::int32_t* list,
                                                 int lane_row, int kb, int range_end, int kmax) {
    SpKeyTile t;
    const int blk = list[kb >> 6];
    t.pos0        = blk * 64 + (kb & 63);
    t.page        = a.kv.block_tables[blk + static_cast<std::int64_t>(a.kv.table_stride) * lane_row];
    t.nvalid      = max(0, min(min(KT, range_end - kb), kmax - t.pos0 + 1));
    return t;
}

// grid: x = query-column tile, y = KV split, z = batch*2 + kv head.
template <int QT, MuseKvStorage Storage, bool Direct>
__launch_bounds__(SpShape<QT>::kThreads) __global__ void sp_attend_kernel(SparseArgs a) {
    using Shape           = SpShape<QT>;
    constexpr int Rows    = Shape::kRows;
    constexpr int Threads = Shape::kThreads;
    constexpr int MT      = Shape::kMTiles;
    constexpr int KT      = Shape::kKeyTile;
    constexpr int NT      = KT / 8;
    constexpr int NKQ     = KT / 16;
    constexpr bool IsInt4 = Storage == MuseKvStorage::PagedInt4G32;
    constexpr bool Fp16   = IsInt4;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto* Qs         = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    auto* stage_base = reinterpret_cast<__nv_bfloat16*>(smem_raw + Shape::kQBytes);
    constexpr int kStageElems = 2 * KT * kLd;

    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int g     = lane >> 2;
    const int tig   = lane & 3;
    const int tile  = blockIdx.x;
    const int split = blockIdx.y;
    const int b     = blockIdx.z >> 1;
    const int h     = blockIdx.z & 1;
    const int T     = a.tokens;
    const int c0    = tile * QT;
    const int ncols = min(QT, T - c0);
    const int lane_row = a.rows[b];
    const std::int32_t* pos = a.positions + static_cast<std::int64_t>(T) * b;
    const std::int64_t part = (static_cast<std::int64_t>(b) * gridDim.x + tile) * 2 + h;
    const std::int32_t* list = a.lists + part * a.list_stride;

    const int kmax        = pos[c0 + ncols - 1];
    const int total       = a.counts[part] * 64;
    const int chunk       = ((total + a.nsplit - 1) / a.nsplit + KT - 1) / KT * KT;
    const int range_begin = split * chunk;
    const int range_end   = min(range_begin + chunk, total);
    const int n_iter      = range_end > range_begin ? (range_end - range_begin + KT - 1) / KT : 0;

    for (int task = tid; task < Rows * 16; task += Threads) {
        const int r   = task >> 4;
        const int cc  = task & 15;
        const int col = c0 + (r >> 4);
        uint4 value   = make_uint4(0, 0, 0, 0);
        if (col < T) {
            const int head = h * 16 + (r & 15);
            const std::int64_t idx = (static_cast<std::int64_t>(b) * T + col) * 32 + head;
            value = *reinterpret_cast<const uint4*>(a.q + idx * 128 + cc * 8);
        }
        if constexpr (Fp16) {
            const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&value);
            std::uint32_t w[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __bfloat1622float2(hv[i]);
                w[i]           = pack_f16(f.x, f.y);
            }
            value = make_uint4(w[0], w[1], w[2], w[3]);
        }
        *reinterpret_cast<uint4*>(Qs + r * kLd + cc * 8) = value;
    }

    int pq[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int col = c0 + warp * MT + mt;
        pq[mt]        = col < T ? pos[col] : -1;
    }

    float acc[MT][16][4];
    float m_run[MT][2];
    float l_run[MT][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int nd = 0; nd < 16; ++nd)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[mt][nd][e] = 0.0F;
        m_run[mt][0] = m_run[mt][1] = -CUDART_INF_F;
        l_run[mt][0] = l_run[mt][1] = 0.0F;
    }

    SpInt4Regs<Threads, KT> regs;
    SpKeyTile cur{0, 0, 0};
    SpKeyTile nxt{0, 0, 0};
    if (n_iter > 0) {
        cur = sp_key_tile<KT>(a, list, lane_row, range_begin, range_end, kmax);
        if constexpr (IsInt4) {
            sp_load_int4_regs<Threads, KT>(regs, a.kv, cur.page, h, cur.pos0, cur.nvalid, tid);
        } else {
            sp_issue_tile_bf16<Storage, Threads, KT>(a.kv, cur.page, h, cur.pos0, cur.nvalid,
                                                     stage_base, stage_base + KT * kLd, tid);
            cp_async_commit();
        }
    }

    for (int it = 0; it < n_iter; ++it) {
        const int kb = range_begin + it * KT;
        __nv_bfloat16* Ks = stage_base + (it & 1) * kStageElems;
        __nv_bfloat16* Vs = Ks + KT * kLd;
        if (it + 1 < n_iter) nxt = sp_key_tile<KT>(a, list, lane_row, kb + KT, range_end, kmax);
        if constexpr (IsInt4) {
            sp_store_int4_regs<Threads, KT>(regs, reinterpret_cast<__half*>(Ks),
                                            reinterpret_cast<__half*>(Vs), tid);
            if (it + 1 < n_iter)
                sp_load_int4_regs<Threads, KT>(regs, a.kv, nxt.page, h, nxt.pos0, nxt.nvalid, tid);
            __syncthreads();
        } else {
            cp_async_wait_all();
            __syncthreads();
            if (it + 1 < n_iter) {
                __nv_bfloat16* Kn = stage_base + ((it + 1) & 1) * kStageElems;
                sp_issue_tile_bf16<Storage, Threads, KT>(a.kv, nxt.page, h, nxt.pos0, nxt.nvalid, Kn,
                                                         Kn + KT * kLd, tid);
                cp_async_commit();
            }
        }

        // ---- S = Q K^T ----
        float s[MT][NT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                for (int e = 0; e < 4; ++e) s[mt][nt][e] = 0.0F;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            std::uint32_t af[MT][4];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const __nv_bfloat16* qrow = Qs + ((warp * MT + mt) * 16 + g) * kLd + ks * 16 + 2 * tig;
                af[mt][0] = *reinterpret_cast<const std::uint32_t*>(qrow);
                af[mt][1] = *reinterpret_cast<const std::uint32_t*>(qrow + 8 * kLd);
                af[mt][2] = *reinterpret_cast<const std::uint32_t*>(qrow + 8);
                af[mt][3] = *reinterpret_cast<const std::uint32_t*>(qrow + 8 * kLd + 8);
            }
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const __nv_bfloat16* krow = Ks + (nt * 8 + g) * kLd + ks * 16 + 2 * tig;
                const std::uint32_t b0 = *reinterpret_cast<const std::uint32_t*>(krow);
                const std::uint32_t b1 = *reinterpret_cast<const std::uint32_t*>(krow + 8);
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) mma_16816<Fp16>(s[mt][nt], af[mt], b0, b1);
            }
        }

        // ---- mask, online softmax (log2 domain) ----
        std::uint32_t pa[MT][NKQ][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            float mx[2] = {-CUDART_INF_F, -CUDART_INF_F};
#pragma unroll
            for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int ko  = nt * 8 + 2 * tig + j;
                    const bool ok = ko < cur.nvalid && cur.pos0 + ko <= pq[mt];
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        const float v = ok ? s[mt][nt][half * 2 + j] * a.scale_log2 : -CUDART_INF_F;
                        s[mt][nt][half * 2 + j] = v;
                        mx[half]                = fmaxf(mx[half], v);
                    }
                }
            float alpha[2];
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                mx[half] = fmaxf(mx[half], __shfl_xor_sync(0xffffffffu, mx[half], 1));
                mx[half] = fmaxf(mx[half], __shfl_xor_sync(0xffffffffu, mx[half], 2));
                const float m_new = fmaxf(m_run[mt][half], mx[half]);
                alpha[half]       = m_new == -CUDART_INF_F ? 1.0F : muse_ex2(m_run[mt][half] - m_new);
                m_run[mt][half]   = m_new;
                float lsum        = 0.0F;
#pragma unroll
                for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        float& v = s[mt][nt][half * 2 + j];
                        v        = m_new == -CUDART_INF_F ? 0.0F : muse_ex2(v - m_new);
                        lsum += v;
                    }
                l_run[mt][half] = l_run[mt][half] * alpha[half] + lsum;
            }
#pragma unroll
            for (int nd = 0; nd < 16; ++nd) {
                acc[mt][nd][0] *= alpha[0];
                acc[mt][nd][1] *= alpha[0];
                acc[mt][nd][2] *= alpha[1];
                acc[mt][nd][3] *= alpha[1];
            }
#pragma unroll
            for (int kq = 0; kq < NKQ; ++kq) {
                pa[mt][kq][0] = pack_operand<Fp16>(s[mt][2 * kq][0], s[mt][2 * kq][1]);
                pa[mt][kq][1] = pack_operand<Fp16>(s[mt][2 * kq][2], s[mt][2 * kq][3]);
                pa[mt][kq][2] = pack_operand<Fp16>(s[mt][2 * kq + 1][0], s[mt][2 * kq + 1][1]);
                pa[mt][kq][3] = pack_operand<Fp16>(s[mt][2 * kq + 1][2], s[mt][2 * kq + 1][3]);
            }
        }

        // ---- O += P V ----
#pragma unroll
        for (int kq = 0; kq < NKQ; ++kq) {
#pragma unroll
            for (int ndp = 0; ndp < 8; ++ndp) {
                std::uint32_t vb[4];
                const int mi = lane >> 3;
                const int r8 = lane & 7;
                const __nv_bfloat16* vp =
                    Vs + (kq * 16 + (mi & 1) * 8 + r8) * kLd + ndp * 16 + (mi >> 1) * 8;
                ldmatrix_x4_trans(vb, vp);
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    mma_16816<Fp16>(acc[mt][2 * ndp], pa[mt][kq], vb[0], vb[1]);
                    mma_16816<Fp16>(acc[mt][2 * ndp + 1], pa[mt][kq], vb[2], vb[3]);
                }
            }
        }
        cur = nxt;
    }

    const MuseAttnArgs ea = sp_exact_args(a);
    muse_attention_epilogue<QT, MT, Direct>(ea, acc, m_run, l_run, b, h, tile, split, c0, warp, g,
                                            tig);
}

} // namespace ninfer::ops::detail::sparse
