#pragma once

// Block-sparse global attention over the paged INT4-G32 cache without dequantizing K: the
// integer-code arithmetic of attention_int4_kernel.cuh (S = Q K^T on the stored 4-bit codes with
// INT8 MMAs, O += P V accumulated in FP16 per stage and folded in FP32; same numerical contract)
// with the keys streamed from a per-tile block list. One pipeline stage is exactly one listed
// 64-token block, i.e. one physical page: a stage is contiguous in every cache plane.
//
// The tensor-core wrappers, the stage layout and dequantization, and the epilogue are the exact
// kernel's own; this file holds the key addressing through the list and the stage loop.
#include "ops/muse_attention/attention_int4_kernel.cuh"
#include "ops/muse_attention/sparse_kernels.cuh"

namespace ninfer::ops::detail::sparse {

constexpr int kSpInt4Columns = 8; // query columns per CTA
using SpInt4Shape = MuseInt4Shape<kSpInt4Columns, kMuseInt4KeyTile>;
static_assert(kMuseInt4KeyTile == 64, "one stage is one 64-token block");

// One listed block as a pipeline stage: first vector index in the planes and the number of keys
// any query of the tile can see (keys past the tile's last position are never read).
struct SpInt4Block {
    std::int64_t vec0;
    int pos0;
    int nvalid;
};

__device__ __forceinline__ SpInt4Block sp_int4_block(const SparseArgs& a, const std::int32_t* list,
                                                     int lane_row, int head, int index, int kmax) {
    SpInt4Block t;
    const int blk  = list[index];
    const int page = a.kv.block_tables[blk + static_cast<std::int64_t>(a.kv.table_stride) * lane_row];
    t.pos0         = blk * 64;
    t.vec0         = 64LL * (page + static_cast<std::int64_t>(a.kv.pages) * head);
    t.nvalid       = max(0, min(64, kmax - t.pos0 + 1));
    return t;
}

// Register-staged part of a stage (V codes + meta, K meta); keys >= nvalid stay zero, which
// dequantizes to V = 0 and K scale = 0.
template <int Threads, int KT>
__device__ __forceinline__ void sp_int4_stage_load(MuseInt4Stage<Threads, KT>& r,
                                                   const MuseKvDevice& kv, const SpInt4Block& blk,
                                                   int tid) {
    const auto* vc = static_cast<const std::uint8_t*>(kv.v);
#pragma unroll
    for (int i = 0; i < MuseInt4Stage<Threads, KT>::kVTasks; ++i) {
        const int task = tid + i * Threads;
        const int key  = task >> 2;
        const int g    = task & 3;
        r.vcode[i]     = make_uint4(0, 0, 0, 0);
        r.vmeta[i]     = 0;
        if (task < KT * 4 && key < blk.nvalid) {
            const std::int64_t vec = blk.vec0 + key;
            r.vcode[i] = *reinterpret_cast<const uint4*>(vc + vec * 64 + g * 16);
            r.vmeta[i] = *reinterpret_cast<const std::uint32_t*>(kv.v_meta + vec * 8 + 2 * g);
        }
    }
#pragma unroll
    for (int i = 0; i < MuseInt4Stage<Threads, KT>::kMTasks; ++i) {
        const int key = tid + i * Threads;
#pragma unroll
        for (int g = 0; g < 4; ++g) r.kmeta[i][g] = 0;
        if (key < KT && key < blk.nvalid) {
            const auto* m = reinterpret_cast<const std::uint32_t*>(kv.k_meta + (blk.vec0 + key) * 8);
#pragma unroll
            for (int g = 0; g < 4; ++g) r.kmeta[i][g] = m[g];
        }
    }
}

template <int Threads, int KT>
__device__ __forceinline__ void sp_int4_issue_k_codes(const MuseKvDevice& kv, const SpInt4Block& blk,
                                                      unsigned char* __restrict__ kc, int tid) {
    const auto* kbase = static_cast<const std::uint8_t*>(kv.k);
#pragma unroll
    for (int task = tid; task < KT * 4; task += Threads) {
        const int key    = task >> 2;
        const int c      = task & 3;
        const bool valid = key < blk.nvalid;
        const void* src  = kbase;
        if (valid) src = kbase + (blk.vec0 + key) * 64 + c * 16;
        cp_async16(kc + key * kMuseKcStride + c * 16, src, valid ? 16 : 0);
    }
}

// grid: x = query-column tile, y = block split, z = batch*2 + kv head.
template <bool Direct>
__launch_bounds__(SpInt4Shape::kThreads) __global__ void sp_attend_int4_kernel(SparseArgs a) {
    constexpr int QT      = kSpInt4Columns;
    using Shape           = SpInt4Shape;
    constexpr int Threads = Shape::kThreads;
    constexpr int MT      = Shape::kMTiles;
    constexpr int KT      = Shape::kKeyTile;
    constexpr int NT      = KT / 8;
    constexpr int NKQ     = KT / 16;
    constexpr int NB      = 2; // n-tiles per batch of independent integer MMAs

    extern __shared__ __align__(16) unsigned char smem_raw[];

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
    const std::int32_t* pos  = a.positions + static_cast<std::int64_t>(T) * b;
    const std::int64_t part  = (static_cast<std::int64_t>(b) * gridDim.x + tile) * 2 + h;
    const std::int32_t* list = a.lists + part * a.list_stride;

    const int kmax      = pos[c0 + ncols - 1];
    const int nblocks   = a.counts[part];
    const int chunk     = (nblocks + a.nsplit - 1) / a.nsplit;
    const int blk_begin = split * chunk;
    const int n_iter    = max(0, min(blk_begin + chunk, nblocks) - blk_begin);

    // ---- query operands: 16-bit integers in two INT8 planes, one FP32 scale per row
    // (attention_int4_kernel.cuh: MMA k index 4*tig + j is dimension 8*tig + 2j of the group and
    // k index 16 + 4*tig + j is dimension 8*tig + 2j + 1) ----
    std::uint32_t qa[MT][4][2][4]; // [m-tile][group][plane: high, low][A register]
    float qsum[MT][2][4];          // sum of the integer query over one group
    float rscale[MT][2];           // scale_log2 * query scale
    int pq[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int col = c0 + warp * MT + mt;
        pq[mt]        = col < T ? pos[col] : -1;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int head = h * 16 + g + 8 * half;
            const std::int64_t idx = (static_cast<std::int64_t>(b) * T + col) * 32 + head;
            float f[4][8];
            float amax = 0.0F;
#pragma unroll
            for (int grp = 0; grp < 4; ++grp) {
                uint4 raw = make_uint4(0, 0, 0, 0);
                if (col < T)
                    raw = *reinterpret_cast<const uint4*>(a.q + idx * 128 + grp * 32 + 8 * tig);
                const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 v    = __bfloat1622float2(hv[i]);
                    f[grp][2 * i]     = v.x;
                    f[grp][2 * i + 1] = v.y;
                    amax              = fmaxf(amax, fmaxf(fabsf(v.x), fabsf(v.y)));
                }
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            const float inv  = amax > 0.0F ? 32767.0F / amax : 0.0F;
            rscale[mt][half] = a.scale_log2 * (amax * (1.0F / 32767.0F));
#pragma unroll
            for (int grp = 0; grp < 4; ++grp) {
                int sum = 0;
                std::uint32_t hi_e = 0, hi_o = 0, lo_e = 0, lo_o = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int qe = __float2int_rn(f[grp][2 * j] * inv);
                    const int qo = __float2int_rn(f[grp][2 * j + 1] * inv);
                    sum += qe + qo;
                    hi_e |= (static_cast<std::uint32_t>(qe >> 8) & 0xffu) << (8 * j);
                    hi_o |= (static_cast<std::uint32_t>(qo >> 8) & 0xffu) << (8 * j);
                    lo_e |= (static_cast<std::uint32_t>(qe) & 0xffu) << (8 * j);
                    lo_o |= (static_cast<std::uint32_t>(qo) & 0xffu) << (8 * j);
                }
                sum += __shfl_xor_sync(0xffffffffu, sum, 1);
                sum += __shfl_xor_sync(0xffffffffu, sum, 2);
                qsum[mt][half][grp]      = static_cast<float>(sum);
                qa[mt][grp][0][half]     = hi_e;
                qa[mt][grp][0][2 + half] = hi_o;
                qa[mt][grp][1][half]     = lo_e;
                qa[mt][grp][1][2 + half] = lo_o;
            }
        }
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

    MuseInt4Stage<Threads, KT> regs;
    SpInt4Block cur{0, 0, 0};
    SpInt4Block nxt{0, 0, 0};
    if (n_iter > 0) {
        cur = sp_int4_block(a, list, lane_row, h, blk_begin, kmax);
        sp_int4_stage_load<Threads, KT>(regs, a.kv, cur, tid);
        sp_int4_issue_k_codes<Threads, KT>(a.kv, cur, smem_raw + Shape::kVBytes, tid);
        cp_async_commit();
    }

    for (int it = 0; it < n_iter; ++it) {
        unsigned char* stage    = smem_raw + (it & 1) * Shape::kStageBytes;
        const __half* Vs        = reinterpret_cast<const __half*>(stage);
        const unsigned char* Kc = stage + Shape::kVBytes;
        const float* Km         = reinterpret_cast<const float*>(Kc + Shape::kKcBytes);

        // Publish this stage's register-staged operands, fetch the next stage's.
        muse_int4_stage_store<Threads, KT>(regs, reinterpret_cast<__half*>(stage),
                                           reinterpret_cast<float*>(stage + Shape::kVBytes +
                                                                    Shape::kKcBytes),
                                           tid);
        if (it + 1 < n_iter) {
            nxt = sp_int4_block(a, list, lane_row, h, blk_begin + it + 1, kmax);
            sp_int4_stage_load<Threads, KT>(regs, a.kv, nxt, tid);
        }
        cp_async_wait_all();
        __syncthreads();
        if (it + 1 < n_iter) {
            sp_int4_issue_k_codes<Threads, KT>(
                a.kv, nxt, smem_raw + ((it + 1) & 1) * Shape::kStageBytes + Shape::kVBytes, tid);
            cp_async_commit();
        }

        // ---- S = Q K^T on the integer codes ----
        float s[MT][NT][4];
#pragma unroll
        for (int nb = 0; nb < NT; nb += NB) {
            int ci[MT][NB][4][4];
            std::uint32_t bw[NB][4][2];
#pragma unroll
            for (int q = 0; q < NB; ++q)
#pragma unroll
                for (int grp = 0; grp < 4; ++grp) {
                    const std::uint32_t word = *reinterpret_cast<const std::uint32_t*>(
                        Kc + ((nb + q) * 8 + g) * kMuseKcStride + grp * 16 + 4 * tig);
                    bw[q][grp][0] = word & 0x0f0f0f0fu;
                    bw[q][grp][1] = (word >> 4) & 0x0f0f0f0fu;
                }
#pragma unroll
            for (int q = 0; q < NB; ++q)
#pragma unroll
                for (int grp = 0; grp < 4; ++grp)
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
                        for (int e = 0; e < 4; ++e) ci[mt][q][grp][e] = 0;
                        mma_s8u8(ci[mt][q][grp], qa[mt][grp][0], bw[q][grp][0], bw[q][grp][1]);
                    }
#pragma unroll
            for (int q = 0; q < NB; ++q)
#pragma unroll
                for (int grp = 0; grp < 4; ++grp)
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
                        for (int e = 0; e < 4; ++e) ci[mt][q][grp][e] <<= 8;
                        mma_u8u8(ci[mt][q][grp], qa[mt][grp][1], bw[q][grp][0], bw[q][grp][1]);
                    }
#pragma unroll
            for (int q = 0; q < NB; ++q) {
                const int nt = nb + q;
                // accumulator columns 2*tig and 2*tig + 1 of this n-tile
                const float4* kmeta = reinterpret_cast<const float4*>(Km + (nt * 8 + 2 * tig) * 8);
                const float4 sc4[2] = {kmeta[0], kmeta[2]};
                const float4 of4[2] = {kmeta[1], kmeta[3]};
                const float sc[2][4] = {{sc4[0].x, sc4[0].y, sc4[0].z, sc4[0].w},
                                        {sc4[1].x, sc4[1].y, sc4[1].z, sc4[1].w}};
                const float of[2][4] = {{of4[0].x, of4[0].y, of4[0].z, of4[0].w},
                                        {of4[1].x, of4[1].y, of4[1].z, of4[1].w}};
#pragma unroll
                for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                    for (int e = 0; e < 4; ++e) s[mt][nt][e] = 0.0F;
#pragma unroll
                for (int grp = 0; grp < 4; ++grp)
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const int half = e >> 1;
                            const int j    = e & 1;
                            const float t  = fmaf(of[j][grp], qsum[mt][half][grp],
                                                  static_cast<float>(ci[mt][q][grp][e]));
                            s[mt][nt][e]   = fmaf(sc[j][grp], t, s[mt][nt][e]);
                        }
            }
        }

        // ---- mask + online softmax (log2 domain); P is normalized to the stage maximum of its
        // row, so the FP16 operands and the FP16 stage accumulation keep full precision ----
        std::uint32_t pa[MT][NKQ][4];
        float wfold[MT][2];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            float mx[2] = {-CUDART_INF_F, -CUDART_INF_F};
            // Every key of the block is visible to this query column (the common case).
            const bool open = cur.pos0 + KT - 1 <= pq[mt];
            if (open) {
#pragma unroll
                for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float v = s[mt][nt][e] * rscale[mt][e >> 1];
                        s[mt][nt][e]  = v;
                        mx[e >> 1]    = fmaxf(mx[e >> 1], v);
                    }
            } else {
#pragma unroll
                for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int kp  = cur.pos0 + nt * 8 + 2 * tig + (e & 1);
                        const bool ok = kp <= pq[mt];
                        const float v = ok ? s[mt][nt][e] * rscale[mt][e >> 1] : -CUDART_INF_F;
                        s[mt][nt][e]  = v;
                        mx[e >> 1]    = fmaxf(mx[e >> 1], v);
                    }
            }
            float alpha[2];
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                mx[half] = fmaxf(mx[half], __shfl_xor_sync(0xffffffffu, mx[half], 1));
                mx[half] = fmaxf(mx[half], __shfl_xor_sync(0xffffffffu, mx[half], 2));
                const float m_old = m_run[mt][half];
                const float m_new = fmaxf(m_old, mx[half]);
                const bool dead   = mx[half] == -CUDART_INF_F;
                alpha[half]       = m_new > m_old ? muse_ex2(m_old - m_new) : 1.0F;
                wfold[mt][half]   = dead ? 0.0F : muse_ex2(mx[half] - m_new);
                m_run[mt][half]   = m_new;
                float lsum        = 0.0F;
#pragma unroll
                for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        float& v = s[mt][nt][half * 2 + j];
                        v        = dead ? 0.0F : muse_ex2(v - mx[half]);
                        lsum += v;
                    }
                l_run[mt][half] = fmaf(wfold[mt][half], lsum, l_run[mt][half] * alpha[half]);
            }
            // The running maximum of a row rarely moves after its first stages.
            if (alpha[0] != 1.0F || alpha[1] != 1.0F) {
#pragma unroll
                for (int nd = 0; nd < 16; ++nd) {
                    acc[mt][nd][0] *= alpha[0];
                    acc[mt][nd][1] *= alpha[0];
                    acc[mt][nd][2] *= alpha[1];
                    acc[mt][nd][3] *= alpha[1];
                }
            }
#pragma unroll
            for (int kq = 0; kq < NKQ; ++kq) {
                pa[mt][kq][0] = pack_f16(s[mt][2 * kq][0], s[mt][2 * kq][1]);
                pa[mt][kq][1] = pack_f16(s[mt][2 * kq][2], s[mt][2 * kq][3]);
                pa[mt][kq][2] = pack_f16(s[mt][2 * kq + 1][0], s[mt][2 * kq + 1][1]);
                pa[mt][kq][3] = pack_f16(s[mt][2 * kq + 1][2], s[mt][2 * kq + 1][3]);
            }
        }

        // ---- O += P V: FP16 accumulation over the stage, FP32 fold ----
        std::uint32_t pc[MT][16][2];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int nd = 0; nd < 16; ++nd) pc[mt][nd][0] = pc[mt][nd][1] = 0u;
#pragma unroll
        for (int kq = 0; kq < NKQ; ++kq) {
#pragma unroll
            for (int ndp = 0; ndp < 8; ++ndp) {
                std::uint32_t vb[4];
                const int mi = lane >> 3;
                const int r8 = lane & 7;
                const __half* vp =
                    Vs + (kq * 16 + (mi & 1) * 8 + r8) * kMuseLd + ndp * 16 + (mi >> 1) * 8;
                ldmatrix_x4_trans(vb, vp);
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    mma_16816_f16acc(pc[mt][2 * ndp], pa[mt][kq], vb[0], vb[1]);
                    mma_16816_f16acc(pc[mt][2 * ndp + 1], pa[mt][kq], vb[2], vb[3]);
                }
            }
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int nd = 0; nd < 16; ++nd) {
                const float2 r0 = __half22float2(*reinterpret_cast<const __half2*>(&pc[mt][nd][0]));
                const float2 r1 = __half22float2(*reinterpret_cast<const __half2*>(&pc[mt][nd][1]));
                acc[mt][nd][0] = fmaf(wfold[mt][0], r0.x, acc[mt][nd][0]);
                acc[mt][nd][1] = fmaf(wfold[mt][0], r0.y, acc[mt][nd][1]);
                acc[mt][nd][2] = fmaf(wfold[mt][1], r1.x, acc[mt][nd][2]);
                acc[mt][nd][3] = fmaf(wfold[mt][1], r1.y, acc[mt][nd][3]);
            }
        cur = nxt;
    }

    const MuseAttnArgs ea = sp_exact_args(a);
    muse_attention_epilogue<QT, MT, Direct>(ea, acc, m_run, l_run, b, h, tile, split, c0, warp, g,
                                            tig);
}

} // namespace ninfer::ops::detail::sparse
