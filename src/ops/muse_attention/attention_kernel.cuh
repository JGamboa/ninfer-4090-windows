#pragma once

#include "ops/muse_attention/kv_addressing.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail {

struct MuseAttnArgs {
    const __nv_bfloat16* q;
    const __nv_bfloat16* gate;
    const std::int32_t* positions;
    const std::int32_t* rows;
    MuseKvDevice kv;
    int tokens;
    int window; // 0 = global
    int nsplit;
    float scale_log2;
    float* ws_acc;
    float* ws_m;
    float* ws_l;
    __nv_bfloat16* out;
};

// One CTA handles QT query columns (16 query heads of one KV head each = one 16-row MMA tile per
// column) of one KV head against one key range, QT in {1,2,4,8}. Warps split the m-tiles; the key
// range is streamed in tiles of 16 keys through a double-buffered shared-memory stage.
constexpr int kMuseLd      = 136; // bf16 elements per shared row (128 + 8 pad: conflict-free)

template <int QT>
struct MuseMmaShape {
    // QT = 8 (prefill): one m-tile per warp over 8 warps, so the softmax of one warp overlaps the
    // MMAs of the other warp on the same scheduler, and 32 keys per stage amortize the online
    // softmax rescale and the barrier.
    static constexpr int kKeyTile = QT == 8 ? 32 : 16; // keys per pipeline stage
    static constexpr int kRows    = 16 * QT;
    static constexpr int kWarps   = QT == 1 ? 1 : (QT <= 4 ? 2 : 8);
    static constexpr int kMTiles  = QT / kWarps; // m-tiles (columns) per warp
    static constexpr int kThreads = 32 * kWarps;
    static constexpr std::size_t kQBytes     = static_cast<std::size_t>(kRows) * kMuseLd * 2;
    static constexpr std::size_t kStageBytes = 2u * kKeyTile * kMuseLd * 2; // K + V
    static constexpr std::size_t kSmemBytes  = kQBytes + 2 * kStageBytes;
};

// Fp16=false: BF16 operands; Fp16=true: FP16 operands (INT4 profile; dequantized values and
// probabilities are FP16). Accumulation is FP32 in both.
template <bool Fp16>
__device__ __forceinline__ void mma_16816(float (&c)[4], const std::uint32_t (&a)[4],
                                          std::uint32_t b0, std::uint32_t b1) {
    if constexpr (Fp16) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    } else {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    }
}

__device__ __forceinline__ void ldmatrix_x4_trans(std::uint32_t (&r)[4], const void* smem) {
    const auto addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, int src_bytes) {
    const auto addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :
                 : "r"(addr), "l"(gmem), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n"); }

__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_group 0;\n"); }

__device__ __forceinline__ std::uint32_t pack_bf16(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const std::uint32_t*>(&v);
}

__device__ __forceinline__ std::uint32_t pack_f16(float lo, float hi) {
    const __half2 v = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const std::uint32_t*>(&v);
}

template <bool Fp16>
__device__ __forceinline__ std::uint32_t pack_operand(float lo, float hi) {
    return Fp16 ? pack_f16(lo, hi) : pack_bf16(lo, hi);
}

// 2^x by the hardware approximation (about 2 ulp, 2^-inf = 0). The build does not use fast-math,
// so exp2f would expand to the correctly rounded software sequence, which dominated the softmax.
__device__ __forceinline__ float muse_ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

// ---- BF16 tiles: cp.async, K tile 32 keys x 16 chunks followed by V -------------------------
template <MuseKvStorage Storage, int Threads, int KT>
__device__ __forceinline__ void muse_issue_tile_bf16(const MuseKvDevice& kv, int row, int head,
                                                     int key0, int key_end,
                                                     __nv_bfloat16* __restrict__ ks,
                                                     __nv_bfloat16* __restrict__ vs, int tid) {
    constexpr bool Ring = Storage == MuseKvStorage::SlidingRingBF16;
    const auto* kbase   = static_cast<const __nv_bfloat16*>(kv.k);
    const auto* vbase   = static_cast<const __nv_bfloat16*>(kv.v);
#pragma unroll 4
    for (int task = tid; task < 2 * KT * 16; task += Threads) {
        const bool is_v = task >= KT * 16;
        const int t     = task & (KT * 16 - 1);
        const int key   = t >> 4;
        const int c     = t & 15;
        const bool valid = key0 + key < key_end;
        const auto* base = is_v ? vbase : kbase;
        const void* src  = base;
        if (valid) src = base + muse_bf16_vector_offset<Ring>(kv, row, head, key0 + key) + c * 8;
        cp_async16((is_v ? vs : ks) + key * kMuseLd + c * 8, src, valid ? 16 : 0);
    }
}

// ---- INT4 tiles: register-staged, dequantized to BF16 in shared memory -----------------------
template <int Threads, int KT>
struct MuseInt4Regs {
    static constexpr int kTasks = 2 * KT * 4 / Threads; // K and V, 4 groups per key
    uint4 code[kTasks];
    std::uint32_t meta[kTasks];
    std::uint32_t valid;
};

template <int Threads, int KT>
__device__ __forceinline__ void muse_load_int4_regs(MuseInt4Regs<Threads, KT>& r, const MuseKvDevice& kv,
                                                    int row, int head, int key0, int key_end,
                                                    int tid) {
    const auto* kc = static_cast<const std::uint8_t*>(kv.k);
    const auto* vc = static_cast<const std::uint8_t*>(kv.v);
    r.valid        = 0;
#pragma unroll
    for (int i = 0; i < MuseInt4Regs<Threads, KT>::kTasks; ++i) {
        const int task  = tid + i * Threads;
        const bool is_v = task >= KT * 4;
        const int t     = task & (KT * 4 - 1);
        const int key   = t >> 2;
        const int g     = t & 3;
        r.code[i]       = make_uint4(0, 0, 0, 0);
        r.meta[i]       = 0;
        if (key0 + key < key_end) {
            r.valid |= 1u << i;
            const std::int64_t vec = muse_int4_vector_index(kv, row, head, key0 + key);
            r.code[i] = *reinterpret_cast<const uint4*>((is_v ? vc : kc) + vec * 64 + g * 16);
            r.meta[i] = *reinterpret_cast<const std::uint32_t*>((is_v ? kv.v_meta : kv.k_meta) +
                                                                  vec * 8 + 2 * g);
        }
    }
}

// Dequantizes to FP16 ((code + offset) * scale) with packed half2 math: the codes are exact in
// FP16 and offset/scale are the stored FP16 values; the product is a single FP16 rounding of
// (code*scale + offset*scale).
template <int Threads, int KT>
__device__ __forceinline__ void muse_store_int4_regs(const MuseInt4Regs<Threads, KT>& r,
                                                     __half* __restrict__ ks, __half* __restrict__ vs,
                                                     int tid) {
#pragma unroll
    for (int i = 0; i < MuseInt4Regs<Threads, KT>::kTasks; ++i) {
        const int task  = tid + i * Threads;
        const bool is_v = task >= KT * 4;
        const int t     = task & (KT * 4 - 1);
        const int key   = t >> 2;
        const int g     = t & 3;
        __half* dst     = (is_v ? vs : ks) + key * kMuseLd + g * 32;
        const __half2 sm = *reinterpret_cast<const __half2*>(&r.meta[i]);
        const __half2 scale2 = __half2half2(__low2half(sm));
        const __half off     = __high2half(sm);
        // (c + off) * scale evaluated as fma(c, scale, off * scale) in one packed FMA.
        const __half2 bias2 = __half2half2(__hmul(off, __low2half(sm)));
        const std::uint32_t words[4] = {r.code[i].x, r.code[i].y, r.code[i].z, r.code[i].w};
        const bool valid             = (r.valid >> i) & 1u;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            std::uint32_t out[4];
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                // byte p of word w = (dim 2j low nibble, dim 2j+1 high nibble)
                const std::uint32_t byte = (words[w] >> (8 * p)) & 0xffu;
                // half2 {1024+lo, 1024+hi}: exponent trick, exact for 0..15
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

// Finishes one CTA: normalizes, applies the sigmoid gate and writes BF16 (Direct), or writes the
// (m, l, acc) partials of its rows for the reduce kernel.
template <int QT, int MT, bool Direct>
__device__ __forceinline__ void muse_attention_epilogue(const MuseAttnArgs& a, float (&acc)[MT][16][4],
                                                        float (&m_run)[MT][2], float (&l_run)[MT][2],
                                                        int b, int h, int tile, int split, int c0,
                                                        int warp, int g, int tig) {
    const int T = a.tokens;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            float l = l_run[mt][half];
            l += __shfl_xor_sync(0xffffffffu, l, 1);
            l += __shfl_xor_sync(0xffffffffu, l, 2);
            l_run[mt][half] = l;
        }

    if constexpr (Direct) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int col = c0 + warp * MT + mt;
            if (col >= T) continue;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int head  = h * 16 + g + 8 * half;
                const float l   = l_run[mt][half];
                const float inv = l > 0.0F ? 1.0F / l : 0.0F;
                const std::int64_t base =
                    ((static_cast<std::int64_t>(b) * T + col) * 32 + head) * 128;
#pragma unroll
                for (int nd = 0; nd < 16; ++nd) {
                    const int d = nd * 8 + 2 * tig;
                    const float2 gt = __bfloat1622float2(
                        *reinterpret_cast<const __nv_bfloat162*>(a.gate + base + d));
                    const float s0 = 1.0F / (1.0F + expf(-gt.x));
                    const float s1 = 1.0F / (1.0F + expf(-gt.y));
                    *reinterpret_cast<std::uint32_t*>(a.out + base + d) =
                        pack_bf16(acc[mt][nd][half * 2] * inv * s0,
                                  acc[mt][nd][half * 2 + 1] * inv * s1);
                }
            }
        }
    } else {
        const int ntiles = gridDim.x;
        constexpr int Rows = 16 * QT;
        const std::int64_t part =
            ((static_cast<std::int64_t>(b) * ntiles + tile) * 2 + h) * a.nsplit + split;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int rl = (warp * MT + mt) * 16 + g + 8 * half;
                if (tig == 0) {
                    a.ws_m[part * Rows + rl] = m_run[mt][half];
                    a.ws_l[part * Rows + rl] = l_run[mt][half];
                }
                float* dst = a.ws_acc + (part * Rows + rl) * 128;
#pragma unroll
                for (int nd = 0; nd < 16; ++nd)
                    *reinterpret_cast<float2*>(dst + nd * 8 + 2 * tig) =
                        make_float2(acc[mt][nd][half * 2], acc[mt][nd][half * 2 + 1]);
            }
    }
}

// grid: x = query-column tile, y = KV split, z = batch*2 + kv head.
template <int QT, MuseKvStorage Storage, bool Direct>
__launch_bounds__(MuseMmaShape<QT>::kThreads) __global__ void muse_attention_kernel(MuseAttnArgs a) {
    using Shape            = MuseMmaShape<QT>;
    constexpr int Rows     = Shape::kRows;
    constexpr int Threads  = Shape::kThreads;
    constexpr int MT       = Shape::kMTiles;
    constexpr int KT       = Shape::kKeyTile;
    constexpr int NT       = KT / 8;
    constexpr int NKQ      = KT / 16;
    constexpr bool IsInt4  = Storage == MuseKvStorage::PagedInt4G32;
    constexpr bool Fp16    = IsInt4;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto* Qs = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    auto* stage_base = reinterpret_cast<__nv_bfloat16*>(smem_raw + Shape::kQBytes);
    (void)Qs;
    constexpr int kStageElems = 2 * KT * kMuseLd;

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

    const int pfirst = pos[c0];
    const int plast  = pos[c0 + ncols - 1];
    const int kmin   = a.window > 0 ? max(0, pfirst - a.window + 1) : 0;
    const int kmax   = plast;
    const int total  = kmax - kmin + 1;
    const int chunk  = ((total + a.nsplit - 1) / a.nsplit + KT - 1) / KT * KT;
    const int range_begin = kmin + split * chunk;
    const int range_end   = min(range_begin + chunk, kmax + 1);
    const int n_iter      = range_end > range_begin ? (range_end - range_begin + KT - 1) / KT : 0;

    // Query tile (BF16) -> shared memory.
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
            // BF16 -> FP16 (exact for the magnitudes of a normalized, scaled query)
            const __nv_bfloat162* hv = reinterpret_cast<const __nv_bfloat162*>(&value);
            std::uint32_t w[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __bfloat1622float2(hv[i]);
                w[i]           = pack_f16(f.x, f.y);
            }
            value = make_uint4(w[0], w[1], w[2], w[3]);
        }
        *reinterpret_cast<uint4*>(Qs + r * kMuseLd + cc * 8) = value;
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

    MuseInt4Regs<Threads, KT> regs;
    if (n_iter > 0) {
        if constexpr (IsInt4) {
            muse_load_int4_regs<Threads, KT>(regs, a.kv, lane_row, h, range_begin, range_end, tid);
        } else {
            muse_issue_tile_bf16<Storage, Threads, KT>(a.kv, lane_row, h, range_begin, range_end,
                                                   stage_base, stage_base + KT * kMuseLd, tid);
            cp_async_commit();
        }
    }

    for (int it = 0; it < n_iter; ++it) {
        const int kb = range_begin + it * KT;
        __nv_bfloat16* Ks = stage_base + (it & 1) * kStageElems;
        __nv_bfloat16* Vs = Ks + KT * kMuseLd;
        if constexpr (IsInt4) {
            muse_store_int4_regs<Threads, KT>(regs, reinterpret_cast<__half*>(Ks), reinterpret_cast<__half*>(Vs), tid);
            if (it + 1 < n_iter)
                muse_load_int4_regs<Threads, KT>(regs, a.kv, lane_row, h, kb + KT, range_end, tid);
            __syncthreads();
        } else {
            cp_async_wait_all();
            __syncthreads();
            if (it + 1 < n_iter) {
                __nv_bfloat16* Kn = stage_base + ((it + 1) & 1) * kStageElems;
                muse_issue_tile_bf16<Storage, Threads, KT>(a.kv, lane_row, h, kb + KT, range_end,
                                                       Kn, Kn + KT * kMuseLd, tid);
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
                const __nv_bfloat16* qrow = Qs + ((warp * MT + mt) * 16 + g) * kMuseLd + ks * 16 + 2 * tig;
                af[mt][0] = *reinterpret_cast<const std::uint32_t*>(qrow);
                af[mt][1] = *reinterpret_cast<const std::uint32_t*>(qrow + 8 * kMuseLd);
                af[mt][2] = *reinterpret_cast<const std::uint32_t*>(qrow + 8);
                af[mt][3] = *reinterpret_cast<const std::uint32_t*>(qrow + 8 * kMuseLd + 8);
            }
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const __nv_bfloat16* krow = Ks + (nt * 8 + g) * kMuseLd + ks * 16 + 2 * tig;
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
            // A stage whose keys are all visible to this column (every stage but the causal
            // front, the range end and the window edge) needs no per-key mask.
            const bool open = kb + KT <= range_end && kb + KT - 1 <= pq[mt] &&
                              (a.window == 0 || pq[mt] - kb < a.window);
            if (open) {
#pragma unroll
                for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float v = s[mt][nt][e] * a.scale_log2;
                        s[mt][nt][e]  = v;
                        mx[e >> 1]    = fmaxf(mx[e >> 1], v);
                    }
            } else {
#pragma unroll
                for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int kp  = kb + nt * 8 + 2 * tig + j;
                        const bool ok = kp < range_end && kp <= pq[mt] &&
                                        (a.window == 0 || pq[mt] - kp < a.window);
#pragma unroll
                        for (int half = 0; half < 2; ++half) {
                            const float v =
                                ok ? s[mt][nt][half * 2 + j] * a.scale_log2 : -CUDART_INF_F;
                            s[mt][nt][half * 2 + j] = v;
                            mx[half]                = fmaxf(mx[half], v);
                        }
                    }
            }
            float alpha[2];
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                mx[half] = fmaxf(mx[half], __shfl_xor_sync(0xffffffffu, mx[half], 1));
                mx[half] = fmaxf(mx[half], __shfl_xor_sync(0xffffffffu, mx[half], 2));
                const float m_old = m_run[mt][half];
                const float m_new = fmaxf(m_old, mx[half]);
                const bool dead   = m_new == -CUDART_INF_F;
                alpha[half]       = m_new > m_old ? muse_ex2(m_old - m_new) : 1.0F;
                m_run[mt][half]   = m_new;
                float lsum        = 0.0F;
#pragma unroll
                for (int nt = 0; nt < NT; ++nt)
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        float& v = s[mt][nt][half * 2 + j];
                        v        = dead ? 0.0F : muse_ex2(v - m_new);
                        lsum += v;
                    }
                l_run[mt][half] = l_run[mt][half] * alpha[half] + lsum;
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
                const int mi  = lane >> 3;
                const int r8  = lane & 7;
                const __nv_bfloat16* vp =
                    Vs + (kq * 16 + (mi & 1) * 8 + r8) * kMuseLd + ndp * 16 + (mi >> 1) * 8;
                ldmatrix_x4_trans(vb, vp);
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    mma_16816<Fp16>(acc[mt][2 * ndp], pa[mt][kq], vb[0], vb[1]);
                    mma_16816<Fp16>(acc[mt][2 * ndp + 1], pa[mt][kq], vb[2], vb[3]);
                }
            }
        }
    }

    muse_attention_epilogue<QT, MT, Direct>(a, acc, m_run, l_run, b, h, tile, split, c0, warp, g,
                                            tig);
}

// Merges the split partials of one (tile, kv head, batch, row) and applies the sigmoid gate.
// grid: x = row within the tile, y = tile*2 + kv head, z = batch; block: 256 threads.
template <int QT>
__launch_bounds__(256) __global__ void muse_attention_reduce_kernel(MuseAttnArgs a) {
    constexpr int Rows = 16 * QT;
    __shared__ float weights[512];
    __shared__ float red[8];
    __shared__ float4 buf[8][32];
    const int tid   = threadIdx.x;
    const int r     = blockIdx.x;
    const int tile  = blockIdx.y >> 1;
    const int h     = blockIdx.y & 1;
    const int b     = blockIdx.z;
    const int T     = a.tokens;
    const int col   = tile * QT + (r >> 4);
    if (col >= T) return;
    const int ntiles = (T + QT - 1) / QT;
    const std::int64_t part0 = ((static_cast<std::int64_t>(b) * ntiles + tile) * 2 + h) * a.nsplit;

    float mloc = -CUDART_INF_F;
    for (int s = tid; s < a.nsplit; s += 256) mloc = fmaxf(mloc, a.ws_m[(part0 + s) * Rows + r]);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) mloc = fmaxf(mloc, __shfl_xor_sync(0xffffffffu, mloc, off));
    if ((tid & 31) == 0) red[tid >> 5] = mloc;
    __syncthreads();
    float gm = red[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) gm = fmaxf(gm, red[i]);
    __syncthreads();

    float lloc = 0.0F;
    for (int s = tid; s < a.nsplit; s += 256) {
        const float ms = a.ws_m[(part0 + s) * Rows + r];
        const float w  = ms == -CUDART_INF_F ? 0.0F : muse_ex2(ms - gm);
        weights[s]     = w;
        lloc += a.ws_l[(part0 + s) * Rows + r] * w;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) lloc += __shfl_xor_sync(0xffffffffu, lloc, off);
    if ((tid & 31) == 0) red[tid >> 5] = lloc;
    __syncthreads();
    float den = 0.0F;
#pragma unroll
    for (int i = 0; i < 8; ++i) den += red[i];

    const int sub = tid >> 5;
    const int dl  = tid & 31;
    float4 v4     = make_float4(0.F, 0.F, 0.F, 0.F);
    if (gm != -CUDART_INF_F) {
        for (int s = sub; s < a.nsplit; s += 8) {
            const float w  = weights[s];
            const float4 x = *reinterpret_cast<const float4*>(
                a.ws_acc + ((part0 + s) * Rows + r) * 128 + dl * 4);
            v4.x += x.x * w;
            v4.y += x.y * w;
            v4.z += x.z * w;
            v4.w += x.w * w;
        }
    }
    buf[sub][dl] = v4;
    __syncthreads();
    if (sub == 0) {
        float4 t = buf[0][dl];
#pragma unroll
        for (int i = 1; i < 8; ++i) {
            t.x += buf[i][dl].x;
            t.y += buf[i][dl].y;
            t.z += buf[i][dl].z;
            t.w += buf[i][dl].w;
        }
        const float inv = den > 0.0F ? 1.0F / den : 0.0F;
        const int head  = h * 16 + (r & 15);
        const std::int64_t idx = (((static_cast<std::int64_t>(b) * T + col) * 32 + head) * 128) + dl * 4;
        const uint2 graw = *reinterpret_cast<const uint2*>(a.gate + idx);
        const float2 g01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.x));
        const float2 g23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.y));
        const float s0 = 1.0F / (1.0F + expf(-g01.x)), s1 = 1.0F / (1.0F + expf(-g01.y));
        const float s2 = 1.0F / (1.0F + expf(-g23.x)), s3 = 1.0F / (1.0F + expf(-g23.y));
        uint2 o;
        o.x = pack_bf16(t.x * inv * s0, t.y * inv * s1);
        o.y = pack_bf16(t.z * inv * s2, t.w * inv * s3);
        *reinterpret_cast<uint2*>(a.out + idx) = o;
    }
}

} // namespace ninfer::ops::detail
