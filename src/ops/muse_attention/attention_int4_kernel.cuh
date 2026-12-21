#pragma once

// Global attention over the paged INT4-G32 cache without dequantizing K.
//
//   S = Q K^T runs on the stored 4-bit K codes with INT8 tensor-core MMAs (m16n8k32). The 32
//   dimensions of one quantization group are exactly the K extent of one MMA, so
//       q . k = sum_g scale_g(key) * ( sum_{d in g} q_d code_d  +  offset_g(key) * sum_{d in g} q_d )
//   needs one exact integer dot product per (row, key, group); scale and offset are applied to
//   the accumulator in FP32. Q is a 16-bit integer per element with one FP32 scale per query row
//   (two INT8 planes: high byte signed, low byte unsigned).
//   O += P V accumulates one key stage in FP16 (m16n8k16 f16 accumulate, P normalized to the
//   stage maximum of its row) and folds the stage into the FP32 accumulator.
//
// Numerical contract: the 16-bit query quantization moves a logit by at most
// 2^-16 * max|q_row| * sum_d |k_d| * scale (about 1e-4 nat at the model's operand ranges); the FP16
// stage accumulation requires sum over one stage of |P' V| < 65504, which holds for |V| < 1023.
#include "ops/muse_attention/attention_kernel.cuh"

namespace ninfer::ops::detail {

// Tile widths (query columns per CTA) that run the integer-code kernel.
template <int QT>
constexpr bool kMuseInt4CodeKernel = QT == 8;

constexpr int kMuseInt4KeyTile = 64; // keys per pipeline stage
constexpr int kMuseKcStride    = 80; // bytes per key of a staged K code tile (64 + 16: conflict-free)

template <int QT, int KTV>
struct MuseInt4Shape {
    static constexpr int kKeyTile = KTV; // keys per pipeline stage
    static constexpr int kWarps   = MuseMmaShape<QT>::kWarps;
    static constexpr int kMTiles  = MuseMmaShape<QT>::kMTiles;
    static constexpr int kThreads = MuseMmaShape<QT>::kThreads;
    static constexpr int kVBytes  = kKeyTile * kMuseLd * 2;      // dequantized V, FP16
    static constexpr int kKcBytes = kKeyTile * kMuseKcStride;    // raw K codes
    static constexpr int kKmBytes = kKeyTile * 32;               // K {scale[4], offset[4]} FP32
    static constexpr int kStageBytes = kVBytes + kKcBytes + kKmBytes;
    static constexpr std::size_t kSmemBytes = 2 * kStageBytes; // double-buffered
};

__device__ __forceinline__ void mma_s8u8(int (&c)[4], const std::uint32_t (&a)[4], std::uint32_t b0,
                                         std::uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_u8u8(int (&c)[4], const std::uint32_t (&a)[4], std::uint32_t b0,
                                         std::uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.u8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// FP16 operands, FP16 accumulate: c = {(row g: n 2t, 2t+1), (row g+8: n 2t, 2t+1)} as half2.
__device__ __forceinline__ void mma_16816_f16acc(std::uint32_t (&c)[2], const std::uint32_t (&a)[4],
                                                 std::uint32_t b0, std::uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                 "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(c[0]), "+r"(c[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Register-staged part of one key stage: V codes + V meta (dequantized by the storing thread)
// and K meta. Keys outside the range stay zero, which dequantizes to V = 0 and K scale = 0.
template <int Threads, int KT>
struct MuseInt4Stage {
    static constexpr int kVTasks = (KT * 4 + Threads - 1) / Threads;
    static constexpr int kMTasks = (KT + Threads - 1) / Threads;
    uint4 vcode[kVTasks];
    std::uint32_t vmeta[kVTasks];
    std::uint32_t kmeta[kMTasks][4];
};

template <int Threads, int KT>
__device__ __forceinline__ void muse_int4_stage_load(MuseInt4Stage<Threads, KT>& r,
                                                     const MuseKvDevice& kv, int row, int head,
                                                     int key0, int key_end, int tid) {
    const auto* vc = static_cast<const std::uint8_t*>(kv.v);
#pragma unroll
    for (int i = 0; i < MuseInt4Stage<Threads, KT>::kVTasks; ++i) {
        const int task = tid + i * Threads;
        const int key  = task >> 2;
        const int g    = task & 3;
        r.vcode[i]     = make_uint4(0, 0, 0, 0);
        r.vmeta[i]     = 0;
        if (task < KT * 4 && key0 + key < key_end) {
            const std::int64_t vec = muse_int4_vector_index(kv, row, head, key0 + key);
            r.vcode[i] = *reinterpret_cast<const uint4*>(vc + vec * 64 + g * 16);
            r.vmeta[i] = *reinterpret_cast<const std::uint32_t*>(kv.v_meta + vec * 8 + 2 * g);
        }
    }
#pragma unroll
    for (int i = 0; i < MuseInt4Stage<Threads, KT>::kMTasks; ++i) {
        const int key = tid + i * Threads;
#pragma unroll
        for (int g = 0; g < 4; ++g) r.kmeta[i][g] = 0;
        if (key < KT && key0 + key < key_end) {
            const std::int64_t vec = muse_int4_vector_index(kv, row, head, key0 + key);
            const auto* m = reinterpret_cast<const std::uint32_t*>(kv.k_meta + vec * 8);
#pragma unroll
            for (int g = 0; g < 4; ++g) r.kmeta[i][g] = m[g];
        }
    }
}

template <int Threads, int KT>
__device__ __forceinline__ void muse_int4_stage_store(const MuseInt4Stage<Threads, KT>& r,
                                                      __half* __restrict__ vs,
                                                      float* __restrict__ km, int tid) {
#pragma unroll
    for (int i = 0; i < MuseInt4Stage<Threads, KT>::kVTasks; ++i) {
        const int task = tid + i * Threads;
        if (task >= KT * 4) continue;
        const int key = task >> 2;
        const int g   = task & 3;
        __half* dst   = vs + key * kMuseLd + g * 32;
        const __half2 sm     = *reinterpret_cast<const __half2*>(&r.vmeta[i]);
        const __half2 scale2 = __half2half2(__low2half(sm));
        // (c + off) * scale evaluated as fma(c, scale, off * scale) in one packed FMA.
        const __half2 bias2 = __half2half2(__hmul(__high2half(sm), __low2half(sm)));
        const std::uint32_t words[4] = {r.vcode[i].x, r.vcode[i].y, r.vcode[i].z, r.vcode[i].w};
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
                out[p]           = *reinterpret_cast<const std::uint32_t*>(&v2);
            }
            *reinterpret_cast<uint4*>(dst + w * 8) = make_uint4(out[0], out[1], out[2], out[3]);
        }
    }
#pragma unroll
    for (int i = 0; i < MuseInt4Stage<Threads, KT>::kMTasks; ++i) {
        const int key = tid + i * Threads;
        if (key >= KT) continue;
        float2 so[4];
#pragma unroll
        for (int g = 0; g < 4; ++g)
            so[g] = __half22float2(*reinterpret_cast<const __half2*>(&r.kmeta[i][g]));
        float4* dst = reinterpret_cast<float4*>(km + key * 8);
        dst[0]      = make_float4(so[0].x, so[1].x, so[2].x, so[3].x); // scales
        dst[1]      = make_float4(so[0].y, so[1].y, so[2].y, so[3].y); // offsets
    }
}

template <int Threads, int KT>
__device__ __forceinline__ void muse_int4_issue_k_codes(const MuseKvDevice& kv, int row, int head,
                                                        int key0, int key_end,
                                                        unsigned char* __restrict__ kc, int tid) {
    const auto* kbase = static_cast<const std::uint8_t*>(kv.k);
#pragma unroll
    for (int task = tid; task < KT * 4; task += Threads) {
        const int key    = task >> 2;
        const int c      = task & 3;
        const bool valid = key0 + key < key_end;
        const void* src  = kbase;
        if (valid) src = kbase + muse_int4_vector_index(kv, row, head, key0 + key) * 64 + c * 16;
        cp_async16(kc + key * kMuseKcStride + c * 16, src, valid ? 16 : 0);
    }
}

// grid: x = query-column tile, y = KV split, z = batch*2 + kv head.
template <int QT, bool Direct, int KTV>
__launch_bounds__(MuseInt4Shape<QT, KTV>::kThreads) __global__
    void muse_attention_int4_kernel(MuseAttnArgs a) {
    static_assert(kMuseInt4CodeKernel<QT>, "qualified for full query tiles only");
    using Shape           = MuseInt4Shape<QT, KTV>;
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
    const std::int32_t* pos = a.positions + static_cast<std::int64_t>(T) * b;

    const int kmax        = pos[c0 + ncols - 1];
    const int total       = kmax + 1;
    const int chunk       = ((total + a.nsplit - 1) / a.nsplit + KT - 1) / KT * KT;
    const int range_begin = split * chunk;
    const int range_end   = min(range_begin + chunk, kmax + 1);
    const int n_iter      = range_end > range_begin ? (range_end - range_begin + KT - 1) / KT : 0;

    // ---- query operands: 16-bit integers in two INT8 planes, one FP32 scale per row ----
    // MMA k index 4*tig + j holds dimension 8*tig + 2j of the group and k index 16 + 4*tig + j
    // holds dimension 8*tig + 2j + 1, so one 32-bit word of K codes splits into both B registers.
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
    if (n_iter > 0) {
        muse_int4_stage_load<Threads, KT>(regs, a.kv, lane_row, h, range_begin, range_end, tid);
        muse_int4_issue_k_codes<Threads, KT>(a.kv, lane_row, h, range_begin, range_end,
                                             smem_raw + Shape::kVBytes, tid);
        cp_async_commit();
    }

    for (int it = 0; it < n_iter; ++it) {
        const int kb            = range_begin + it * KT;
        unsigned char* stage    = smem_raw + (it & 1) * Shape::kStageBytes;
        const __half* Vs        = reinterpret_cast<const __half*>(stage);
        const unsigned char* Kc = stage + Shape::kVBytes;
        const float* Km         = reinterpret_cast<const float*>(Kc + Shape::kKcBytes);

        // Publish this stage's register-staged operands, fetch the next stage's.
        muse_int4_stage_store<Threads, KT>(regs, reinterpret_cast<__half*>(stage),
                                           reinterpret_cast<float*>(stage + Shape::kVBytes +
                                                                    Shape::kKcBytes),
                                           tid);
        if (it + 1 < n_iter)
            muse_int4_stage_load<Threads, KT>(regs, a.kv, lane_row, h, kb + KT, range_end, tid);
        cp_async_wait_all();
        __syncthreads();
        if (it + 1 < n_iter) {
            muse_int4_issue_k_codes<Threads, KT>(
                a.kv, lane_row, h, kb + KT, range_end,
                smem_raw + ((it + 1) & 1) * Shape::kStageBytes + Shape::kVBytes, tid);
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
            // Every key of the stage is visible to this query column (the common case).
            const bool open = kb + KT <= range_end && kb + KT - 1 <= pq[mt];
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
                        const int kp  = kb + nt * 8 + 2 * tig + (e & 1);
                        const bool ok = kp < range_end && kp <= pq[mt];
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
    }

    muse_attention_epilogue<QT, MT, Direct>(a, acc, m_run, l_run, b, h, tile, split, c0, warp, g,
                                            tig);
}

} // namespace ninfer::ops::detail
