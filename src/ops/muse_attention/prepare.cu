#include "core/device.h"
#include "ops/muse_attention/kv_addressing.cuh"
#include "ops/muse_attention/launch.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace ninfer::ops::detail {
namespace {

constexpr int kWarps = 18; // 36 head vectors per token, two per warp

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) x += __shfl_xor_sync(0xffffffffu, x, offset);
    return x;
}

__device__ __forceinline__ float warp_min(float x) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        x = fminf(x, __shfl_xor_sync(0xffffffffu, x, offset));
    return x;
}

__device__ __forceinline__ float warp_max(float x) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, offset));
    return x;
}

// Lane l holds dimensions l, l+32, l+64, l+96 of one head vector. The INT4 group g is exactly the
// j == g register of the 32 lanes. Codes: byte c holds dims 2c (low nibble) and 2c+1 (high).
__device__ __forceinline__ void encode_int4_vector(const float (&x)[4], int lane,
                                                   std::uint8_t* __restrict__ codes,
                                                   __half* __restrict__ meta) {
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const float lo   = warp_min(x[g]);
        const float hi   = warp_max(x[g]);
        const float span = (hi - lo > 0.0F) ? (hi - lo) : fabsf(hi);
        const __half scale_h = __float2half_rn(fmaxf(span / 15.0F, 5.9604644775390625e-08F));
        const float s        = __half2float(scale_h);
        const __half off_h   = __float2half_rn(lo / s);
        const float o        = __half2float(off_h);
        const float t        = rintf(x[g] / s - o);
        const int code       = static_cast<int>(fminf(fmaxf(t, 0.0F), 15.0F));
        const int next       = __shfl_down_sync(0xffffffffu, code, 1);
        if ((lane & 1) == 0) codes[16 * g + (lane >> 1)] = static_cast<std::uint8_t>(code | (next << 4));
        if (lane == 0) {
            meta[2 * g]     = scale_h;
            meta[2 * g + 1] = off_h;
        }
    }
}

template <MuseKvStorage Storage>
__device__ __forceinline__ void store_kv_vector(const MuseKvDevice& kv, const float (&x)[4],
                                                bool is_v, int row, int head, int position,
                                                int lane) {
    // x holds BF16-representable values (already rounded for K).
    if constexpr (Storage == MuseKvStorage::PagedInt4G32) {
        const std::int64_t vec = muse_int4_vector_index(kv, row, head, position);
        auto* codes = static_cast<std::uint8_t*>(is_v ? kv.v : kv.k) + vec * 64;
        __half* meta = (is_v ? kv.v_meta : kv.k_meta) + vec * 8;
        encode_int4_vector(x, lane, codes, meta);
    } else {
        constexpr bool Ring = Storage == MuseKvStorage::SlidingRingBF16;
        const std::int64_t base = muse_bf16_vector_offset<Ring>(kv, row, head, position);
        auto* dst = static_cast<__nv_bfloat16*>(is_v ? kv.v : kv.k) + base;
#pragma unroll
        for (int j = 0; j < 4; ++j) dst[lane + 32 * j] = __float2bfloat16_rn(x[j]);
    }
}

template <MuseKvStorage Storage>
__launch_bounds__(kWarps * 32) __global__
    void muse_qk_prepare_kernel(const std::int32_t* __restrict__ positions,
                                const std::int32_t* __restrict__ rows,
                                const std::int32_t* __restrict__ valid_columns,
                                __nv_bfloat16* __restrict__ q,
                                const __nv_bfloat16* __restrict__ k,
                                const __nv_bfloat16* __restrict__ v, MuseKvDevice kv, int tokens,
                                float q_scale, float eps, double theta, bool rope) {
    __shared__ float cos_table[64];
    __shared__ float sin_table[64];

    const int token = blockIdx.x; // flattened (t, b), t fastest
    const int batch = token / tokens;
    const int tid   = threadIdx.x;
    const int lane  = tid & 31;
    const int warp  = tid >> 5;
    const int position = positions[token];
    const int row      = rows[batch];
    const bool live    = valid_columns == nullptr || (token - batch * tokens) < valid_columns[batch];

    if (rope && tid < 64) {
        const double inv_freq = pow(theta, -2.0 * tid / 128.0);
        double s, c;
        sincos(static_cast<double>(position) * inv_freq, &s, &c);
        cos_table[tid] = static_cast<float>(c);
        sin_table[tid] = static_cast<float>(s);
    }
    __syncthreads();

#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int head = warp + pass * kWarps; // 0..31 q, 32..33 k, 34..35 v
        const bool is_q = head < 32;
        const bool is_k = head >= 32 && head < 34;
        const bool is_v = head >= 34;
        const __nv_bfloat16* src;
        if (is_q) {
            src = q + (static_cast<std::int64_t>(token) * 32 + head) * 128;
        } else if (is_k) {
            src = k + (static_cast<std::int64_t>(token) * 2 + (head - 32)) * 128;
        } else {
            src = v + (static_cast<std::int64_t>(token) * 2 + (head - 34)) * 128;
        }
        float x[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) x[j] = __bfloat162float(src[lane + 32 * j]);

        if (!is_v) {
            float ss = 0.0F;
#pragma unroll
            for (int j = 0; j < 4; ++j) ss += x[j] * x[j];
            ss = warp_sum(ss);
            const float inv = 1.0F / sqrtf(ss * (1.0F / 128.0F) + eps);
#pragma unroll
            for (int j = 0; j < 4; ++j) x[j] *= inv;
            if (is_q) {
#pragma unroll
                for (int j = 0; j < 4; ++j) x[j] *= q_scale;
            }
            if (rope) {
                // pairs (i, i+64): lane holds i=lane (j=0,2) and i=lane+32 (j=1,3)
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int i    = lane + 32 * j;
                    const float c  = cos_table[i];
                    const float s  = sin_table[i];
                    const float lo = x[j];
                    const float hi = x[j + 2];
                    x[j]     = lo * c - hi * s;
                    x[j + 2] = hi * c + lo * s;
                }
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) x[j] = __bfloat162float(__float2bfloat16_rn(x[j]));
        }

        if (is_q) {
            auto* dst = q + (static_cast<std::int64_t>(token) * 32 + head) * 128;
#pragma unroll
            for (int j = 0; j < 4; ++j) dst[lane + 32 * j] = __float2bfloat16_rn(x[j]);
        } else if (live) {
            store_kv_vector<Storage>(kv, x, is_v, row, is_v ? head - 34 : head - 32,
                                     position, lane);
        }
    }
}

template <MuseKvStorage Storage>
void launch_prepare(const Tensor& positions, const Tensor& rows, Tensor& q, const Tensor& k,
                    const Tensor& v, const MuseQkPrepareParams& params, const MuseKvDevice& kv,
                    cudaStream_t stream) {
    const int tokens = q.ne[2];
    const dim3 grid(static_cast<unsigned>(q.ne[2]) * static_cast<unsigned>(q.ne[3]));
    muse_qk_prepare_kernel<Storage><<<grid, kWarps * 32, 0, stream>>>(
        static_cast<const std::int32_t*>(positions.data),
        static_cast<const std::int32_t*>(rows.data),
        params.valid_columns != nullptr ? static_cast<const std::int32_t*>(params.valid_columns->data)
                                        : nullptr,
        static_cast<__nv_bfloat16*>(q.data), static_cast<const __nv_bfloat16*>(k.data), static_cast<const __nv_bfloat16*>(v.data), kv,
        tokens, params.q_scale, params.eps, static_cast<double>(params.rope_theta), params.rope);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void muse_qk_prepare_launch(const Tensor& positions, const Tensor& rows, Tensor& q, const Tensor& k,
                            const Tensor& v, const MuseQkPrepareParams& params,
                            const MuseKvCacheView& cache, cudaStream_t stream) {
    const MuseKvDevice kv = muse_kv_device(cache);
    switch (cache.storage) {
    case MuseKvStorage::SlidingRingBF16:
        launch_prepare<MuseKvStorage::SlidingRingBF16>(positions, rows, q, k, v, params, kv, stream);
        break;
    case MuseKvStorage::PagedBF16:
        launch_prepare<MuseKvStorage::PagedBF16>(positions, rows, q, k, v, params, kv, stream);
        break;
    case MuseKvStorage::PagedInt4G32:
        launch_prepare<MuseKvStorage::PagedInt4G32>(positions, rows, q, k, v, params, kv, stream);
        break;
    }
}

} // namespace ninfer::ops::detail
