#include "ops/linear_fq4/fq4_launch.h"

#include "core/device.h"
#include "ops/common/math.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace ninfer::ops::detail {
namespace {

constexpr int kQuantWarps = 8;

__device__ __forceinline__ float bf16_lo(std::uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf16_hi(std::uint32_t w) { return __uint_as_float(w & 0xffff0000u); }

__device__ __forceinline__ void unpack8(const uint4& v, float (&e)[8]) {
    e[0] = bf16_lo(v.x);
    e[1] = bf16_hi(v.x);
    e[2] = bf16_lo(v.y);
    e[3] = bf16_hi(v.y);
    e[4] = bf16_lo(v.z);
    e[5] = bf16_hi(v.z);
    e[6] = bf16_lo(v.w);
    e[7] = bf16_hi(v.w);
}

__device__ __forceinline__ int quant_one(float x, float scale) {
    const float r = rintf(__fdiv_rn(x, scale));
    return static_cast<int>(fminf(fmaxf(r, -127.0F), 127.0F));
}

__device__ __forceinline__ std::uint32_t pack4(int a, int b, int c, int d) {
    return (static_cast<std::uint32_t>(a) & 0xffu) | ((static_cast<std::uint32_t>(b) & 0xffu) << 8) |
           ((static_cast<std::uint32_t>(c) & 0xffu) << 16) |
           ((static_cast<std::uint32_t>(d) & 0xffu) << 24);
}

// One CTA per token. Warp w owns groups w, w+8, ...; lane i of the warp owns the 8-element unit
// 32*g + i, so one warp reduction yields a group sum.
__global__ void __launch_bounds__(kQuantWarps * 32)
    fq4_quantize_kernel(const __nv_bfloat16* __restrict__ x, int k, std::int8_t* __restrict__ q,
                        __half* __restrict__ scale, std::int32_t* __restrict__ group_sum) {
    __shared__ float smem_max[kQuantWarps];
    __shared__ float smem_scale;
    const int token = blockIdx.x;
    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int groups = k >> 8;

    const uint4* xt = reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(token) * k);

    float amax = 0.0F;
    for (int g = warp; g < groups; g += kQuantWarps) {
        float e[8];
        unpack8(xt[g * 32 + lane], e);
#pragma unroll
        for (int i = 0; i < 8; ++i) { amax = fmaxf(amax, fabsf(e[i])); }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
    }
    if (lane == 0) { smem_max[warp] = amax; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = smem_max[0];
#pragma unroll
        for (int i = 1; i < kQuantWarps; ++i) { m = fmaxf(m, smem_max[i]); }
        const __half h = __float2half_rn(fmaxf(m / 127.0F, 5.9604644775390625e-08F));
        scale[token]   = h;
        smem_scale     = __half2float(h);
    }
    __syncthreads();
    const float sf = smem_scale;

    uint2* qt = reinterpret_cast<uint2*>(q + static_cast<std::size_t>(token) * k);
    for (int g = warp; g < groups; g += kQuantWarps) {
        float e[8];
        unpack8(xt[g * 32 + lane], e);
        int v[8];
        int sum = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = quant_one(e[i], sf);
            sum += v[i];
        }
        // Stored element order within the unit: e0,e2,e4,e6,e1,e3,e5,e7.
        qt[g * 32 + lane] = make_uint2(pack4(v[0], v[2], v[4], v[6]), pack4(v[1], v[3], v[5], v[7]));
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum += __shfl_xor_sync(0xffffffffu, sum, offset);
        }
        if (lane == 0) { group_sum[static_cast<std::size_t>(token) * groups + g] = sum; }
    }
}

// ---- fused producers ------------------------------------------------------------------------
// One CTA per token, warp w owns groups w, w + Warps, ..., at most MaxGroups of them, and keeps
// the BF16-rounded values of its units in registers: the producer (RMSNorm or SwiGLU) and the
// quantizer share one read of the input and nothing but the INT8 activation is written.

__device__ __forceinline__ float round_bf16(float v) {
    return __bfloat162float(__float2bfloat16_rn(v));
}

template <int Warps>
__device__ __forceinline__ float block_sum(float v, float* red, int warp, int lane) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    if (lane == 0) { red[warp] = v; }
    __syncthreads();
    float s = red[0];
#pragma unroll
    for (int i = 1; i < Warps; ++i) { s += red[i]; }
    return s;
}

// Quantizes the register-resident units `v` of this thread with the contract formula and writes
// the token's scale, INT8 units and group sums.
template <int Warps, int MaxGroups>
__device__ __forceinline__ void quantize_units(const float (&v)[MaxGroups][8], int groups, int k,
                                               int token, int warp, int lane, float* red_max,
                                               std::int8_t* __restrict__ q,
                                               __half* __restrict__ scale,
                                               std::int32_t* __restrict__ group_sum) {
    float amax = 0.0F;
#pragma unroll
    for (int i = 0; i < MaxGroups; ++i) {
        if (warp + i * Warps < groups) {
#pragma unroll
            for (int e = 0; e < 8; ++e) { amax = fmaxf(amax, fabsf(v[i][e])); }
        }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
    }
    if (lane == 0) { red_max[warp] = amax; }
    __syncthreads();
    float m = red_max[0];
#pragma unroll
    for (int i = 1; i < Warps; ++i) { m = fmaxf(m, red_max[i]); }
    const __half h = __float2half_rn(fmaxf(__fdiv_rn(m, 127.0F), 5.9604644775390625e-08F));
    if (threadIdx.x == 0) { scale[token] = h; }
    const float sf = __half2float(h);

    uint2* qt = reinterpret_cast<uint2*>(q + static_cast<std::size_t>(token) * k);
#pragma unroll
    for (int i = 0; i < MaxGroups; ++i) {
        const int g = warp + i * Warps;
        if (g < groups) {
            int c[8];
            int sum = 0;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                c[e] = quant_one(v[i][e], sf);
                sum += c[e];
            }
            qt[g * 32 + lane] =
                make_uint2(pack4(c[0], c[2], c[4], c[6]), pack4(c[1], c[3], c[5], c[7]));
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                sum += __shfl_xor_sync(0xffffffffu, sum, offset);
            }
            if (lane == 0) { group_sum[static_cast<std::size_t>(token) * groups + g] = sum; }
        }
    }
}

template <int Warps, int MaxGroups>
__global__ void __launch_bounds__(Warps * 32)
    fq4_rmsnorm_quantize_kernel(const __nv_bfloat16* __restrict__ x,
                                const __nv_bfloat16* __restrict__ weight, int k, float eps,
                                float gain_offset, std::int8_t* __restrict__ q,
                                __half* __restrict__ scale, std::int32_t* __restrict__ group_sum) {
    __shared__ float red_sum[Warps];
    __shared__ float red_max[Warps];
    const int token  = blockIdx.x;
    const int warp   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int groups = k >> 8;

    const uint4* xt = reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(token) * k);
    const uint4* wt = reinterpret_cast<const uint4*>(weight);
    float v[MaxGroups][8];
    float sum = 0.0F;
#pragma unroll
    for (int i = 0; i < MaxGroups; ++i) {
        const int g = warp + i * Warps;
        if (g < groups) {
            unpack8(xt[g * 32 + lane], v[i]);
#pragma unroll
            for (int e = 0; e < 8; ++e) { sum += v[i][e] * v[i][e]; }
        }
    }
    sum             = block_sum<Warps>(sum, red_sum, warp, lane);
    const float inv = rsqrtf(sum / static_cast<float>(k) + eps);
#pragma unroll
    for (int i = 0; i < MaxGroups; ++i) {
        const int g = warp + i * Warps;
        if (g < groups) {
            float gain[8];
            unpack8(wt[g * 32 + lane], gain);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                v[i][e] = round_bf16(v[i][e] * inv * (gain[e] + gain_offset));
            }
        }
    }
    quantize_units<Warps, MaxGroups>(v, groups, k, token, warp, lane, red_max, q, scale,
                                     group_sum);
}

template <int Warps, int MaxGroups>
__global__ void __launch_bounds__(Warps * 32)
    fq4_silu_mul_quantize_kernel(const __nv_bfloat16* __restrict__ gate,
                                 const __nv_bfloat16* __restrict__ up, std::int64_t gate_stride,
                                 std::int64_t up_stride, int k, std::int8_t* __restrict__ q,
                                 __half* __restrict__ scale, std::int32_t* __restrict__ group_sum) {
    __shared__ float red_max[Warps];
    const int token  = blockIdx.x;
    const int warp   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int groups = k >> 8;

    const uint4* gt = reinterpret_cast<const uint4*>(gate + token * gate_stride);
    const uint4* ut = reinterpret_cast<const uint4*>(up + token * up_stride);
    float v[MaxGroups][8];
#pragma unroll
    for (int i = 0; i < MaxGroups; ++i) {
        const int g = warp + i * Warps;
        if (g < groups) {
            float u[8];
            unpack8(gt[g * 32 + lane], v[i]);
            unpack8(ut[g * 32 + lane], u);
#pragma unroll
            for (int e = 0; e < 8; ++e) { v[i][e] = round_bf16(silu(v[i][e]) * u[e]); }
        }
    }
    quantize_units<Warps, MaxGroups>(v, groups, k, token, warp, lane, red_max, q, scale,
                                     group_sum);
}

__device__ __forceinline__ std::uint32_t bf16_pair(float lo, float hi) {
    const __nv_bfloat162 p = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const std::uint32_t*>(&p);
}

// x += rmsnorm(y, post); with Quantize also act = quantize(rmsnorm(x, pre)) of the updated BF16 x,
// which is still in registers.
template <int Warps, int MaxGroups, bool Quantize>
__global__ void __launch_bounds__(Warps * 32)
    fq4_rmsnorm_residual_kernel(const __nv_bfloat16* __restrict__ y,
                                const __nv_bfloat16* __restrict__ post_weight, float post_eps,
                                float post_offset, __nv_bfloat16* __restrict__ x, int k,
                                const __nv_bfloat16* __restrict__ pre_weight, float pre_eps,
                                float pre_offset, std::int8_t* __restrict__ q,
                                __half* __restrict__ scale, std::int32_t* __restrict__ group_sum) {
    __shared__ float red_post[Warps];
    __shared__ float red_pre[Warps];
    __shared__ float red_max[Warps];
    const int token  = blockIdx.x;
    const int warp   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int groups = k >> 8;

    const uint4* yt = reinterpret_cast<const uint4*>(y + static_cast<std::size_t>(token) * k);
    uint4* xt       = reinterpret_cast<uint4*>(x + static_cast<std::size_t>(token) * k);
    float v[MaxGroups][8];
    uint4 xr[MaxGroups];
    float sum = 0.0F;
#pragma unroll
    for (int i = 0; i < MaxGroups; ++i) {
        const int g = warp + i * Warps;
        if (g < groups) {
            unpack8(yt[g * 32 + lane], v[i]);
            xr[i] = xt[g * 32 + lane];
#pragma unroll
            for (int e = 0; e < 8; ++e) { sum += v[i][e] * v[i][e]; }
        }
    }
    sum       = block_sum<Warps>(sum, red_post, warp, lane);
    float inv = rsqrtf(sum / static_cast<float>(k) + post_eps);
    sum       = 0.0F;
#pragma unroll
    for (int i = 0; i < MaxGroups; ++i) {
        const int g = warp + i * Warps;
        if (g < groups) {
            float gain[8];
            float r[8];
            unpack8(reinterpret_cast<const uint4*>(post_weight)[g * 32 + lane], gain);
            unpack8(xr[i], r);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                v[i][e] = round_bf16(r[e] + v[i][e] * inv * (gain[e] + post_offset));
                sum += v[i][e] * v[i][e];
            }
            xt[g * 32 + lane] =
                make_uint4(bf16_pair(v[i][0], v[i][1]), bf16_pair(v[i][2], v[i][3]),
                           bf16_pair(v[i][4], v[i][5]), bf16_pair(v[i][6], v[i][7]));
        }
    }
    if constexpr (Quantize) {
        sum = block_sum<Warps>(sum, red_pre, warp, lane);
        inv = rsqrtf(sum / static_cast<float>(k) + pre_eps);
#pragma unroll
        for (int i = 0; i < MaxGroups; ++i) {
            const int g = warp + i * Warps;
            if (g < groups) {
                float gain[8];
                unpack8(reinterpret_cast<const uint4*>(pre_weight)[g * 32 + lane], gain);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    v[i][e] = round_bf16(v[i][e] * inv * (gain[e] + pre_offset));
                }
            }
        }
        quantize_units<Warps, MaxGroups>(v, groups, k, token, warp, lane, red_max, q, scale,
                                         group_sum);
    }
}

} // namespace

void launch_fq4_rmsnorm_residual(const void* y_bf16, const Fq4NormArgs& post, void* x_bf16,
                                 std::int32_t k, std::int32_t tokens, const Fq4NormArgs* pre,
                                 std::int8_t* q, void* scale_f16, std::int32_t* group_sum,
                                 cudaStream_t stream) {
    const auto* y  = static_cast<const __nv_bfloat16*>(y_bf16);
    auto* x        = static_cast<__nv_bfloat16*>(x_bf16);
    const auto* pw = static_cast<const __nv_bfloat16*>(post.weight_bf16);
    const float po = post.unit_offset ? 1.0F : 0.0F;
    auto* scale    = static_cast<__half*>(scale_f16);
    const bool small = k <= 8 * 4 * 256;
    if (pre == nullptr) {
        if (small) {
            fq4_rmsnorm_residual_kernel<8, 4, false><<<tokens, 8 * 32, 0, stream>>>(
                y, pw, post.eps, po, x, k, nullptr, 0.0F, 0.0F, nullptr, nullptr, nullptr);
        } else {
            fq4_rmsnorm_residual_kernel<32, 3, false><<<tokens, 32 * 32, 0, stream>>>(
                y, pw, post.eps, po, x, k, nullptr, 0.0F, 0.0F, nullptr, nullptr, nullptr);
        }
    } else {
        const auto* rw = static_cast<const __nv_bfloat16*>(pre->weight_bf16);
        const float ro = pre->unit_offset ? 1.0F : 0.0F;
        if (small) {
            fq4_rmsnorm_residual_kernel<8, 4, true><<<tokens, 8 * 32, 0, stream>>>(
                y, pw, post.eps, po, x, k, rw, pre->eps, ro, q, scale, group_sum);
        } else {
            fq4_rmsnorm_residual_kernel<32, 3, true><<<tokens, 32 * 32, 0, stream>>>(
                y, pw, post.eps, po, x, k, rw, pre->eps, ro, q, scale, group_sum);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_fq4_silu_mul_quantize(const void* gate_bf16, const void* up_bf16,
                                  std::int64_t gate_stride, std::int64_t up_stride, std::int32_t k,
                                  std::int32_t tokens, std::int8_t* q, void* scale_f16,
                                  std::int32_t* group_sum, cudaStream_t stream) {
    const auto* gate = static_cast<const __nv_bfloat16*>(gate_bf16);
    const auto* up   = static_cast<const __nv_bfloat16*>(up_bf16);
    auto* scale      = static_cast<__half*>(scale_f16);
    if (k <= 8 * 4 * 256) {
        fq4_silu_mul_quantize_kernel<8, 4><<<tokens, 8 * 32, 0, stream>>>(
            gate, up, gate_stride, up_stride, k, q, scale, group_sum);
    } else {
        fq4_silu_mul_quantize_kernel<32, 3><<<tokens, 32 * 32, 0, stream>>>(
            gate, up, gate_stride, up_stride, k, q, scale, group_sum);
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_fq4_rmsnorm_quantize(const void* x_bf16, const void* weight_bf16, std::int32_t k,
                                 std::int32_t tokens, float eps, bool unit_offset, std::int8_t* q,
                                 void* scale_f16, std::int32_t* group_sum, cudaStream_t stream) {
    const auto* x      = static_cast<const __nv_bfloat16*>(x_bf16);
    const auto* weight = static_cast<const __nv_bfloat16*>(weight_bf16);
    auto* scale        = static_cast<__half*>(scale_f16);
    const float offset = unit_offset ? 1.0F : 0.0F;
    if (k <= 8 * 4 * 256) {
        fq4_rmsnorm_quantize_kernel<8, 4><<<tokens, 8 * 32, 0, stream>>>(x, weight, k, eps, offset,
                                                                         q, scale, group_sum);
    } else {
        fq4_rmsnorm_quantize_kernel<32, 3><<<tokens, 32 * 32, 0, stream>>>(
            x, weight, k, eps, offset, q, scale, group_sum);
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_fq4_quantize(const void* x_bf16, std::int32_t k, std::int32_t tokens, std::int8_t* q,
                         void* scale_f16, std::int32_t* group_sum, cudaStream_t stream) {
    fq4_quantize_kernel<<<tokens, kQuantWarps * 32, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x_bf16), k, q, static_cast<__half*>(scale_f16),
        group_sum);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
