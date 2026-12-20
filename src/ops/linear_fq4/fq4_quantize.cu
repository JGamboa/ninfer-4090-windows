#include "ops/linear_fq4/fq4_launch.h"

#include "core/device.h"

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

} // namespace

void launch_fq4_quantize(const void* x_bf16, std::int32_t k, std::int32_t tokens, std::int8_t* q,
                         void* scale_f16, std::int32_t* group_sum, cudaStream_t stream) {
    fq4_quantize_kernel<<<tokens, kQuantWarps * 32, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x_bf16), k, q, static_cast<__half*>(scale_f16),
        group_sum);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
