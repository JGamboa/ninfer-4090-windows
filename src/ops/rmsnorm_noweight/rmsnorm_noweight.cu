// ninfer::ops - weightless RMSNorm (public validation, kernels and launch in one translation unit).
#include "ninfer/ops/rmsnorm_noweight.h"

#include "core/device.h" // CUDA_CHECK
#include "ops/common/warp.cuh"

#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace ninfer::ops {
namespace {

constexpr int kWarpRowMaxD = 1024;

// One warp per row for narrow rows (per-head norms): lanes stride the row, a shuffle reduces.
__global__ void rmsnorm_noweight_warp_kernel(const __nv_bfloat16* __restrict__ x,
                                             __nv_bfloat16* __restrict__ out, std::int32_t d,
                                             std::int64_t rows, float eps) {
    const int lane         = static_cast<int>(threadIdx.x) & 31;
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x) * (blockDim.x / 32) +
                             static_cast<int>(threadIdx.x) / 32;
    if (row >= rows) { return; }
    const __nv_bfloat16* xr = x + row * d;
    float sum               = 0.0f;
    for (int i = lane; i < d; i += 32) {
        const float v = __bfloat162float(xr[i]);
        sum += v * v;
    }
    sum       = warp_reduce_sum(sum);
    float inv = lane == 0 ? rsqrtf(sum / static_cast<float>(d) + eps) : 0.0f;
    inv       = __shfl_sync(kFullWarpMask, inv, 0);
    __nv_bfloat16* orow = out + row * d;
    for (int i = lane; i < d; i += 32) { orow[i] = __float2bfloat16_rn(__bfloat162float(xr[i]) * inv); }
}

// One CTA per row for wide rows (hidden-size norms).
__global__ void rmsnorm_noweight_cta_kernel(const __nv_bfloat16* __restrict__ x,
                                            __nv_bfloat16* __restrict__ out, std::int32_t d,
                                            float eps) {
    __shared__ float partial[32];
    __shared__ float shared_inv;
    const __nv_bfloat16* xr = x + static_cast<std::int64_t>(blockIdx.x) * d;
    float sum               = 0.0f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        const float v = __bfloat162float(xr[i]);
        sum += v * v;
    }
    sum = warp_reduce_sum(sum);
    if ((threadIdx.x & 31) == 0) { partial[threadIdx.x / 32] = sum; }
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < blockDim.x / 32 ? partial[threadIdx.x] : 0.0f;
        v       = warp_reduce_sum(v);
        if (threadIdx.x == 0) { shared_inv = rsqrtf(v / static_cast<float>(d) + eps); }
    }
    __syncthreads();
    const float inv         = shared_inv;
    __nv_bfloat16* orow = out + static_cast<std::int64_t>(blockIdx.x) * d;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        orow[i] = __float2bfloat16_rn(__bfloat162float(xr[i]) * inv);
    }
}

} // namespace

void rmsnorm_noweight(const Tensor& x, float eps, Tensor& out, cudaStream_t stream) {
    if (x.dtype != DType::BF16 || out.dtype != DType::BF16) {
        throw std::invalid_argument("rmsnorm_noweight: x/out must be BF16");
    }
    if (!(eps > 0.0f) || !std::isfinite(eps)) {
        throw std::invalid_argument("rmsnorm_noweight: eps must be positive and finite");
    }
    std::int64_t n = 1;
    for (int i = 0; i < 4; ++i) {
        if (x.ne[i] < 0 || x.ne[i] != out.ne[i]) {
            throw std::invalid_argument("rmsnorm_noweight: x/out shapes must match");
        }
        n *= x.ne[i];
    }
    if (n == 0) { return; }
    if (!x.is_contiguous() || !out.is_contiguous() || x.data == nullptr || out.data == nullptr) {
        throw std::invalid_argument("rmsnorm_noweight: x/out must be non-null and contiguous");
    }
    const std::int32_t d    = x.ne[0];
    const std::int64_t rows = n / d;
    if (rows > std::numeric_limits<int>::max()) {
        throw std::overflow_error("rmsnorm_noweight: row count exceeds CUDA grid limit");
    }
    if (d <= kWarpRowMaxD) {
        constexpr int kBlock = 128;
        const auto blocks    = static_cast<unsigned>((rows + kBlock / 32 - 1) / (kBlock / 32));
        rmsnorm_noweight_warp_kernel<<<blocks, kBlock, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), static_cast<__nv_bfloat16*>(out.data), d,
            rows, eps);
    } else {
        rmsnorm_noweight_cta_kernel<<<static_cast<unsigned>(rows), 512, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), static_cast<__nv_bfloat16*>(out.data), d,
            eps);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
