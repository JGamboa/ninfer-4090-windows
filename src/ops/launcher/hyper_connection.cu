// Derived from sybrix/qwen3.8-flash-next-ninfer@a2fd69b (Apache-2.0): ninfer-flash-next/src/ops/launcher/hyper_connection.cu.
// Changes: 16-byte (eight BF16 values) access kernels for grouped RMSNorm, stream mix and stream injection, one CTA per row or token, same FP32 expressions and summation order as the scalar kernels, which stay for widths that are not a multiple of 8 and unaligned operands.
// Implements: include/ninfer/ops/hyper_connection.h
// Bandwidth-bound elementwise and per-group reductions over contiguous BF16 stream state.
#include "ops/launcher/hyper_connection.h"

#include "core/device.h" // CUDA_CHECK
#include "ops/common/warp.cuh"

#include <cuda_bf16.h>

#include <algorithm>
#include <cstdint>

namespace ninfer::ops::detail {
namespace {

constexpr int kBlock   = 256;
constexpr int kMaxGrid = 8192;

__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + __expf(-x)); }

int elementwise_grid(std::int64_t n) {
    return static_cast<int>(std::clamp<std::int64_t>((n + kBlock - 1) / kBlock, 1, kMaxGrid));
}

// One CTA per (group, column) row of D contiguous values.
__global__ void grouped_rmsnorm_kernel(const __nv_bfloat16* __restrict__ x,
                                       const __nv_bfloat16* __restrict__ weight,
                                       __nv_bfloat16* __restrict__ out, std::int32_t d,
                                       std::int32_t groups, float eps) {
    const std::int64_t row = blockIdx.x;
    const std::int32_t g   = static_cast<std::int32_t>(row % groups);
    const auto* in         = x + row * d;
    auto* dst              = out + row * d;
    const auto* w          = weight + static_cast<std::int64_t>(g) * d;

    float sum = 0.0f;
    for (std::int32_t i = threadIdx.x; i < d; i += blockDim.x) {
        const float v = __bfloat162float(in[i]);
        sum += v * v;
    }
    __shared__ float partial[kBlock / 32];
    sum = warp_reduce_sum(sum);
    if ((threadIdx.x & 31) == 0) { partial[threadIdx.x >> 5] = sum; }
    __syncthreads();
    if (threadIdx.x < 32) {
        float total = threadIdx.x < kBlock / 32 ? partial[threadIdx.x] : 0.0f;
        total       = warp_reduce_sum(total);
        if (threadIdx.x == 0) { partial[0] = total; }
    }
    __syncthreads();
    const float inv = rsqrtf(partial[0] / static_cast<float>(d) + eps);
    for (std::int32_t i = threadIdx.x; i < d; i += blockDim.x) {
        const float v = __bfloat162float(in[i]) * inv * (1.0f + __bfloat162float(w[i]));
        dst[i]        = __float2bfloat16_rn(v);
    }
}

__global__ void hyper_connection_mix_kernel(const __nv_bfloat16* __restrict__ normalized,
                                            const __nv_bfloat16* __restrict__ logits,
                                            __nv_bfloat16* __restrict__ out, std::int32_t h,
                                            std::int32_t streams, std::int64_t n) {
    const float scale = 1.0f / static_cast<float>(streams);
    for (std::int64_t i = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const std::int64_t t   = i / h;
        const std::int32_t col = static_cast<std::int32_t>(i - t * h);
        const std::int64_t base = t * static_cast<std::int64_t>(streams) * h + col;
        float acc              = 0.0f;
        for (std::int32_t s = 0; s < streams; ++s) {
            const std::int64_t at = base + static_cast<std::int64_t>(s) * h;
            acc += sigmoidf_(__bfloat162float(logits[at])) * __bfloat162float(normalized[at]);
        }
        out[i] = __float2bfloat16_rn(acc * scale);
    }
}

__global__ void hyper_connection_hidden_kernel(const __nv_bfloat16* __restrict__ down,
                                               __nv_bfloat16* __restrict__ hidden, float inv_streams,
                                               std::int64_t n) {
    for (std::int64_t i = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const float v = __bfloat162float(down[i]) * inv_streams;
        hidden[i]     = __float2bfloat16_rn(v * sigmoidf_(v));
    }
}

__global__ void hyper_connection_inject_weights_kernel(const __nv_bfloat16* __restrict__ logits,
                                                       float* __restrict__ inject, float inv_streams,
                                                       std::int64_t n) {
    for (std::int64_t i = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        inject[i] = 2.0f * sigmoidf_(__bfloat162float(logits[i]) * inv_streams);
    }
}

__global__ void hyper_connection_inject_kernel(const __nv_bfloat16* __restrict__ y,
                                               const float* __restrict__ inject,
                                               __nv_bfloat16* __restrict__ state, std::int32_t h,
                                               std::int32_t streams, std::int64_t n) {
    const std::int64_t width = static_cast<std::int64_t>(streams) * h;
    for (std::int64_t i = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const std::int64_t t   = i / width;
        const std::int64_t r   = i - t * width;
        const std::int32_t s   = static_cast<std::int32_t>(r / h);
        const std::int64_t col = r - static_cast<std::int64_t>(s) * h;
        const float v          = __bfloat162float(state[i]) +
                        inject[t * streams + s] * __bfloat162float(y[t * h + col]);
        state[i] = __float2bfloat16_rn(v);
    }
}

// 16-byte access variants. A thread owns eight consecutive BF16 values of a row; the arithmetic
// per element is the one of the scalar kernels, so the results are bit-identical.
constexpr int kVec      = 8;
constexpr int kNormMinD = 1024; // narrower rows leave most of the CTA idle either way
constexpr int kNormMaxD = 4096;

__device__ __forceinline__ void unpack_bf16x8(uint4 packed, float* v) {
    const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&packed);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(pairs[j]);
        v[2 * j]       = f.x;
        v[2 * j + 1]   = f.y;
    }
}

__device__ __forceinline__ uint4 pack_bf16x8(const float* v) {
    uint4 packed;
    auto* pairs = reinterpret_cast<__nv_bfloat162*>(&packed);
#pragma unroll
    for (int j = 0; j < 4; ++j) pairs[j] = __floats2bfloat162_rn(v[2 * j], v[2 * j + 1]);
    return packed;
}

// One CTA per (group, column) row. The row is staged in shared memory so the sum of squares
// keeps the order of the scalar kernel (thread i adds elements i, i + 256, ...) while the global
// accesses are one 16-byte load of x, one of the weight and one store per thread.
__global__ void __launch_bounds__(kBlock)
    grouped_rmsnorm_vec_kernel(const __nv_bfloat16* __restrict__ x,
                               const __nv_bfloat16* __restrict__ weight,
                               __nv_bfloat16* __restrict__ out, std::int32_t d,
                               std::int32_t groups, float eps) {
    __shared__ __align__(16) __nv_bfloat16 staged[kNormMaxD];
    __shared__ float partial[kBlock / 32];
    const std::int64_t row = blockIdx.x;
    const std::int32_t g   = static_cast<std::int32_t>(row % groups);
    const auto* in         = reinterpret_cast<const uint4*>(x + row * d);
    auto* dst              = reinterpret_cast<uint4*>(out + row * d);
    const auto* w  = reinterpret_cast<const uint4*>(weight + static_cast<std::int64_t>(g) * d);
    auto* staged16 = reinterpret_cast<uint4*>(staged);
    const std::int32_t vectors = d / kVec;
    for (std::int32_t c = threadIdx.x; c < vectors; c += blockDim.x) staged16[c] = in[c];
    __syncthreads();

    float sum = 0.0f;
    for (std::int32_t i = threadIdx.x; i < d; i += blockDim.x) {
        const float v = __bfloat162float(staged[i]);
        sum += v * v;
    }
    sum = warp_reduce_sum(sum);
    if ((threadIdx.x & 31) == 0) { partial[threadIdx.x >> 5] = sum; }
    __syncthreads();
    if (threadIdx.x < 32) {
        float total = threadIdx.x < kBlock / 32 ? partial[threadIdx.x] : 0.0f;
        total       = warp_reduce_sum(total);
        if (threadIdx.x == 0) { partial[0] = total; }
    }
    __syncthreads();
    const float inv = rsqrtf(partial[0] / static_cast<float>(d) + eps);
    for (std::int32_t c = threadIdx.x; c < vectors; c += blockDim.x) {
        float xv[kVec], wv[kVec];
        unpack_bf16x8(staged16[c], xv);
        unpack_bf16x8(w[c], wv);
#pragma unroll
        for (int j = 0; j < kVec; ++j) xv[j] = xv[j] * inv * (1.0f + wv[j]);
        dst[c] = pack_bf16x8(xv);
    }
}

// Mix and inject walk the [column, 8-value vector] space; a thread handles one vector of every
// stream, so y is read once per column. Streams > 0 unrolls the stream loop (its loads are issued
// together); Streams == 0 takes the count at run time.
template <int Streams>
__global__ void __launch_bounds__(kBlock)
    hyper_connection_mix_vec_kernel(const __nv_bfloat16* __restrict__ normalized,
                                    const __nv_bfloat16* __restrict__ logits,
                                    __nv_bfloat16* __restrict__ out, std::int32_t h,
                                    std::int32_t stream_count, std::int64_t total) {
    const std::int32_t streams = Streams > 0 ? Streams : stream_count;
    const float scale          = 1.0f / static_cast<float>(streams);
    const std::uint32_t vectors = static_cast<std::uint32_t>(h / kVec);
    const auto* n = reinterpret_cast<const uint4*>(normalized);
    const auto* l = reinterpret_cast<const uint4*>(logits);
    auto* dst     = reinterpret_cast<uint4*>(out);
    for (std::int64_t i = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
         i < total; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const std::uint32_t v = static_cast<std::uint32_t>(i);
        const std::uint32_t t = v / vectors, c = v - t * vectors;
        const std::int64_t base = static_cast<std::int64_t>(t) * streams * vectors + c;
        float acc[kVec];
#pragma unroll
        for (int j = 0; j < kVec; ++j) acc[j] = 0.0f;
#pragma unroll
        for (std::int32_t s = 0; s < streams; ++s) {
            float nv[kVec], lv[kVec];
            unpack_bf16x8(n[base + static_cast<std::int64_t>(s) * vectors], nv);
            unpack_bf16x8(l[base + static_cast<std::int64_t>(s) * vectors], lv);
#pragma unroll
            for (int j = 0; j < kVec; ++j) acc[j] += sigmoidf_(lv[j]) * nv[j];
        }
#pragma unroll
        for (int j = 0; j < kVec; ++j) acc[j] = acc[j] * scale;
        dst[i] = pack_bf16x8(acc);
    }
}

template <int Streams>
__global__ void __launch_bounds__(kBlock)
    hyper_connection_inject_vec_kernel(const __nv_bfloat16* __restrict__ y,
                                       const float* __restrict__ inject,
                                       __nv_bfloat16* __restrict__ state, std::int32_t h,
                                       std::int32_t stream_count, std::int64_t total) {
    const std::int32_t streams  = Streams > 0 ? Streams : stream_count;
    const std::uint32_t vectors = static_cast<std::uint32_t>(h / kVec);
    const auto* src = reinterpret_cast<const uint4*>(y);
    auto* dst       = reinterpret_cast<uint4*>(state);
    for (std::int64_t i = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
         i < total; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const std::uint32_t v = static_cast<std::uint32_t>(i);
        const std::uint32_t t = v / vectors, c = v - t * vectors;
        const std::int64_t base = static_cast<std::int64_t>(t) * streams * vectors + c;
        const float* coef       = inject + static_cast<std::int64_t>(t) * streams;
        float yv[kVec];
        unpack_bf16x8(src[i], yv);
#pragma unroll
        for (std::int32_t s = 0; s < streams; ++s) {
            const float weight = coef[s];
            float value[kVec];
            unpack_bf16x8(dst[base + static_cast<std::int64_t>(s) * vectors], value);
#pragma unroll
            for (int j = 0; j < kVec; ++j) value[j] = value[j] + weight * yv[j];
            dst[base + static_cast<std::int64_t>(s) * vectors] = pack_bf16x8(value);
        }
    }
}

bool aligned16(const Tensor& t) { return (reinterpret_cast<std::uintptr_t>(t.data) & 15u) == 0; }

} // namespace

void grouped_rmsnorm_launch(const Tensor& x, const Tensor& weight, std::int32_t groups, float eps,
                            Tensor& out, cudaStream_t stream) {
    const std::int32_t d    = x.ne[0] / groups;
    const std::int64_t rows = x.numel() / d;
    if (d % kVec == 0 && d >= kNormMinD && d <= kNormMaxD && aligned16(x) && aligned16(weight) && aligned16(out)) {
        grouped_rmsnorm_vec_kernel<<<static_cast<unsigned>(rows), kBlock, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const __nv_bfloat16*>(weight.data), static_cast<__nv_bfloat16*>(out.data),
            d, groups, eps);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    grouped_rmsnorm_kernel<<<static_cast<unsigned>(rows), kBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const __nv_bfloat16*>(weight.data),
        static_cast<__nv_bfloat16*>(out.data), d, groups, eps);
    CUDA_CHECK(cudaGetLastError());
}

void hyper_connection_mix_launch(const Tensor& normalized, const Tensor& logits,
                                 std::int32_t streams, Tensor& out, cudaStream_t stream) {
    const std::int64_t n = out.numel();
    if (out.ne[0] % kVec == 0 && n / kVec <= INT32_MAX && aligned16(normalized) &&
        aligned16(logits) && aligned16(out)) {
        const std::int64_t total = n / kVec;
        const auto launch        = [&](auto kernel) {
            kernel<<<elementwise_grid(total), kBlock, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(normalized.data),
                static_cast<const __nv_bfloat16*>(logits.data),
                static_cast<__nv_bfloat16*>(out.data), out.ne[0], streams, total);
        };
        streams == 4 ? launch(hyper_connection_mix_vec_kernel<4>)
                     : launch(hyper_connection_mix_vec_kernel<0>);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    hyper_connection_mix_kernel<<<elementwise_grid(n), kBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(normalized.data),
        static_cast<const __nv_bfloat16*>(logits.data), static_cast<__nv_bfloat16*>(out.data),
        out.ne[0], streams, n);
    CUDA_CHECK(cudaGetLastError());
}

void hyper_connection_gates_launch(const Tensor& down, const Tensor& inject_logits,
                                   std::int32_t streams, Tensor& hidden, Tensor& inject,
                                   cudaStream_t stream) {
    const float inv_streams = 1.0f / static_cast<float>(streams);
    if (down.data != nullptr) {
        const std::int64_t n = down.numel();
        hyper_connection_hidden_kernel<<<elementwise_grid(n), kBlock, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(down.data), static_cast<__nv_bfloat16*>(hidden.data),
            inv_streams, n);
        CUDA_CHECK(cudaGetLastError());
    }
    if (inject_logits.data != nullptr) {
        const std::int64_t n = inject_logits.numel();
        hyper_connection_inject_weights_kernel<<<elementwise_grid(n), kBlock, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(inject_logits.data), static_cast<float*>(inject.data),
            inv_streams, n);
        CUDA_CHECK(cudaGetLastError());
    }
}

void hyper_connection_inject_launch(const Tensor& y, const Tensor& inject, Tensor& state,
                                    cudaStream_t stream) {
    const std::int64_t n        = state.numel();
    const std::int32_t streams  = inject.ne[0];
    const std::int64_t total = y.numel() / kVec;
    if (y.ne[0] % kVec == 0 && total <= INT32_MAX && aligned16(y) && aligned16(state)) {
        const auto launch = [&](auto kernel) {
            kernel<<<elementwise_grid(total), kBlock, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(y.data), static_cast<const float*>(inject.data),
                static_cast<__nv_bfloat16*>(state.data), y.ne[0], streams, total);
        };
        streams == 4 ? launch(hyper_connection_inject_vec_kernel<4>)
                     : launch(hyper_connection_inject_vec_kernel<0>);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    hyper_connection_inject_kernel<<<elementwise_grid(n), kBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(y.data), static_cast<const float*>(inject.data),
        static_cast<__nv_bfloat16*>(state.data), y.ne[0], streams, n);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
