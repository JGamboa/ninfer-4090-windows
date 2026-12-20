#include "ninfer/ops/logit_softcap.h"

#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

__global__ void logit_softcap_kernel(__nv_bfloat16* data, std::int64_t count, float multiplier,
                                     float cap) {
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    const float scale         = multiplier / cap;
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        const float x = __bfloat162float(data[i]);
        data[i]       = __float2bfloat16_rn(cap * tanhf(scale * x));
    }
}

} // namespace

void logit_softcap(Tensor& logits, float multiplier, float cap, cudaStream_t stream) {
    constexpr const char* op = "logit_softcap";
    if (logits.dtype != DType::BF16 || !logits.is_contiguous() || logits.data == nullptr ||
        logits.bytes() == 0) {
        throw std::invalid_argument(std::string(op) + ": logits must be contiguous BF16");
    }
    if (!(multiplier > 0.0F) || !(cap > 0.0F) || !std::isfinite(multiplier) ||
        !std::isfinite(cap)) {
        throw std::invalid_argument(std::string(op) + ": multiplier and cap must be positive");
    }
    const std::int64_t count = static_cast<std::int64_t>(logits.bytes() / sizeof(std::uint16_t));
    constexpr int kThreads   = 256;
    const std::int64_t want  = (count + kThreads - 1) / kThreads;
    const int blocks         = static_cast<int>(want < 4096 ? want : 4096);
    logit_softcap_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(logits.data), count, multiplier, cap);
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(op) + ": launch failed: " + cudaGetErrorString(status));
    }
}

} // namespace ninfer::ops
