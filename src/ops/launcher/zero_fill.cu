// Implements: include/ninfer/ops/zero_fill.h
#include "ops/launcher/zero_fill.h"

#include "core/device.h" // CUDA_CHECK

#include <algorithm>
#include <cstdint>

namespace ninfer::ops::detail {
namespace {

constexpr int kThreads            = 256;
constexpr std::int64_t kMaxBlocks = 1024;

// `words` 16-byte stores, then `tail` (0..3) 4-byte stores after them.
__global__ void __launch_bounds__(kThreads)
    zero_fill_kernel(uint4* data, std::int64_t words, int tail) {
    const std::int64_t step = std::int64_t(gridDim.x) * blockDim.x;
    for (std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < words;
         i += step) {
        data[i] = make_uint4(0u, 0u, 0u, 0u);
    }
    if (blockIdx.x == 0 && threadIdx.x < tail) {
        reinterpret_cast<unsigned*>(data + words)[threadIdx.x] = 0u;
    }
}

} // namespace

void zero_fill_launch(void* data, std::size_t bytes, cudaStream_t stream) {
    const std::int64_t words = std::int64_t(bytes / 16);
    const int tail           = static_cast<int>((bytes % 16) / 4);
    const std::int64_t grid =
        std::max<std::int64_t>(1, std::min<std::int64_t>((words + kThreads - 1) / kThreads, kMaxBlocks));
    zero_fill_kernel<<<static_cast<unsigned>(grid), kThreads, 0, stream>>>(
        static_cast<uint4*>(data), words, tail);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
