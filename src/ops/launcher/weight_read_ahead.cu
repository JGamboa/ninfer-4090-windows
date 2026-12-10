// Derived from iamwavecut/ninfer-all@dab19476 (Apache-2.0): src/ops/moe_experts/moe_expert_prefetch.cu (read_ahead_kernel).
// Changes: the sink word and the turn word are one caller-owned state; the SM count is read at
// launch instead of through a process-wide table with a hidden allocation.
// Implements: include/ninfer/ops/weight_read_ahead.h
// A small grid reads spans of device memory line by line into L2 and discards the values.
#include "ops/launcher/weight_read_ahead.h"

#include "core/device.h" // CUDA_CHECK

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace ninfer::ops::detail {
namespace {

constexpr int kAheadThreads = 128;
// Nine blocks for 32 multiprocessors. Qwen4-35B-A3B decode on an RTX 4090 (128 SMs), tok/s with
// 32 / 36 / 40 / 44 blocks: 268.2 / 270.1 / 270.7 / 268.0 (264.9-269.4), with the step's own
// weight loads evict-first in L2 (ops/common/memory.cuh); without that policy 32 was the optimum
// (40 blocks lost 2.6%).
constexpr int kAheadGridBlocks = 9;
constexpr int kAheadGridShare  = 32;

struct AheadSpans {
    const unsigned char* data[kWeightReadAheadSpans];
    std::int64_t lines[kWeightReadAheadSpans];
};

// One read that brings a 128-byte line into L2: the sm_90+ images ask for the bytes around the
// word (a read every 128 bytes leaves the whole span in L2, a plain read only its 32-byte
// sector); the others read a word of every sector.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
constexpr int kAheadReads = 1;
__device__ __forceinline__ unsigned ahead_read(const unsigned char* line, int) {
    unsigned v;
    asm volatile("ld.global.cg.L2::256B.u32 %0, [%1];" : "=r"(v) : "l"(line));
    return v;
}
#else
constexpr int kAheadReads = 4;
__device__ __forceinline__ unsigned ahead_read(const unsigned char* line, int sector) {
    return __ldcg(reinterpret_cast<const unsigned*>(line + 32 * sector));
}
#endif

// The grid reads every span's lines in order, one line a thread at a time. One in flight leaves
// the memory's request queue to the kernels that run beside it.
__global__ void __launch_bounds__(kAheadThreads)
    read_ahead_kernel(AheadSpans s, int count, unsigned* state, unsigned id) {
    unsigned* const turn = state;
    unsigned* const sink = state + 1;
    const std::int64_t step = std::int64_t(gridDim.x) * blockDim.x;
    const std::int64_t self = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (self == 0) { *turn = id; }
    unsigned acc  = 0;
    unsigned poll = 0;
    bool yield    = false;
    for (int i = 0; i < count && !yield; ++i) {
        const std::int64_t lines = s.lines[i];
        for (std::int64_t w = self; w < lines; w += step) {
            if ((poll++ & 3u) == 0u) {
                // A later launch of the chain has started: its ids are 1..31 ahead modulo 64.
                unsigned seen;
                asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(seen) : "l"(turn));
                if (((seen - id) & 63u) - 1u < 31u) {
                    yield = true;
                    break;
                }
            }
#pragma unroll
            for (int r = 0; r < kAheadReads; ++r) { acc ^= ahead_read(s.data[i] + w * 128, r); }
        }
    }
    // A data-dependent store the compiler cannot prove dead keeps the loads.
    if (acc == 0x9E3779B9u) { *sink = acc; }
}

} // namespace

void weight_read_ahead_launch(const ReadAheadLines* spans, int count, std::uint32_t* state,
                              std::uint32_t launch_id, cudaStream_t stream, int grid_blocks) {
    AheadSpans s{};
    for (int i = 0; i < count; ++i) {
        s.data[i]  = spans[i].first;
        s.lines[i] = spans[i].lines;
    }
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    int multiprocessors = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device));
    int blocks = std::max(
        1, (multiprocessors * kAheadGridBlocks + kAheadGridShare - 1) / kAheadGridShare);
    if (grid_blocks > 0) { blocks = grid_blocks; }
    read_ahead_kernel<<<blocks, kAheadThreads, 0, stream>>>(s, count, state, launch_id & 63u);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
