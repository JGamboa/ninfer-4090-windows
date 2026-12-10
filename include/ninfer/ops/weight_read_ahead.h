// Derived from iamwavecut/ninfer-all@dab19476 (Apache-2.0): include/ninfer/ops/moe_expert_prefetch.h.
// Changes: only the weight read-ahead half; the kernel's yield word and sink are one caller-owned
// device state (no process-wide allocation), and the grid is sized from the device's SM count.
#pragma once

#include <cuda_runtime.h> // cudaStream_t

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

/**
 * One device span of weight bytes: `bytes` bytes starting at `data`.
 */
struct WeightSpan {
    const void* data   = nullptr;
    std::int64_t bytes = 0;
};

inline constexpr int kWeightReadAheadSpans = 64;
// Device words of the state one chain of read-aheads owns (weight_read_ahead's `state`).
// Words 2 and 3 are a second, independent (turn, sink) pair for a read-ahead outside the chain.
inline constexpr int kWeightReadAheadStateWords = 4;

/**
 * weight_read_ahead reads `count` spans of device weights (count <= kWeightReadAheadSpans) into
 * the device's L2 cache, in their order, on `stream`: the weights a later kernel of the step
 * streams, read while the kernels before it leave the memory's bandwidth unused, so that kernel
 * finds them in L2. No tensor, weight or state value changes: the reads are discarded. Only whole
 * 128-byte lines inside each span are read, so no read leaves a span. A null span or one with
 * fewer than 128 aligned bytes is skipped. The cache keeps what was read last: the caller passes
 * the spans in the order their kernels read them and no more bytes than weight_read_ahead_budget.
 *
 * `state` points at kWeightReadAheadStateWords device words the caller owns, one set per chain of
 * read-aheads and zeroed before the chain's first launch: word 0 is the chain's turn, word 1 a
 * sink that keeps the loads. The kernel writes `launch_id` to the turn as it starts and stops as
 * soon as the turn holds the id of a later launch (ids advance by one a launch, modulo 64), so a
 * read-ahead that runs late gives way to the next one. `launch_id` is 1-based within a chain.
 *
 * Enqueued on `stream` without host synchronization; valid inside CUDA Graph capture.
 */
void weight_read_ahead(const WeightSpan* spans, int count, std::uint32_t* state,
                       std::uint32_t launch_id, cudaStream_t stream, int grid_blocks = 0);

/**
 * The bytes one read-ahead launch may hold on `device`: its L2 cache; 0 on a device whose L2
 * cache is under kWeightReadAheadMinCache (a card whose cache holds less than a layer's weights
 * gains nothing and loses DRAM bandwidth to the reads).
 */
inline constexpr std::int64_t kWeightReadAheadMinCache = std::int64_t{16} << 20;
[[nodiscard]] std::int64_t weight_read_ahead_budget(int device);

} // namespace ninfer::ops
