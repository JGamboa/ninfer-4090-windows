#pragma once

#include <cuda_runtime.h> // cudaStream_t

#include <cstddef>

namespace ninfer::ops {

/**
 * zero_fill sets `bytes` bytes of device memory at `data` to zero on `stream`. `data` is
 * 16-byte aligned and `bytes` a multiple of 4 (a zero count is a no-op). The same result as
 * cudaMemsetAsync, enqueued as a kernel: a memset node in a CUDA Graph that has a concurrent
 * branch waits for that branch's kernels to finish (the weight read-ahead lanes held every
 * layer's FFN back for it), a kernel node does not.
 *
 * Enqueued on `stream` without host synchronization; valid inside CUDA Graph capture.
 * Throws std::invalid_argument for a null pointer with a nonzero count, a misaligned `data` or a
 * `bytes` that is not a multiple of 4.
 */
void zero_fill(void* data, std::size_t bytes, cudaStream_t stream);

} // namespace ninfer::ops
