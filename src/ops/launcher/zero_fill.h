#pragma once

// ninfer::ops::detail - private launch prototype for zero_fill. Included by the wrapper (host)
// and defined by the launcher (.cu). Not part of the public api.

#include <cuda_runtime.h>

#include <cstddef>

namespace ninfer::ops::detail {

// Host entry; assumes `data` is 16-aligned, `bytes` a multiple of 4 and bytes > 0.
void zero_fill_launch(void* data, std::size_t bytes, cudaStream_t stream);

} // namespace ninfer::ops::detail
