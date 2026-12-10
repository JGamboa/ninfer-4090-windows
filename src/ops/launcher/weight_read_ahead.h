#pragma once

// ninfer::ops::detail - private launch prototype for weight_read_ahead. Included by the wrapper
// (host) and defined by the launcher (.cu). Not part of the public api.

#include "ninfer/ops/weight_read_ahead.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

// Whole 128-byte lines of one span: `first` is 128-aligned, `lines` > 0.
struct ReadAheadLines {
    const unsigned char* first = nullptr;
    std::int64_t lines         = 0;
};

// Host entry; assumes the wrapper trimmed every span to whole lines and 0 < count <= kWeightReadAheadSpans.
void weight_read_ahead_launch(const ReadAheadLines* spans, int count, std::uint32_t* state,
                              std::uint32_t launch_id, cudaStream_t stream, int grid_blocks = 0);

} // namespace ninfer::ops::detail
