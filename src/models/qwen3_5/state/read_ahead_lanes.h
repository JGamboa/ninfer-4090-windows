// Derived from iamwavecut/ninfer-all@dab19476 (Apache-2.0): src/models/weight_read_ahead.{h,cpp}.
// Changes: the lanes' turn word is a region of the Program's persistent layout instead of a
// DeviceBuffer; the chain restarts at id 1 every pass and its turn is zeroed in the pass, so a
// graph replay never reads a previous replay's ids; a Weight's spans follow the artifact's
// WeightGeometry (RowSplit, ternary, row-scaled FP8, NVFP4, contiguous).
#pragma once

// Weight read-ahead of a decode pass (ops::weight_read_ahead). At a layer's start the pass
// launches, on a lane beside its stream, a kernel that reads the weights the layer's kernels come
// to into the L2 cache, in the order those kernels use them, so each of them finds its weights
// there, read while the kernels before it left the memory's bandwidth unused. Two lanes alternate
// and take turns: a launch that runs late stops when the next one starts. No value changes.
//
// The lanes are Program state created at planning: two streams, two events and the turn words.
// A pass (one captured Graph or one eager call) begins with begin(), launches any number of times
// and ends with join(), which makes the pass's stream wait for every lane that launched, so a
// capture ends with every stream it forked joined. One pass at a time uses them.

#include "core/tensor.h"
#include "core/weight.h"
#include "ninfer/ops/weight_read_ahead.h"

#include <cuda_runtime_api.h>

#include <array>
#include <cstdint>

namespace ninfer::models::qwen3_5 {

// The widest decode call that reads ahead: one column, an ordinary decode step of one request.
// Qwen4-35B-A3B on an RTX 4090 (greedy, KV fp8, median of three, A/B in one binary): one column
// gains 5% (189.5 -> 199.4-201.0 tok/s); the verify rounds of MTP lose, 3 columns 4.8% (288.0 ->
// 274.3 tok/s) and 7.6% on an 8K prompt (373.2 -> 344.7), 2 columns 7.5% (247.9 -> 229.2). A wider
// call's own kernels leave the memory less bandwidth to spare, so the lane takes it from them.
inline constexpr int kReadAheadMaxColumns = 1;

// The device spans one read-ahead launch takes, in the order their kernels read them.
struct ReadAheadSpans {
    std::array<ops::WeightSpan, ops::kWeightReadAheadSpans> items{};
    int count = 0;

    // Nothing for a null pointer, no bytes, or a full list.
    void add(const void* data, std::int64_t bytes);
    // The device planes of a matrix: contiguous BF16/FP32 values, or the codes, high bits and
    // scales of a row-split, ternary, row-scaled FP8 or NVFP4 weight. Nothing for another form.
    void add(const Weight& weight);
};

class ReadAheadLanes {
public:
    // On the current device; `state` is an I32 tensor of at least ops::kWeightReadAheadStateWords
    // words the lanes own (zeroed here). `max_columns` is the widest call that launches; 0, or a
    // device whose L2 cache is under ops::kWeightReadAheadMinCache, leaves the lanes inactive:
    // no stream or event is created.
    ReadAheadLanes(const Tensor& state, int max_columns, cudaStream_t stream);
    ~ReadAheadLanes();
    ReadAheadLanes(const ReadAheadLanes&)            = delete;
    ReadAheadLanes& operator=(const ReadAheadLanes&) = delete;

    [[nodiscard]] bool active() const noexcept { return budget_ > 0 && max_columns_ > 0; }
    [[nodiscard]] bool reads(int columns) const noexcept { return active() && columns <= max_columns_; }
    [[nodiscard]] int max_columns() const noexcept { return max_columns_; }
    // The bytes one launch holds at most: the device's L2 cache.
    [[nodiscard]] std::int64_t budget() const noexcept { return budget_; }

    // Starts a pass whose work goes to `stream`.
    void begin() noexcept;
    // Reads the prefix of `spans` that fits the budget on the next lane, after the work `stream`
    // has issued. False when no span fits or the lanes are inactive.
    // `consumed_first` bytes at the head of `spans` are read by the pass before the rest is held
    // (a layer's own first weights), so they do not count against the budget. `grid_blocks` 0
    // keeps the read kernel's default grid (ops::weight_read_ahead).
    bool launch(const ReadAheadSpans& spans, cudaStream_t stream, std::int64_t consumed_first = 0,
                int grid_blocks = 0);
    // Makes `stream` wait for the lanes that launched in this pass.
    void join(cudaStream_t stream);
    // Outside a pass: reads `spans` into L2 once the work `after` has issued is done, on a lane of
    // its own turn words, while the host prepares the next pass (the device is idle then). Eager,
    // never captured; `grid_blocks` 0 keeps the chain's grid. False when nothing was launched.
    bool prime(const ReadAheadSpans& spans, cudaStream_t after, int grid_blocks);

private:
    std::array<cudaStream_t, 2> lanes_{};
    std::array<bool, 2> forked_{};
    cudaEvent_t fork_ = nullptr, join_ = nullptr;
    cudaStream_t prime_lane_ = nullptr;
    cudaEvent_t prime_event_ = nullptr;
    std::uint32_t* state_ = nullptr;
    std::uint32_t launches_ = 0;
    std::int64_t budget_    = 0;
    int max_columns_        = 0;
};

} // namespace ninfer::models::qwen3_5
