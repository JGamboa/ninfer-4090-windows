// Derived from iamwavecut/ninfer-all@dab19476 (Apache-2.0): src/models/weight_read_ahead.{h,cpp}.
// Changes: see read_ahead_lanes.h.
#include "models/qwen3_5/state/read_ahead_lanes.h"

#include "core/device.h"
#include "core/weight_view.h"
#include "ninfer/ops/weight_read_ahead.h"
#include "ninfer/ops/zero_fill.h"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <stdexcept>

namespace ninfer::models::qwen3_5 {

void ReadAheadSpans::add(const void* data, std::int64_t bytes) {
    if (data == nullptr || bytes <= 0 || count >= ops::kWeightReadAheadSpans) { return; }
    items[std::size_t(count++)] = {data, bytes};
}

void ReadAheadSpans::add(const Weight& w) {
    if (w.n <= 0 || w.k <= 0) { return; }
    const std::uint64_t shape[2] = {std::uint64_t(w.n), std::uint64_t(w.k)};
    if (w.layout == QuantLayout::Contiguous) {
        const std::int64_t word = w.qtype == QType::BF16 ? 2 : w.qtype == QType::FP32 ? 4 : 0;
        add(w.qdata, std::int64_t(w.n) * w.k * word);
        return;
    }
    if (w.layout != QuantLayout::RowSplit && w.layout != QuantLayout::TernaryRowK128 &&
        w.layout != QuantLayout::RowScale && w.layout != QuantLayout::BlockScaleK16M128x4) {
        return;
    }
    // A row view of a parent shares the parent's K, so its planes are its rows of the parent's.
    const WeightGeometry g = weight_geometry(w.qtype, w.layout, shape);
    add(w.qdata, std::int64_t(w.n) * std::int64_t(g.code_bytes_per_row));
    add(w.qhigh, std::int64_t(w.n) * std::int64_t(g.high_bytes_per_row));
    add(w.scales, std::int64_t(w.n) * std::int64_t(g.scale_bytes_per_row));
}

ReadAheadLanes::ReadAheadLanes(const Tensor& state, int max_columns, cudaStream_t stream) {
    if (max_columns <= 0) { return; }
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    budget_ = ops::weight_read_ahead_budget(device);
    if (budget_ <= 0) { return; }
    if (state.data == nullptr || state.bytes() < ops::kWeightReadAheadStateWords * 4) {
        throw std::invalid_argument("read-ahead lanes need their device state words");
    }
    max_columns_ = max_columns;
    state_       = static_cast<std::uint32_t*>(state.data);
    for (cudaStream_t& lane : lanes_) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&lane, cudaStreamNonBlocking));
    }
    CUDA_CHECK(cudaStreamCreateWithFlags(&prime_lane_, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&prime_event_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&fork_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&join_, cudaEventDisableTiming));
    CUDA_CHECK(cudaMemsetAsync(state_, 0, ops::kWeightReadAheadStateWords * 4, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

ReadAheadLanes::~ReadAheadLanes() {
    for (const cudaStream_t lane : lanes_) {
        if (lane != nullptr) {
            cudaStreamSynchronize(lane);
            cudaStreamDestroy(lane);
        }
    }
    if (prime_lane_ != nullptr) {
        cudaStreamSynchronize(prime_lane_);
        cudaStreamDestroy(prime_lane_);
    }
    if (prime_event_ != nullptr) { cudaEventDestroy(prime_event_); }
    if (fork_ != nullptr) { cudaEventDestroy(fork_); }
    if (join_ != nullptr) { cudaEventDestroy(join_); }
}

void ReadAheadLanes::begin() noexcept {
    launches_ = 0;
    forked_   = {};
}

bool ReadAheadLanes::launch(const ReadAheadSpans& spans, cudaStream_t stream,
                            std::int64_t consumed_first, int grid_blocks) {
    if (!active()) { return false; }
    // The cache keeps what was read last: the spans' prefix that fits the launch's budget.
    const std::int64_t budget = budget_ + std::max<std::int64_t>(consumed_first, 0);
    std::int64_t bytes        = 0;
    int kept                  = 0;
    while (kept < spans.count && bytes + spans.items[std::size_t(kept)].bytes <= budget) {
        bytes += spans.items[std::size_t(kept++)].bytes;
    }
    if (kept == 0) { return false; }
    // The chain's turn starts from zero in every pass, whatever the pass before it left there.
    // A kernel, not a memset node: a memset node in this graph stalls the main branch's first
    // kernels for hundreds of microseconds while a lane runs.
    if (launches_ == 0) { ops::zero_fill(state_, 2 * 4, stream); }
    const std::uint32_t id = ++launches_;
    const std::size_t lane = id & 1u;
    CUDA_CHECK(cudaEventRecord(fork_, stream));
    CUDA_CHECK(cudaStreamWaitEvent(lanes_[lane], fork_));
    ops::weight_read_ahead(spans.items.data(), kept, state_, id, lanes_[lane], grid_blocks);
    forked_[lane] = true;
    return true;
}

void ReadAheadLanes::join(cudaStream_t stream) {
    for (std::size_t lane = 0; lane < lanes_.size(); ++lane) {
        if (!forked_[lane]) { continue; }
        CUDA_CHECK(cudaEventRecord(join_, lanes_[lane]));
        CUDA_CHECK(cudaStreamWaitEvent(stream, join_));
        forked_[lane] = false;
    }
}

bool ReadAheadLanes::prime(const ReadAheadSpans& spans, cudaStream_t after, int grid_blocks) {
    if (!active() || prime_lane_ == nullptr) { return false; }
    std::int64_t bytes = 0;
    int kept           = 0;
    while (kept < spans.count && bytes + spans.items[std::size_t(kept)].bytes <= budget_) {
        bytes += spans.items[std::size_t(kept++)].bytes;
    }
    if (kept == 0) { return false; }
    // After the pass `after` carries: the device is busy until then, and idle from then until the
    // host submits the next pass.
    CUDA_CHECK(cudaEventRecord(prime_event_, after));
    CUDA_CHECK(cudaStreamWaitEvent(prime_lane_, prime_event_));
    // Its own turn words (2, 3) and a constant id: it never yields to the chain.
    ops::weight_read_ahead(spans.items.data(), kept, state_ + 2, 1, prime_lane_, grid_blocks);
    return true;
}

} // namespace ninfer::models::qwen3_5
