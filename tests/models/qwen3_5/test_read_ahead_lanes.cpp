// Weight read-ahead lanes of a Qwen4 decode pass (state/read_ahead_lanes.h).
//  - Host: the spans a Weight contributes are its device planes, sized from the stored geometry
//    (Q4/Q5/Q6/Q8 row-split codes, high bits and scales; contiguous BF16), computed here by hand.
//  - Device: a pass of launches captured into one CUDA Graph (the lanes fork and join inside the
//    capture), instantiated and replayed more than once, and the same pass run eagerly, leave every
//    weight byte unchanged and the lanes reusable.
#include "models/qwen3_5/state/read_ahead_lanes.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

using namespace ninfer;
using namespace ninfer::models::qwen3_5;

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

Weight row_split(QType type, std::int32_t n, std::int32_t k, const void* codes, const void* high,
                 const void* scales) {
    Weight w;
    w.qtype  = type;
    w.layout = QuantLayout::RowSplit;
    w.n      = n;
    w.k      = k;
    w.qdata  = codes;
    w.qhigh  = high;
    w.scales = scales;
    return w;
}

void host_spans() {
    // Distinct non-null addresses; the host test only reads sizes.
    static char arena[4096];
    const std::int32_t n = 256, k = 2048;
    // Groups of 64 columns hold 32 code bytes (4 bits), 2 scale bytes, and 0/8/16 high bytes
    // (Q4/Q5/Q6); Q8 groups are 32 columns of 32 code bytes. K = 2048 is 32 (Q8: 64) groups a row.
    {
        ReadAheadSpans s;
        s.add(row_split(QType::Q4_G64_FP16, n, k, arena, nullptr, arena + 64));
        check(s.count == 2, "Q4 contributes codes and scales");
        check(s.items[0].bytes == 256 * 32 * 32 && s.items[1].bytes == 256 * 32 * 2,
              "Q4 plane sizes");
    }
    {
        ReadAheadSpans s;
        s.add(row_split(QType::Q5_G64_FP16, n, k, arena, arena + 32, arena + 64));
        check(s.count == 3, "Q5 contributes codes, high bits and scales");
        check(s.items[0].bytes == 256 * 32 * 32 && s.items[1].bytes == 256 * 32 * 8 &&
                  s.items[2].bytes == 256 * 32 * 2,
              "Q5 plane sizes");
    }
    {
        ReadAheadSpans s;
        s.add(row_split(QType::Q6_G64_FP16, n, k, arena, arena + 32, arena + 64));
        check(s.count == 3 && s.items[1].bytes == 256 * 32 * 16, "Q6 high-bit plane size");
    }
    {
        ReadAheadSpans s;
        s.add(row_split(QType::Q8_G32_FP16, n, k, arena, nullptr, arena + 64));
        check(s.count == 2 && s.items[0].bytes == 256 * 64 * 32 && s.items[1].bytes == 256 * 64 * 2,
              "Q8 plane sizes");
    }
    {
        // A K that is not a multiple of 128 pads to the stored geometry: 192 -> 256 columns.
        ReadAheadSpans s;
        s.add(row_split(QType::Q4_G64_FP16, 8, 192, arena, nullptr, arena + 64));
        check(s.count == 2 && s.items[0].bytes == 8 * 4 * 32 && s.items[1].bytes == 8 * 4 * 2,
              "Q4 K padded to 128 columns");
    }
    {
        Weight w;
        w.qtype  = QType::BF16;
        w.layout = QuantLayout::Contiguous;
        w.n      = 257;
        w.k      = 2048;
        w.qdata  = arena;
        ReadAheadSpans s;
        s.add(w);
        check(s.count == 1 && s.items[0].bytes == 257 * 2048 * 2, "BF16 matrix bytes");
        w.qtype = QType::FP32;
        ReadAheadSpans f;
        f.add(w);
        check(f.count == 1 && f.items[0].bytes == 257 * 2048 * 4, "FP32 matrix bytes");
    }
    {
        // Ternary rows are one plane of 13-byte units per 64 columns (26 per 128, scale included).
        Weight w;
        w.qtype  = QType::T5_G128_FP16;
        w.layout = QuantLayout::TernaryRowK128;
        w.n      = 5120;
        w.k      = 6144;
        w.qdata  = arena;
        ReadAheadSpans s;
        s.add(w);
        check(s.count == 1 && s.items[0].bytes == std::int64_t(5120) * 48 * 26,
              "ternary code plane bytes");
    }
    {
        // Nothing for an unsupported form, a null plane, or a full list.
        Weight w = row_split(QType::Q4_G64_FP16, n, k, nullptr, nullptr, nullptr);
        ReadAheadSpans s;
        s.add(w);
        check(s.count == 0, "null planes add nothing");
        w.layout = QuantLayout::Iq4NlRow;
        w.qdata  = arena;
        s.add(w);
        check(s.count == 0, "a table format adds nothing");
        for (int i = 0; i < ops::kWeightReadAheadSpans + 5; ++i) { s.add(arena, 128); }
        check(s.count == ops::kWeightReadAheadSpans, "the list stops at its capacity");
    }
}

void check_unchanged(const std::vector<void*>& buffers, const std::vector<std::uint8_t>& expected,
                     const char* what) {
    for (void* buffer : buffers) {
        std::vector<std::uint8_t> got(expected.size());
        check(cudaMemcpy(got.data(), buffer, got.size(), cudaMemcpyDeviceToHost) == cudaSuccess,
              "copy back");
        check(got == expected, what);
    }
}

void device_lanes() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::cout << "no CUDA device: the lane lifecycle was not run\n";
        return;
    }
    cudaStream_t stream = nullptr;
    check(cudaStreamCreate(&stream) == cudaSuccess, "stream");
    void* state = nullptr;
    check(cudaMalloc(&state, 256) == cudaSuccess, "state");
    const Tensor state_tensor(state, DType::I32, {int(ops::kWeightReadAheadStateWords)});

    // Inactive: no columns, and the width gate.
    {
        ReadAheadLanes off(state_tensor, 0, stream);
        check(!off.active() && !off.reads(1), "0 columns leaves the lanes inactive");
    }
    ReadAheadLanes lanes(state_tensor, 8, stream);
    int device = 0;
    cudaGetDevice(&device);
    const bool expect_active = ops::weight_read_ahead_budget(device) > 0;
    check(lanes.active() == expect_active, "the lanes are active exactly where the L2 cache admits");
    if (!lanes.active()) {
        std::cout << "device L2 cache under the read-ahead minimum: lane lifecycle skipped\n";
        cudaFree(state);
        cudaStreamDestroy(stream);
        return;
    }
    check(lanes.reads(8) && !lanes.reads(9), "reads() gates on the width");

    constexpr std::size_t kBytes = std::size_t{3} << 20;
    std::vector<std::uint8_t> host(kBytes);
    for (std::size_t i = 0; i < host.size(); ++i) { host[i] = std::uint8_t(i * 2654435761u >> 13); }
    std::vector<void*> buffers(3, nullptr);
    for (void*& b : buffers) {
        check(cudaMalloc(&b, kBytes) == cudaSuccess, "weight buffer");
        check(cudaMemcpy(b, host.data(), kBytes, cudaMemcpyHostToDevice) == cudaSuccess, "upload");
    }
    ReadAheadSpans spans;
    for (void* b : buffers) { spans.add(b, std::int64_t(kBytes)); }
    // A span list bigger than the budget keeps its prefix: nothing is launched for a first span
    // that alone exceeds it.
    ReadAheadSpans too_big;
    too_big.add(buffers[0], lanes.budget() + 1);

    // Eager pass.
    lanes.begin();
    check(lanes.launch(spans, stream), "eager launch");
    check(lanes.launch(spans, stream), "second eager launch on the other lane");
    check(lanes.launch(spans, stream, 0, 48), "eager launch with an explicit grid");
    check(!lanes.launch(too_big, stream), "a first span over the budget launches nothing");
    lanes.join(stream);
    check(cudaStreamSynchronize(stream) == cudaSuccess, "eager pass completes");
    check_unchanged(buffers, host, "eager pass leaves the weights unchanged");

    // The same pass captured into a Graph: the lanes fork from the stream and join back, so the
    // capture ends with nothing forked; replayed twice, and a second capture reuses the lanes.
    for (int capture = 0; capture < 2; ++capture) {
        cudaGraph_t graph = nullptr;
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess,
              "begin capture");
        lanes.begin();
        for (int i = 0; i < 5; ++i) { check(lanes.launch(spans, stream), "captured launch"); }
        lanes.join(stream);
        check(cudaStreamEndCapture(stream, &graph) == cudaSuccess && graph != nullptr,
              "end capture: every forked lane joined");
        cudaGraphExec_t exec = nullptr;
        check(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess, "instantiate");
        for (int replay = 0; replay < 3; ++replay) {
            check(cudaGraphLaunch(exec, stream) == cudaSuccess, "replay");
        }
        check(cudaStreamSynchronize(stream) == cudaSuccess, "graph replays complete");
        check_unchanged(buffers, host, "graph replays leave the weights unchanged");
        // Replays do not leave the chain's turn at a stale id: it holds the last launch's.
        std::uint32_t words[ops::kWeightReadAheadStateWords] = {};
        cudaMemcpy(words, state, sizeof(words), cudaMemcpyDeviceToHost);
        check(words[0] >= 1 && words[0] <= 5 && words[1] == 0, "the turn is an id of the last pass");
        // Between passes: a primed read on its own lane and turn words, then the pass again.
        check(lanes.prime(spans, stream, 8), "prime between passes");
        check(!lanes.prime(too_big, stream, 8), "a first span over the budget primes nothing");
        check(cudaGraphLaunch(exec, stream) == cudaSuccess, "replay after a primed read");
        check(cudaDeviceSynchronize() == cudaSuccess, "primed read and replay complete");
        check_unchanged(buffers, host, "a primed read leaves the weights unchanged");
        cudaMemcpy(words, state, sizeof(words), cudaMemcpyDeviceToHost);
        check(words[0] >= 1 && words[0] <= 5 && words[1] == 0 && words[3] == 0,
              "a primed read leaves the chain's turn alone");
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
    }
    for (void* b : buffers) { cudaFree(b); }
    cudaFree(state);
}

} // namespace

int main() {
    host_spans();
    device_lanes();
    std::cout << (failures ? "FAIL" : "OK") << " read_ahead_lanes\n";
    return failures ? 1 : 0;
}
