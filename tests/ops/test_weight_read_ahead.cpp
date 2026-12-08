// weight_read_ahead has no output: its contract is that it changes no value (the spans it reads,
// its neighbours, the state's sink) and reads nothing outside the spans. The oracle is exact: the
// bytes of every buffer before and after, with spans of every alignment and size around the
// 128-byte line the Op trims to. Reads outside a span are checked by running this test under
// compute-sanitizer with spans that end exactly at the end of an allocation.
#include "ninfer/ops/weight_read_ahead.h"
#include "ops/op_tester.h"

#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

struct Device {
    void* p = nullptr;
    explicit Device(std::size_t bytes) { cuda_check(cudaMalloc(&p, bytes), "cudaMalloc"); }
    ~Device() { cudaFree(p); }
    Device(const Device&)            = delete;
    Device& operator=(const Device&) = delete;
};

std::vector<std::uint8_t> pattern(std::size_t bytes, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<std::uint8_t> out(bytes);
    for (auto& b : out) { b = static_cast<std::uint8_t>(rng()); }
    return out;
}

std::vector<std::uint32_t> read_state(const Device& state) {
    return from_device<std::uint32_t>(state.p, ops::kWeightReadAheadStateWords);
}

// Spans of every alignment inside one buffer that ends exactly at its allocation's end.
int run_spans(std::size_t bytes) {
    const auto host = pattern(bytes, 17u);
    Device buffer(bytes);
    Device state(ops::kWeightReadAheadStateWords * 4);
    cuda_check(cudaMemcpy(buffer.p, host.data(), bytes, cudaMemcpyHostToDevice), "upload");
    cuda_check(cudaMemset(state.p, 0, ops::kWeightReadAheadStateWords * 4), "state");
    cuda_synchronize(); // the legacy stream does not order the non-blocking lanes after it
    const auto* base = static_cast<const std::uint8_t*>(buffer.p);

    std::vector<ops::WeightSpan> spans;
    spans.push_back({base, std::int64_t(bytes)});                // whole buffer, to its end
    spans.push_back({base + 37, std::int64_t(bytes) - 37 - 45}); // unaligned both ends
    spans.push_back({base + 3, 100});                            // under one line
    spans.push_back({base + 5, 130});                            // holds no whole aligned line
    spans.push_back({nullptr, 4096});                            // skipped
    spans.push_back({base, 0});                                  // skipped
    spans.push_back({base + 128, 128});                          // exactly one line
    spans.push_back({base + bytes - 128, 128});                  // the last line of the allocation
    spans.push_back({base + bytes - 1, 1});                      // the last byte

    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    ops::weight_read_ahead(spans.data(), int(spans.size()), static_cast<std::uint32_t*>(state.p), 1,
                           stream);
    cuda_synchronize(stream);
    cuda_check(cudaStreamDestroy(stream), "stream destroy");

    int failures = verify_exact("weight_read_ahead leaves the span bytes unchanged",
                                from_device<std::uint8_t>(buffer.p, bytes), host);
    const auto words = read_state(state);
    if (words[0] != 1u) {
        std::cerr << "weight_read_ahead (" << bytes << " bytes): the turn word holds " << words[0]
                  << ", expected 1\n";
        ++failures;
    }
    if (words[1] != 0u) {
        std::cerr << "weight_read_ahead: the sink word was written\n";
        ++failures;
    }
    return failures;
}

// Two chained launches on two streams and an id past the modulo: no value changes whichever
// launch yields, and the turn ends as the id of one of the launches.
int run_chain() {
    const std::size_t bytes = std::size_t{24} << 20;
    const auto host         = pattern(bytes, 29u);
    Device buffer(bytes);
    Device state(ops::kWeightReadAheadStateWords * 4);
    cuda_check(cudaMemcpy(buffer.p, host.data(), bytes, cudaMemcpyHostToDevice), "upload");
    cuda_check(cudaMemset(state.p, 0, ops::kWeightReadAheadStateWords * 4), "state");
    cuda_synchronize(); // the legacy stream does not order the non-blocking lanes after it
    cudaStream_t lanes[2] = {};
    for (auto& lane : lanes) {
        cuda_check(cudaStreamCreateWithFlags(&lane, cudaStreamNonBlocking), "stream");
    }
    const ops::WeightSpan span{buffer.p, std::int64_t(bytes)};
    const std::uint32_t first = 63;
    for (std::uint32_t i = 0; i < 6; ++i) {
        ops::weight_read_ahead(&span, 1, static_cast<std::uint32_t*>(state.p), first + i,
                               lanes[(first + i) & 1u]);
    }
    for (auto lane : lanes) {
        cuda_synchronize(lane);
        cuda_check(cudaStreamDestroy(lane), "stream destroy");
    }
    int failures = verify_exact("weight_read_ahead chain leaves the bytes unchanged",
                                from_device<std::uint8_t>(buffer.p, bytes), host);
    const auto words = read_state(state);
    bool is_a_launch = false;
    for (std::uint32_t i = 0; i < 6; ++i) { is_a_launch |= words[0] == ((first + i) & 63u); }
    if (!is_a_launch || words[1] != 0u) {
        std::cerr << "weight_read_ahead chain: unexpected state " << words[0] << ", " << words[1]
                  << '\n';
        ++failures;
    }
    return failures;
}

template <class F>
int expect_invalid(const char* label, F&& call) {
    try {
        call();
    } catch (const std::invalid_argument&) { return 0; }
    std::cerr << label << ": expected std::invalid_argument\n";
    return 1;
}

int run_validation() {
    Device buffer(1024);
    Device state(ops::kWeightReadAheadStateWords * 4);
    auto* words = static_cast<std::uint32_t*>(state.p);
    const ops::WeightSpan span{buffer.p, 1024};
    std::vector<ops::WeightSpan> too_many(std::size_t(ops::kWeightReadAheadSpans) + 1, span);
    int failures = 0;
    failures += expect_invalid("too many spans", [&] {
        ops::weight_read_ahead(too_many.data(), int(too_many.size()), words, 1, nullptr);
    });
    failures += expect_invalid("no state",
                               [&] { ops::weight_read_ahead(&span, 1, nullptr, 1, nullptr); });
    failures += expect_invalid("launch id 0",
                               [&] { ops::weight_read_ahead(&span, 1, words, 0, nullptr); });
    failures += expect_invalid("no spans", [&] { ops::weight_read_ahead(nullptr, 1, words, 1, nullptr); });
    // No spans: nothing launches and the state is untouched.
    cuda_check(cudaMemset(state.p, 0, ops::kWeightReadAheadStateWords * 4), "state");
    cuda_synchronize(); // the legacy stream does not order the non-blocking lanes after it
    ops::weight_read_ahead(nullptr, 0, words, 1, nullptr);
    cuda_synchronize();
    for (std::uint32_t w : read_state(state)) {
        if (w != 0u) {
            std::cerr << "weight_read_ahead with no spans wrote the state\n";
            ++failures;
        }
    }
    int device = 0;
    cuda_check(cudaGetDevice(&device), "cudaGetDevice");
    int l2 = 0;
    cuda_check(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, device), "L2 size");
    const std::int64_t budget = ops::weight_read_ahead_budget(device);
    if (budget != (l2 < ops::kWeightReadAheadMinCache ? 0 : l2)) {
        std::cerr << "weight_read_ahead_budget " << budget << " does not match the L2 size " << l2
                  << '\n';
        ++failures;
    }
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = 0;
    for (const std::size_t bytes : {std::size_t{4096}, std::size_t{1} << 20, (std::size_t{9} << 20) + 256}) {
        failures += run_spans(bytes);
    }
    failures += run_chain();
    failures += run_validation();
    std::cout << (failures ? "FAIL" : "OK") << " weight_read_ahead\n";
    return failures ? 1 : 0;
}
