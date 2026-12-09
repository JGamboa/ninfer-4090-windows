// zero_fill is exact: the oracle is the bytes. The filled range reads zero and the bytes around
// it (a guard on each side, sizes around the grid-stride boundary) keep their pattern.
#include "ninfer/ops/zero_fill.h"
#include "ops/op_tester.h"

#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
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

int run_size(std::size_t bytes) {
    constexpr std::size_t kGuard = 256;
    std::mt19937 rng(static_cast<std::uint32_t>(bytes));
    std::vector<std::uint8_t> host(bytes + 2 * kGuard);
    for (auto& b : host) { b = static_cast<std::uint8_t>(rng() | 1u); }
    Device buffer(host.size());
    cuda_check(cudaMemcpy(buffer.p, host.data(), host.size(), cudaMemcpyHostToDevice), "upload");
    auto* mid = static_cast<std::uint8_t*>(buffer.p) + kGuard;
    ops::zero_fill(mid, bytes, nullptr);
    cuda_synchronize();
    for (std::size_t i = 0; i < bytes; ++i) { host[kGuard + i] = 0; }
    return verify_exact("zero_fill range and guards", from_device<std::uint8_t>(buffer.p, host.size()),
                        host);
}

int run_validation() {
    Device buffer(1024);
    int failures = 0;
    auto expect_invalid = [&](const char* label, auto&& call) {
        try {
            call();
        } catch (const std::invalid_argument&) { return; }
        std::cerr << label << ": expected std::invalid_argument\n";
        ++failures;
    };
    expect_invalid("null data", [&] { ops::zero_fill(nullptr, 16, nullptr); });
    expect_invalid("size not a multiple of 4", [&] { ops::zero_fill(buffer.p, 18, nullptr); });
    expect_invalid("misaligned data", [&] {
        ops::zero_fill(static_cast<std::uint8_t*>(buffer.p) + 8, 16, nullptr);
    });
    ops::zero_fill(nullptr, 0, nullptr); // a zero count is a no-op
    return failures;
}

} // namespace

int main() {
    int failures = 0;
    // 4096 B: one decode column of the BF16 hidden state; the others cross the grid-stride limit
    // (1024 blocks x 256 threads x 16 B = 4 MiB) and a prefill chunk's hidden state.
    for (const std::size_t bytes : {std::size_t{4}, std::size_t{8}, std::size_t{12}, std::size_t{16},
                                    std::size_t{20}, std::size_t{4096}, std::size_t{4096 * 7},
                                    std::size_t{4} << 20, (std::size_t{4} << 20) + 16,
                                    std::size_t{24} << 20}) {
        failures += run_size(bytes);
    }
    failures += run_validation();
    if (failures == 0) { std::cout << "zero_fill: OK\n"; }
    return failures == 0 ? 0 : 1;
}
