// Derived from iamwavecut/ninfer-all@dab19476 (Apache-2.0): src/ops/moe_experts/moe_expert_prefetch.cu (weight_read_ahead, weight_read_ahead_budget).
// Changes: validation and the line trimming live in this host wrapper; the budget reads the
// device attribute directly.
// ninfer::ops - weight_read_ahead wrapper: validates the public contract, trims each span to its
// whole 128-byte lines and dispatches to the launcher. Host-compiled.
#include "ninfer/ops/weight_read_ahead.h"

#include "core/device.h" // CUDA_CHECK
#include "ops/launcher/weight_read_ahead.h"

#include <array>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {

void weight_read_ahead(const WeightSpan* spans, int count, std::uint32_t* state,
                       std::uint32_t launch_id, cudaStream_t stream, int grid_blocks) {
    if (count <= 0) { return; }
    if (count > kWeightReadAheadSpans || spans == nullptr || state == nullptr || launch_id == 0) {
        throw std::invalid_argument(
            "weight_read_ahead: invalid span count, spans, state or launch id");
    }
    std::array<detail::ReadAheadLines, kWeightReadAheadSpans> lines{};
    int n = 0;
    for (int i = 0; i < count; ++i) {
        if (spans[i].data == nullptr || spans[i].bytes < 128) { continue; }
        const auto begin = reinterpret_cast<std::uintptr_t>(spans[i].data);
        const auto first = (begin + 127) & ~std::uintptr_t(127);
        const auto last  = (begin + std::uintptr_t(spans[i].bytes)) & ~std::uintptr_t(127);
        if (last <= first) { continue; }
        lines[std::size_t(n)] = {reinterpret_cast<const unsigned char*>(first),
                                 std::int64_t(last - first) / 128};
        ++n;
    }
    if (n == 0) { return; }
    detail::weight_read_ahead_launch(lines.data(), n, state, launch_id, stream, grid_blocks);
}

std::int64_t weight_read_ahead_budget(int device) {
    int l2_bytes = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, device));
    return l2_bytes < kWeightReadAheadMinCache ? 0 : std::int64_t(l2_bytes);
}

} // namespace ninfer::ops
