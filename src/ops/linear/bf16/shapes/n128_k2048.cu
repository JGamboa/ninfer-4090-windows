#include "ops/linear/bf16/bf16_shapes.h"
#include "ops/linear/bf16/bf16_launch.cuh"

namespace ninfer::ops::detail {
namespace {
using Geometry = Bf16Geometry<128, 2048>;
using Gemv = Bf16GemvSchedule<8, 8, 1, 8, 2, Bf16ActivationAccess::Direct, Bf16WeightCache::Default,
                              Bf16PhaseOrder::Sequential, 1, 2, 1, 2>;
using C = Bf16SimtSchedule<8, 8, 1, 8, 1, 4, Bf16SimtActivationAccess::WarpPacked,
                              Bf16WeightCache::Default, Bf16PhaseOrder::Sequential, 1, 2, 1, 2>;
using Mma16 = Bf16SmallRowsMmaSchedule<128, 2048, 16, 8>;
using Mma8  = Bf16SmallRowsMmaSchedule<128, 2048, 8, 16>;
} // namespace

Bf16Launch select_bf16_n128_k2048(std::int32_t tokens) {
    if (tokens == 1) return launch_bf16_gemv<Geometry, Gemv>;
    if (tokens <= 2) return launch_bf16_simt<Geometry, 2, C>;
    if (tokens <= 4) return launch_bf16_simt<Geometry, 4, C>;
    if (tokens <= 8) return launch_bf16_simt<Geometry, 8, C>;
    if (tokens <= 76) return launch_bf16_small_rows_mma<Mma16>;
    return launch_bf16_small_rows_mma<Mma8>;
}

} // namespace ninfer::ops::detail
