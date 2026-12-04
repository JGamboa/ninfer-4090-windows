#include "ops/linear/bf16/bf16_shapes.h"
#include "ops/linear/bf16/bf16_launch.cuh"

namespace ninfer::ops::detail {
namespace {
using Mma16 = Bf16SmallRowsMmaSchedule<256, 5120, 16, 8>;
using Mma8  = Bf16SmallRowsMmaSchedule<256, 5120, 8, 16>;
} // namespace

Bf16Launch select_bf16_n256_k5120(std::int32_t tokens) {
    if (tokens <= 76) return launch_bf16_small_rows_mma<Mma16>;
    return launch_bf16_small_rows_mma<Mma8>;
}

} // namespace ninfer::ops::detail
