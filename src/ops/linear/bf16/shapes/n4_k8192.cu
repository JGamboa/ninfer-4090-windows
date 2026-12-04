#include "ops/linear/bf16/bf16_shapes.h"
#include "ops/linear/bf16/bf16_launch.cuh"

namespace ninfer::ops::detail {
namespace {
using Geometry = Bf16Geometry<4, 8192>;
using Decode = Bf16FewRowsSchedule<8, 1>;
using Bulk   = Bf16FewRowsSchedule<1, 8>;
} // namespace

Bf16Launch select_bf16_n4_k8192(std::int32_t tokens) {
    if (tokens <= 8) return launch_bf16_few_rows<Geometry, Decode>;
    return launch_bf16_few_rows<Geometry, Bulk>;
}

} // namespace ninfer::ops::detail
