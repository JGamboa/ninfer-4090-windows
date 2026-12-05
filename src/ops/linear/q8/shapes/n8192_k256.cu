#include "ops/linear/q8/q8_few_rows_gemv.cuh"
#include "ops/linear/q8/q8_shapes.h"

namespace ninfer::ops::detail {
namespace {
// Hyper-connection up-mixer [8192,256]: a warp owns whole rows (one 256-code phase per row).
using Geometry = Q8N8192K256;
template <int R, int T>
using Gemv = Q8FewRowsSchedule<8, 1, 8, R, T>;
} // namespace

Q8Launch select_q8_n8192_k256(std::int32_t tokens) {
    if (tokens <= 1) return launch_q8_few_rows_gemv<Geometry, Gemv<2, 1>>;
    if (tokens <= 2) return launch_q8_few_rows_gemv<Geometry, Gemv<2, 2>>;
    if (tokens <= 4) return launch_q8_few_rows_gemv<Geometry, Gemv<2, 4>>;
    if (tokens <= 64) return launch_q8_mma_r32_c64;
    if (tokens < 896) return launch_q8_mma_r32_c128;
    return launch_q8_mma_r64_c128;
}

} // namespace ninfer::ops::detail
