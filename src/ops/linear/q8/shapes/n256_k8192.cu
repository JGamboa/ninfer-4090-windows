#include "ops/linear/q8/q8_few_rows_gemv.cuh"
#include "ops/linear/q8/q8_ksplit_launch.cuh"
#include "ops/linear/q8/q8_shapes.h"

namespace ninfer::ops::detail {
namespace {
// Hyper-connection down-mixer [256,8192].
using Geometry = Q8N256K8192;
// T <= 8: one row per CTA, eight K warps (the 2-4 MB weight read dominates).
template <int R, int T>
using Gemv = Q8FewRowsSchedule<16, 8, 1, R, T>;
// T <= 64: tensor-core K-split tile.
using Access = Q8KSplitScaleAccess;
using Stage  = Q8KSplitActivationStage;
using S64 = Q8KSplitSchedule<4, 64, 2, Access::Shared, Cache::ca, Cache::cg, Stage::RuntimeActive>;
} // namespace

Q8Launch select_q8_n256_k8192(std::int32_t tokens) {
    if (tokens <= 1) return launch_q8_few_rows_gemv<Geometry, Gemv<1, 1>>;
    if (tokens <= 2) return launch_q8_few_rows_gemv<Geometry, Gemv<1, 2>>;
    if (tokens <= 4) return launch_q8_few_rows_gemv<Geometry, Gemv<1, 4>>;
    if (tokens <= 8) return launch_q8_few_rows_gemv<Geometry, Gemv<1, 8>>;
    if (tokens <= 16) return launch_q8_few_rows_gemv<Geometry, Gemv<2, 16>>;
    if (tokens <= 32) return launch_q8_few_rows_gemv<Geometry, Gemv<4, 32>>;
    if (tokens <= 64) return launch_q8_ksplit<Geometry, 64, S64>;
    // 256 rows are two to eight CTAs of a 32..128-row tile, so the 128-iteration K loop of a
    // handful of CTAs is the critical path, not the tensor cores. 16-row tiles give 16 x ceil(T/64)
    // CTAs (two per SM at T = 1024) and win up to T = 1280; beyond it their extra weight re-reads
    // lose to the 32-row tile (T = 1536: 123 against 118 us).
    if (tokens <= 1280) return launch_q8_mma_r16_c64;
    return launch_q8_mma_r32_c64;
}

} // namespace ninfer::ops::detail
