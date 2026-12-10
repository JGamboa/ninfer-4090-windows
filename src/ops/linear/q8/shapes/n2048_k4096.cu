#include "ops/linear/q8/q8_shapes.h"
#include "ops/launcher/hyper_connection.h"
#include "ops/linear/q8/q8_decode.cuh"
#include "ops/linear/q8/q8_ksplit_launch.cuh"

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {
using Geometry = Q8N2048K4096;
using Access   = Q8KSplitScaleAccess;
using Stage    = Q8KSplitActivationStage;
#if defined(NINFER_SM86)
// This geometry's brackets were retuned on a 5090 up to 16 warps/CTA. The fork's original
// W8LinearSmallTProductionSchedule override for this geometry (35B MoE routed projection) folded
// every bracket onto a flat 4-warp K-split instead of inheriting the wider sm_120a schedule, and
// this preserves that same conservative choice across upstream's now per-bracket dispatch; it has
// not been independently re-tuned against these new brackets on sm_89.
using C4  = Q8KSplitSchedule<4, 8, 2, Access::Direct, Cache::cg, Cache::cg, Stage::RuntimeActive>;
using C8  = Q8KSplitSchedule<4, 8, 2, Access::Shared, Cache::ca, Cache::cg, Stage::RuntimeActive>;
using C16 = Q8KSplitSchedule<4, 16, 2, Access::Shared, Cache::ca, Cache::cg, Stage::ActiveOnly>;
using C24 = Q8KSplitSchedule<4, 24, 2, Access::Shared, Cache::ca, Cache::cg, Stage::RuntimeActive>;
using C32 = Q8KSplitSchedule<4, 32, 2, Access::Shared, Cache::cg, Cache::cg, Stage::ActiveOnly>;
using C40 = Q8KSplitSchedule<4, 40, 2, Access::Shared, Cache::cg, Cache::cg, Stage::ActiveOnly>;
using C48 = Q8KSplitSchedule<4, 48, 2, Access::Shared, Cache::ca, Cache::cg, Stage::RuntimeActive>;
using C56 = Q8KSplitSchedule<4, 56, 2, Access::Shared, Cache::ca, Cache::cg, Stage::ActiveOnly>;
using C64 = Q8KSplitSchedule<4, 64, 2, Access::Shared, Cache::ca, Cache::cg, Stage::RuntimeActive>;
#else
using C4  = Q8KSplitSchedule<16, 8, 1, Access::Direct, Cache::cg, Cache::cg, Stage::RuntimeActive>;
using C8  = Q8KSplitSchedule<16, 8, 1, Access::Shared, Cache::ca, Cache::cg, Stage::RuntimeActive>;
using C16 = Q8KSplitSchedule<16, 16, 1, Access::Shared, Cache::ca, Cache::cg, Stage::ActiveOnly>;
using C24 = Q8KSplitSchedule<8, 24, 2, Access::Shared, Cache::ca, Cache::cg, Stage::RuntimeActive>;
using C32 = Q8KSplitSchedule<8, 32, 2, Access::Shared, Cache::cg, Cache::cg, Stage::ActiveOnly>;
using C40 = Q8KSplitSchedule<8, 40, 2, Access::Shared, Cache::cg, Cache::cg, Stage::ActiveOnly>;
using C48 = Q8KSplitSchedule<8, 48, 2, Access::Shared, Cache::ca, Cache::cg, Stage::RuntimeActive>;
using C56 = Q8KSplitSchedule<8, 56, 2, Access::Shared, Cache::ca, Cache::cg, Stage::ActiveOnly>;
using C64 = Q8KSplitSchedule<8, 64, 2, Access::Shared, Cache::ca, Cache::cg, Stage::RuntimeActive>;
#endif

#if defined(NINFER_SM86)
// One column, the mixer output projection of a Qwen4 decode step. The K-split tile above spends
// 15.7 us on it (RTX 4090, in the step, weights read ahead into L2); one warp per row reading its
// 4096 codes directly takes 5.1 us. 16 rows a CTA is one CTA per SM. An activation column that is
// not 16-byte aligned keeps the K-split route.
void launch_q8_decode_r16(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    constexpr int kRowsPerCta = 16;
    if ((reinterpret_cast<std::uintptr_t>(x.data) & 0xfu) != 0) {
        launch_q8_ksplit<Geometry, 4, C4>(x, weight, out, stream);
        return;
    }
    if (weight.padded_shape[1] != Geometry::kInputRows) {
        throw std::invalid_argument("q8 decode: padded K differs from the registered geometry");
    }
    const Q8ContiguousOutput output{static_cast<__nv_bfloat16*>(out.data), Geometry::kOutputRows};
    q8_decode_kernel<Geometry::kInputRows, Geometry::kOutputRows, kRowsPerCta>
        <<<Geometry::kOutputRows / kRowsPerCta, kRowsPerCta * 32, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const std::uint8_t*>(weight.qdata),
            static_cast<const std::uint8_t*>(weight.scales), output);
    CUDA_CHECK(cudaGetLastError());
}

// The row's BF16 projection is injected into the four hyper-connection streams by the lane that
// would have stored it: state[s * 2048 + row] += inject[s] * bf16(row), the arithmetic of
// hyper_connection_inject_kernel.
struct Q8DecodeHyperInjectEpilogue {
    const float* inject;
    __nv_bfloat16* state;

    template <class Output>
    __device__ __forceinline__ void operator()(const Output&, std::int32_t, std::int32_t row,
                                               float accumulator) const {
        const __nv_bfloat16 y = __float2bfloat16_rn(accumulator);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            __nv_bfloat16* slot = state + s * Geometry::kOutputRows + row;
            const float v       = __bfloat162float(*slot) + inject[s] * __bfloat162float(y);
            *slot               = __float2bfloat16_rn(v);
        }
    }
};
#endif
} // namespace

bool q8_n2048_k4096_hyper_inject_supported(const Tensor& x, const Weight& weight) {
#if defined(NINFER_SM86)
    return x.ne[1] == 1 && (reinterpret_cast<std::uintptr_t>(x.data) & 0xfu) == 0 &&
           weight.qtype == QType::Q8_G32_FP16 && weight.layout == QuantLayout::RowSplit &&
           weight.n == Geometry::kOutputRows && weight.k == Geometry::kInputRows &&
           weight.padded_shape[1] == Geometry::kInputRows && weight.qdata != nullptr &&
           weight.scales != nullptr;
#else
    (void)x;
    (void)weight;
    return false;
#endif
}

void q8_n2048_k4096_hyper_inject_launch(const Tensor& x, const Weight& weight, const Tensor& inject,
                                        Tensor& state, cudaStream_t stream) {
#if defined(NINFER_SM86)
    constexpr int kRowsPerCta = 16;
    const Q8ContiguousOutput output{nullptr, Geometry::kOutputRows};
    const Q8DecodeHyperInjectEpilogue epilogue{static_cast<const float*>(inject.data),
                                               static_cast<__nv_bfloat16*>(state.data)};
    q8_decode_kernel<Geometry::kInputRows, Geometry::kOutputRows, kRowsPerCta, Q8ContiguousOutput,
                     Q8DecodeHyperInjectEpilogue>
        <<<Geometry::kOutputRows / kRowsPerCta, kRowsPerCta * 32, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const std::uint8_t*>(weight.qdata),
            static_cast<const std::uint8_t*>(weight.scales), output, epilogue);
    CUDA_CHECK(cudaGetLastError());
#else
    (void)x;
    (void)weight;
    (void)inject;
    (void)state;
    (void)stream;
    throw std::logic_error("q8 hyper inject: route is not built for this target");
#endif
}

Q8Launch select_q8_n2048_k4096(std::int32_t tokens) {
#if defined(NINFER_SM86)
    if (tokens == 1) return launch_q8_decode_r16;
#endif
    if (tokens <= 4) return launch_q8_ksplit<Geometry, 4, C4>;
    if (tokens <= 8) return launch_q8_ksplit<Geometry, 8, C8>;
    if (tokens <= 16) return launch_q8_ksplit<Geometry, 16, C16>;
    if (tokens <= 24) return launch_q8_ksplit<Geometry, 24, C24>;
    if (tokens <= 32) return launch_q8_ksplit<Geometry, 32, C32>;
    if (tokens <= 40) return launch_q8_ksplit<Geometry, 40, C40>;
    if (tokens <= 48) return launch_q8_ksplit<Geometry, 48, C48>;
    if (tokens <= 56) return launch_q8_ksplit<Geometry, 56, C56>;
    if (tokens <= 64) return launch_q8_ksplit<Geometry, 64, C64>;
    if (tokens < 896) return launch_q8_mma_r32_c128;
    return launch_q8_mma_r64_c128;
}

} // namespace ninfer::ops::detail
