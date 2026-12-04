#pragma once
#include "core/device.h"
#include "ops/common/math.h"
#include "ops/common/token_slices.h"
#include "ops/linear/bf16/bf16_launch.h"
#include "ops/linear/bf16/bf16_few_rows.cuh"
#include "ops/linear/bf16/bf16_gemv.cuh"
#include "ops/linear/bf16/bf16_simt.cuh"
#include "ops/linear/bf16/bf16_gemm_mma.cuh"
#include "ops/linear/bf16/bf16_small_rows_mma.cuh"

namespace ninfer::ops::detail {
template <class Geometry, class Schedule>
void launch_bf16_gemv(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    const Bf16ContiguousOutput output{static_cast<__nv_bfloat16*>(out.data)};
    bf16_gemv_kernel<Geometry, Schedule>
        <<<Geometry::kOutputRows / Schedule::kRowsPerCta, Schedule::kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const __nv_bfloat16*>(weight.qdata), output);
    CUDA_CHECK(cudaGetLastError());
}

template <class Geometry, int Capacity, class Schedule>
void launch_bf16_simt(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    static_assert(Geometry::kOutputRows % Schedule::kRowsPerCta == 0);
    const Bf16SimtContiguousOutput output{static_cast<__nv_bfloat16*>(out.data),
                                          Geometry::kOutputRows};
    bf16_simt_kernel<Geometry, Capacity, Schedule, Bf16SimtContiguousOutput, true>
        <<<Geometry::kOutputRows / Schedule::kRowsPerCta, Schedule::kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const __nv_bfloat16*>(weight.qdata), output, x.ne[1]);
    CUDA_CHECK(cudaGetLastError());
}

template <class Geometry, class Schedule, bool FullTokens>
void launch_bf16_mma_variant(const Tensor& x, const Weight& weight, Tensor& out,
                             cudaStream_t stream) {
    static_assert(Geometry::kOutputRows % Schedule::kBlockRows == 0);
    static_assert(Geometry::kInputRows % Schedule::kBlockK == 0);
    const int blocks =
        Geometry::kOutputRows / Schedule::kBlockRows * div_up(x.ne[1], Schedule::kBlockCols);
    const Bf16MmaContiguousOutput output{static_cast<__nv_bfloat16*>(out.data),
                                         Geometry::kOutputRows};
    if constexpr (Schedule::kSharedBytes > 48 * 1024) {
        static const cudaError_t attr = cudaFuncSetAttribute(
            bf16_gemm_mma_kernel<Geometry, Schedule, FullTokens, Bf16MmaContiguousOutput>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, Schedule::kSharedBytes);
        CUDA_CHECK(attr);
    }
    bf16_gemm_mma_kernel<Geometry, Schedule, FullTokens>
        <<<blocks, Schedule::kThreads, Schedule::kSharedBytes, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const __nv_bfloat16*>(weight.qdata), output, x.ne[1]);
    CUDA_CHECK(cudaGetLastError());
}

template <class Geometry, class Schedule>
void launch_bf16_mma(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    if (x.ne[1] % Schedule::kBlockCols == 0)
        launch_bf16_mma_variant<Geometry, Schedule, true>(x, weight, out, stream);
    else
        launch_bf16_mma_variant<Geometry, Schedule, false>(x, weight, out, stream);
}

template <class Schedule>
void launch_bf16_small_rows_chunk(const __nv_bfloat16* x, const __nv_bfloat16* weight,
                                  __nv_bfloat16* out, std::int32_t tokens, cudaStream_t stream) {
    constexpr int kRowTiles = Schedule::kRows / Schedule::kOutputRowsPerCta;
    const dim3 grid(kRowTiles, div_up(tokens, Schedule::kTileTokens));
    static const cudaError_t attr =
        cudaFuncSetAttribute(bf16_small_rows_mma_kernel<Schedule>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, Schedule::kSharedBytes);
    CUDA_CHECK(attr);
    bf16_small_rows_mma_kernel<Schedule>
        <<<grid, Schedule::kThreads, Schedule::kSharedBytes, stream>>>(x, weight, out, tokens);
    CUDA_CHECK(cudaGetLastError());
}

template <class Schedule>
void launch_bf16_small_rows_mma(const Tensor& x, const Weight& weight, Tensor& out,
                                cudaStream_t stream) {
    for_each_token_slice(x.ne[1], Schedule::kTileTokens, [&](int offset, int count) {
        launch_bf16_small_rows_chunk<Schedule>(
            static_cast<const __nv_bfloat16*>(x.data) +
                static_cast<std::int64_t>(offset) * Schedule::kHidden,
            static_cast<const __nv_bfloat16*>(weight.qdata),
            static_cast<__nv_bfloat16*>(out.data) +
                static_cast<std::int64_t>(offset) * Schedule::kRows,
            count, stream);
    });
}

template <class Geometry, class Schedule>
void launch_bf16_few_rows(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    bf16_few_rows_kernel<Geometry, Schedule>
        <<<div_up(x.ne[1], Schedule::kTokensPerCta), Schedule::kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const __nv_bfloat16*>(weight.qdata), static_cast<__nv_bfloat16*>(out.data),
            x.ne[1]);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::ops::detail
