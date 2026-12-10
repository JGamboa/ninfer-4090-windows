// Derived from sybrix/qwen3.8-flash-next-ninfer@a2fd69b (Apache-2.0): ninfer-flash-next/src/ops/launcher/hyper_connection.h.
// Changes: none to the interface.
#pragma once

// ninfer::ops::detail - private launch prototypes for the hyper-connection Ops.

#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

void grouped_rmsnorm_launch(const Tensor& x, const Tensor& weight, std::int32_t groups, float eps,
                            Tensor& out, cudaStream_t stream);
void hyper_connection_mix_launch(const Tensor& normalized, const Tensor& logits,
                                 std::int32_t streams, Tensor& out, cudaStream_t stream);
void hyper_connection_gates_launch(const Tensor& down, const Tensor& inject_logits,
                                   std::int32_t streams, Tensor& hidden, Tensor& inject,
                                   cudaStream_t stream);
void hyper_connection_inject_launch(const Tensor& y, const Tensor& inject, Tensor& state,
                                    cudaStream_t stream);

// Fused gated residual (hyper_gated_residual_launch): validated operands, Qwen4 geometry only.
inline constexpr std::int32_t kGatedResidualMaxTokens = 8;

struct GatedResidualArgs {
    Tensor x;                       // BF16 [8192,T] stream state
    Tensor norm_weight;             // BF16 [8192]
    const Weight* down   = nullptr; // Q8 [256,8192]
    const Weight* inject_weight = nullptr; // BF16 [4,8192] or nullptr
    const Weight* up     = nullptr; // Q8 [8192,256]
    float eps            = 0.0f;
    Tensor hidden;                  // BF16 [256,T] scratch
    Tensor inv;                     // FP32 [4,T] scratch
    Tensor inject;                  // FP32 [4,T] (unused without inject_weight)
    Tensor mixed;                   // BF16 [2048,T]
};

void hyper_gated_residual_launch(const GatedResidualArgs& args, cudaStream_t stream);

// One-column Q8 [2048,4096] projection with the stream injection in its epilogue
// (src/ops/linear/q8/shapes/n2048_k4096.cu).
[[nodiscard]] bool q8_n2048_k4096_hyper_inject_supported(const Tensor& x, const Weight& weight);
void q8_n2048_k4096_hyper_inject_launch(const Tensor& x, const Weight& weight, const Tensor& inject,
                                        Tensor& state, cudaStream_t stream);

} // namespace ninfer::ops::detail
