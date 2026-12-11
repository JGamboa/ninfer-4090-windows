// Derived from sybrix/qwen3.8-flash-next-ninfer@a2fd69b (Apache-2.0): ninfer-flash-next/include/ninfer/ops/hyper_connection.h.
// Changes: model naming and the reference pointer follow this tree (Qwen4 text models, qwen4_moe and qwen4_exp share the mathematics).
#pragma once

#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_runtime.h> // cudaStream_t

namespace ninfer::ops {

/**
 * Qwen4 hyper-connection residual streams (qwen4_moe, qwen4_exp). A residual state holds S streams of width H per
 * token as contiguous BF16 [S*H,T], stream-major within each column. The gated-residual math is
 * composed from these Ops and ordinary BF16 projections:
 *
 *   N = grouped_rmsnorm(X)                    zero-centred weight over S groups of H
 *   m = sigmoid(U * hyper_connection_gates(D * N).hidden)
 *   u = hyper_connection_mix(N, U-projection logits)     the block input
 *   c = hyper_connection_gates(B * N).inject             injection weights
 *   X <- hyper_connection_inject(X, block output, c)
 *
 * See the Qwen4 model reference (docs/maintainer/qwen4-model.md, added with the model). Every Op accepts any positive T, uses no workspace and
 * has no persistent state. Inputs and outputs must not overlap unless an in-place form says so.
 * Oracles evaluate the stated formula naively in FP64 from the represented inputs; BF16 outputs
 * are compared after promotion under each Op's named criterion.
 */

/**
 * Grouped zero-centred RMS normalization:
 *
 *   inv[g,t]   = 1 / sqrt((1/D) * sum_d x[g*D+d,t]^2 + eps)
 *   ideal[i,t] = x[i,t] * inv[i/D,t] * (1 + weight[i]).
 *
 * `x` and `out` are contiguous BF16 [G*D,T]; `weight` is contiguous BF16 [G*D]. eps is positive and
 * finite.
 */
void grouped_rmsnorm(const Tensor& x, const Tensor& weight, std::int32_t groups, float eps,
                     Tensor& out, cudaStream_t stream);

/**
 * Sigmoid-weighted stream mean:
 *
 *   ideal[h,t] = (1/S) * sum_s sigmoid(logits[s*H+h,t]) * normalized[s*H+h,t].
 *
 * `normalized` and `logits` are contiguous BF16 [S*H,T]; `out` is contiguous BF16 [H,T].
 */
void hyper_connection_mix(const Tensor& normalized, const Tensor& logits, std::int32_t streams,
                          Tensor& out, cudaStream_t stream);

/**
 * Elementwise gate preparation with stream count S:
 *
 *   hidden[r,t] = SiLU(down[r,t] / S)            BF16 [R,T]
 *   inject[s,t] = 2 * sigmoid(inject_logits[s,t] / S)   FP32 [S,T]
 *
 * `down` is contiguous BF16 [R,T] and `inject_logits` contiguous BF16 [S,T]. Either pair may be
 * empty Tensors (no data) to skip it; at least one pair is present.
 */
void hyper_connection_gates(const Tensor& down, const Tensor& inject_logits, std::int32_t streams,
                            Tensor& hidden, Tensor& inject, cudaStream_t stream);

/**
 * In-place stream injection:
 *
 *   ideal[s*H+h,t] = state[s*H+h,t] + inject[s,t] * y[h,t].
 *
 * `state` is contiguous BF16 [S*H,T], updated in place; `y` is contiguous BF16 [H,T]; `inject`
 * is contiguous FP32 [S,T].
 */
void hyper_connection_inject(const Tensor& y, const Tensor& inject, Tensor& state,
                             cudaStream_t stream);

/**
 * Whether `hyper_linear_inject` implements this projection: one column, a 16-byte aligned `x` and a
 * Q8_G32_FP16 RowSplit weight [2048,4096] on a target that builds the one-column Q8 route, or a
 * Q5_G64_FP16 / Q6_G64_FP16 RowSplit weight [2048,4096] (the one-column dense decode kernel).
 */
bool hyper_linear_inject_supported(const Tensor& x, const Weight& weight);

/**
 * A block's output projection with the stream injection in its epilogue, one launch:
 *
 *   y        = bf16(weight . x)                       the route of `linear` for this call
 *   state[s*H+h] = bf16(state[s*H+h] + inject[s] * y[h])
 *
 * bitwise equal to `linear` followed by `hyper_connection_inject`; `y` is not materialized. `x` is
 * BF16 [4096,1], `inject` FP32 [4,1], `state` BF16 [4*2048,1], updated in place. `x` and `inject`
 * must not overlap `state`.
 */
void hyper_linear_inject(const Tensor& x, const Weight& weight, const Tensor& inject, Tensor& state,
                         cudaStream_t stream);

/**
 * Whether `hyper_gated_residual` implements this gated residual: Q8_G32_FP16 RowSplit down [256,8192]
 * and up [8192,256] mixers, an absent or BF16 inject mixer [4,8192], and 1 <= tokens <= 8. Other
 * weights or wider calls compose the Ops above with ordinary projections.
 */
bool hyper_gated_residual_supported(const Weight& down, const Weight* inject, const Weight& up,
                                    std::int32_t tokens);

/**
 * One complete gated residual for the narrow-T Qwen4 geometry (S=4, H=2048, R=256), in two launches
 * and without materializing N:
 *
 *   inv, hidden = SiLU(D . N / S), c = 2 sigmoid((B . N) / S)     (`inject` omitted when `inject_weight`
 *   mixed       = hyper_connection_mix(N, U . hidden)              is null; pass an empty Tensor)
 *
 * with the arithmetic order and BF16 rounding points of the composed route, so `mixed`, `hidden`
 * and `inject` are bitwise equal to grouped_rmsnorm + linear + hyper_connection_gates + linear +
 * hyper_connection_mix. `x` is BF16 [8192,T], `norm_weight` BF16 [8192]; `hidden` (BF16 [256,T]) and
 * `inv_rms` (FP32 [4,T]) are caller scratch; `mixed` is BF16 [2048,T]; `inject` is FP32 [4,T].
 * No operand may overlap another.
 */
void hyper_gated_residual(const Tensor& x, const Tensor& norm_weight, const Weight& down,
                          const Weight* inject_weight, const Weight& up, float eps, Tensor& hidden,
                          Tensor& inv_rms, Tensor& inject, Tensor& mixed, cudaStream_t stream);

} // namespace ninfer::ops
