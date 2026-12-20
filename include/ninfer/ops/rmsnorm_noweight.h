#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h> // cudaStream_t

namespace ninfer::ops {

/**
 * Weightless RMSNorm over the fastest dimension D=ne[0] (Muse Glimmer's query/key norm):
 *
 *   inv_r      = 1 / sqrt((1/D) * sum_d x[d,r]^2 + eps)
 *   ideal[d,r] = x[d,r] * inv_r.
 *
 * `x` and `out` are same-shaped contiguous BF16 tensors, eps is positive and finite, and `out`
 * must not overlap `x`. The sum and the scaling run in FP32 and the result is rounded once to
 * BF16. The oracle evaluates `ideal` naively in FP64 from the represented inputs. For a weighted
 * norm (plain or `1 + weight`) use rmsnorm(). There is no workspace or persistent state side
 * effect.
 */
void rmsnorm_noweight(const Tensor& x, float eps, Tensor& out, cudaStream_t stream);

} // namespace ninfer::ops
