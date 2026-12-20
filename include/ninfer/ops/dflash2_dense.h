#pragma once

// Geometry-generic Ops of the DFlash2 drafter for targets whose hidden width, vocabulary and
// weight format differ from the registered Qwen profiles (the Muse Glimmer drafter: H=6656,
// vocabulary 202048, fractional-Q4 projections). They carry no Qwen constant and own no state.
// Authority for the drafter mathematics: docs/maintainer/dflash.md.

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops {

/**
 * Op: dense BF16 projection of independent columns (bias free):
 *
 *   ideal[n,t] = sum_k w[k,n] * x[k,t]
 *
 * `x` is contiguous BF16 [K,T], `w` contiguous BF16 [K,N] (row n of the logical [N,K] matrix is
 * contiguous), `out` contiguous BF16 [N,T]. K % 16 == 0, N % 16 == 0, T >= 1, every pointer
 * 16-byte aligned and `w` 32-byte aligned. `out` must not overlap `x` or `w`. Accumulation is FP32
 * on tensor cores; the output is rounded once to BF16. The oracle is the naive FP64 dot product of
 * the represented BF16 inputs. No workspace or persistent state.
 */
void linear_bf16_dense(const Tensor& x, const Tensor& w, Tensor& out, cudaStream_t stream);

/**
 * Op: input side of the DFlash2 dynamic grouped convolution (two taps, group width 16).
 *
 * `x` is the normalized branch input BF16 [H,W,B]; `base_kernel` is BF16 [H,2,2] with axes
 * [channel,tap,side]; `delta` is the BF16 projection of x, [4G,W,B] with G=H/16 and row
 * `(side*2+tap)*G+group` (the same row convention as the registered Qwen Op). For h=16*g+j:
 *
 *   prepared[h,i,b] = (base[h,0,0] + delta[0*2+0,g,i,b]) * x[h,i,b]
 *                   + I(i>0) * (base[h,1,0] + delta[0*2+1,g,i,b]) * x[h,i-1,b]
 *
 * H % 16 == 0, W >= 1, B >= 1, all tensors contiguous and 16-byte aligned, `prepared` must not
 * overlap an input. The oracle evaluates the formula in FP64 from the represented inputs; the
 * output is rounded once to BF16. Position 0 never reads another sequence or round.
 */
void dynamic_conv_input(const Tensor& x, const Tensor& base_kernel, const Tensor& delta,
                        Tensor& prepared, cudaStream_t stream);

/**
 * Op: output side of the dynamic grouped convolution, added in place to the residual stream.
 *
 *   residual[h,i,b] += (base[h,0,1] + delta[1*2+0,g,i,b]) * z[h,i,b]
 *                    + I(i>0) * (base[h,1,1] + delta[1*2+1,g,i,b]) * z[h,i-1,b]
 *
 * Same shapes and conventions as dynamic_conv_input; `z` is the BF16 branch output [H,W,B]
 * (attention o_proj or MLP down_proj output) and `residual` BF16 [H,W,B] is updated in place and
 * rounded once to BF16. `z` and `delta` must not overlap `residual`.
 */
void dynamic_conv_output_add(const Tensor& z, const Tensor& base_kernel, const Tensor& delta,
                             Tensor& residual, cudaStream_t stream);

/**
 * Op: stable top-16 of dense logit columns.
 *
 * `logits` is contiguous BF16 [V,U]; only rows [0,valid_rows) participate. For every column the
 * 16 largest values are returned in descending order, exact ties resolved by the lower row index
 * (the contract of linear_topk). `candidate_ids` is contiguous I32 [16,U] and
 * `candidate_scores` contiguous FP32 [16,U] holding the BF16 logit values exactly. Requires
 * 16 <= valid_rows <= V, U >= 1 and finite logits. The oracle is an exact host sort. Both outputs
 * are completely overwritten; no workspace or persistent state.
 */
void topk16_logits(const Tensor& logits, std::int32_t valid_rows, Tensor& candidate_ids,
                   Tensor& candidate_scores, cudaStream_t stream);

} // namespace ninfer::ops
