#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace ninfer::ops {

/**
 * Op: logit_softcap - the Muse Glimmer output-logit transform, in place.
 *
 * Math / indexing:
 *   logits is contiguous BF16 [rows, columns]. For every element x,
 *     x' = BF16_RNE( cap * tanh( multiplier * x / cap ) )
 *   with FP32 arithmetic on the represented BF16 value (one BF16 rounding of the result; the
 *   reference pipeline rounds after the multiplier, after the division and after the tanh, so the
 *   two differ by at most a few BF16 ulps).
 *   multiplier and cap are positive finite. The transform is strictly increasing in x, so the
 *   argmax of a column is unchanged, but top-k/top-p/logprob consumers must read the transformed
 *   values: the Program applies it once, directly after the output-head projection, before any
 *   consumer.
 * Domain: x finite. The tail of tanh saturates at +-cap.
 * Effects: logits completely overwritten; no workspace.
 */
void logit_softcap(Tensor& logits, float multiplier, float cap, cudaStream_t stream);

} // namespace ninfer::ops
