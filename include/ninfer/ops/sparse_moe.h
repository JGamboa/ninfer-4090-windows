#pragma once

#include "core/weight.h"
#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/linear.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

struct SparseMoeWeights {
    Weight router_shared_gate;
    Weight routed_gate_up;
    Weight routed_down;
    Weight shared_gate_up;
    Weight shared_down;
    // The activation permission of the routed banks (docs/maintainer/op-development.md section
    // 6.4): with AllowA8, a Q4 gate/up quantizes x and a Q4/Q5/Q6 down quantizes the SwiGLU output
    // per token and 64-column group from 129 columns on. The shared expert stays A16.
    LinearPolicy routed_gate_up_policy = LinearPolicy::A16Only;
    LinearPolicy routed_down_policy    = LinearPolicy::A16Only;
};

enum class SparseMoeEpilogue : std::uint8_t {
    AddResidual,
    // The destination's incoming value is not read: the result is what AddResidual leaves on a
    // zeroed destination.
    Store,
};

/**
 * Optional per-call execution hints. Every field is a pure cache hint with no numeric effect:
 * the same call with a default-constructed SparseMoeHints produces bit-identical output.
 *
 * next_weight_prefetch names a weight span the next decode-step consumer will stream; the decode
 * D4 epilogue issues fire-and-forget L2 prefetches over its first bytes. The span is caller-owned
 * and read once, inside the call: the Op keeps no state between calls, and no hidden channel
 * carries it.
 */
struct SparseMoeHints {
    const void* next_weight_prefetch       = nullptr;
    std::size_t next_weight_prefetch_bytes = 0;
};

/**
 * Returns the transient capacity required by SparseMoe for every T in the inclusive
 * [min_tokens,max_tokens] interval. The routed QTypes are the fixed implementation profile.
 * Invalid profiles or intervals throw.
 */
[[nodiscard]] std::size_t sparse_moe_workspace_capacity_bytes(QType routed_gate_up,
                                                              QType routed_down,
                                                              LinearPolicy routed_gate_up_policy,
                                                              LinearPolicy routed_down_policy,
                                                              std::int32_t min_tokens,
                                                              std::int32_t max_tokens);

/**
 * Closed sparse-MoE Op for the exact future 35B-A3B geometry.
 *
 * For contiguous BF16 x [2048,T] and destination [2048,T] with T>0, 256 routed experts, top-8
 * selection, and one always-on shared expert, this Op owns router projection and selection,
 * selected routed and shared SwiGLU projections, down projections, their merge, and the
 * AddResidual epilogue independently for every token column. At an exact top-8 boundary tie the
 * lower expert id wins. destination is the only observable mutation: its incoming value is the
 * residual and its outgoing value is the BF16 sparse-MoE result plus that residual.
 *
 * The complete mathematical oracle starts from represented BF16 inputs, exact stored-weight
 * decode, and evaluates the logical formula naively in FP32/FP64. Scores, route weights, expert
 * activations, workspace representation, reduction association, and scale placement are private
 * execution choices rather than semantic rounding boundaries.
 *
 * The five weights have the exact registered shapes: BF16 router/shared gate [257,2048], routed
 * gate/up [256*1024,2048], routed down [256*2048,512], shared gate/up [1024,2048], and shared down
 * [2048,512]. Admitted codec profiles (gate/up + down) are Q4+Q4, Q4+Q5, Q4+Q6, and Q8+Q8 for the two routed banks; both
 * shared banks are Q8. Expert e directly selects its stored row spans; no selected-weight gather
 * or repack occurs.
 *
 * Every positive T is supported.
 *
 * x, destination, all weight planes, and live workspace must be pairwise non-overlapping.
 * Execution is enqueued on stream without host synchronization. Workspace is caller-owned,
 * graph-stable transient storage and carries no state beyond the call.
 */
void sparse_moe(const Tensor& x, const SparseMoeWeights& weights, SparseMoeEpilogue epilogue,
                Tensor& destination, WorkspaceArena& workspace, cudaStream_t stream);

/**
 * The same Op with caller-supplied execution hints. Semantics, workspace requirement and output
 * are exactly those of the overload above; hints only steer cache warming.
 */
void sparse_moe(const Tensor& x, const SparseMoeWeights& weights, SparseMoeEpilogue epilogue,
                Tensor& destination, const SparseMoeHints& hints, WorkspaceArena& workspace,
                cudaStream_t stream);

/** Whether `sparse_moe_inject` implements a call of this many columns (the one-column route). */
[[nodiscard]] bool sparse_moe_inject_supported(std::int32_t tokens) noexcept;

/**
 * The one-column SparseMoe with the hyper-connection stream injection in its last kernel:
 *
 *   y            = SparseMoe(x) as SparseMoeEpilogue::Store leaves it (BF16 [2048])
 *   state[s*H+h] = bf16(state[s*H+h] + inject[s] * y[h])        s = 0..3, H = 2048
 *
 * bitwise equal to `sparse_moe` with Store followed by `hyper_connection_inject`; `y` is not
 * materialized. `x` is BF16 [2048,1], `inject` FP32 [4,1], `state` BF16 [8192,1], updated in
 * place. Weights, hints and workspace are those of `sparse_moe`; no operand may overlap another.
 */
void sparse_moe_inject(const Tensor& x, const SparseMoeWeights& weights, const Tensor& inject,
                       Tensor& state, const SparseMoeHints& hints, WorkspaceArena& workspace,
                       cudaStream_t stream);

} // namespace ninfer::ops
