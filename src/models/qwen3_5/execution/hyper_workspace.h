#pragma once

// Startup sizing of the Qwen4 hyper-connection layers. The execution (text_hyper.cpp) and these
// queries allocate through the same workspace:: helpers in the same order, so a layer's peak is
// what the walk below reports.

#include "ninfer/types.h"
#include "models/qwen3_5/execution/parameters.h"
#include "models/qwen3_5/state/read_ahead_lanes.h"
#include "ninfer/ops/softmax_attention.h"

#include <cstddef>
#include <cstdint>

namespace ninfer::models::qwen3_5::execution {

enum class HyperGdnPath : std::uint8_t {
    Prefill,  // single sequence, GDN convolution and recurrence through state slots
    Snapshot, // batched ordinary decode (width 1): fused projection + convolution snapshot
    Record,   // batched speculative verify: convolution/recurrence records for the replay fold
};

struct HyperWorkspaceQuery {
    // Aggregate column interval the layer runs over.
    std::int32_t first = 1;
    std::int32_t last  = 1;
    // Sequence batch the columns split into (batch*width == columns; prefill: 1 sequence).
    std::int32_t batch     = 1;
    std::int32_t min_width = 1;
    std::int32_t max_width = 1;
    HyperGdnPath gdn_path  = HyperGdnPath::Prefill;
    KvCacheStorage kv_storage = KvCacheStorage::BFloat16;
    // The execution envelope the attention call is made with; beyond the dense-equivalent
    // extent the layer takes the QSA route (dense scratch is also counted while min is within it).
    ops::CausalAttentionExecutionEnvelope envelope;
};

/// Peak transient workspace of one block (PLE stage, mixer branch, MoE branch) of a Qwen4 text
/// layer, above the roots the caller keeps live (residual streams, embedding, PLE rows).
[[nodiscard]] std::size_t hyper_layer_workspace_bytes(const Parameters& parameters,
                                                      std::size_t layer,
                                                      const HyperWorkspaceQuery& query);

/// Peak transient workspace of the draft's one block (no PLE; attention and MoE branches) above
/// the roots the caller keeps live.
[[nodiscard]] std::size_t hyper_mtp_block_workspace_bytes(const Parameters& parameters,
                                                          const HyperWorkspaceQuery& query);

/// Peak workspace of the draft stem (embedding, normalizations and both projections) over
/// `first..last` columns above the streams the caller keeps live.
[[nodiscard]] std::size_t hyper_mtp_stem_workspace_bytes(const Parameters& parameters,
                                                         std::int32_t first, std::int32_t last,
                                                         bool allocate_embedding);

/// Peak workspace of the draft's final stream mixer over `first..last` columns including its
/// [H,last] output; the output head's Linear scratch is not included.
[[nodiscard]] std::size_t hyper_mtp_final_workspace_bytes(const Parameters& parameters,
                                                          std::int32_t first, std::int32_t last);

/// Peak workspace of the final stream mixer over `first..last` columns including its [H,last]
/// output. The output head's Linear scratch is not included.
[[nodiscard]] std::size_t hyper_final_workspace_bytes(const Parameters& parameters,
                                                      std::int32_t first, std::int32_t last);

/// Reads the first layer's head weights (mixer gated residual and the mixer's input projections)
/// into L2 on the lanes' own stream once the work `after` carries is done: the next one-column
/// decode pass finds them there. Launched after a pass is submitted, it runs in the host's gap
/// between two passes, when the device is idle. False when nothing was launched.
bool hyper_prime_read_ahead(const Parameters& parameters, ReadAheadLanes& lanes, cudaStream_t after,
                            int grid_blocks);

} // namespace ninfer::models::qwen3_5::execution
