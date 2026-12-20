#pragma once

// Execution of the Muse Glimmer DFlash2 drafter: context K/V materialization from target taps and
// one masked-block proposal. Mathematics: docs/maintainer/dflash.md; Muse specifics:
// docs/maintainer/muse-glimmer-model.md, section "DFlash2 drafter".
//
// This unit owns no state and no allocation: rings, lanes, positions and workspace are supplied by
// the caller (the Program), exactly like the Qwen DFlash2 path. Weights are native Weight/Tensor
// views resolved from the Parameters of config.h.

#include "core/arena.h"
#include "core/cyclic_kv_cache.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "models/muse_glimmer/dflash2/config.h"
#include "ninfer/ops/kv_cache_append.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/sliding_window_attention.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <span>
#include <vector>

namespace ninfer::models::muse_glimmer::dflash2 {

struct ConvolutionWeights {
    Tensor base_kernel;       // BF16 [hidden, taps, 2]
    Tensor kernel_projection; // BF16 [hidden, conv_rows] (row r contiguous)
};

struct LayerWeights {
    Tensor input_norm, post_attention_norm; // BF16 [hidden]
    Tensor query_norm, key_norm;            // BF16 [head_dim]
    Weight query, key, value, output;       // fq4; key/value are also the context projections
    Weight gate, up, down;                  // fq4
    ConvolutionWeights attention_conv, mlp_conv;
};

struct Weights {
    Weight feature_projection;              // fq4 [hidden, feature_width]
    Tensor context_norm, final_norm;        // BF16 [hidden]
    std::vector<LayerWeights> layers;
    Tensor selector_projection;             // BF16 [hidden, rank]
    Tensor predecessor_codebook, successor_codebook; // BF16 [rank, vocab]
};

// Target-owned operands the drafter reads: the embedding table (gathered), the output head
// (proposal logits) and the number of public vocabulary rows (candidates are drawn from them).
struct TargetOperands {
    Weight token_embedding; // fq4 [vocab, hidden]
    Weight output_head;     // fq4 [vocab, hidden]
    std::int32_t public_token_count = 0;
};

// One ring per drafter layer (window capacity, lanes = concurrency).
using Rings = std::span<const CyclicKVCacheLayerView>;

// Transient bytes for append_context with up to `max_columns` = width * batch columns.
[[nodiscard]] std::size_t append_context_workspace_bytes(const Config& config,
                                                         std::int32_t max_columns);

// Transient bytes for propose() for every K in [1,max_drafts] and B in [1,max_batch].
[[nodiscard]] std::size_t propose_workspace_bytes(
    const Config& config, std::int32_t max_drafts, std::int32_t max_batch,
    ops::SlidingWindowAttentionExecutionEnvelope envelope);

struct ContextAppend {
    Tensor features;  // BF16 [feature_width, W, B]: concatenated tap residuals, recorded order
    Tensor positions; // I32 [W, B]: absolute positions, sequential per row
    Tensor counts;    // I32 [B]: committed columns per row (a prefix of W)
    Tensor lanes;     // I32 [B]: ring lane of each row
    ops::KVCacheAppendPrefixExecutionEnvelope envelope;
    // Device I32 [1] holding `window`; required iff W > window (then B must be 1 and counts[0]
    // W): only the last `window` columns are stored, the frontier still advances by W.
    const Tensor* full_window_count = nullptr;
};

// Materializes feature projection, context norm and the K/V of every layer for the committed
// columns and appends them to the rings (BF16 K, FP16 V).
void append_context(const Config& config, const Weights& weights, Rings rings,
                    const ContextAppend& input, WorkspaceArena& workspace, cudaStream_t stream);

struct Proposal {
    Tensor anchors;       // I32 [B]: the unprocessed anchor token of each row
    Tensor frontiers;     // I32 [B]: absolute position F of the anchor (context covers [0,F))
    Tensor valid_columns; // I32 [B]: proposal-valid columns V in [1,W] (positions clamp past V)
    Tensor lanes;         // I32 [B]: ring lane of each row
    const ops::SamplingConfig* sampling = nullptr; // device SamplingConfig[B]
    ops::SlidingWindowAttentionExecutionEnvelope envelope;
    // Outputs, fully overwritten.
    Tensor drafts;        // I32 [K, B]
    Tensor candidate_ids; // I32 [16, K, B]
    Tensor proposal_q;    // FP32 [16, K, B]
    // Optional diagnostic copy (data != nullptr) of the final-norm hidden states of the mask
    // columns, BF16 [hidden, K*B], column u = b*K + i.
    Tensor mask_hidden;
    // Optional diagnostic copy (data != nullptr) of the residual stream after the attention branch
    // (slot 2l) and after the MLP branch (slot 2l+1) of every drafter layer l, BF16
    // [hidden, W*B, 2*layers], column c = b*W + i (anchor column included).
    Tensor residual_trace;
};

// One masked block of width W=K+1 per row: embeds [anchor, MASK x K], runs the drafter stack with
// non-causal window attention over the rings plus the block's own K/V, and writes the conditional
// selector path (drafts, the retained candidate ids and proposal distribution q).
void propose(const Config& config, const Weights& weights, const TargetOperands& target,
             Rings rings, const Proposal& io, std::int32_t drafts, std::int32_t batch,
             WorkspaceArena& workspace, cudaStream_t stream);

} // namespace ninfer::models::muse_glimmer::dflash2
