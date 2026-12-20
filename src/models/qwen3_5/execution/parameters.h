#pragma once

#include "models/qwen3_5/execution/muse_text.h"
#include "models/muse_glimmer/dflash2/drafter.h"
#include "models/qwen3_5/model.h"
#include "ninfer/ops/ple.h" // PleTable
#include "ninfer/ops/weight_input.h"

#include <array>
#include <memory>
#include <limits>
#include <optional>
#include <stdexcept>
#include <variant>
#include <vector>

namespace ninfer::models::qwen3_5::execution {

using LinearParameters = ops::SingleProjectionWeight;

[[nodiscard]] inline std::int32_t dimension(std::uint64_t value) {
    if (value > std::uint64_t(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error("model dimension exceeds the Tensor integer domain");
    }
    return static_cast<std::int32_t>(value);
}

// A Prism sign vector is present exactly when the projection's weight is ternary (T2/T5); the
// caller rotates that projection's (single-consumer) input in place before the Op.
struct DenseParameters {
    LinearParameters gate_up;
    LinearParameters down;
};

using FfnParameters = std::variant<DenseParameters, ops::SparseMoeWeights>;

// Qwen4 QSA indexer of one full-attention layer: the [heads*Di,H] query and [Di,H] key projections
// of the block input and their zero-centred Di norms.
struct IndexerParameters {
    LinearParameters query, key;
    Tensor query_norm, key_norm;
};

struct AttentionParameters {
    ops::ProjectionWeights projection;
    Tensor query_norm, key_norm;
    LinearParameters output;
    std::optional<IndexerParameters> indexer; // Qwen4 only
};

struct GdnParameters {
    ops::ProjectionWeights projection;
    ops::ProjectionWeights control;
    Tensor a_log, dt_bias, convolution, norm;
    LinearParameters output;
};

// Qwen4 gated residual (hyper-connection mixer) over S streams of width H. `norm` is the
// zero-centred [S*H] grouped norm weight, `down` [R,S*H], `up` [S*H,R] and `inject` [S,S*H]
// (absent on the final mixer).
struct GatedResidualParameters {
    Tensor norm;
    LinearParameters down, up;
    std::optional<LinearParameters> inject;
};

// Qwen4 per-layer n-gram embedding. `table` holds the host addresses of the row shards in the
// artifact's `format` (shard_rows rows of row_bytes bytes each, last shard possibly shorter); rows
// are gathered on the host (ple_rows.h), never uploaded whole, and decoded on the device by
// ple_dequantize.
struct PleParameters {
    const PleLayerConfig* config = nullptr;
    LinearParameters key_projection, value_projection;
    Tensor key_norm, query_norm, conv_norm, convolution, table_scale;
    std::vector<const std::uint8_t*> table;
    std::uint64_t shard_rows = 0;
    std::uint32_t row_bytes  = 0; // stored bytes of one head's row
    ops::PleTable format     = ops::PleTable::Fp8E4M3;
};

struct HyperBlockParameters {
    GatedResidualParameters mixer_residual, ffn_residual;
    std::optional<PleParameters> ple;
};

struct BlockParameters {
    // Qwen4 replaces both norms by the gated residuals in `hyper`; the tensors are then empty.
    Tensor input_norm, post_attention_norm;
    std::variant<AttentionParameters, GdnParameters> mixer;
    FfnParameters ffn;
    ops::SparseMoeHints projection_prefetch;
    std::optional<HyperBlockParameters> hyper;
};

struct TextParameters {
    Weight token_embedding;
    LinearParameters output_head;
    Tensor final_norm; // empty for Qwen4
    std::vector<BlockParameters> layers;
    std::optional<GatedResidualParameters> final_residual; // Qwen4 only
    // Muse Glimmer only (`layers` is then empty): the weights of each layer as the Ops see them.
    // gate_up is the fused gate/up bank when the two rows are adjacent in one parent.
    std::vector<MuseLayerWeights> muse_layers;
};

// The MTP layer's Q/K/gate/V projection. `complete` is the whole projection of the decode
// path: one contiguous parent is a Linear over the parent followed by the split (dense) or the
// single-parent attention-input Op (MoE); a Q4 query/key parent with a Q5 gate/value parent
// (the text layers' mixed form) is the paired attention-input Op. Dense MTP also keeps the
// four row views: its incremental prefill projects K/V and Q/gate independently.
struct MtpProjectionParameters {
    ops::ProjectionWeights complete;
    std::optional<std::array<LinearParameters, 4>> rows;
};

// Qwen4 draft: the stem projections of the S target streams and of the embedding, the draft's
// own hyper-connection block (full attention with a QSA indexer, routed MoE, no PLE) and its
// final stream mixer. The Qwen3.5 members of MtpParameters are then unused.
struct HyperMtpParameters {
    LinearParameters embedding_projection, hidden_projection;
    BlockParameters layer;
    GatedResidualParameters final_residual;
};

struct MtpParameters {
    LinearParameters input_projection;
    Tensor embedding_norm, hidden_norm, input_norm, post_attention_norm, final_norm;
    MtpProjectionParameters projection;
    Tensor query_norm, key_norm;
    LinearParameters output;
    FfnParameters ffn;
    LinearParameters output_head;
    std::optional<HyperMtpParameters> hyper; // Qwen4 only
};

struct NormParameters {
    Tensor weight, bias;
};

struct VisionBlockParameters {
    NormParameters norm1, norm2;
    LinearParameters qkv;
    Tensor qkv_bias;
    LinearParameters output, fc1, fc2;
    Tensor output_bias, fc1_bias, fc2_bias;
};

struct VisionParameters {
    LinearParameters patch_embedding;
    Tensor patch_embedding_bias, position_embedding;
    std::vector<VisionBlockParameters> layers;
    NormParameters merger_norm;
    LinearParameters merger_fc1, merger_fc2;
    Tensor merger_fc1_bias, merger_fc2_bias;
};

struct DynamicConvParameters {
    Tensor base_kernel;
    LinearParameters kernel_projection;
};

struct DraftBlockParameters {
    Tensor input_norm, post_attention_norm;
    LinearParameters query_key_value, context_key, context_value;
    Tensor query_norm, key_norm;
    LinearParameters output;
    DenseParameters mlp;
    std::optional<DynamicConvParameters> attention_conv, mlp_conv;
};

struct SelectorParameters {
    LinearParameters hidden_projection;
    Tensor predecessor_codebook, successor_codebook;
};

struct DraftParameters {
    LinearParameters feature_projection;
    Tensor context_norm, final_norm;
    std::vector<DraftBlockParameters> layers;
    std::optional<SelectorParameters> selector;
    LinearParameters output_head;
};

// The Muse Glimmer DFlash2 drafter as models/muse_glimmer/dflash2 executes it: its own weights, and
// the target's embedding table and output head it reads (borrowed from `text`).
struct MuseDraftParameters {
    muse_glimmer::dflash2::Weights weights;
    muse_glimmer::dflash2::TargetOperands target;
};

struct ProposalParameters {
    LinearParameters head;
    std::optional<Tensor> token_ids;
    std::uint32_t rows = 0;
};

// Cold native preparation for the fixed model implementation. This owner is stable before
// startup sizing, execution, or Graph capture; all weight addresses borrow the source Model.
// Shape-dependent kernel selection and scratch remain with the calling implementation and Op.
class Parameters {
public:
    explicit Parameters(const Model& source);
    Parameters(const Parameters&)            = delete;
    Parameters& operator=(const Parameters&) = delete;
    Parameters(Parameters&&)                 = delete;
    Parameters& operator=(Parameters&&)      = delete;

    const Model& model;
    TextParameters text;
    std::optional<MtpParameters> mtp;
    std::optional<VisionParameters> vision;
    std::optional<DraftParameters> draft;
    std::optional<MuseDraftParameters> muse_draft; // Muse Glimmer target; `draft` is then empty
    std::optional<ProposalParameters> proposal;
};

} // namespace ninfer::models::qwen3_5::execution
