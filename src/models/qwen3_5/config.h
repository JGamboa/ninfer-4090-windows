#pragma once

#include "models/load_options.h"
#include "models/muse_glimmer/dflash2/config.h"
#include "models/registry.h"

#include <array>
#include <algorithm>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <variant>
#include <vector>

namespace ninfer::artifact {
struct Directory;
}

namespace ninfer::models::qwen3_5 {

// Muse Glimmer: SlidingAttention is a RoPE sliding-window layer over a per-lane BF16 ring,
// FullAttention is a global NoPE layer over the paged KV pool.
enum class MixerKind { FullAttention, LinearAttention, SlidingAttention };
enum class DraftAttentionKind { FullAttention, SlidingAttention };

struct AttentionConfig {
    std::uint32_t num_attention_heads = 0;
    std::uint32_t num_key_value_heads = 0;
    std::uint32_t head_dim            = 0;

    [[nodiscard]] std::uint64_t query_width() const noexcept {
        return std::uint64_t(num_attention_heads) * head_dim;
    }

    [[nodiscard]] std::uint64_t key_width() const noexcept {
        return std::uint64_t(num_key_value_heads) * head_dim;
    }
};

struct RopeConfig {
    float rope_theta            = 0;
    float partial_rotary_factor = 0;
    std::array<std::uint32_t, 3> mrope_section{};
    std::uint32_t rotary_dim = 0;
    std::vector<std::uint8_t> pair_axes;
};

struct GdnConfig {
    std::uint32_t linear_num_key_heads   = 0;
    std::uint32_t linear_key_head_dim    = 0;
    std::uint32_t linear_num_value_heads = 0;
    std::uint32_t linear_value_head_dim  = 0;
    std::uint32_t linear_conv_kernel_dim = 0;

    [[nodiscard]] std::uint64_t key_width() const noexcept {
        return std::uint64_t(linear_num_key_heads) * linear_key_head_dim;
    }

    [[nodiscard]] std::uint64_t value_width() const noexcept {
        return std::uint64_t(linear_num_value_heads) * linear_value_head_dim;
    }

    [[nodiscard]] std::uint64_t conv_channels() const;
};

// Prism Walsh-Hadamard rotation of ternary projection inputs (Bonsai artifacts). Each listed
// per-layer projection stores rotated weights and consumes H_1024(signs * x) of its input.
struct PrismHadamardConfig {
    static constexpr std::uint32_t kBlockSize = 1024;
    std::map<std::uint64_t, std::string> signs; // input width -> BF16 sign-vector parameter
    // Per-layer projections ("gdn/query", "mlp/down", ...) and "output_head" (text/output_head).
    std::set<std::string, std::less<>> rotated_inputs;
    // text/token_embedding stores rotated t5 rows; the gather applies signs * H_1024 z' / 32.
    bool embedding_inverse = false;
};

// Qwen4 hyper-connection residual: every block carries `streams` residual streams of
// hidden_size and mixes them through low-rank gated residuals (docs/maintainer/qwen4-model.md).
struct HyperConnectionConfig {
    std::uint32_t streams = 0; // hc_count
    std::uint32_t lowrank = 0; // hc_lowrank
};

// Qwen4 query-sparse attention indexer of every full-attention layer.
struct QsaConfig {
    std::uint32_t index_heads    = 0;
    std::uint32_t index_head_dim = 0;
    std::uint32_t compress_ratio = 0;
    std::uint32_t budget         = 0;

    // Contexts up to this many visible tokens select every key, so QSA equals dense attention.
    [[nodiscard]] std::uint32_t dense_equivalent_extent() const noexcept {
        return budget + compress_ratio - 1;
    }
};

// One PLE block: the hash parameters the checkpoint derives from its seed, and the shape of the
// concatenated FP8 n-gram table the converter stores as `table_shards` row shards.
struct PleLayerConfig {
    std::uint32_t layer = 0; // zero-based Text block
    std::vector<std::int64_t> multipliers;
    std::vector<std::int64_t> head_vocab_sizes;
    std::vector<std::int64_t> head_offsets;
    std::uint64_t table_rows   = 0;
    std::uint32_t table_shards = 0;
};

struct PleConfig {
    std::uint32_t ngram_size      = 0;
    std::uint32_t heads_per_ngram = 0;
    std::uint32_t embed_dim       = 0;
    std::uint32_t conv_kernel     = 0;
    std::int32_t eos_token_id     = 0;
    std::vector<PleLayerConfig> layers;

    // One table head per (order, head-in-order) for orders 2..ngram_size.
    [[nodiscard]] std::uint32_t heads() const noexcept { return (ngram_size - 1) * heads_per_ngram; }
    [[nodiscard]] std::uint32_t head_dim() const noexcept { return embed_dim / heads(); }
    // Tokens of history a position's hash reads beyond itself.
    [[nodiscard]] std::uint32_t history() const noexcept { return ngram_size - 1; }
};

// Activation of the GDN output gate: SiLU for Qwen3.5, sigmoid for Qwen4.
enum class OutputGate { SiLU, Sigmoid };

struct DenseConfig {
    std::uint32_t intermediate_size = 0;
};

struct MoeConfig {
    std::uint32_t num_experts                     = 0;
    std::uint32_t num_experts_per_tok             = 0;
    std::uint32_t moe_intermediate_size           = 0;
    std::uint32_t shared_expert_intermediate_size = 0;
};

// Muse Glimmer 1.5 text model (dense, attention-only; docs/maintainer/muse-glimmer-model.md).
// The checkpoint's four layer norms are centered ((1 + w) gain); input/pre-FFN use
// TextConfig::rms_norm_eps, the two post norms use post_norm_eps. The projection geometry is the
// fixed D=128 / Hq=32 / Hkv=2 profile of the muse_attention Ops, validated at parse time.
struct MuseConfig {
    std::uint32_t sliding_window = 0;
    float rope_theta             = 0; // sliding layers only; global layers are NoPE
    float qk_scale_factor        = 0; // multiplies the normalized query only
    float post_norm_eps          = 0;
    // logits = softcap * tanh(output_multiplier * head_output / softcap)
    float output_multiplier = 0;
    float logit_softcap     = 0;
};

struct TextConfig {
    Architecture architecture             = Architecture::Qwen3_5;
    std::uint32_t hidden_size             = 0;
    std::uint32_t vocab_size              = 0;
    std::uint32_t num_hidden_layers       = 0;
    std::uint32_t max_position_embeddings = 0;
    bool tie_word_embeddings              = false;
    float rms_norm_eps                    = 0;
    std::vector<MixerKind> layer_types;
    std::vector<std::uint32_t> compact_layer_indices;
    std::uint32_t full_attention_layers   = 0;
    std::uint32_t linear_attention_layers = 0;
    std::uint32_t sliding_attention_layers = 0; // Muse: index space of compact_layer_indices
    std::optional<AttentionConfig> attention;
    std::optional<RopeConfig> rope_parameters;
    std::optional<GdnConfig> gdn;
    std::variant<DenseConfig, MoeConfig> ffn;
    std::optional<PrismHadamardConfig> prism_hadamard;
    OutputGate gdn_output_gate = OutputGate::SiLU;

    // Muse Glimmer only.
    std::optional<MuseConfig> muse;

    // Qwen4 only.
    std::optional<HyperConnectionConfig> hyper_connection;
    std::optional<QsaConfig> qsa;
    std::optional<PleConfig> ple;

    // Width of the residual state carried between blocks.
    [[nodiscard]] std::uint32_t residual_width() const noexcept {
        return hyper_connection ? hyper_connection->streams * hidden_size : hidden_size;
    }

    // Width of the per-token hidden state carried across rounds (continuation hidden, checkpoint
    // hidden, MTP stem input, draft feedback). Qwen4 carries its pre-mixer streams; consumers
    // that need logits apply the final stream mixer first.
    [[nodiscard]] std::uint32_t carried_hidden_width() const noexcept { return residual_width(); }

    [[nodiscard]] const PleLayerConfig* ple_layer(std::uint32_t layer) const noexcept {
        if (!ple) { return nullptr; }
        for (const auto& record : ple->layers) {
            if (record.layer == layer) { return &record; }
        }
        return nullptr;
    }
};

struct VisionConfig {
    std::uint32_t depth                   = 0;
    std::uint32_t hidden_size             = 0;
    std::uint32_t intermediate_size       = 0;
    std::uint32_t num_heads               = 0;
    std::uint32_t patch_size              = 0;
    std::uint32_t temporal_patch_size     = 0;
    std::uint32_t spatial_merge_size      = 0;
    std::uint32_t num_position_embeddings = 0;
    std::uint32_t position_grid_side      = 0;
    [[nodiscard]] std::uint64_t patch_width() const;
    [[nodiscard]] std::uint64_t merger_width() const;
};

struct DFlash2Config {
    std::uint32_t conv_kernel_size = 0;
    std::uint32_t conv_group_size  = 0;
    std::uint32_t selector_rank    = 0;
    std::uint32_t selector_top_k   = 0;
};

struct DraftConfig {
    AttentionConfig attention;
    std::uint32_t intermediate_size       = 0;
    std::uint32_t num_hidden_layers       = 0;
    std::uint32_t max_position_embeddings = 0;
    float rms_norm_eps                    = 0;
    float rope_theta                      = 0;
    std::vector<DraftAttentionKind> layer_types;
    std::optional<std::uint32_t> sliding_window;
    std::vector<std::uint32_t> target_layer_ids;
    std::uint32_t mask_token_id = 0;
    std::optional<DFlash2Config> dflash2;
    // Muse Glimmer drafter (fractional-Q4, executed by models/muse_glimmer/dflash2): the validated
    // component config. The fields above describe the same geometry for the generic planners.
    std::optional<muse_glimmer::dflash2::Config> muse;

    [[nodiscard]] std::uint32_t local_layer_count() const noexcept {
        return static_cast<std::uint32_t>(std::count(layer_types.begin(), layer_types.end(),
                                                     DraftAttentionKind::SlidingAttention));
    }

    [[nodiscard]] std::uint32_t full_layer_count() const noexcept {
        return num_hidden_layers - local_layer_count();
    }

    [[nodiscard]] std::uint32_t compact_layer_index(std::uint32_t layer) const {
        const auto kind = layer_types.at(layer);
        return static_cast<std::uint32_t>(
            std::count(layer_types.begin(), layer_types.begin() + layer, kind));
    }
};

struct Config {
    TextConfig text;
    std::optional<VisionConfig> vision;
    bool mtp = false;
    std::optional<DraftConfig> draft;
};

[[nodiscard]] Config parse_config(const artifact::Directory& directory, const LoadOptions& options);

} // namespace ninfer::models::qwen3_5
