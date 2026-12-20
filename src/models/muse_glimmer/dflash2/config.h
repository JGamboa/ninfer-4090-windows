#pragma once

// Runtime configuration and artifact binding of the Muse Glimmer DFlash2 drafter component
// (`dflash2`). The mathematics is docs/maintainer/dflash.md; the Muse-specific facts
// (geometry, taps, embedding semantics, logits shaping) are in muse-glimmer-model.md section
// "DFlash2 drafter". The component is converted by tools/convert/muse_glimmer.py.

#include "artifact/binder.h"
#include "models/muse_glimmer/binding.h"

#include <cstdint>
#include <string>
#include <vector>

namespace ninfer::models::muse_glimmer::dflash2 {

inline constexpr std::string_view kComponent    = "dflash2";
inline constexpr std::string_view kArchitecture = "DFlash2DraftModel";
inline constexpr std::uint32_t kMaxDrafts       = 15; // block width W = K + 1 <= 16
inline constexpr std::uint32_t kCandidates      = 16; // selector_top_k

// The validated `config` of the `dflash2` component record.
struct Config {
    std::uint64_t hidden       = 0; // equals the target hidden width
    std::uint64_t intermediate = 0;
    std::uint64_t layers       = 0;
    std::uint64_t heads        = 0;
    std::uint64_t kv_heads     = 0;
    std::uint64_t head_dim     = 0;
    std::uint64_t vocab        = 0; // equals the target vocabulary
    std::uint64_t window       = 0; // sliding window and cyclic ring capacity of every layer
    float eps                  = 0.0F;
    float rope_theta           = 0.0F;
    std::vector<std::uint32_t> target_layers; // zero-based target block ids, recorded order
    std::uint32_t mask_token   = 0;
    std::uint32_t conv_taps    = 0;
    std::uint32_t conv_group   = 0;
    std::uint32_t selector_rank = 0;
    std::uint32_t selector_top_k = 0;
    // Whether the drafter's query-block input is the target embedding AFTER the target's weightless
    // embedding RMSNorm (true) or the raw gathered embedding (false). Meta's modeling file keeps
    // the norm out of the embedding matrix "as Dflash implem needs to embed without the norm", so
    // the artifact default is false; the converter records the choice (dflash_config.embedding_norm).
    bool embedding_norm        = false;
    float embedding_norm_eps   = 0.0F; // meaningful only when embedding_norm

    [[nodiscard]] std::uint64_t query_rows() const { return heads * head_dim; }
    [[nodiscard]] std::uint64_t kv_rows() const { return kv_heads * head_dim; }
    [[nodiscard]] std::uint64_t groups() const { return hidden / conv_group; }
    // Rows of the dynamic convolution projection: 2 sides x conv_taps x groups.
    [[nodiscard]] std::uint64_t conv_rows() const { return 2ULL * conv_taps * groups(); }
    [[nodiscard]] std::uint64_t feature_width() const { return hidden * target_layers.size(); }
};

// Parses and validates the `dflash2` component config against the target text dimensions.
// Throws artifact::ArtifactError. Accepted geometry is exactly what the generic Ops implement:
// head_dim 128 with 32/8 heads, two convolution taps of group width 16, selector rank 256 with
// 16 candidates, an all-sliding layer pattern with one window, and 1 <= taps <= 8.
[[nodiscard]] Config parse_config(const artifact::Json& component_config, const Dims& target);

struct ConvolutionParameters {
    Parameter base_kernel;       // BF16 [2, taps, hidden] (stored [side][tap][channel])
    Parameter kernel_projection; // BF16 [conv_rows, hidden]; Use "<prefix>_input"
};

struct LayerParameters {
    Parameter input_norm, post_attention_norm; // BF16 [hidden]
    Parameter query_norm, key_norm;            // BF16 [head_dim]
    Parameter query, key, value;               // fq4 [q|kv rows, hidden]; Use query_projection_input
    Parameter context_key, context_value;      // the same bytes as key/value; Use context_input
    Parameter output;                          // fq4 [hidden, q rows]; Use attention_output
    Parameter mlp_gate, mlp_up, mlp_down;      // fq4; Uses mlp_input / mlp_input / mlp/product
    ConvolutionParameters attention_conv, mlp_conv;
};

struct Parameters {
    Config config;
    Parameter feature_projection; // fq4 [hidden, feature_width]; Use target_features
    Parameter context_norm, final_norm; // BF16 [hidden]
    Parameter selector_projection;      // BF16 [rank, hidden]; Use final_hidden
    Parameter predecessor_codebook, successor_codebook; // BF16 [vocab, rank]
    std::vector<LayerParameters> layers;
};

// Declares every drafter parameter to `binder` (Device residency, exact stored format) and reads
// the Uses. Projection Uses must allow A8 for the fq4 matrices.
[[nodiscard]] Parameters bind_drafter(artifact::Binder& binder, const Config& config);

} // namespace ninfer::models::muse_glimmer::dflash2
