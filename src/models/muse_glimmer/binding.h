#pragma once

// Muse Glimmer 1.5 logical parameters: the names, shapes, stored representations and Use
// permissions the converter (tools/convert/muse_glimmer.py) publishes, resolved against a Binder.
// The authority for the names is docs/maintainer/muse-glimmer-model.md, section "Bound
// parameters". This header owns only artifact binding; execution belongs to the model.

#include "artifact/binder.h"

#include <cstdint>
#include <string>
#include <vector>

namespace ninfer::models::muse_glimmer {

// The architecture and model_type the converter writes into the text component's config.
inline constexpr std::string_view kArchitecture = "MuseGlimmerForCausalLM";
inline constexpr std::string_view kModelType    = "muse_glimmer_text";

// Tensor extents read from the text component's config.
struct Dims {
    std::uint64_t layers       = 0;
    std::uint64_t hidden       = 0;
    std::uint64_t intermediate = 0;
    std::uint64_t heads        = 0;
    std::uint64_t kv_heads     = 0;
    std::uint64_t head_dim     = 0;
    std::uint64_t vocab        = 0;

    [[nodiscard]] std::uint64_t query_rows() const { return heads * head_dim; }
    [[nodiscard]] std::uint64_t kv_rows() const { return kv_heads * head_dim; }
};

// Validates architecture/model_type and the group-256 divisibility of every projection K.
[[nodiscard]] Dims parse_dims(const artifact::Json& text_config);

// One bound logical parameter and its declared Uses, in declaration order.
struct Parameter {
    artifact::ParameterReference reference;
    // Projections only: (input name, permission). Every permission allows A8 (checked at bind).
    std::vector<std::pair<std::string, artifact::ActivationPolicy>> uses;

    [[nodiscard]] const std::string& name() const { return reference.name; }
};

struct LayerParameters {
    Parameter input_norm;           // BF16 [hidden]
    Parameter query, key, value, gate;  // fq4 [heads*d, h], [kv*d, h], [kv*d, h], [heads*d, h]
    Parameter output;               // fq4 [hidden, heads*d]
    Parameter post_attention_norm;  // BF16 [hidden]
    Parameter pre_feedforward_norm; // BF16 [hidden]
    Parameter mlp_gate, mlp_up;     // fq4 [intermediate, hidden]
    Parameter mlp_down;             // fq4 [hidden, intermediate]
    Parameter post_feedforward_norm; // BF16 [hidden]
};

struct TextParameters {
    Dims dims;
    Parameter token_embedding;  // fq4 [vocab, hidden]; gathered, no Use
    Parameter output_head;      // fq4 [vocab, hidden]; Use "text/final_hidden"
    Parameter final_norm;       // BF16 [hidden]
    std::vector<LayerParameters> layers;
};

// Declares every text parameter to `binder` (Device residency) with its exact stored format and
// reads its Uses. Throws artifact::ArtifactError for a missing parameter or Use, a shape or format
// that differs from the declared one, or a projection Use that does not allow A8.
[[nodiscard]] TextParameters bind_text(artifact::Binder& binder, const Dims& dims);

// Calls `visit(parameter)` for every parameter of `text` in a fixed order (embedding, head, final
// norm, then layer by layer).
template <class Visit>
void for_each_parameter(const TextParameters& text, Visit&& visit) {
    visit(text.token_embedding);
    visit(text.output_head);
    visit(text.final_norm);
    for (const auto& l : text.layers) {
        visit(l.input_norm);
        visit(l.query);
        visit(l.key);
        visit(l.value);
        visit(l.gate);
        visit(l.output);
        visit(l.post_attention_norm);
        visit(l.pre_feedforward_norm);
        visit(l.mlp_gate);
        visit(l.mlp_up);
        visit(l.mlp_down);
        visit(l.post_feedforward_norm);
    }
}

} // namespace ninfer::models::muse_glimmer
