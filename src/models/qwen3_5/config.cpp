#include "models/qwen3_5/config.h"
#include "models/qwen3_5/config_json.h"

#include "artifact/schema.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <string>
#include <vector>

namespace ninfer::models::qwen3_5 {
namespace {

using artifact::ArtifactError;
using artifact::Json;
using artifact::require_members;

std::uint32_t integer(const Json& value, std::string_view label, bool positive = true) {
    const auto n = artifact::require_u64(value, label, positive);
    if (n > std::numeric_limits<std::uint32_t>::max()) {
        throw ArtifactError(std::string(label) + ": config dimension exceeds u32");
    }
    return static_cast<std::uint32_t>(n);
}

std::uint32_t dimension(const Json& config, const char* name) {
    return integer(config.at(name), name);
}

float positive_float(const Json& config, const char* name) {
    const auto& value = config.at(name);
    if (!value.is_number()) { throw ArtifactError(std::string(name) + " must be a real value"); }
    const float result = value.get<float>();
    if (!std::isfinite(result) || result <= 0) {
        throw ArtifactError(std::string(name) + " must be positive finite FP32");
    }
    return result;
}

std::string architecture(const Json& config) {
    const auto& names = config.at("architectures");
    if (!names.is_array() || names.size() != 1) {
        throw ArtifactError("architectures must name one implementation");
    }
    return artifact::require_id(names[0], "architecture");
}

const artifact::Component& companion(const artifact::Directory& directory, std::string_view name) {
    const auto& component = directory.component(name);
    if (component.target != "text") {
        throw ArtifactError(std::string(name) + ": target must be text");
    }
    return component;
}

AttentionConfig attention(const Json& value) {
    AttentionConfig out{dimension(value, "num_attention_heads"),
                        dimension(value, "num_key_value_heads"), dimension(value, "head_dim")};
    if (out.num_attention_heads % out.num_key_value_heads) {
        throw ArtifactError("attention query heads must be divisible by KV heads");
    }
    return out;
}

RopeConfig rope(const Json& value, std::uint32_t head_dim) {
    require_members(value, {"rope_theta", "partial_rotary_factor", "mrope_section"}, {},
                    "text RoPE");
    RopeConfig out;
    out.rope_theta            = positive_float(value, "rope_theta");
    out.partial_rotary_factor = positive_float(value, "partial_rotary_factor");
    if (out.partial_rotary_factor > 1) { throw ArtifactError("partial_rotary_factor exceeds one"); }
    out.rotary_dim = static_cast<std::uint32_t>(double(head_dim) * out.partial_rotary_factor);
    if (!out.rotary_dim || out.rotary_dim % 2) {
        throw ArtifactError("rotary dimension must be positive and even");
    }
    const auto& sections = value.at("mrope_section");
    if (!sections.is_array() || sections.size() != 3) {
        throw ArtifactError("MRoPE requires three sections");
    }
    std::uint64_t sum = 0;
    for (std::size_t i = 0; i < 3; ++i) {
        out.mrope_section[i] = integer(sections[i], "MRoPE section", false);
        sum += out.mrope_section[i];
    }
    if (sum != out.rotary_dim / 2) {
        throw ArtifactError("MRoPE sections differ from the rotary width");
    }
    std::array<std::uint32_t, 3> counts{};
    for (std::uint32_t pair = 0; pair < out.rotary_dim / 2; ++pair) {
        const std::uint8_t axis = pair % 3 == 1 && pair < 3ULL * out.mrope_section[1]   ? 1
                                  : pair % 3 == 2 && pair < 3ULL * out.mrope_section[2] ? 2
                                                                                        : 0;
        out.pair_axes.push_back(axis);
        ++counts[axis];
    }
    if (counts != out.mrope_section) {
        throw ArtifactError("MRoPE sections exceed interleaved axis ranges");
    }
    return out;
}

PrismHadamardConfig prism_hadamard(const Json& value) {
    require_members(value,
                    {"version", "transform", "block_size", "sign_mode", "sign_widths", "signs",
                     "rotated_inputs", "embedding_inverse"},
                    {}, "prism_hadamard");
    if (value.at("version") != 1 || value.at("transform") != "normalized-sylvester-walsh-hadamard" ||
        value.at("sign_mode") != "explicit" ||
        value.at("block_size") != PrismHadamardConfig::kBlockSize) {
        throw ArtifactError("prism_hadamard: unsupported version, transform, sign mode or block");
    }
    if (!value.at("embedding_inverse").is_boolean()) {
        throw ArtifactError("prism_hadamard: embedding_inverse must be boolean");
    }
    PrismHadamardConfig out;
    out.embedding_inverse = value.at("embedding_inverse").get<bool>();
    const auto& widths = value.at("sign_widths");
    const auto& signs  = value.at("signs");
    if (!widths.is_array() || widths.empty() || !signs.is_object() ||
        signs.size() != widths.size()) {
        throw ArtifactError("prism_hadamard: every sign width needs one sign parameter");
    }
    for (const auto& item : widths) {
        const auto width = artifact::require_u64(item, "prism_hadamard sign width", true);
        const auto key   = std::to_string(width);
        if (width % PrismHadamardConfig::kBlockSize || !signs.contains(key) ||
            !signs.at(key).is_string() ||
            !out.signs.emplace(width, signs.at(key).get<std::string>()).second) {
            throw ArtifactError("prism_hadamard: invalid or duplicate sign width " + key);
        }
    }
    static const std::set<std::string_view> kProjections = {
        "attention/query", "attention/key",  "attention/gate", "attention/value",
        "attention/output", "gdn/query",     "gdn/key",        "gdn/value",
        "gdn/z",            "gdn/output",    "mlp/gate",       "mlp/up",
        "mlp/down",         "output_head"};
    const auto& rotated = value.at("rotated_inputs");
    if (!rotated.is_array() || rotated.empty()) {
        throw ArtifactError("prism_hadamard: rotated_inputs must list projections");
    }
    for (const auto& item : rotated) {
        if (!item.is_string() || !kProjections.contains(item.get<std::string>()) ||
            !out.rotated_inputs.insert(item.get<std::string>()).second) {
            throw ArtifactError("prism_hadamard: unknown or repeated rotated input");
        }
    }
    return out;
}

std::vector<std::int64_t> int64_array(const Json& value, std::string_view label,
                                      std::size_t count, bool positive) {
    if (!value.is_array() || value.size() != count) {
        throw ArtifactError(std::string(label) + ": expected " + std::to_string(count) +
                            " integers");
    }
    std::vector<std::int64_t> out;
    out.reserve(count);
    for (const auto& item : value) {
        if (!item.is_number_integer()) {
            throw ArtifactError(std::string(label) + ": expected integers");
        }
        const auto v = item.get<std::int64_t>();
        if (v < 0 || (positive && v == 0)) {
            throw ArtifactError(std::string(label) + ": value out of range");
        }
        out.push_back(v);
    }
    return out;
}

// Qwen4 fields beyond the Qwen3.5 text keys (docs/maintainer/qwen4-model.md). The PLE hash
// parameters (multipliers, per-head moduli and offsets) derive from the checkpoint's seed; the
// converter computes them and they travel in `ple_layers`. The execution reads them, never a seed.
void qwen4_fields(const Json& value, TextConfig& out) {
    if (value.contains("output_gate_type") && value.at("output_gate_type") != "sigmoid") {
        throw ArtifactError("Qwen4 GDN output gate must be sigmoid");
    }
    out.gdn_output_gate = OutputGate::Sigmoid;
    out.hyper_connection =
        HyperConnectionConfig{dimension(value, "hc_count"), dimension(value, "hc_lowrank")};
    out.qsa = QsaConfig{dimension(value, "indexer_n_heads"), dimension(value, "indexer_head_dim"),
                        dimension(value, "indexer_compress_ratio"),
                        dimension(value, "indexer_budget")};
    if (dimension(value, "indexer_kv_heads") != 1 || out.qsa->budget % out.qsa->compress_ratio) {
        throw ArtifactError("QSA requires one index KV head and a whole block budget");
    }
    if (out.full_attention_layers == 0 || !out.gdn || !out.attention) {
        throw ArtifactError("Qwen4 requires full-attention and Gated DeltaNet layers");
    }
    PleConfig ple;
    ple.ngram_size      = dimension(value, "ngram_size");
    ple.heads_per_ngram = dimension(value, "heads_per_ngram");
    ple.embed_dim       = dimension(value, "ple_embed_dim");
    ple.conv_kernel     = dimension(value, "ple_conv_kernel_size");
    const auto eos      = integer(value.at("eos_token_id"), "eos_token_id", false);
    // The PLE convolution Ops implement kernel width 4 with dilation equal to the n-gram order 3.
    if (ple.ngram_size != 3 || ple.conv_kernel != 4) {
        throw ArtifactError("PLE supports n-gram order 3 and convolution width 4");
    }
    if (eos >= out.vocab_size || ple.embed_dim % ple.heads()) {
        throw ArtifactError("invalid PLE geometry");
    }
    ple.eos_token_id    = static_cast<std::int32_t>(eos);
    const auto& records = value.at("ple_layers");
    if (!records.is_array() || records.size() != 1) {
        throw ArtifactError("ple_layers must list exactly one PLE block");
    }
    if (value.contains("ple_layer_ids")) {
        const auto& ids = value.at("ple_layer_ids");
        if (!ids.is_array() || ids.size() != 1) {
            throw ArtifactError("ple_layer_ids must list exactly one 1-based layer");
        }
    }
    for (const auto& record : records) {
        require_members(record,
                        {"layer", "multipliers", "head_vocab_sizes", "head_offsets", "table_rows",
                         "table_shards"},
                        {}, "PLE layer");
        PleLayerConfig layer;
        layer.layer = integer(record.at("layer"), "PLE layer", false);
        if (layer.layer >= out.num_hidden_layers) {
            throw ArtifactError("PLE layer is outside Text");
        }
        if (value.contains("ple_layer_ids") &&
            integer(value.at("ple_layer_ids")[0], "PLE layer id") != layer.layer + 1) {
            throw ArtifactError("ple_layers differs from the 1-based ple_layer_ids");
        }
        layer.multipliers =
            int64_array(record.at("multipliers"), "PLE multipliers", ple.ngram_size, true);
        layer.head_vocab_sizes =
            int64_array(record.at("head_vocab_sizes"), "PLE head sizes", ple.heads(), true);
        layer.head_offsets =
            int64_array(record.at("head_offsets"), "PLE head offsets", ple.heads(), false);
        layer.table_rows   = artifact::require_u64(record.at("table_rows"), "PLE rows", true);
        layer.table_shards = integer(record.at("table_shards"), "PLE shards");
        if (layer.table_shards > layer.table_rows) {
            throw ArtifactError("PLE table has more shards than rows");
        }
        for (std::uint32_t h = 0; h < ple.heads(); ++h) {
            if (static_cast<std::uint64_t>(layer.head_offsets[h]) +
                    static_cast<std::uint64_t>(layer.head_vocab_sizes[h]) >
                layer.table_rows) {
                throw ArtifactError("PLE head range exceeds its table");
            }
        }
        ple.layers.push_back(std::move(layer));
    }
    out.ple = std::move(ple);
}

// Muse Glimmer text config: the member set of the checkpoint's text_config, copied verbatim by
// the converter. Geometry the Ops fix (D=128, Hq=32, Hkv=2) is validated here so a mismatching
// artifact fails at load, not inside a kernel launch.
TextConfig muse_text(const Json& value, bool mtp) {
    require_members(
        value,
        {"architectures", "model_type", "hidden_size", "vocab_size", "num_hidden_layers",
         "max_position_embeddings", "tie_word_embeddings", "rms_norm_eps", "layer_types",
         "num_attention_heads", "num_key_value_heads", "head_dim", "intermediate_size",
         "sliding_window", "post_norm_eps", "qk_scale_factor", "output_multiplier",
         "final_logit_softcapping"},
        {"rope_parameters", "layer_rope_theta", "hidden_activation", "attention_bias",
         "attention_dropout", "initializer_range", "use_cache", "bos_token_id", "eos_token_id",
         "pad_token_id", "activation_quantization", "global_kv_cache"},
        "Muse text config");
    if (mtp) { throw ArtifactError("Muse Glimmer has no MTP head"); }
    if (value.contains("hidden_activation") && value.at("hidden_activation") != "silu") {
        throw ArtifactError("Muse hidden_activation must be silu");
    }
    if (value.contains("attention_bias") && value.at("attention_bias") != false) {
        throw ArtifactError("Muse attention projections carry no bias");
    }
    TextConfig out;
    out.architecture            = Architecture::MuseGlimmer;
    out.hidden_size             = dimension(value, "hidden_size");
    out.vocab_size              = dimension(value, "vocab_size");
    out.num_hidden_layers       = dimension(value, "num_hidden_layers");
    out.max_position_embeddings = dimension(value, "max_position_embeddings");
    out.rms_norm_eps            = positive_float(value, "rms_norm_eps");
    if (!value.at("tie_word_embeddings").is_boolean() ||
        value.at("tie_word_embeddings").get<bool>()) {
        throw ArtifactError("Muse embedding and output head are separate parameters");
    }
    out.tie_word_embeddings = false;
    out.attention           = attention(value);
    if (out.attention->head_dim != 128 || out.attention->num_attention_heads != 32 ||
        out.attention->num_key_value_heads != 2) {
        throw ArtifactError("Muse attention Ops require head_dim 128, 32 query and 2 KV heads");
    }
    if (out.hidden_size % 256 || dimension(value, "intermediate_size") % 256) {
        throw ArtifactError("Muse fractional-Q4 projections require widths divisible by 256");
    }
    out.ffn = DenseConfig{dimension(value, "intermediate_size")};

    MuseConfig muse;
    muse.sliding_window   = dimension(value, "sliding_window");
    muse.qk_scale_factor  = positive_float(value, "qk_scale_factor");
    muse.post_norm_eps    = positive_float(value, "post_norm_eps");
    muse.output_multiplier = positive_float(value, "output_multiplier");
    muse.logit_softcap     = positive_float(value, "final_logit_softcapping");
    if (value.contains("rope_parameters")) {
        const auto& rope_value = value.at("rope_parameters");
        require_members(rope_value, {"rope_theta"}, {"rope_type"}, "Muse RoPE");
        if (rope_value.contains("rope_type") && rope_value.at("rope_type") != "default") {
            throw ArtifactError("Muse RoPE type must be default");
        }
        muse.rope_theta = positive_float(rope_value, "rope_theta");
    }

    const auto& layers = value.at("layer_types");
    if (!layers.is_array() || layers.size() != out.num_hidden_layers) {
        throw ArtifactError("layer_types must cover every text block");
    }
    for (const auto& layer : layers) {
        if (layer == "full_attention") {
            out.layer_types.push_back(MixerKind::FullAttention);
            out.compact_layer_indices.push_back(out.full_attention_layers++);
        } else if (layer == "sliding_attention") {
            out.layer_types.push_back(MixerKind::SlidingAttention);
            out.compact_layer_indices.push_back(out.sliding_attention_layers++);
        } else {
            throw ArtifactError("unknown Muse layer_type");
        }
    }
    if (!value.contains("rope_parameters") && !value.contains("layer_rope_theta")) {
        throw ArtifactError("Muse text config: missing rope_parameters or layer_rope_theta");
    }
    if (value.contains("layer_rope_theta")) {
        const auto& thetas = value.at("layer_rope_theta");
        if (!thetas.is_array() || thetas.size() != out.num_hidden_layers) {
            throw ArtifactError("layer_rope_theta must cover every text block");
        }
        if (muse.rope_theta == 0) {
            // The sliding layers' shared base is read from the per-layer list.
            for (std::size_t i = 0; i < thetas.size(); ++i) {
                if (out.layer_types[i] == MixerKind::SlidingAttention && thetas[i].is_number() &&
                    thetas[i].get<double>() > 0) {
                    muse.rope_theta = static_cast<float>(thetas[i].get<double>());
                    break;
                }
            }
            if (muse.rope_theta == 0) {
                throw ArtifactError("Muse layer_rope_theta has no positive sliding-layer base");
            }
        }
        for (std::size_t i = 0; i < thetas.size(); ++i) {
            const double expected =
                out.layer_types[i] == MixerKind::SlidingAttention ? double(muse.rope_theta) : 0.0;
            if (!thetas[i].is_number() || thetas[i].get<double>() != expected) {
                throw ArtifactError("layer_rope_theta differs from the layer types and RoPE theta");
            }
        }
    }
    if (out.full_attention_layers == 0) {
        throw ArtifactError("Muse requires at least one global attention layer (paged KV pool)");
    }
    out.muse = muse;
    return out;
}

TextConfig text(const Json& value, bool mtp) {
    const auto resolved = resolve_architecture(
        architecture(value), artifact::require_id(value.at("model_type"), "model_type"));
    if (resolved == Architecture::MuseGlimmer) { return muse_text(value, mtp); }
    if (resolved == Architecture::Qwen4Moe) {
        require_members(
            value,
            {"architectures", "model_type", "hidden_size", "vocab_size", "num_hidden_layers",
             "max_position_embeddings", "tie_word_embeddings", "rms_norm_eps", "layer_types",
             "num_attention_heads", "num_key_value_heads", "head_dim", "rope_parameters",
             "linear_num_key_heads", "linear_key_head_dim", "linear_num_value_heads",
             "linear_value_head_dim", "linear_conv_kernel_dim", "num_experts",
             "num_experts_per_tok", "moe_intermediate_size", "shared_expert_intermediate_size",
             "hc_count", "hc_lowrank", "indexer_n_heads", "indexer_kv_heads", "indexer_head_dim",
             "indexer_compress_ratio", "indexer_budget", "ngram_size", "heads_per_ngram",
             "ple_embed_dim", "ple_conv_kernel_size", "eos_token_id", "ple_layers"},
            {"output_gate_type", "ple_layer_ids", "mtp", "mtp_num_hidden_layers"},
            "text config");
    } else {
        require_members(
            value,
            {"architectures", "model_type", "hidden_size", "vocab_size", "num_hidden_layers",
             "max_position_embeddings", "tie_word_embeddings", "rms_norm_eps", "layer_types"},
            {"num_attention_heads", "num_key_value_heads", "head_dim", "rope_parameters",
             "linear_num_key_heads", "linear_key_head_dim", "linear_num_value_heads",
             "linear_value_head_dim", "linear_conv_kernel_dim", "intermediate_size", "num_experts",
             "num_experts_per_tok", "moe_intermediate_size", "shared_expert_intermediate_size",
             "prism_hadamard"},
            "text config");
    }
    TextConfig out;
    out.architecture = resolved;
    out.hidden_size             = dimension(value, "hidden_size");
    out.vocab_size              = dimension(value, "vocab_size");
    out.num_hidden_layers       = dimension(value, "num_hidden_layers");
    out.max_position_embeddings = dimension(value, "max_position_embeddings");
    out.rms_norm_eps            = positive_float(value, "rms_norm_eps");
    if (!value.at("tie_word_embeddings").is_boolean()) {
        throw ArtifactError("tie_word_embeddings must be boolean");
    }
    out.tie_word_embeddings = value.at("tie_word_embeddings").get<bool>();
    const auto& layers      = value.at("layer_types");
    if (!layers.is_array() || layers.size() != out.num_hidden_layers) {
        throw ArtifactError("layer_types must cover every text block");
    }
    for (const auto& layer : layers) {
        if (layer == "full_attention") {
            out.layer_types.push_back(MixerKind::FullAttention);
            out.compact_layer_indices.push_back(out.full_attention_layers++);
        } else if (layer == "linear_attention") {
            out.layer_types.push_back(MixerKind::LinearAttention);
            out.compact_layer_indices.push_back(out.linear_attention_layers++);
        } else {
            throw ArtifactError("unknown text layer_type");
        }
    }
    if (out.full_attention_layers || mtp || value.contains("head_dim") ||
        value.contains("rope_parameters") || value.contains("num_attention_heads") ||
        value.contains("num_key_value_heads")) {
        out.attention       = attention(value);
        out.rope_parameters = rope(value.at("rope_parameters"), out.attention->head_dim);
    }
    if (out.linear_attention_layers || value.contains("linear_num_key_heads") ||
        value.contains("linear_key_head_dim") || value.contains("linear_num_value_heads") ||
        value.contains("linear_value_head_dim") || value.contains("linear_conv_kernel_dim")) {
        GdnConfig gdn{
            dimension(value, "linear_num_key_heads"), dimension(value, "linear_key_head_dim"),
            dimension(value, "linear_num_value_heads"), dimension(value, "linear_value_head_dim"),
            dimension(value, "linear_conv_kernel_dim")};
        if (gdn.linear_num_value_heads % gdn.linear_num_key_heads) {
            throw ArtifactError("GDN value heads must be divisible by key heads");
        }
        (void)gdn.conv_channels();
        out.gdn = gdn;
    }
    if (out.architecture == Architecture::Qwen3_5Moe || out.architecture == Architecture::Qwen4Moe) {
        if (value.contains("intermediate_size")) {
            throw ArtifactError("MoE config carries Dense FFN width");
        }
        MoeConfig moe{dimension(value, "num_experts"), dimension(value, "num_experts_per_tok"),
                      dimension(value, "moe_intermediate_size"),
                      dimension(value, "shared_expert_intermediate_size")};
        if (moe.num_experts_per_tok > moe.num_experts) {
            throw ArtifactError("selected experts exceed expert count");
        }
        out.ffn = moe;
    } else {
        for (const auto* key : {"num_experts", "num_experts_per_tok", "moe_intermediate_size",
                                "shared_expert_intermediate_size"}) {
            if (value.contains(key)) { throw ArtifactError("Dense config carries MoE fields"); }
        }
        out.ffn = DenseConfig{dimension(value, "intermediate_size")};
    }
    if (value.contains("prism_hadamard")) {
        out.prism_hadamard = prism_hadamard(value.at("prism_hadamard"));
    }
    if (out.architecture == Architecture::Qwen4Moe) { qwen4_fields(value, out); }
    return out;
}

VisionConfig vision(const Json& value) {
    require_members(value,
                    {"model_type", "depth", "hidden_size", "intermediate_size", "num_heads",
                     "patch_size", "temporal_patch_size", "spatial_merge_size",
                     "num_position_embeddings"},
                    {}, "vision config");
    if (value.at("model_type") != "qwen3_5_vision" &&
        value.at("model_type") != "qwen3_5_moe_vision") {
        throw ArtifactError("unknown Vision model_type");
    }
    VisionConfig out;
    out.depth                   = dimension(value, "depth");
    out.hidden_size             = dimension(value, "hidden_size");
    out.intermediate_size       = dimension(value, "intermediate_size");
    out.num_heads               = dimension(value, "num_heads");
    out.patch_size              = dimension(value, "patch_size");
    out.temporal_patch_size     = dimension(value, "temporal_patch_size");
    out.spatial_merge_size      = dimension(value, "spatial_merge_size");
    out.num_position_embeddings = dimension(value, "num_position_embeddings");
    out.position_grid_side =
        static_cast<std::uint32_t>(std::sqrt(double(out.num_position_embeddings)));
    if (out.hidden_size % out.num_heads || (out.hidden_size / out.num_heads) % 4 ||
        std::uint64_t(out.position_grid_side) * out.position_grid_side !=
            out.num_position_embeddings) {
        throw ArtifactError("invalid Vision head or square position geometry");
    }
    (void)out.patch_width();
    (void)out.merger_width();
    return out;
}

DraftConfig draft(const Json& value, const TextConfig& target, bool dflash2) {
    require_members(value,
                    {"architectures", "model_type", "intermediate_size", "num_attention_heads",
                     "num_key_value_heads", "head_dim", "num_hidden_layers",
                     "max_position_embeddings", "rms_norm_eps", "rope_parameters", "layer_types",
                     "dflash_config"},
                    {"sliding_window"}, "draft config");
    if (architecture(value) != (dflash2 ? "DFlash2DraftModel" : "DFlashDraftModel") ||
        value.at("model_type") != "qwen3") {
        throw ArtifactError("draft architecture/model_type mismatch");
    }
    DraftConfig out;
    out.attention = attention(value);
    if (out.attention.head_dim % 2) { throw ArtifactError("draft head dimension must be even"); }
    out.intermediate_size       = dimension(value, "intermediate_size");
    out.num_hidden_layers       = dimension(value, "num_hidden_layers");
    out.max_position_embeddings = dimension(value, "max_position_embeddings");
    out.rms_norm_eps            = positive_float(value, "rms_norm_eps");
    require_members(value.at("rope_parameters"), {"rope_theta"}, {}, "draft RoPE");
    out.rope_theta     = positive_float(value.at("rope_parameters"), "rope_theta");
    const auto& layers = value.at("layer_types");
    if (!layers.is_array() || layers.size() != out.num_hidden_layers) {
        throw ArtifactError("draft layer_types length mismatch");
    }
    bool sliding = false;
    for (const auto& layer : layers) {
        if (layer == "full_attention") {
            out.layer_types.push_back(DraftAttentionKind::FullAttention);
        } else if (layer == "sliding_attention") {
            out.layer_types.push_back(DraftAttentionKind::SlidingAttention);
            sliding = true;
        } else {
            throw ArtifactError("unknown draft layer_type");
        }
    }
    if (sliding || value.contains("sliding_window")) {
        out.sliding_window = dimension(value, "sliding_window");
    }
    const auto& config = value.at("dflash_config");
    if (dflash2) {
        require_members(config,
                        {"target_layer_ids", "mask_token_id", "conv_kernel_size", "conv_group_size",
                         "selector_rank", "selector_top_k"},
                        {}, "DFlash2 config");
    } else {
        require_members(config, {"target_layer_ids", "mask_token_id"}, {}, "DFlash config");
    }
    const auto& taps = config.at("target_layer_ids");
    if (!taps.is_array() || taps.empty()) {
        throw ArtifactError("target_layer_ids must be nonempty");
    }
    std::set<std::uint32_t> unique;
    for (const auto& tap : taps) {
        const auto index = integer(tap, "target layer index", false);
        if (index >= target.num_hidden_layers || !unique.insert(index).second) {
            throw ArtifactError("invalid target layer index");
        }
        out.target_layer_ids.push_back(index);
    }
    out.mask_token_id = integer(config.at("mask_token_id"), "mask token", false);
    if (out.mask_token_id >= target.vocab_size) {
        throw ArtifactError("mask token exceeds target embedding rows");
    }
    if (dflash2) {
        DFlash2Config extra{
            dimension(config, "conv_kernel_size"), dimension(config, "conv_group_size"),
            dimension(config, "selector_rank"), dimension(config, "selector_top_k")};
        if (target.hidden_size % extra.conv_group_size) {
            throw ArtifactError("DFlash2 conv group does not divide hidden width");
        }
        out.dflash2 = extra;
    }
    return out;
}

// The Muse Glimmer DFlash2 drafter: validated by muse_glimmer::dflash2::parse_config (the geometry
// the generic Ops implement) and described to the Program's planners through the same DraftConfig.
DraftConfig muse_draft(const Json& value, const TextConfig& target) {
    muse_glimmer::Dims dims;
    dims.layers = target.num_hidden_layers;
    dims.hidden = target.hidden_size;
    dims.vocab  = target.vocab_size;
    auto parsed = muse_glimmer::dflash2::parse_config(value, dims);
    DraftConfig out;
    out.attention = {static_cast<std::uint32_t>(parsed.heads),
                     static_cast<std::uint32_t>(parsed.kv_heads),
                     static_cast<std::uint32_t>(parsed.head_dim)};
    out.intermediate_size       = static_cast<std::uint32_t>(parsed.intermediate);
    out.num_hidden_layers       = static_cast<std::uint32_t>(parsed.layers);
    out.max_position_embeddings = dimension(value, "max_position_embeddings");
    out.rms_norm_eps            = parsed.eps;
    out.rope_theta              = parsed.rope_theta;
    out.layer_types.assign(parsed.layers, DraftAttentionKind::SlidingAttention);
    out.sliding_window  = static_cast<std::uint32_t>(parsed.window);
    out.target_layer_ids = parsed.target_layers;
    out.mask_token_id    = parsed.mask_token;
    out.dflash2          = DFlash2Config{parsed.conv_taps, parsed.conv_group, parsed.selector_rank,
                                         parsed.selector_top_k};
    out.muse             = std::move(parsed);
    return out;
}

} // namespace

TextConfig parse_text_config(const Json& value, bool mtp) { return text(value, mtp); }

std::uint64_t GdnConfig::conv_channels() const {
    return artifact::checked_add(artifact::checked_mul(2, key_width(), "GDN key width"),
                                 value_width(), "GDN convolution channels");
}

std::uint64_t VisionConfig::patch_width() const {
    return artifact::checked_mul(artifact::checked_mul(3, temporal_patch_size, "patch channels"),
                                 std::uint64_t(patch_size) * patch_size, "patch width");
}

std::uint64_t VisionConfig::merger_width() const {
    return artifact::checked_mul(std::uint64_t(spatial_merge_size) * spatial_merge_size,
                                 hidden_size, "merger width");
}

Config parse_config(const artifact::Directory& directory, const LoadOptions& options) {
    try {
        if (options.purpose != EnginePurpose::Generation &&
            options.purpose != EnginePurpose::CausalScoring) {
            throw ArtifactError("unknown loading purpose");
        }
        if (options.purpose == EnginePurpose::CausalScoring &&
            (options.vision || options.speculative != SpeculativeBackend::None)) {
            throw ArtifactError("CausalScoring loads the Text backbone only");
        }
        if (options.speculative != SpeculativeBackend::None &&
            options.speculative_component().empty()) {
            throw ArtifactError("unknown speculative backend");
        }
        if (options.proposal_head != ProposalHead::Full &&
            options.proposal_head != ProposalHead::Optimized) {
            throw ArtifactError("unknown proposal head selection");
        }
        Config out;
        out.mtp  = options.speculative == SpeculativeBackend::Mtp;
        out.text = text(directory.component("text").config, out.mtp);
        if (out.text.architecture == Architecture::Qwen4Moe &&
            options.speculative != SpeculativeBackend::None &&
            options.speculative != SpeculativeBackend::Mtp) {
            // Qwen4 Text generation, the Qwen3.5 Vision tower and MTP self-speculation are
            // implemented; masked drafts are not (docs/maintainer/qwen4-model.md).
            throw ArtifactError(
                "Qwen4 supports Text generation and Vision with optional MTP speculation, "
                "without masked drafts");
        }
        if (out.text.architecture == Architecture::MuseGlimmer &&
            (options.vision ||
             (options.speculative != SpeculativeBackend::None &&
              options.speculative != SpeculativeBackend::DFlash2) ||
             options.proposal_enabled())) {
            throw ArtifactError(
                "Muse Glimmer supports Text generation and scoring, with optional DFlash2 "
                "speculation over the full output head");
        }
        if (options.vision) { out.vision = vision(companion(directory, "vision").config); }
        if (out.mtp) {
            const auto& config = companion(directory, "mtp").config;
            require_members(config, {"architectures"}, {}, "MTP config");
            const char* expected = out.text.architecture == Architecture::Qwen4Moe
                                       ? "Qwen4MoeMTP"
                                       : (out.text.architecture == Architecture::Qwen3_5Moe
                                              ? "Qwen3_5MoeMTP"
                                              : "Qwen3_5MTP");
            if (architecture(config) != expected) {
                throw ArtifactError("MTP architecture differs from target mathematics");
            }
        }
        if (options.speculative == SpeculativeBackend::DFlash ||
            options.speculative == SpeculativeBackend::DFlash2) {
            const auto& draft_config = companion(directory, options.speculative_component()).config;
            out.draft = out.text.architecture == Architecture::MuseGlimmer
                            ? muse_draft(draft_config, out.text)
                            : draft(draft_config, out.text, options.speculative == SpeculativeBackend::DFlash2);
        }
        return out;
    } catch (const std::exception& error) {
        throw ArtifactError(std::string("Qwen3.5 config: ") + error.what());
    }
}

} // namespace ninfer::models::qwen3_5
