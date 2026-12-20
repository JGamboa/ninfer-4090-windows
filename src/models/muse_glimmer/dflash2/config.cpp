#include "models/muse_glimmer/dflash2/config.h"

#include <cmath>
#include <set>

namespace ninfer::models::muse_glimmer::dflash2 {
namespace {

using artifact::ArtifactError;

std::uint64_t positive(const artifact::Json& object, const char* key) {
    const auto found = object.find(key);
    if (found == object.end() || !found->is_number_unsigned() || found->get<std::uint64_t>() == 0) {
        throw ArtifactError(std::string("dflash2 config: ") + key + " must be a positive integer");
    }
    return found->get<std::uint64_t>();
}

float positive_real(const artifact::Json& object, const char* key) {
    const auto found = object.find(key);
    if (found == object.end() || !found->is_number()) {
        throw ArtifactError(std::string("dflash2 config: ") + key + " must be a number");
    }
    const double value = found->get<double>();
    if (!(value > 0.0) || !std::isfinite(value)) {
        throw ArtifactError(std::string("dflash2 config: ") + key + " must be positive and finite");
    }
    return static_cast<float>(value);
}

class Declarer {
public:
    explicit Declarer(artifact::Binder& binder) : binder_(binder) {}

    Parameter bf16(std::string name, artifact::Shape shape, const std::string& input = {}) {
        Parameter out{binder_.parameter(name, std::move(shape), artifact::Residency::Device,
                                        QType::BF16),
                      {}};
        if (!input.empty()) { (void)binder_.use(name, input); }
        return out;
    }

    Parameter fq4(std::string name, artifact::Shape shape, const std::string& input) {
        Parameter out{binder_.parameter(name, std::move(shape), artifact::Residency::Device,
                                        QType::FQ4_G256_FP16),
                      {}};
        require_a8(name, input, out);
        return out;
    }

    void require_a8(const std::string& name, const std::string& input, Parameter& out) {
        const auto& use = binder_.use(name, input);
        if (!use.activation_policy || *use.activation_policy == artifact::ActivationPolicy::A16Only) {
            throw ArtifactError(name + "@" + input +
                                ": fq4_g256_fp16 requires a Use that allows A8");
        }
        out.uses.emplace_back(input, *use.activation_policy);
    }

private:
    artifact::Binder& binder_;
};

} // namespace

Config parse_config(const artifact::Json& raw, const Dims& target) {
    const auto architectures = raw.find("architectures");
    if (architectures == raw.end() || *architectures != artifact::Json::array({kArchitecture}) ||
        raw.value("model_type", "") != "qwen3") {
        throw ArtifactError("not a DFlash2 draft config");
    }
    Config c;
    c.hidden       = target.hidden;
    c.vocab        = target.vocab;
    c.intermediate = positive(raw, "intermediate_size");
    c.layers       = positive(raw, "num_hidden_layers");
    c.heads        = positive(raw, "num_attention_heads");
    c.kv_heads     = positive(raw, "num_key_value_heads");
    c.head_dim     = positive(raw, "head_dim");
    c.eps          = positive_real(raw, "rms_norm_eps");
    const auto rope = raw.find("rope_parameters");
    if (rope == raw.end() || !rope->is_object()) {
        throw ArtifactError("dflash2 config: rope_parameters missing");
    }
    c.rope_theta = positive_real(*rope, "rope_theta");

    const auto types = raw.find("layer_types");
    if (types == raw.end() || !types->is_array() || types->size() != c.layers) {
        throw ArtifactError("dflash2 config: layer_types must list one entry per layer");
    }
    for (const auto& type : *types) {
        if (type != "sliding_attention") {
            throw ArtifactError("dflash2 config: every Muse drafter layer is sliding_attention");
        }
    }
    c.window = positive(raw, "sliding_window");

    const auto dflash = raw.find("dflash_config");
    if (dflash == raw.end() || !dflash->is_object()) {
        throw ArtifactError("dflash2 config: dflash_config missing");
    }
    const auto taps = dflash->find("target_layer_ids");
    if (taps == dflash->end() || !taps->is_array() || taps->empty()) {
        throw ArtifactError("dflash2 config: target_layer_ids must be a nonempty list");
    }
    std::set<std::uint32_t> unique;
    for (const auto& tap : *taps) {
        if (!tap.is_number_unsigned() || tap.get<std::uint64_t>() >= target.layers) {
            throw ArtifactError("dflash2 config: target layer id outside the target");
        }
        c.target_layers.push_back(tap.get<std::uint32_t>());
        unique.insert(c.target_layers.back());
    }
    if (unique.size() != c.target_layers.size()) {
        throw ArtifactError("dflash2 config: target layer ids must be distinct");
    }
    c.mask_token = static_cast<std::uint32_t>(positive(*dflash, "mask_token_id") );
    if (c.mask_token >= c.vocab) { throw ArtifactError("dflash2 config: mask token outside vocabulary"); }
    c.conv_taps      = static_cast<std::uint32_t>(positive(*dflash, "conv_kernel_size"));
    c.conv_group     = static_cast<std::uint32_t>(positive(*dflash, "conv_group_size"));
    c.selector_rank  = static_cast<std::uint32_t>(positive(*dflash, "selector_rank"));
    c.selector_top_k = static_cast<std::uint32_t>(positive(*dflash, "selector_top_k"));
    if (const auto norm = dflash->find("embedding_norm"); norm != dflash->end()) {
        if (!norm->is_boolean()) { throw ArtifactError("dflash2 config: embedding_norm must be boolean"); }
        c.embedding_norm = norm->get<bool>();
    }
    if (c.embedding_norm) { c.embedding_norm_eps = positive_real(*dflash, "embedding_norm_eps"); }

    // Geometry implemented by the generic Ops: Q/K/V attention D128 32/8, two taps of width 16,
    // selector rank 256 with 16 candidates, hidden width divisible by 256 (fq4 groups) and 16.
    if (c.head_dim != 128 || c.heads != 32 || c.kv_heads != 8) {
        throw ArtifactError("dflash2 config: attention geometry must be D128 with 32/8 heads");
    }
    if (c.conv_taps != 2 || c.conv_group != 16 || c.selector_rank != 256 ||
        c.selector_top_k != kCandidates) {
        throw ArtifactError("dflash2 config: convolution/selector geometry is not registered");
    }
    if (c.hidden % 256 || c.intermediate % 256 || c.query_rows() % 256 || c.hidden % c.conv_group ||
        c.feature_width() % 256 || c.vocab % 16) {
        throw ArtifactError("dflash2 config: projection extents violate the fq4 group constraints");
    }
    if (c.window != 2048 && c.window != 4096) {
        throw ArtifactError("dflash2 config: sliding window must be 2048 or 4096 (ring profiles)");
    }
    return c;
}

Parameters bind_drafter(artifact::Binder& binder, const Config& c) {
    Declarer declare(binder);
    Parameters out;
    out.config  = c;
    const auto h = c.hidden;
    const std::string root = std::string(kComponent) + "/";
    out.feature_projection = declare.fq4(root + "feature_projection", {h, c.feature_width()},
                                         root + "target_features");
    out.context_norm = declare.bf16(root + "context_norm", {h});
    out.final_norm   = declare.bf16(root + "final_norm", {h});
    for (std::uint64_t i = 0; i < c.layers; ++i) {
        const std::string p = root + "layers/" + std::to_string(i) + "/";
        LayerParameters l;
        l.input_norm          = declare.bf16(p + "input_norm", {h});
        l.post_attention_norm = declare.bf16(p + "post_attention_norm", {h});
        const auto qin        = p + "query_projection_input";
        l.query = declare.fq4(p + "attention/query", {c.query_rows(), h}, qin);
        l.key   = declare.fq4(p + "attention/key", {c.kv_rows(), h}, qin);
        l.value = declare.fq4(p + "attention/value", {c.kv_rows(), h}, qin);
        l.context_key   = declare.fq4(p + "attention/context_key", {c.kv_rows(), h}, root + "context_input");
        l.context_value = declare.fq4(p + "attention/context_value", {c.kv_rows(), h}, root + "context_input");
        l.query_norm = declare.bf16(p + "attention/query_norm", {c.head_dim});
        l.key_norm   = declare.bf16(p + "attention/key_norm", {c.head_dim});
        l.output     = declare.fq4(p + "attention/output", {h, c.query_rows()}, p + "attention_output");
        l.mlp_gate   = declare.fq4(p + "mlp/gate", {c.intermediate, h}, p + "mlp_input");
        l.mlp_up     = declare.fq4(p + "mlp/up", {c.intermediate, h}, p + "mlp_input");
        l.mlp_down   = declare.fq4(p + "mlp/down", {h, c.intermediate}, p + "mlp_product");
        for (const auto* name : {"attention_conv", "mlp_conv"}) {
            ConvolutionParameters conv;
            conv.base_kernel = declare.bf16(p + name + std::string("/base_kernel"),
                                            {2, c.conv_taps, h});
            conv.kernel_projection =
                declare.bf16(p + name + std::string("/kernel_projection"), {c.conv_rows(), h},
                             p + name + std::string("_input"));
            (std::string_view(name) == "attention_conv" ? l.attention_conv : l.mlp_conv) =
                std::move(conv);
        }
        out.layers.push_back(std::move(l));
    }
    out.selector_projection = declare.bf16(root + "candidate_selector/hidden_projection",
                                           {c.selector_rank, h}, root + "final_hidden");
    out.predecessor_codebook =
        declare.bf16(root + "candidate_selector/predecessor_codebook", {c.vocab, c.selector_rank});
    out.successor_codebook =
        declare.bf16(root + "candidate_selector/successor_codebook", {c.vocab, c.selector_rank});
    // The drafter's proposal logits use the target head on dflash2/final_hidden; that Use must
    // allow A8 like text/final_hidden (declared on the target head parameter by the converter).
    Parameter head_use{{}, {}};
    declare.require_a8("text/output_head", root + "final_hidden", head_use);
    return out;
}

} // namespace ninfer::models::muse_glimmer::dflash2
