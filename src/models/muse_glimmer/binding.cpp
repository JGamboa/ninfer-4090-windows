#include "models/muse_glimmer/binding.h"

namespace ninfer::models::muse_glimmer {
namespace {

using artifact::ArtifactError;

std::uint64_t positive(const artifact::Json& config, const char* key) {
    const auto found = config.find(key);
    if (found == config.end() || !found->is_number_unsigned() || found->get<std::uint64_t>() == 0) {
        throw ArtifactError(std::string("Muse config: ") + key + " must be a positive integer");
    }
    return found->get<std::uint64_t>();
}

constexpr std::uint64_t kGroup = 256;

class Declarer {
public:
    Declarer(artifact::Binder& binder) : binder_(binder) {}

    Parameter norm(std::string name, std::uint64_t width) {
        return {binder_.parameter(name, {width}, artifact::Residency::Device, QType::BF16), {}};
    }

    // `input` empty: a gathered table without a Use.
    Parameter fq4(std::string name, artifact::Shape shape, const std::string& input) {
        Parameter out{binder_.parameter(name, std::move(shape), artifact::Residency::Device,
                                        QType::FQ4_G256_FP16),
                      {}};
        if (!input.empty()) {
            const auto& use = binder_.use(name, input);
            if (!use.activation_policy ||
                *use.activation_policy == artifact::ActivationPolicy::A16Only) {
                throw ArtifactError(name + "@" + input +
                                    ": fq4_g256_fp16 requires a Use that allows A8");
            }
            out.uses.emplace_back(input, *use.activation_policy);
        }
        return out;
    }

private:
    artifact::Binder& binder_;
};

} // namespace

Dims parse_dims(const artifact::Json& config) {
    const auto architectures = config.find("architectures");
    if (architectures == config.end() || *architectures != artifact::Json::array({kArchitecture}) ||
        config.value("model_type", "") != kModelType) {
        throw ArtifactError("not a Muse Glimmer text config");
    }
    Dims dims;
    dims.layers       = positive(config, "num_hidden_layers");
    dims.hidden       = positive(config, "hidden_size");
    dims.intermediate = positive(config, "intermediate_size");
    dims.heads        = positive(config, "num_attention_heads");
    dims.kv_heads     = positive(config, "num_key_value_heads");
    dims.head_dim     = positive(config, "head_dim");
    dims.vocab        = positive(config, "vocab_size");
    if (dims.hidden % kGroup || dims.intermediate % kGroup || dims.query_rows() % kGroup ||
        dims.heads % dims.kv_heads) {
        throw ArtifactError("Muse config: projection K must be a multiple of 256");
    }
    return dims;
}

TextParameters bind_text(artifact::Binder& binder, const Dims& dims) {
    Declarer declare(binder);
    TextParameters text;
    text.dims            = dims;
    const auto h         = dims.hidden;
    text.token_embedding = declare.fq4("text/token_embedding", {dims.vocab, h}, "");
    text.output_head     = declare.fq4("text/output_head", {dims.vocab, h}, "text/final_hidden");
    text.final_norm      = declare.norm("text/final_norm", h);
    for (std::uint64_t i = 0; i < dims.layers; ++i) {
        const std::string p = "text/layers/" + std::to_string(i) + "/";
        LayerParameters l;
        l.input_norm = declare.norm(p + "input_norm", h);
        l.query      = declare.fq4(p + "attention/query", {dims.query_rows(), h}, p + "mixer_input");
        l.key        = declare.fq4(p + "attention/key", {dims.kv_rows(), h}, p + "mixer_input");
        l.value      = declare.fq4(p + "attention/value", {dims.kv_rows(), h}, p + "mixer_input");
        l.gate       = declare.fq4(p + "attention/gate", {dims.query_rows(), h}, p + "mixer_input");
        l.output     = declare.fq4(p + "attention/output", {h, dims.query_rows()},
                                   p + "attention/gated_output");
        l.post_attention_norm  = declare.norm(p + "post_attention_norm", h);
        l.pre_feedforward_norm = declare.norm(p + "pre_feedforward_norm", h);
        l.mlp_gate = declare.fq4(p + "mlp/gate", {dims.intermediate, h}, p + "ffn_input");
        l.mlp_up   = declare.fq4(p + "mlp/up", {dims.intermediate, h}, p + "ffn_input");
        l.mlp_down = declare.fq4(p + "mlp/down", {h, dims.intermediate}, p + "mlp/product");
        l.post_feedforward_norm = declare.norm(p + "post_feedforward_norm", h);
        text.layers.push_back(std::move(l));
    }
    return text;
}

} // namespace ninfer::models::muse_glimmer
