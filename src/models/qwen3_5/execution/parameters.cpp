#include "models/qwen3_5/execution/parameters.h"

#include "core/weight_view.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::models::qwen3_5::execution {
namespace {

template <class Function>
auto with_context(const std::string& context, Function&& function) {
    try {
        return function();
    } catch (const std::invalid_argument& error) {
        throw std::invalid_argument(context + ": " + error.what());
    }
}

class Prepare {
public:
    explicit Prepare(const Model& model) : model_(model) {}

    LinearParameters linear(WeightId id) const {
        return with_context(model_.weight(id).name,
                            [&] { return ops::prepare_linear_weight(model_.input(id)); });
    }

    LinearParameters linear(WeightUseId id) const {
        return with_context(model_.weight(id.parameter).name,
                            [&] { return ops::prepare_linear_weight(model_.input(id)); });
    }

    Tensor tensor(WeightId id) const {
        const auto& bound = model_.weight(id);
        return with_context(bound.name, [&] {
            const auto& view = bound.view;
            if (view.shape.size() > 4) {
                throw std::invalid_argument("direct parameter exceeds Tensor rank");
            }
            std::array<std::int32_t, 4> axes{1, 1, 1, 1};
            for (std::size_t i = 0; i < view.shape.size(); ++i) {
                const auto extent = view.shape[view.shape.size() - 1 - i];
                if (extent > std::uint64_t(std::numeric_limits<std::int32_t>::max())) {
                    throw std::invalid_argument("direct parameter exceeds Tensor extent");
                }
                axes[i] = static_cast<std::int32_t>(extent);
            }
            return weight_tensor(view, {axes[0], axes[1], axes[2], axes[3]});
        });
    }

    // A t5 projection is stored in the Prism-rotated basis: attach the sign vector of its input
    // width so the projection rotates its (primal) input itself.
    void rotate(Weight& weight) const {
        if (weight.qtype != QType::T5_G128_FP16) { return; }
        const auto& signs = model_.weights().text.hadamard_signs;
        const auto found  = signs.find(static_cast<std::uint64_t>(weight.k));
        if (found == signs.end()) {
            throw std::invalid_argument("t5 projection has no Hadamard sign vector of its width");
        }
        weight.input_signs = tensor(found->second).data;
    }

    void rotate(ops::ProjectionWeights& projection) const {
        if (auto* single = std::get_if<LinearParameters>(&projection)) { rotate(single->weight); }
    }

    DenseParameters dense(const DenseWeights& w) const {
        DenseParameters out{with_context(model_.weight(w.gate).name,
                                         [&] {
                                             return ops::prepare_linear_swiglu_weight(
                                                 model_.input(w.gate), model_.input(w.up));
                                         }),
                            linear(w.down)};
        rotate(out.gate_up.weight);
        rotate(out.down.weight);
        return out;
    }

    FfnParameters ffn(const BlockWeights& w) const {
        if (const auto* d = std::get_if<DenseWeights>(&w.ffn)) { return dense(*d); }
        const auto& moe = std::get<MoeWeights>(w.ffn);
        if (std::get<MoeConfig>(model_.config().text.ffn).num_experts_per_tok != 8) {
            throw std::invalid_argument("SparseMoe implements top-8 routing");
        }
        std::vector<ops::WeightInput> gate_up, down;
        gate_up.reserve(2 * moe.experts.size());
        down.reserve(moe.experts.size());
        for (const auto& expert : moe.experts) {
            gate_up.push_back(model_.input(expert.gate));
            gate_up.push_back(model_.input(expert.up));
            down.push_back(model_.input(expert.down));
        }
        return with_context(model_.weight(moe.router).name, [&] {
            return ops::prepare_sparse_moe_weights(
                model_.input(moe.router), model_.input(moe.shared_score), gate_up, down,
                model_.input(moe.shared.gate), model_.input(moe.shared.up),
                model_.input(moe.shared.down));
        });
    }

    GatedResidualParameters gated_residual(const GatedResidualWeights& w) const {
        GatedResidualParameters out{tensor(w.norm), linear(w.down), linear(w.up), std::nullopt};
        if (w.inject) { out.inject = linear(*w.inject); }
        return out;
    }

    PleParameters ple(const PleWeights& w, const PleLayerConfig& config) const {
        PleParameters out;
        out.config           = &config;
        out.key_projection   = linear(w.key_projection);
        out.value_projection = linear(w.value_projection);
        out.key_norm         = tensor(w.key_norm);
        out.query_norm       = tensor(w.query_norm);
        out.conv_norm        = tensor(w.conv_norm);
        out.convolution      = tensor(w.convolution);
        out.table_scale      = tensor(w.table_scale);
        for (const auto id : w.table) {
            const auto& view  = model_.weight(id).view;
            const auto region = contiguous_weight_region(view);
            if (region.parent == nullptr || region.parent->data == nullptr) {
                throw std::invalid_argument("PLE table shard has no host storage");
            }
            // The stored words: raw E4M3FN bytes (one per element) or IQ4_NL blocks. A row is
            // one contiguous range of `code_bytes_per_row` bytes in both.
            const auto& geometry = region.parent->geometry;
            ops::PleTable format;
            if (geometry.format == QType::FP8_E4M3FN && geometry.layout == QuantLayout::Contiguous) {
                format = ops::PleTable::Fp8E4M3;
            } else if (geometry.format == QType::IQ4_NL_G32_FP16 &&
                       geometry.layout == QuantLayout::Iq4NlRow) {
                format = ops::PleTable::Iq4Nl;
            } else {
                throw std::invalid_argument("PLE table shard is neither FP8_E4M3FN nor IQ4_NL");
            }
            const auto row_bytes = static_cast<std::uint32_t>(geometry.code_bytes_per_row);
            const auto width     = view.shape.at(1);
            if (geometry.shape.size() != 2 || width != geometry.shape[1] || region.begin % width != 0 ||
                static_cast<std::uint64_t>(ops::ple_column_bytes(format, static_cast<std::int32_t>(width))) !=
                    row_bytes) {
                throw std::invalid_argument("PLE table shard geometry is inconsistent");
            }
            // Shards are equal-sized except the last, which may be shorter.
            if (out.table.empty()) {
                out.shard_rows = view.shape.at(0);
                out.row_bytes  = row_bytes;
                out.format     = format;
            } else if (format != out.format || row_bytes != out.row_bytes ||
                       view.shape.at(0) > out.shard_rows) {
                throw std::invalid_argument("PLE table shards disagree in geometry");
            }
            out.table.push_back(reinterpret_cast<const std::uint8_t*>(region.parent->data) +
                                region.begin / width * row_bytes);
        }
        if (out.table.empty()) { throw std::invalid_argument("PLE has no table shards"); }
        return out;
    }

    BlockParameters block(const BlockWeights& w, std::uint32_t layer) const {
        BlockParameters out;
        const auto& text = model_.config().text;
        if (text.hyper_connection) {
            HyperBlockParameters hyper;
            hyper.mixer_residual = gated_residual(w.mixer_residual.value());
            hyper.ffn_residual   = gated_residual(w.ffn_residual.value());
            if (w.ple) { hyper.ple = ple(*w.ple, *text.ple_layer(layer)); }
            out.hyper = std::move(hyper);
        } else {
            out.input_norm          = tensor(w.input_norm);
            out.post_attention_norm = tensor(w.post_attention_norm);
        }
        out.ffn = ffn(w);
        if (const auto* a = std::get_if<AttentionWeights>(&w.mixer)) {
            out.mixer = AttentionParameters{
                ops::prepare_attn_input_proj_weights(model_.input(a->query), model_.input(a->key),
                                                     model_.input(a->gate), model_.input(a->value)),
                tensor(a->query_norm), tensor(a->key_norm), linear(a->output)};
            auto& attention               = std::get<AttentionParameters>(out.mixer);
            if (a->indexer) {
                const auto& index = *a->indexer;
                attention.indexer = IndexerParameters{linear(index.query), linear(index.key),
                                                      tensor(index.query_norm),
                                                      tensor(index.key_norm)};
            }
            rotate(attention.projection);
            rotate(attention.output.weight);
            out.projection_prefetch       = prefetch(attention.projection, a->query);
        } else {
            const auto& g = std::get<GdnWeights>(w.mixer);
            out.mixer     = GdnParameters{
                ops::prepare_gdn_input_proj_weights(model_.input(g.query), model_.input(g.key),
                                                        model_.input(g.value), model_.input(g.z)),
                ops::prepare_gdn_gating_proj_weights(model_.input(g.a_projection),
                                                         model_.input(g.b_projection)),
                tensor(g.a_log),
                tensor(g.dt_bias),
                tensor(g.convolution),
                tensor(g.norm),
                linear(g.output)};
            auto& gdn               = std::get<GdnParameters>(out.mixer);
            rotate(gdn.projection);
            rotate(gdn.output.weight);
            out.projection_prefetch = prefetch(gdn.projection, g.query);
        }
        return out;
    }

    ops::Fq4Weight fq4(WeightId id) const {
        return with_context(model_.weight(id).name, [&] {
            return ops::fq4_weight(native_weight(model_.weight(id).view));
        });
    }

    MuseLayerWeights muse_block(const MuseBlockWeights& w) const {
        MuseLayerWeights out;
        out.input_norm           = tensor(w.input_norm);
        out.post_attention_norm  = tensor(w.post_attention_norm);
        out.pre_feedforward_norm = tensor(w.pre_feedforward_norm);
        out.post_feedforward_norm = tensor(w.post_feedforward_norm);
        out.q    = fq4(w.query);
        out.k    = fq4(w.key);
        out.v    = fq4(w.value);
        out.gate = fq4(w.gate);
        out.o    = fq4(w.output);
        out.down = fq4(w.mlp_down);
        out.mlp_gate = fq4(w.mlp_gate);
        out.mlp_up   = fq4(w.mlp_up);
        // gate and up are adjacent row ranges of one parent in the converter's layout: one fused
        // bank (a single GEMM and one INT8 activation pass) when they are.
        const std::array rows{model_.input(w.mlp_gate), model_.input(w.mlp_up)};
        try {
            const auto fused = ops::prepare_linear_weight(rows);
            out.gate_up      = ops::fq4_weight(fused.weight);
        } catch (const std::invalid_argument&) {
            out.gate_up = {};
        }
        // Likewise q, k, v and the attention gate: one GEMM over the parent, split by row range.
        const std::array attention{model_.input(w.query), model_.input(w.key),
                                   model_.input(w.value), model_.input(w.gate)};
        try {
            out.qkvg = ops::fq4_weight(ops::prepare_linear_weight(attention).weight);
        } catch (const std::invalid_argument&) {
            out.qkvg = {};
        }
        return out;
    }

    ops::SparseMoeHints prefetch(const ops::ProjectionWeights& projection, WeightId query) const {
        const auto* single = std::get_if<LinearParameters>(&projection);
        const auto& weight =
            single ? single->weight : std::get<ops::PairedProjectionWeights>(projection).first;
        const auto& geometry = model_.weight(query).view.parts.front().parent->geometry;
        const auto row_bytes = geometry.layout == QuantLayout::Contiguous
                                   ? std::uint64_t(weight.k) * dtype_size(DType::BF16)
                                   : geometry.code_bytes_per_row;
        return {weight.qdata, static_cast<std::size_t>(row_bytes * weight.n)};
    }

    MtpParameters mtp(const MtpWeights& w) const {
        if (w.final_residual) {
            MtpParameters out;
            out.embedding_norm = tensor(w.embedding_norm);
            out.hidden_norm    = tensor(w.hidden_norm);
            out.hyper          = HyperMtpParameters{
                linear(w.embedding_projection), linear(w.hidden_projection),
                block(w.layer, std::numeric_limits<std::uint32_t>::max()),
                gated_residual(*w.final_residual)};
            out.output_head = linear(w.output_head_use);
            rotate(out.output_head.weight);
            return out;
        }
        const auto& a = std::get<AttentionWeights>(w.layer.mixer);
        const std::array inputs{model_.input(a.query), model_.input(a.key), model_.input(a.gate),
                                model_.input(a.value)};
        MtpParameters out;
        out.input_projection    = linear(w.input_projection);
        out.embedding_norm      = tensor(w.embedding_norm);
        out.hidden_norm         = tensor(w.hidden_norm);
        out.input_norm          = tensor(w.layer.input_norm);
        out.post_attention_norm = tensor(w.layer.post_attention_norm);
        out.final_norm          = tensor(w.final_norm);
        // The recipe stores the four row banks in one parent or, in the mixed Q4/Q5 form, in a
        // query/key parent and a gate/value parent.
        const auto* parent = model_.weight(a.query).view.parts.front().parent;
        const bool one_parent = std::ranges::all_of(inputs, [&](const ops::WeightInput& input) {
            return std::ranges::all_of(input.weight.parts,
                                       [&](const auto& part) { return part.parent == parent; });
        });
        if (one_parent) {
            out.projection.complete = ops::prepare_linear_weight(inputs);
        } else {
            out.projection.complete = ops::prepare_attn_input_proj_weights(
                inputs[0], inputs[1], inputs[2], inputs[3]);
        }
        if (model_.config().text.architecture == Architecture::Qwen3_5) {
            out.projection.rows = {linear(a.query), linear(a.key), linear(a.gate), linear(a.value)};
        }
        out.query_norm  = tensor(a.query_norm);
        out.key_norm    = tensor(a.key_norm);
        out.output      = linear(a.output);
        out.ffn         = ffn(w.layer);
        out.output_head = linear(w.output_head_use);
        rotate(out.output_head.weight);
        return out;
    }

    NormParameters norm(const NormWeights& w) const { return {tensor(w.weight), tensor(w.bias)}; }

    std::optional<Tensor> joined_bias(const std::array<WeightId, 3>& ids) const {
        WeightView view;
        std::uint64_t count = 0;
        for (const auto id : ids) {
            const auto& input = model_.weight(id).view;
            count += weight_element_count(input.shape);
            for (const auto& part : input.parts) {
                if (!view.parts.empty() && (view.parts.back().parent != part.parent ||
                                            view.parts.back().end != part.begin)) {
                    return std::nullopt;
                }
                view.parts.push_back(part);
            }
        }
        if (count > std::uint64_t(std::numeric_limits<std::int32_t>::max())) {
            throw std::invalid_argument("Vision bias exceeds Tensor extent");
        }
        view.shape = {count};
        return weight_tensor(view, {static_cast<std::int32_t>(count)});
    }

    VisionParameters vision(const VisionWeights& w) const {
        VisionParameters out;
        out.patch_embedding      = linear(w.patch_embedding);
        out.patch_embedding_bias = tensor(w.patch_embedding_bias);
        out.position_embedding   = tensor(w.position_embedding);
        out.layers.reserve(w.layers.size());
        for (std::size_t i = 0; i < w.layers.size(); ++i) {
            out.layers.push_back(with_context("vision/layers/" + std::to_string(i), [&] {
                const auto& layer = w.layers[i];
                const std::array qkv{model_.input(layer.query), model_.input(layer.key),
                                     model_.input(layer.value)};
                const std::array ids{layer.query_bias, layer.key_bias, layer.value_bias};
                const auto bias = joined_bias(ids);
                if (!bias) {
                    throw std::invalid_argument(
                        "Vision QKV bias: this fixed call requires a contiguous bias bank");
                }
                return VisionBlockParameters{norm(layer.norm1),
                                             norm(layer.norm2),
                                             ops::prepare_linear_weight(qkv),
                                             *bias,
                                             linear(layer.output),
                                             linear(layer.fc1),
                                             linear(layer.fc2),
                                             tensor(layer.output_bias),
                                             tensor(layer.fc1_bias),
                                             tensor(layer.fc2_bias)};
            }));
        }
        out.merger_norm     = norm(w.merger_norm);
        out.merger_fc1      = linear(w.merger_fc1);
        out.merger_fc2      = linear(w.merger_fc2);
        out.merger_fc1_bias = tensor(w.merger_fc1_bias);
        out.merger_fc2_bias = tensor(w.merger_fc2_bias);
        return out;
    }

    DynamicConvParameters convolution(const DynamicConvWeights& w) const {
        return {tensor(w.base_kernel), linear(w.kernel_projection)};
    }

    DraftParameters draft(const DraftWeights& w) const {
        DraftParameters out;
        out.feature_projection = linear(w.feature_projection);
        out.context_norm       = tensor(w.context_norm);
        out.final_norm         = tensor(w.final_norm);
        out.output_head = linear(w.output_head_use);
        rotate(out.output_head.weight);
        out.layers.reserve(w.layers.size());
        for (std::size_t i = 0; i < w.layers.size(); ++i) {
            out.layers.push_back(with_context(
                std::string(model_.options().speculative_component()) + "/layers/" +
                    std::to_string(i),
                [&] {
                    const auto& layer = w.layers[i];
                    const auto& a     = layer.attention;
                    DraftBlockParameters result;
                    result.input_norm          = tensor(layer.input_norm);
                    result.post_attention_norm = tensor(layer.post_attention_norm);
                    result.query_key_value     = ops::prepare_attn_input_proj_weights(
                        model_.input(a.query), model_.input(a.key), model_.input(a.value));
                    result.context_key   = linear(a.context_key);
                    result.context_value = linear(a.context_value);
                    result.query_norm    = tensor(a.query_norm);
                    result.key_norm      = tensor(a.key_norm);
                    result.output        = linear(a.output);
                    result.mlp           = dense(layer.mlp);
                    if (layer.attention_conv) {
                        result.attention_conv = convolution(*layer.attention_conv);
                    }
                    if (layer.mlp_conv) { result.mlp_conv = convolution(*layer.mlp_conv); }
                    return result;
                }));
        }
        if (w.selector) {
            out.selector = SelectorParameters{linear(w.selector->hidden_projection),
                                              tensor(w.selector->predecessor_codebook),
                                              tensor(w.selector->successor_codebook)};
        }
        return out;
    }

    MuseDraftParameters muse_draft(const DraftWeights& w, const DraftConfig& config,
                                   const TextParameters& text) const {
        MuseDraftParameters out;
        auto& d = out.weights;
        const auto weight = [&](WeightId id) {
            return with_context(model_.weight(id).name,
                                [&] { return native_weight(model_.weight(id).view); });
        };
        d.feature_projection = weight(w.feature_projection);
        d.context_norm       = tensor(w.context_norm);
        d.final_norm         = tensor(w.final_norm);
        d.layers.reserve(w.layers.size());
        for (std::size_t i = 0; i < w.layers.size(); ++i) {
            with_context("dflash2/layers/" + std::to_string(i), [&] {
                const auto& layer = w.layers[i];
                const auto& a     = layer.attention;
                muse_glimmer::dflash2::LayerWeights l;
                l.input_norm          = tensor(layer.input_norm);
                l.post_attention_norm = tensor(layer.post_attention_norm);
                l.query_norm          = tensor(a.query_norm);
                l.key_norm            = tensor(a.key_norm);
                l.query               = weight(a.query);
                l.key                 = weight(a.key);
                l.value               = weight(a.value);
                l.output              = weight(a.output);
                l.gate                = weight(layer.mlp.gate);
                l.up                  = weight(layer.mlp.up);
                l.down                = weight(layer.mlp.down);
                l.attention_conv = {tensor(layer.attention_conv->base_kernel),
                                    tensor(layer.attention_conv->kernel_projection)};
                l.mlp_conv       = {tensor(layer.mlp_conv->base_kernel),
                                    tensor(layer.mlp_conv->kernel_projection)};
                d.layers.push_back(std::move(l));
                return 0;
            });
        }
        d.selector_projection  = tensor(w.selector->hidden_projection);
        d.predecessor_codebook = tensor(w.selector->predecessor_codebook);
        d.successor_codebook   = tensor(w.selector->successor_codebook);
        out.target.token_embedding = text.token_embedding;
        out.target.output_head     = text.output_head.weight;
        (void)config;
        return out;
    }

private:
    const Model& model_;
};

} // namespace

Parameters::Parameters(const Model& source) : model(source) {
    const Prepare prepare(model);
    const auto& w        = model.weights();
    text.token_embedding = native_weight(model.weight(w.text.token_embedding).view);
    prepare.rotate(text.token_embedding);
    text.output_head     = prepare.linear(w.text.output_head_use);
    prepare.rotate(text.output_head.weight);
    if (w.text.final_residual) {
        text.final_residual = with_context("text/final_residual", [&] {
            return prepare.gated_residual(*w.text.final_residual);
        });
    } else {
        text.final_norm = prepare.tensor(w.text.final_norm);
    }
    text.muse_layers.reserve(w.text.muse_layers.size());
    for (std::size_t i = 0; i < w.text.muse_layers.size(); ++i) {
        text.muse_layers.push_back(with_context("text/layers/" + std::to_string(i), [&] {
            return prepare.muse_block(w.text.muse_layers[i]);
        }));
    }
    text.layers.reserve(w.text.layers.size());
    for (std::size_t i = 0; i < w.text.layers.size(); ++i) {
        text.layers.push_back(with_context("text/layers/" + std::to_string(i), [&] {
            return prepare.block(w.text.layers[i], static_cast<std::uint32_t>(i));
        }));
    }
    if (w.mtp) {
        mtp = with_context("mtp", [&] { return prepare.mtp(*w.mtp); });
    }
    if (w.vision) {
        vision = with_context("vision", [&] { return prepare.vision(*w.vision); });
    }
    if (w.draft && model.config().draft->muse) {
        muse_draft = with_context("dflash2", [&] {
            auto out = prepare.muse_draft(*w.draft, *model.config().draft, text);
            out.target.public_token_count =
                dimension(model.resources().public_token_count);
            return out;
        });
    } else if (w.draft) {
        draft = with_context(std::string(model.options().speculative_component()),
                             [&] { return prepare.draft(*w.draft); });
    }
    if (w.proposal) {
        proposal =
            ProposalParameters{prepare.linear(w.proposal->head), std::nullopt, w.proposal->rows};
        if (w.proposal->token_ids) { proposal->token_ids = prepare.tensor(*w.proposal->token_ids); }
    }
}

} // namespace ninfer::models::qwen3_5::execution
