// Muse Glimmer DFlash2 drafter: component config validation, ring planning for the K+1 verify
// width, and (with a converted artifact) artifact binding of every drafter parameter.
//
// Host part: always runs. Artifact part: pass <dflash2 artifact.ninfer> as the first argument or
// set NINFER_MUSE_DFLASH2_ARTIFACT; without it only the host part runs (the result is still a
// pass, the missing part is reported).
#include "artifact/binder.h"
#include "artifact/reader.h"
#include "models/muse_glimmer/dflash2/config.h"
#include "models/qwen3_5/muse_geometry.h"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string_view>

namespace {

namespace dflash2 = ninfer::models::muse_glimmer::dflash2;
using ninfer::artifact::Json;
using ninfer::models::muse_glimmer::Dims;

int failures = 0;

void expect(bool condition, std::string_view message) {
    if (condition) { return; }
    ++failures;
    std::cerr << "FAIL: " << message << '\n';
}

template <class Fn>
void rejects(Fn&& fn, std::string_view message) {
    try {
        fn();
    } catch (const std::exception&) { return; }
    ++failures;
    std::cerr << "FAIL (accepted): " << message << '\n';
}

Dims target() {
    Dims d;
    d.layers = 52; d.hidden = 6656; d.intermediate = 19968; d.heads = 32; d.kv_heads = 2;
    d.head_dim = 128; d.vocab = 202048;
    return d;
}

// The component config of the Muse Glimmer 1.5 30B assistant (values from its config.json).
Json drafter_config() {
    // Parsed from text so positive integers are unsigned, as in the artifact's JSON.
    return Json::parse(R"({
      "architectures": ["DFlash2DraftModel"], "model_type": "qwen3",
      "intermediate_size": 19968, "num_hidden_layers": 5, "num_attention_heads": 32,
      "num_key_value_heads": 8, "head_dim": 128, "rms_norm_eps": 1e-5,
      "rope_parameters": {"rope_theta": 500000.0},
      "layer_types": ["sliding_attention","sliding_attention","sliding_attention",
                      "sliding_attention","sliding_attention"],
      "sliding_window": 2048,
      "dflash_config": {"target_layer_ids": [1, 13, 25, 37, 49], "mask_token_id": 201818,
                        "conv_kernel_size": 2, "conv_group_size": 16, "selector_rank": 256,
                        "selector_top_k": 16, "embedding_norm": false}
    })");
}

void config_parsing() {
    const dflash2::Config c = dflash2::parse_config(drafter_config(), target());
    expect(c.hidden == 6656 && c.vocab == 202048 && c.layers == 5 && c.intermediate == 19968,
           "sizes inherited from the target / read from the component");
    expect(c.query_rows() == 4096 && c.kv_rows() == 1024 && c.window == 2048, "attention geometry");
    expect(c.target_layers == std::vector<std::uint32_t>({1, 13, 25, 37, 49}) &&
               c.feature_width() == 33280,
           "taps and fc input width (5 x 6656)");
    expect(c.groups() == 416 && c.conv_rows() == 1664, "dynamic convolution geometry (G=416, 4G=1664)");
    expect(c.mask_token == 201818 && c.selector_rank == 256 && c.selector_top_k == 16 &&
               !c.embedding_norm,
           "mask token, selector, embedding_norm default false");

    Json normed = drafter_config();
    normed["dflash_config"]["embedding_norm"]     = true;
    normed["dflash_config"]["embedding_norm_eps"] = 1e-5;
    const auto n = dflash2::parse_config(normed, target());
    expect(n.embedding_norm && n.embedding_norm_eps == 1e-5F, "embedding_norm with its eps");

    const auto mutate = [](auto&& edit) {
        Json j = drafter_config();
        edit(j);
        (void)dflash2::parse_config(j, target());
    };
    rejects([&] { mutate([](Json& j) { j["architectures"] = Json::array({"Qwen3ForCausalLM"}); }); },
            "wrong architecture");
    rejects([&] { mutate([](Json& j) { j["model_type"] = "llama"; }); }, "wrong model_type");
    rejects([&] { mutate([](Json& j) { j["head_dim"] = Json::parse("64"); }); }, "head_dim 64");
    rejects([&] { mutate([](Json& j) { j["num_attention_heads"] = Json::parse("16"); }); }, "16 heads");
    rejects([&] { mutate([](Json& j) { j["num_key_value_heads"] = Json::parse("4"); }); }, "4 KV heads");
    rejects([&] { mutate([](Json& j) { j["layer_types"][2] = "full_attention"; }); },
            "full-attention drafter layer");
    rejects([&] { mutate([](Json& j) { j["layer_types"].push_back("sliding_attention"); }); },
            "layer_types length differs from the layer count");
    rejects([&] { mutate([](Json& j) { j["sliding_window"] = Json::parse("1000"); }); }, "unregistered window");
    rejects([&] { mutate([](Json& j) { j.erase("rope_parameters"); }); }, "missing rope_parameters");
    rejects([&] { mutate([](Json& j) { j["dflash_config"]["target_layer_ids"] = Json::parse("[1,13,13]"); }); },
            "duplicate tap");
    rejects([&] { mutate([](Json& j) { j["dflash_config"]["target_layer_ids"] = Json::parse("[1,52]"); }); },
            "tap outside the target");
    rejects([&] { mutate([](Json& j) { j["dflash_config"]["target_layer_ids"] = Json::array(); }); },
            "no taps");
    rejects([&] { mutate([](Json& j) { j["dflash_config"]["mask_token_id"] = Json::parse("202048"); }); },
            "mask token outside the vocabulary");
    rejects([&] { mutate([](Json& j) { j["dflash_config"]["conv_kernel_size"] = Json::parse("3"); }); },
            "three convolution taps");
    rejects([&] { mutate([](Json& j) { j["dflash_config"]["selector_rank"] = Json::parse("128"); }); },
            "selector rank 128");
    rejects([&] { mutate([](Json& j) { j["dflash_config"]["selector_top_k"] = Json::parse("8"); }); },
            "selector top-k 8");
    rejects([&] { mutate([](Json& j) { j["dflash_config"]["embedding_norm"] = true; }); },
            "embedding_norm without its eps");
    rejects([&] { mutate([](Json& j) { j["intermediate_size"] = Json::parse("19900"); }); }, "FFN not /256");
    Dims odd = target();
    odd.hidden = 6600;
    rejects([&] { (void)dflash2::parse_config(drafter_config(), odd); }, "target hidden not /256");
}

// The sliding ring of the target must hold the window plus the widest call minus one; a verify
// round of K+1 = 16 columns and a 1024-column prefill chunk are the two widths that matter.
void ring_planning() {
    namespace q = ninfer::models::qwen3_5;
    for (std::uint32_t columns : {1U, 16U, 512U, 1024U, 2048U}) {
        const std::uint32_t r = q::muse_ring_capacity(2048, columns);
        expect(r >= 2048U + columns - 1U && r % 128U == 0 && r < 2048U + columns - 1U + 128U,
               "ring capacity holds window + columns - 1, rounded up to 128");
    }
    // The verify width: every K in 1..15 stays within the capacity of the prefill chunk profile.
    expect(q::muse_ring_capacity(2048, 16) == 2176, "16-column verify ring is 2176 slots");
    expect(q::muse_ring_capacity(2048, 1024) == 3072, "1024-column chunk ring is 3072 slots");
    bool threw = false;
    try { (void)q::muse_ring_capacity(2048, 0); } catch (const std::exception&) { threw = true; }
    expect(threw, "zero-width call is rejected");
}

// Binding against the real artifact: every drafter parameter is declared with its exact stored
// format, the Uses allow A8, and the head gains the dflash2/final_hidden Use.
void artifact_binding(const std::string& path) {
    ninfer::artifact::Reader reader(path);
    const auto& directory = reader.directory();
    const auto& text      = directory.component("text");
    const Dims dims       = ninfer::models::muse_glimmer::parse_dims(text.config);
    const auto& component = directory.component("dflash2");
    const dflash2::Config config = dflash2::parse_config(component.config, dims);
    ninfer::artifact::Binder binder(reader);
    (void)ninfer::models::muse_glimmer::bind_text(binder, dims);
    const dflash2::Parameters p = dflash2::bind_drafter(binder, config);
    expect(p.layers.size() == config.layers && config.layers == 5, "five drafter layers bound");
    std::size_t fq4 = 0;
    const auto count = [&](const ninfer::models::muse_glimmer::Parameter& parameter) {
        if (!parameter.uses.empty()) {
            ++fq4;
            for (const auto& use : parameter.uses) {
                expect(use.second != ninfer::artifact::ActivationPolicy::A16Only,
                       "fq4 projection Use allows A8");
            }
        }
    };
    count(p.feature_projection);
    for (const auto& l : p.layers) {
        for (const auto* q : {&l.query, &l.key, &l.value, &l.context_key, &l.context_value, &l.output,
                              &l.mlp_gate, &l.mlp_up, &l.mlp_down}) {
            count(*q);
        }
    }
    // fc + 5 x (q, k, v, context k, context v, o, gate, up, down) = 46 fq4 logical parameters.
    expect(fq4 == 46, "46 fq4 logical parameters (36 matrices + 10 shared context aliases)");
    expect(p.feature_projection.reference.shape ==
               ninfer::artifact::Shape({dims.hidden, config.feature_width()}),
           "fc shape [hidden, 5 x hidden]");
    expect(p.predecessor_codebook.reference.shape ==
               ninfer::artifact::Shape({dims.vocab, config.selector_rank}),
           "codebook shape [vocab, rank]");
}

} // namespace

int main(int argc, char** argv) {
    try {
        config_parsing();
        ring_planning();
        std::string artifact = argc > 1 ? argv[1] : "";
        if (artifact.empty() && std::getenv("NINFER_MUSE_DFLASH2_ARTIFACT") != nullptr) {
            artifact = std::getenv("NINFER_MUSE_DFLASH2_ARTIFACT");
        }
        if (artifact.empty()) {
            std::cout << "note: artifact binding part skipped (no NINFER_MUSE_DFLASH2_ARTIFACT)\n";
        } else {
            artifact_binding(artifact);
        }
    } catch (const std::exception& error) {
        std::cerr << "exception: " << error.what() << '\n';
        return 1;
    }
    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
