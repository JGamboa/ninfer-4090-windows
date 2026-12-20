// Host-only qualification of the Muse Glimmer model description: registry resolution, config
// parsing and validation, and the memory geometry (sliding rings, global KV profiles, capacity
// on a 24 GB card) computed through the real layout planners and resolve_kv_capacity.
#include "core/layout.h"
#include "models/qwen3_5/config_json.h"
#include "models/qwen3_5/muse_geometry.h"
#include "models/qwen3_5/state/decoder_state.h"
#include "models/qwen3_5/state/state_image.h"
#include "runtime/engine/kv_capacity.h"

#include <cstdint>
#include <cstdio>
#include <iostream>
#include <string_view>

namespace {

using namespace ninfer;
using namespace ninfer::models;
namespace qwen = ninfer::models::qwen3_5;
using artifact::Json;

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

// The text_config of Muse-Glimmer-1.5-30B (values copied from its config.json).
Json muse_config() {
    Json layers = Json::array(), thetas = Json::array();
    for (int i = 0; i < 52; ++i) {
        const bool global = i % 4 == 3;
        layers.push_back(global ? "full_attention" : "sliding_attention");
        thetas.push_back(global ? 0.0 : 500000.0);
    }
    return {{"architectures", {"MuseGlimmerForConditionalGeneration"}},
            {"model_type", "muse_glimmer_text"},
            {"hidden_size", 6656},
            {"vocab_size", 202048},
            {"num_hidden_layers", 52},
            {"max_position_embeddings", 1048576},
            {"tie_word_embeddings", false},
            {"rms_norm_eps", 1e-5},
            {"layer_types", layers},
            {"layer_rope_theta", thetas},
            {"num_attention_heads", 32},
            {"num_key_value_heads", 2},
            {"head_dim", 128},
            {"intermediate_size", 19968},
            {"rope_parameters", {{"rope_theta", 500000.0}, {"rope_type", "default"}}},
            {"sliding_window", 2048},
            {"post_norm_eps", 1e-8},
            {"qk_scale_factor", 3.87},
            {"output_multiplier", 0.19611613513818404},
            {"final_logit_softcapping", 20.0},
            {"hidden_activation", "silu"},
            {"attention_bias", false},
            {"bos_token_id", 200000},
            {"eos_token_id", 200001},
            {"pad_token_id", 200018}};
}

void registry_and_config() {
    expect(resolve_architecture("MuseGlimmerForConditionalGeneration", "muse_glimmer") ==
                   Architecture::MuseGlimmer &&
               resolve_architecture("MuseGlimmerForConditionalGeneration", "muse_glimmer_text") ==
                   Architecture::MuseGlimmer,
           "registry resolves the Muse pair");
    expect(architecture_name(Architecture::MuseGlimmer) == "MuseGlimmerForConditionalGeneration",
           "architecture name");
    rejects([] { (void)resolve_architecture("MuseGlimmerForConditionalGeneration", "qwen3_5_text"); },
            "Muse architecture with a Qwen model_type");
    rejects([] { (void)resolve_architecture("Qwen3_5ForCausalLM", "muse_glimmer"); },
            "Qwen architecture with a Muse model_type");

    const auto t = qwen::parse_text_config(muse_config(), false);
    expect(t.architecture == Architecture::MuseGlimmer && t.muse.has_value(), "architecture");
    expect(t.hidden_size == 6656 && t.vocab_size == 202048 && t.num_hidden_layers == 52, "sizes");
    expect(t.full_attention_layers == 13 && t.sliding_attention_layers == 39 &&
               t.linear_attention_layers == 0 && !t.gdn.has_value(),
           "layer counts: 13 global, 39 sliding, no GDN");
    expect(t.layer_types[3] == qwen::MixerKind::FullAttention &&
               t.layer_types[51] == qwen::MixerKind::FullAttention &&
               t.layer_types[0] == qwen::MixerKind::SlidingAttention &&
               t.layer_types[4] == qwen::MixerKind::SlidingAttention,
           "global layers are 3,7,...,51");
    // compact index = ordinal within its own kind (global: pool layer, sliding: ring layer)
    expect(t.compact_layer_indices[3] == 0 && t.compact_layer_indices[7] == 1 &&
               t.compact_layer_indices[51] == 12 && t.compact_layer_indices[0] == 0 &&
               t.compact_layer_indices[4] == 3 && t.compact_layer_indices[50] == 38,
           "compact layer indices");
    expect(t.attention->num_attention_heads == 32 && t.attention->num_key_value_heads == 2 &&
               t.attention->head_dim == 128 && !t.rope_parameters.has_value(),
           "attention geometry");
    expect(std::get<qwen::DenseConfig>(t.ffn).intermediate_size == 19968, "dense FFN width");
    expect(t.muse->sliding_window == 2048 && t.muse->rope_theta == 500000.0F &&
               t.muse->qk_scale_factor == 3.87F && t.muse->post_norm_eps == 1e-8F &&
               t.rms_norm_eps == 1e-5F && t.muse->output_multiplier == 0.19611613513818404F &&
               t.muse->logit_softcap == 20.0F,
           "Muse constants");
    expect(t.carried_hidden_width() == 6656 && !t.hyper_connection && !t.qsa && !t.ple,
           "no Qwen4 features");

    const auto mutate = [](auto&& edit) {
        Json c = muse_config();
        edit(c);
        (void)qwen::parse_text_config(c, false);
    };
    rejects([&] { mutate([](Json& c) { c["head_dim"] = 64; }); }, "head_dim 64");
    rejects([&] { mutate([](Json& c) { c["num_key_value_heads"] = 4; }); }, "4 KV heads");
    rejects([&] { mutate([](Json& c) { c["tie_word_embeddings"] = true; }); }, "tied embeddings");
    rejects([&] { mutate([](Json& c) { c["layer_types"][2] = "linear_attention"; }); },
            "GDN layer in a Muse model");
    rejects([&] { mutate([](Json& c) { c["layer_rope_theta"][3] = 500000.0; }); },
            "RoPE theta on a global NoPE layer");
    rejects([&] { mutate([](Json& c) { c["layer_rope_theta"][0] = 1.0; }); },
            "layer_rope_theta differing from rope_theta");
    rejects([&] { mutate([](Json& c) { c.erase("post_norm_eps"); }); }, "missing post_norm_eps");
    rejects([&] { mutate([](Json& c) { c["hidden_size"] = 6600; }); }, "hidden not /256");
    rejects([&] { mutate([](Json& c) { c["hidden_activation"] = "gelu"; }); }, "gelu");
    rejects([&] { mutate([](Json& c) { c["unknown_field"] = 1; }); }, "unknown member");
    rejects([&] {
        Json c = muse_config();
        (void)qwen::parse_text_config(c, true);
    }, "MTP requested");
    rejects([&] {
        mutate([](Json& c) {
            for (auto& l : c["layer_types"]) { l = "sliding_attention"; }
            for (auto& v : c["layer_rope_theta"]) { v = 500000.0; }
        });
    }, "no global layer (no paged pool)");
}

// ---- memory geometry --------------------------------------------------------------------------
struct Plan {
    std::size_t fixed_bytes   = 0; // everything but the extra page groups, excluding weights
    std::size_t per_group     = 0;
    std::uint32_t min_groups  = 0;
    std::size_t ring_per_slot = 0;
};

Plan plan_for(const qwen::TextConfig& t, KvCacheStorage storage, std::uint32_t max_context,
              std::uint32_t concurrency, std::uint32_t checkpoint_slots,
              std::uint32_t prefill_chunk) {
    const std::uint32_t logical = 1U + (max_context - 1U) / 64U;
    const auto build            = [&](std::uint32_t groups) {
        LayoutBuilder builder;
        (void)qwen::plan_decoder_state(
            builder, qwen::DecoderStateSpec{.full_attention_layers = t.full_attention_layers,
                                            .capacity              = max_context,
                                            .kv_heads              = 2,
                                            .attention_head_dim    = 128,
                                            .kv_storage = qwen::muse_global_kv_storage(storage),
                                            .kv_table_rows = static_cast<std::int32_t>(concurrency),
                                            .text_physical_page_groups = groups});
        const std::uint32_t ring = qwen::muse_ring_capacity(t.muse->sliding_window, prefill_chunk);
        (void)qwen::plan_state_image_device_pool(
            builder,
            qwen::StateImageSpec{
                .linear  = {.layers = 0, .slot_count = static_cast<std::int32_t>(concurrency +
                                                                                 checkpoint_slots)},
                .hidden  = static_cast<std::int32_t>(t.hidden_size),
                .sliding = qwen::SlidingRingStateSpec{.layers   = t.sliding_attention_layers,
                                                      .capacity = ring,
                                                      .kv_heads = 2,
                                                      .head_dim = 128}});
        return builder.finish(256, "muse persistent");
    };
    Plan p;
    p.min_groups = logical;
    p.fixed_bytes = build(logical);
    p.per_group   = build(logical + 1) - p.fixed_bytes;
    p.ring_per_slot =
        qwen::muse_ring_slot_bytes(t, qwen::muse_ring_capacity(t.muse->sliding_window, prefill_chunk));
    return p;
}

void geometry() {
    const auto t = qwen::parse_text_config(muse_config(), false);
    // Per-token global KV bytes across the 13 global layers: 13312 (BF16) and 4160 (INT4-G32).
    expect(qwen::muse_page_group_bytes(t, KvCacheStorage::MuseBFloat16) == 13312ULL * 64 &&
               qwen::muse_page_group_bytes(t, KvCacheStorage::BFloat16) == 13312ULL * 64 &&
               qwen::muse_page_group_bytes(t, KvCacheStorage::Int4Group32) == 4160ULL * 64,
           "global KV bytes per token (13312 BF16, 4160 INT4)");
    rejects([&] { (void)qwen::muse_page_group_bytes(t, KvCacheStorage::Int8Group64); },
            "unsupported Muse KV storage");
    // Sliding ring: 39 layers x 2 (K,V) x 128 x 2 heads x 2 B = 39936 B per ring position.
    expect(qwen::muse_ring_slot_bytes(t, 2560) == 39936ULL * 2560, "ring bytes per slot");

    // Real layout planners: bytes per additional page group equal the model formula.
    const auto bf16 = plan_for(t, KvCacheStorage::BFloat16, 131072, 1, 1, 512);
    const auto int4 = plan_for(t, KvCacheStorage::Int4Group32, 131072, 1, 1, 512);
    expect(bf16.per_group >= 13312ULL * 64 && bf16.per_group < 13312ULL * 64 + 2048 &&
               int4.per_group >= 4160ULL * 64 && int4.per_group < 4160ULL * 64 + 2048,
           "layout planner page-group bytes match the profile (plus 256B alignment slack)");

    // Capacity on a 24 GB RTX 4090: 24564 MiB total, 14.4 GB of weights (text shards), and a
    // 1.5 GiB allowance for the CUDA context, graphs and the activation workspace of a 512-token
    // chunk (the allowance is an assumption of this test, not a measurement).
    const std::size_t total     = 24564ULL << 20;
    const std::size_t weights   = 14'400'000'000ULL;
    const std::size_t allowance = 3ULL << 29;
    const auto capacity = [&](const Plan& plan, std::uint32_t max_context) {
        const runtime::SequenceCapacityCurve curve{
            .main_page_tokens                     = 64,
            .minimum_main_page_groups             = plan.min_groups,
            .maximum_main_page_groups             = 1U << 22,
            .minimum_device_reservation_bytes     = plan.fixed_bytes,
            .bytes_per_additional_main_page_group = plan.per_group,
        };
        return runtime::resolve_kv_capacity(KvCapacityPolicy::automatic(0), curve,
                                            total - weights - allowance);
    };
    const auto r_bf16 = capacity(bf16, 131072);
    const auto r_int4 = capacity(int4, 131072);
    std::printf("24 GB, 1 lane + 1 checkpoint slot: BF16 KV %u tokens (%.2f GiB), INT4 KV %u tokens "
                "(%.2f GiB); ring %.1f MiB/slot\n",
                r_bf16.resolved_tokens,
                double(r_bf16.resolved_tokens) / 64 * bf16.per_group / (1 << 30), r_int4.resolved_tokens,
                double(r_int4.resolved_tokens) / 64 * int4.per_group / (1 << 30),
                double(int4.ring_per_slot) / (1 << 20));
    expect(r_bf16.resolved_tokens >= 500000, "BF16 global KV: at least 500K tokens fit in 24 GB");
    expect(r_int4.resolved_tokens >= 1000000, "INT4 global KV: the 1M-token model limit fits");
    expect(double(r_int4.resolved_tokens) / r_bf16.resolved_tokens > 3.0 &&
               double(r_int4.resolved_tokens) / r_bf16.resolved_tokens < 3.3,
           "INT4 holds about 3.2x the tokens of BF16");

    // 8 lanes and 4 checkpoint slots: the rings are a fixed cost of (8+4) * ring_per_slot.
    const auto wide = plan_for(t, KvCacheStorage::Int4Group32, 131072, 8, 4, 512);
    expect(wide.fixed_bytes > int4.fixed_bytes &&
               wide.fixed_bytes - int4.fixed_bytes >= 10 * int4.ring_per_slot,
           "ring state scales with lanes + checkpoint slots");
    const auto r_wide = capacity(wide, 131072);
    std::printf("24 GB, 8 lanes + 4 checkpoint slots, INT4: %u tokens\n", r_wide.resolved_tokens);
    expect(r_wide.resolved_tokens >= 1000000, "INT4 with 8 lanes still holds 1M tokens");
}

} // namespace

int main() {
    try {
        registry_and_config();
        geometry();
    } catch (const std::exception& error) {
        std::cerr << "exception: " << error.what() << '\n';
        return 1;
    }
    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
