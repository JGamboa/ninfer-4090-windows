#include "models/qwen3_5/execution/attention.h"
#include "models/qwen3_5/execution/ffn.h"
#include "models/qwen3_5/execution/gdn.h"
#include "models/qwen3_5/execution/hyper_workspace.h"
#include "models/qwen3_5/execution/mtp.h"
#include "models/qwen3_5/execution/text.h"
#include "models/qwen3_5/program/planning/graph_profiles.h"
#include "models/muse_glimmer/dflash2/drafter.h"
#include "models/qwen3_5/muse_geometry.h"
#include "models/qwen3_5/program/internal.h"
#include "models/qwen3_5/program/planning/startup.h"
#include "models/qwen3_5/program/speculative/ngram_policy.h"
#include "models/qwen3_5/execution/vision.h"
#include "models/qwen3_5/execution/workspace.h"
#include "core/device.h"
#include "ninfer/ops/gated_delta_net.h"
#include "ninfer/ops/candidate_selector.h"
#include "ninfer/ops/context_kv_materialize.h"
#include "ninfer/ops/dynamic_grouped_conv.h"
#include "ninfer/ops/linear_topk.h"
#include "ninfer/ops/gdn_gating_proj.h"
#include "ninfer/ops/gdn_input_proj.h"
#include "ninfer/ops/linear_add.h"
#include "ninfer/ops/linear_swiglu.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/sliding_window_attention.h"
#include "ninfer/ops/softmax_attention.h"
#include "ninfer/ops/speculative_round.h"
#include <algorithm>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::models::qwen3_5::detail {
namespace {

using execution::dimension;
namespace workspace = execution::workspace;

constexpr std::size_t kMiB        = 1024ULL * 1024ULL;
constexpr std::size_t kArenaAlign = 256ULL;

enum class GdnWorkspacePath : std::uint8_t {
    Prefill,
    Snapshot,
    ReplayRecord,
};

std::size_t checked_add(std::size_t a, std::size_t b, const char* label) {
    if (b > std::numeric_limits<std::size_t>::max() - a) { throw std::overflow_error(label); }
    return a + b;
}

std::size_t checked_mul(std::size_t a, std::size_t b, const char* label) {
    if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b) {
        throw std::overflow_error(label);
    }
    return a * b;
}

std::int32_t checked_i32(std::uint64_t value, const char* label) {
    if (value == 0 ||
        value > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error(label);
    }
    return static_cast<std::int32_t>(value);
}

std::uint32_t page_count(std::uint32_t capacity) {
    if (capacity == 0) { throw std::invalid_argument("Paged KV capacity must be positive"); }
    return 1U + (capacity - 1U) / static_cast<std::uint32_t>(kPagedKVPageSize);
}

template <class ProfileAllowance>
std::size_t graph_topology_allowance(const std::vector<GraphExecutionProfile>& profiles,
                                     ProfileAllowance&& profile_allowance, const char* label) {
    std::vector<std::pair<std::uint32_t, std::size_t>> classes;
    for (const GraphExecutionProfile profile : profiles) {
        const std::size_t allowance = profile_allowance(profile);
        const auto existing = std::find_if(classes.begin(), classes.end(), [&](const auto& entry) {
            return entry.first == profile.topology_class;
        });
        if (existing == classes.end()) {
            classes.emplace_back(profile.topology_class, allowance);
        } else {
            existing->second = std::max(existing->second, allowance);
        }
    }

    std::size_t total = 0;
    for (const auto& [topology_class, allowance] : classes) {
        (void)topology_class;
        total = checked_add(total, allowance, label);
    }
    return total;
}

TensorLayout add_tensor(LayoutBuilder& builder, DType dtype,
                        std::initializer_list<std::int32_t> shape, const char* label) {
    return builder.add_tensor(dtype, shape, kArenaAlign, label);
}

PersistentLayout persistent_layout(const SequencePlanImpl& plan) {
    const auto& parameters = *plan.parameters;
    const auto& config     = parameters.model.config().text;

    if (!plan.context_cache.device_state_slots) {
        throw std::logic_error("Qwen3.5 context cache options are not normalized");
    }
    const std::int32_t state_image_slots = checked_i32(
        static_cast<std::uint64_t>(plan.max_concurrency) + *plan.context_cache.device_state_slots,
        "Qwen3.5 StateImage slot count exceeds int32");
    const auto effective_prefill_chunk =
        static_cast<std::int32_t>(std::min(plan.prefill_chunk, plan.capacity));
    const std::uint32_t logical_pages  = page_count(plan.capacity);
    const std::uint32_t physical_pages = plan.main_page_groups;
    const std::uint64_t mtp_extra_pages =
        plan.features.mtp()
            ? static_cast<std::uint64_t>(plan.max_concurrency) *
                  ((static_cast<std::uint64_t>(plan.draft_window - 1U) + kPagedKVPageSize - 1U) /
                   static_cast<std::uint32_t>(kPagedKVPageSize))
            : 0ULL;
    const std::uint32_t mtp_physical_pages = static_cast<std::uint32_t>(
        checked_i32(static_cast<std::uint64_t>(physical_pages) + mtp_extra_pages,
                    "MTP Paged KV physical pages exceed int32"));
    LayoutBuilder builder;
    LayoutBuilder host_builder;
    PersistentLayout out;
    const bool muse = config.muse.has_value();
    out.decoder = qwen3_5::plan_decoder_state(
        builder, qwen3_5::DecoderStateSpec{
                     .full_attention_layers     = config.full_attention_layers,
                     .mtp_layers                = 1,
                     .capacity                  = plan.capacity,
                     .kv_heads                  = dimension(config.attention->num_key_value_heads),
                     .attention_head_dim        = dimension(config.attention->head_dim),
                     .kv_storage                = muse ? qwen3_5::muse_global_kv_storage(plan.kv_storage)
                                                       : plan.kv_storage,
                     .enable_mtp                = plan.features.mtp(),
                     .kv_table_rows             = static_cast<std::int32_t>(plan.max_concurrency),
                     .text_physical_page_groups = physical_pages,
                     .mtp_physical_page_groups  = mtp_physical_pages,
                     .index_head_dim = config.qsa ? dimension(config.qsa->index_head_dim) : 0,
                     .index_compress_ratio =
                         config.qsa ? dimension(config.qsa->compress_ratio) : 4,
                     .text_kv_host_resident = plan.kv_host,
                     .host_builder          = plan.kv_host ? &host_builder : nullptr,
                     .global_attention      = plan.global_attention,
                 });
    qwen3_5::StateImageSpec state_image_spec{
        .linear =
            {
                .layers        = config.linear_attention_layers,
                .conv_channels = (config.gdn ? dimension(config.gdn->conv_channels()) : 0),
                .conv_width  = (config.gdn ? dimension(config.gdn->linear_conv_kernel_dim - 1) : 0),
                .value_heads = (config.gdn ? dimension(config.gdn->linear_num_value_heads) : 0),
                .value_head_dim = (config.gdn ? dimension(config.gdn->linear_value_head_dim) : 0),
                .key_head_dim   = (config.gdn ? dimension(config.gdn->linear_key_head_dim) : 0),
                .slot_count     = state_image_slots,
                .conv_dtype     = DType::BF16,
            },
        .hidden = dimension(config.carried_hidden_width()),
        .ple    = qwen3_5::qwen4_ple_state_spec(config),
    };
    {
        const auto* draft =
            parameters.model.config().draft ? &*parameters.model.config().draft : nullptr;
        if (plan.features.masked_draft()) {
            state_image_spec.dflash_local = qwen3_5::DFlashLocalStateSpec{
                .layers   = draft->local_layer_count(),
                .capacity = draft->sliding_window.value_or(0),
                .kv_heads = dimension(draft->attention.num_key_value_heads),
                .head_dim = dimension(draft->attention.head_dim),
            };
        }
    }
    if (muse) {
        // Sliding layers keep a BF16 ring per StateImage slot, wide enough for the widest call
        // (a Prefill chunk or one decode column per lane).
        state_image_spec.sliding = qwen3_5::SlidingRingStateSpec{
            .layers   = config.sliding_attention_layers,
            .capacity = qwen3_5::muse_ring_capacity(
                config.muse->sliding_window,
                std::max(static_cast<std::uint32_t>(std::max(effective_prefill_chunk, 1)),
                         plan.speculative_backend == SpeculativeBackend::None
                             ? 1U
                             : plan.draft_window + 1U)),
            .kv_heads = dimension(config.attention->num_key_value_heads),
            .head_dim = dimension(config.attention->head_dim),
        };
    }
    out.state_images = qwen3_5::plan_state_image_device_pool(builder, state_image_spec);
    // Muse Glimmer has no recurrent layers: nothing to record or fold.
    if (plan.speculative_backend != SpeculativeBackend::None && !muse) {
        out.replay_records = plan_gdn_replay_records(
            builder,
            GdnReplayRecordSpec{
                .layers          = dimension(config.linear_attention_layers),
                .record_capacity = static_cast<std::int32_t>(plan.max_concurrency),
                // MTP records its widest verify round (V+1); DFlash verifies K+1.
                .width = static_cast<std::int32_t>(
                    (plan.speculative_backend == SpeculativeBackend::Mtp ? plan.verify_window
                                                                         : plan.draft_window) +
                    1U),
                .conv_channels   = (config.gdn ? dimension(config.gdn->conv_channels()) : 0),
                .qk_heads        = (config.gdn ? dimension(config.gdn->linear_num_key_heads) : 0),
                .value_heads     = (config.gdn ? dimension(config.gdn->linear_num_value_heads) : 0),
                .key_dim         = (config.gdn ? dimension(config.gdn->linear_key_head_dim) : 0),
                .value_dim       = (config.gdn ? dimension(config.gdn->linear_value_head_dim) : 0),
            });
    }
    {
        const auto* draft =
            parameters.model.config().draft ? &*parameters.model.config().draft : nullptr;
        if (plan.features.masked_draft()) {
            DFlashPersistentLayout& dflash = out.dflash.emplace();
            if (draft->full_layer_count() != 0) {
                const PagedKVStorageLayout full_storage = paged_kv_storage_layout(
                    KvCacheStorage::BFloat16, dimension(draft->attention.head_dim));
                KVPageGeometry full_geometry{
                    .page_tokens        = kPagedKVPageSize,
                    .device_plane_order = PagedKVPlaneOrder::HeadMajor,
                    .planes =
                        {
                            {full_storage.key.data_dtype, full_storage.key.data_leading_extent,
                             dimension(draft->attention.num_key_value_heads), 256},
                            {full_storage.value.data_dtype, full_storage.value.data_leading_extent,
                             dimension(draft->attention.num_key_value_heads), 256},
                        },
                };
                const auto planes = full_geometry.planes;
                for (std::uint32_t layer = 1; layer < draft->full_layer_count(); ++layer) {
                    full_geometry.planes.insert(full_geometry.planes.end(), planes.begin(),
                                                planes.end());
                }
                dflash.full = qwen3_5::PagedKVCacheLayout{
                    .pages = plan_device_kv_page_pool(
                        builder, DeviceKVPagePoolSpec{.page_group_count = physical_pages,
                                                      .geometry = std::move(full_geometry)}),
                    .execution_tables = plan_kv_execution_tables(
                        builder,
                        KVExecutionTableSpec{
                            .logical_page_capacity = logical_pages,
                            .table_rows = static_cast<std::int32_t>(plan.max_concurrency),
                        }),
                    .layers        = draft->full_layer_count(),
                    .max_context   = plan.capacity,
                    .kv_heads      = dimension(draft->attention.num_key_value_heads),
                    .layer_storage = full_storage,
                };
            }
            dflash.prefill_features = add_tensor(
                builder, DType::BF16,
                {dimension(config.hidden_size * std::uint64_t(draft->target_layer_ids.size())),
                 effective_prefill_chunk},
                "DFlash prefill target features");
            dflash.prefill_positions = add_tensor(builder, DType::I32, {effective_prefill_chunk},
                                                  "DFlash prefill target positions");
            dflash.pending_features  = add_tensor(
                builder, DType::BF16,
                {dimension(config.hidden_size * std::uint64_t(draft->target_layer_ids.size())),
                  static_cast<std::int32_t>(plan.draft_window + 1U),
                  static_cast<std::int32_t>(plan.max_concurrency)},
                "DFlash pending target features");
        }
    }

    out.round = qwen3_5::begin_round_state_layout(
        builder, qwen3_5::RoundStateSpec{.hidden         = dimension(config.carried_hidden_width()),
                                         .output_rows    = dimension(config.vocab_size),
                                         .batch_capacity = plan.max_concurrency,
                                         .draft_window   = plan.draft_window,
                                         .verify_window  = plan.speculative_backend ==
                                                                  SpeculativeBackend::Mtp
                                                               ? plan.verify_window
                                                               : 0U,
                                         .backend        = plan.speculative_backend,
                                         .causal_scoring = plan.causal_scoring,
                                         .ple_rows       = config.ple.has_value()});
    // The latest chunk's hidden: the carried hidden (Qwen4: the S*H pre-mixer streams) of a
    // generation Program; the output-head input of a scoring Program, which carries nothing.
    out.prefill_hidden = add_tensor(
        builder, DType::BF16,
        {dimension(plan.causal_scoring ? config.hidden_size : config.carried_hidden_width()),
         effective_prefill_chunk},
        "step prefill hidden");
    if (config.hyper_connection) {
        // Streams of the latest Prefill chunk and the stream-broadcast ones; the broadcast width is
        // a whole chunk or one decode round over all lanes, whichever is larger.
        const std::uint32_t round_columns =
            plan.max_concurrency *
            (plan.speculative_backend == SpeculativeBackend::None ? 1U : plan.draft_window + 1U);
        const std::uint32_t record_columns = plan.speculative_backend == SpeculativeBackend::Mtp
                                                 ? plan.max_concurrency * (plan.verify_window + 1U)
                                                 : 0U;
        qwen3_5::Qwen4HotCacheSpec hot;
        if (plan.kv_host && plan.kv_host_cache_blocks != 0) {
            // One call lists at most (budget blocks + the tail block) per column, and never more
            // distinct blocks than the pool holds.
            const std::uint64_t pool_blocks = static_cast<std::uint64_t>(physical_pages) * 16U;
            const std::uint64_t columns = std::max<std::uint64_t>(
                {static_cast<std::uint64_t>(effective_prefill_chunk), round_columns, record_columns});
            const std::uint64_t per_column = config.qsa->budget / config.qsa->compress_ratio + 1U;
            hot.slots = static_cast<std::uint32_t>(
                std::min<std::uint64_t>(plan.kv_host_cache_blocks, pool_blocks));
            hot.stage_slots = static_cast<std::uint32_t>(
                std::min<std::uint64_t>(plan.kv_host_stage_blocks, pool_blocks));
            hot.layers         = config.full_attention_layers;
            hot.kv_heads       = dimension(config.attention->num_key_value_heads);
            hot.physical_pages = physical_pages;
            hot.miss_capacity  = static_cast<std::uint32_t>(
                std::min<std::uint64_t>(columns * per_column, pool_blocks));
        }
        out.qwen4 = qwen3_5::plan_qwen4_state(
            builder, config, static_cast<std::uint32_t>(effective_prefill_chunk),
            std::max(static_cast<std::uint32_t>(effective_prefill_chunk), round_columns),
            record_columns, hot);
    }
    if (!plan.causal_scoring && execution::dense_read_ahead_columns(parameters) > 0) {
        out.read_ahead_state =
            add_tensor(builder, DType::I32, {ops::kWeightReadAheadStateWords},
                       "weight read-ahead state");
    }
    if (plan.causal_scoring) {
        out.score_hidden =
            add_tensor(builder, DType::BF16,
                       {dimension(config.hidden_size), static_cast<std::int32_t>(kCausalScoreTile)},
                       "causal score hidden staging");
    }
    qwen3_5::complete_round_state_layout(builder, out.round);
    if (!plan.causal_scoring) {
        out.token_counts        = add_tensor(builder, DType::I32,
                                             {dimension(parameters.model.resources().public_token_count),
                                              static_cast<std::int32_t>(plan.max_concurrency)},
                                             "sampling token counts");
        const auto config_words = static_cast<std::int32_t>(
            (sizeof(ops::SamplingConfig) + sizeof(std::int32_t) - 1) / sizeof(std::int32_t));
        out.sampling_config = add_tensor(
            builder, DType::I32, {config_words, static_cast<std::int32_t>(plan.max_concurrency)},
            "sampling config");
    }
    out.bytes = builder.finish(kArenaAlign, "persistent layout");
    out.kv_payload_bytes =
        out.decoder.kv_payload_bytes() + (out.dflash ? out.dflash->kv_payload_bytes() : 0);
    if (plan.kv_host) { out.host_kv_bytes = host_builder.finish(kArenaAlign, "host KV layout"); }
    return out;
}

WorkspacePlan build_workspace_plan(const SequencePlanImpl& plan) {
    const auto& parameters = *plan.parameters;
    const auto& config     = parameters.model.config().text;

    const std::uint32_t chunk_u32 = std::min(plan.prefill_chunk, plan.capacity);
    if (chunk_u32 == 0 ||
        chunk_u32 > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()) ||
        plan.draft_window >= static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("sequence workspace dimensions are invalid");
    }
    const auto chunk  = static_cast<std::int32_t>(chunk_u32);
    const auto drafts = static_cast<std::int32_t>(plan.draft_window);
    const auto verify = drafts + 1;
    // MTP verifies up to V drafts per round (the MTP proposal plus host drafts); its proposal
    // and prefill keep the MTP depth K (drafts).
    const auto mtp_verify_drafts = static_cast<std::int32_t>(plan.verify_window);
    const auto mtp_verify        = mtp_verify_drafts + 1;
    const ops::CausalAttentionExecutionEnvelope text_envelope{1, plan.capacity};

    const auto matrix  = [](WorkspaceLayoutBuilder& layout, DType dtype, std::int32_t rows,
                           std::int32_t tokens) { (void)layout.alloc(dtype, {rows, tokens}); };
    const auto scratch = [](WorkspaceLayoutBuilder& layout, std::size_t bytes) {
        if (bytes == 0) { return; }
        auto scope = layout.scope();
        (void)layout.alloc_bytes(bytes);
    };
    const auto finish = [](const WorkspaceLayoutBuilder& layout) { return layout.peak_bytes(1); };

    const auto text_common_root = [&](WorkspaceLayoutBuilder& layout, std::int32_t tokens) {
        (void)workspace::text_prefill_roots(layout, config, tokens, plan.features.vision ? 3 : 0,
                                            plan.features.vision ? tokens : 0);
    };
    const auto linear_scratch = [&](WorkspaceLayoutBuilder& layout,
                                    const execution::LinearParameters& p, int first, int last) {
        scratch(layout, ops::linear_workspace_capacity_bytes(p.weight.qtype, p.weight.n, p.weight.k,
                                                             p.policy, first, last));
    };
    const auto add_scratch = [&](WorkspaceLayoutBuilder& layout,
                                 const execution::LinearParameters& p, int first, int last) {
        scratch(layout, ops::linear_add_workspace_capacity_bytes(
                            p.weight.qtype, p.weight.n, p.weight.k, p.policy, first, last));
    };
    const auto target_body = [&](WorkspaceLayoutBuilder& layout, std::int32_t first,
                                 std::int32_t last, TextPhase phase, GdnWorkspacePath path,
                                 std::int32_t batch_size, std::int32_t min_width,
                                 std::int32_t max_width,
                                 ops::CausalAttentionExecutionEnvelope envelope) {
        if (config.hyper_connection) {
            // Qwen4: execution/hyper_workspace.h walks each block's allocations (PLE stage, mixer
            // and MoE branches) above the roots the caller keeps live: the Prefill roots, or the
            // decode streams.
            execution::HyperWorkspaceQuery query;
            query.first     = first;
            query.last      = last;
            query.batch     = batch_size;
            query.min_width = min_width;
            query.max_width = max_width;
            query.gdn_path = path == GdnWorkspacePath::Snapshot
                                 ? execution::HyperGdnPath::Snapshot
                                 : (path == GdnWorkspacePath::ReplayRecord
                                        ? execution::HyperGdnPath::Record
                                        : execution::HyperGdnPath::Prefill);
            query.kv_storage = plan.kv_storage;
            query.envelope   = envelope;
            for (std::size_t index = 0; index < parameters.text.layers.size(); ++index) {
                auto stage = layout.scope();
                scratch(layout, execution::hyper_layer_workspace_bytes(parameters, index, query));
            }
            {
                auto stage = layout.scope();
                scratch(layout, execution::hyper_final_workspace_bytes(parameters, first, last));
                if (!plan.causal_scoring) {
                    linear_scratch(layout, parameters.text.output_head, first, last);
                }
            }
            return;
        }
        if (config.muse) {
            // Muse: the gathered embedding rows, one layer's scratch (the wider layer kind), then
            // the normalized hidden of the chunk with the output head's scratch.
            {
                auto stage = layout.scope();
                matrix(layout, DType::BF16, dimension(config.hidden_size), last);
            }
            {
                auto stage = layout.scope();
                scratch(layout, execution::muse_text_workspace_bytes(
                                    config, max_width, batch_size, envelope.max_visible_keys,
                                    plan.global_attention));
            }
            {
                auto stage = layout.scope();
                matrix(layout, DType::BF16, dimension(config.hidden_size), last);
                if (!plan.causal_scoring) {
                    linear_scratch(layout, parameters.text.output_head, first, last);
                }
            }
            return;
        }
        for (const auto& block : parameters.text.layers) {
            {
                auto stage = layout.scope();
                if (const auto* attention =
                        std::get_if<execution::AttentionParameters>(&block.mixer)) {
                    (void)workspace::text_attention_projection(layout, config, last);
                    scratch(layout, execution::attention_projection_workspace_bytes(*attention,
                                                                                    first, last));
                    (void)workspace::text_attention_results(layout, config, last);
                    scratch(layout,
                            ops::causal_softmax_attention_workspace_capacity_bytes(
                                {dimension(config.attention->head_dim),
                                 dimension(config.attention->num_attention_heads),
                                 dimension(config.attention->num_key_value_heads)},
                                plan.kv_storage, envelope, batch_size, min_width, max_width));
                    add_scratch(layout, attention->output, first, last);
                } else {
                    const auto& gdn = std::get<execution::GdnParameters>(block.mixer);
                    (void)workspace::gdn_control(layout, config, last);
                    scratch(layout, ops::gdn_norm_gating_proj_workspace_capacity_bytes(
                                        dimension(config.gdn->linear_num_value_heads),
                                        dimension(config.hidden_size), first, last));
                    (void)workspace::gdn_projection(layout, config, last);
                    if (path == GdnWorkspacePath::Snapshot) {
                        scratch(layout, execution::gdn_snapshot_workspace_bytes(
                                            gdn, *config.gdn, batch_size, min_width, max_width));
                    } else if (path == GdnWorkspacePath::ReplayRecord) {
                        scratch(layout, execution::gdn_record_workspace_bytes(
                                            gdn, *config.gdn, batch_size, min_width, max_width));
                    } else {
                        (void)workspace::gdn_prefill_conv(layout, config, last);
                        scratch(layout,
                                execution::gdn_projection_workspace_bytes(gdn, first, last));
                    }
                    (void)workspace::gdn_recurrent_output(layout, config, last);
                    if (path == GdnWorkspacePath::Prefill) {
                        scratch(layout, ops::gated_delta_net_workspace_capacity_bytes(
                                            dimension(config.gdn->linear_num_key_heads),
                                            dimension(config.gdn->linear_num_value_heads), true,
                                            first, last));
                    }
                    (void)workspace::gdn_normalized_output(layout, config, last);
                    add_scratch(layout, gdn.output, first, last);
                }
            }
            auto stage = layout.scope();
            if (!execution::ffn_fuses_rmsnorm(block.ffn)) {
                (void)workspace::post_mixer_hidden(layout, config, last);
            }
            scratch(layout, execution::ffn_workspace_bytes(block.ffn, first, last));
        }
        if (!plan.causal_scoring) {
            linear_scratch(layout, parameters.text.output_head, first, last);
        }
    };
    const auto mtp_post_mixer = [&](WorkspaceLayoutBuilder& layout, int first, int last) {
        linear_scratch(layout, parameters.mtp->output, first, last);
        scratch(layout, execution::ffn_workspace_bytes(parameters.mtp->ffn, first, last, true));
    };
    // Qwen4 draft: the stem, the one hyper block and the final stream mixer replace the Qwen3.5
    // MTP layer walks below.
    const auto hyper_mtp_core = [&](WorkspaceLayoutBuilder& layout, std::int32_t tokens,
                                    std::int32_t batch, std::int32_t width,
                                    ops::CausalAttentionExecutionEnvelope envelope,
                                    bool preembedded) {
        auto core = layout.scope();
        scratch(layout, execution::hyper_mtp_stem_workspace_bytes(parameters, 1, tokens,
                                                                  !preembedded));
        execution::HyperWorkspaceQuery query;
        query.first      = 1;
        query.last       = tokens;
        query.batch      = batch;
        query.min_width  = batch == 1 ? 1 : width;
        query.max_width  = width;
        query.kv_storage = plan.kv_storage;
        query.envelope   = envelope;
        scratch(layout, execution::hyper_mtp_block_workspace_bytes(parameters, query));
    };
    const auto proposal_scratch = [&](WorkspaceLayoutBuilder& layout, std::int32_t columns) {
        if (config.hyper_connection) {
            scratch(layout, execution::hyper_mtp_final_workspace_bytes(parameters, columns, columns));
            auto head = layout.scope();
            matrix(layout, DType::BF16, dimension(config.hidden_size), columns);
            linear_scratch(layout, parameters.mtp->output_head, columns, columns);
            return;
        }
        if (plan.proposal_head == ProposalHead::Optimized) {
            matrix(layout, DType::BF16, dimension(parameters.proposal->rows), columns);
            linear_scratch(layout, parameters.proposal->head, columns, columns);
        } else {
            linear_scratch(layout, parameters.mtp->output_head, columns, columns);
        }
    };
    const auto mtp_stem = [&](WorkspaceLayoutBuilder& layout, std::int32_t tokens,
                              bool preembedded) {
        (void)workspace::mtp_stem(layout, config, tokens, !preembedded);
        linear_scratch(layout, parameters.mtp->input_projection, 1, tokens);
    };
    const auto mtp_full_core = [&](WorkspaceLayoutBuilder& layout, std::int32_t tokens,
                                   ops::CausalAttentionExecutionEnvelope envelope) {
        if (config.hyper_connection) {
            hyper_mtp_core(layout, tokens, 1, tokens, envelope, false);
            return;
        }
        auto core = layout.scope();
        mtp_stem(layout, tokens, false);
        (void)workspace::mtp_attention_projection(layout, config, tokens);
        scratch(layout, execution::mtp_projection_workspace_bytes(parameters.mtp->projection,
                                                                  tokens, tokens));
        (void)workspace::mtp_attention_results(layout, config, tokens);
        scratch(layout, ops::causal_softmax_attention_workspace_capacity_bytes(
                            {dimension(config.attention->head_dim),
                             dimension(config.attention->num_attention_heads),
                             dimension(config.attention->num_key_value_heads)},
                            plan.kv_storage, envelope, 1, tokens, tokens));
        (void)workspace::mtp_post_attention(layout, config, tokens);
        mtp_post_mixer(layout, tokens, tokens);
    };
    const auto mtp_full_call = [&](WorkspaceLayoutBuilder& layout, std::int32_t tokens,
                                   ops::CausalAttentionExecutionEnvelope envelope,
                                   bool build_proposal) {
        auto call = layout.scope();
        matrix(layout, DType::I32, 1, tokens);
        mtp_full_core(layout, tokens, envelope);
        if (build_proposal) {
            auto proposal = layout.scope();
            proposal_scratch(layout, 1);
        }
    };
    const auto mtp_prefill_chunk = [&](WorkspaceLayoutBuilder& layout, std::int32_t first,
                                       std::int32_t last, bool preembedded) {
        auto call = layout.scope();
        if (config.hyper_connection) {
            matrix(layout, DType::BF16, dimension(config.residual_width()), last);
            hyper_mtp_core(layout, last, 1, last, text_envelope, preembedded);
            proposal_scratch(layout, 1);
            return;
        }
        matrix(layout, DType::BF16, dimension(config.hidden_size), 1);
        matrix(layout, DType::BF16, dimension(config.hidden_size), 1);
        {
            auto bulk = layout.scope();
            mtp_stem(layout, last, preembedded);
            matrix(layout, DType::BF16, dimension(config.attention->key_width()), last);
            matrix(layout, DType::BF16, dimension(config.attention->key_width()), last);
            scratch(layout, execution::mtp_kv_workspace_bytes(parameters.mtp->projection,
                                                              *config.attention, first, last));
            matrix(layout, DType::BF16, dimension(config.attention->key_width()), last);
        }
        matrix(layout, DType::BF16, dimension(config.attention->query_width()), 1);
        matrix(layout, DType::BF16, dimension(config.attention->query_width()), 1);
        scratch(layout, execution::mtp_query_gate_workspace_bytes(parameters.mtp->projection,
                                                                  *config.attention, 1, 1));
        matrix(layout, DType::BF16, dimension(config.attention->query_width()), 1);
        matrix(layout, DType::I32, 3, 1);
        matrix(layout, DType::BF16, dimension(config.attention->query_width()), 1);
        scratch(layout, ops::causal_softmax_attention_workspace_capacity_bytes(
                            {dimension(config.attention->head_dim),
                             dimension(config.attention->num_attention_heads),
                             dimension(config.attention->num_key_value_heads)},
                            plan.kv_storage, text_envelope, 1, 1, 1));
        matrix(layout, DType::BF16, dimension(config.hidden_size), 1);
        matrix(layout, DType::BF16, dimension(config.hidden_size), 1);
        mtp_post_mixer(layout, 1, 1);
        proposal_scratch(layout, 1);
    };

    WorkspacePlan out;
    WorkspaceLayoutBuilder text_prefill;
    text_common_root(text_prefill, chunk);
    target_body(text_prefill, 1, chunk, qwen3_5::TextPhase::Prefill, GdnWorkspacePath::Prefill, 1,
                1, chunk, text_envelope);
    if (!plan.causal_scoring) {
        scratch(text_prefill,
                ops::sampling_workspace_capacity_bytes(
                    dimension(parameters.model.resources().public_token_count), 1, 1));
    }
    out.text_prefill = finish(text_prefill);

    if (plan.causal_scoring) {
        WorkspaceLayoutBuilder causal_score;
        matrix(causal_score, DType::BF16, dimension(config.vocab_size),
               static_cast<std::int32_t>(kCausalScoreTile));
        matrix(causal_score, DType::I32, 1, static_cast<std::int32_t>(kCausalScoreTile));
        matrix(causal_score, DType::FP32, 1, static_cast<std::int32_t>(kCausalScoreTile));
        linear_scratch(causal_score, parameters.text.output_head, 1, kCausalScoreTile);
        out.causal_score = finish(causal_score);
    }

    if (!plan.causal_scoring) {
        for (std::int32_t batch = 1; batch <= static_cast<std::int32_t>(plan.max_concurrency);
             ++batch) {
            WorkspaceLayoutBuilder ordinary;
            if (config.hyper_connection) {
                (void)workspace::hyper_decode_roots(ordinary, config, batch);
            } else {
                matrix(ordinary, DType::BF16, dimension(config.hidden_size), batch);
            }
            target_body(ordinary, batch, batch, qwen3_5::TextPhase::Verify,
                        GdnWorkspacePath::Snapshot, batch, 1, 1, text_envelope);
            scratch(ordinary,
                    ops::sampling_workspace_capacity_bytes(
                        dimension(parameters.model.resources().public_token_count), batch, batch));
            out.ordinary_round = std::max(out.ordinary_round, finish(ordinary));
        }
    }

    if (plan.features.mtp()) {
        WorkspaceLayoutBuilder mtp_prefill;
        text_common_root(mtp_prefill, chunk);
        target_body(mtp_prefill, 1, chunk, qwen3_5::TextPhase::Prefill, GdnWorkspacePath::Prefill,
                    1, 1, chunk, text_envelope);
        matrix(mtp_prefill, DType::I32, 1, chunk);
        if (plan.features.vision) {
            matrix(mtp_prefill, DType::BF16, dimension(config.hidden_size), chunk);
            (void)workspace::visual_scatter_indices(mtp_prefill, chunk);
        }
        mtp_prefill_chunk(mtp_prefill, 1, chunk, plan.features.vision);
        for (std::int32_t i = 1; i < drafts; ++i) {
            matrix(mtp_prefill, DType::BF16, dimension(config.hidden_size), 1);
            mtp_full_call(mtp_prefill, 1, text_envelope, true);
        }
        out.mtp_prefill = finish(mtp_prefill);

        WorkspaceLayoutBuilder mtp_batch;
        mtp_full_call(mtp_batch, mtp_verify, text_envelope, false);
        WorkspaceLayoutBuilder mtp_ar;
        mtp_full_call(mtp_ar, 1, text_envelope, true);
        WorkspaceLayoutBuilder mtp_align;
        mtp_full_call(mtp_align, 1, text_envelope, false);
        WorkspaceLayoutBuilder mtp_proposal;
        proposal_scratch(mtp_proposal, 1);
        const std::size_t accept = ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(
            dimension(parameters.model.resources().public_token_count), mtp_verify_drafts,
            mtp_verify_drafts, 1, 1);
        out.mtp_round = std::max({accept, finish(mtp_batch), finish(mtp_ar), finish(mtp_proposal)});
        out.ordinary_round = std::max(out.ordinary_round, finish(mtp_align));

        for (std::int32_t batch = 1; batch <= static_cast<std::int32_t>(plan.max_concurrency);
             ++batch) {
            const std::int32_t aggregate = batch * mtp_verify;
            WorkspaceLayoutBuilder target;
            if (config.hyper_connection) {
                (void)workspace::hyper_decode_roots(target, config, aggregate);
            } else {
                matrix(target, DType::BF16, dimension(config.hidden_size), aggregate);
            }
            target_body(target, aggregate, aggregate, qwen3_5::TextPhase::Verify,
                        GdnWorkspacePath::ReplayRecord, batch, mtp_verify, mtp_verify,
                        text_envelope);

            const auto mtp_decode_core = [&](WorkspaceLayoutBuilder& layout, std::int32_t width) {
                const std::int32_t tokens = batch * width;
                if (config.hyper_connection) {
                    hyper_mtp_core(layout, tokens, batch, width, text_envelope, false);
                    return;
                }
                auto core = layout.scope();
                mtp_stem(layout, tokens, false);
                (void)workspace::mtp_attention_projection(layout, config, tokens);
                scratch(layout, execution::mtp_projection_workspace_bytes(
                                    parameters.mtp->projection, tokens, tokens));
                (void)workspace::mtp_attention_results(layout, config, tokens);
                scratch(layout, ops::causal_softmax_attention_workspace_capacity_bytes(
                                    {dimension(config.attention->head_dim),
                                     dimension(config.attention->num_attention_heads),
                                     dimension(config.attention->num_key_value_heads)},
                                    plan.kv_storage, text_envelope, batch, width, width));
                (void)workspace::mtp_post_attention(layout, config, tokens);
                mtp_post_mixer(layout, tokens, tokens);
            };

            WorkspaceLayoutBuilder alignment;
            mtp_decode_core(alignment, mtp_verify);
            WorkspaceLayoutBuilder ar;
            mtp_decode_core(ar, 1);
            WorkspaceLayoutBuilder proposal;
            proposal_scratch(proposal, batch);
            const std::size_t batch_accept =
                ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(
                    dimension(parameters.model.resources().public_token_count), mtp_verify_drafts,
                    mtp_verify_drafts, batch, batch);
            out.mtp_round = std::max({out.mtp_round, finish(target), finish(alignment), finish(ar),
                                      finish(proposal), batch_accept});
        }
    }

    if (plan.features.masked_draft() && config.muse) {
        // Muse Glimmer DFlash2: the drafter's own transient bytes, then the K+1 verify round.
        const auto& muse = *parameters.model.config().draft->muse;
        const auto sliding_envelope =
            ops::SlidingWindowAttentionExecutionEnvelope{0, plan.capacity};
        out.dflash_context = muse_glimmer::dflash2::append_context_workspace_bytes(muse, chunk);
        for (std::int32_t batch = 1; batch <= static_cast<std::int32_t>(plan.max_concurrency);
             ++batch) {
            for (const std::int32_t round_drafts :
                 {static_cast<std::int32_t>(plan.narrow_draft_window), drafts}) {
                const std::int32_t width     = round_drafts + 1;
                const std::int32_t aggregate = width * batch;
                WorkspaceLayoutBuilder target;
                matrix(target, DType::BF16, dimension(config.hidden_size), aggregate);
                target_body(target, aggregate, aggregate, qwen3_5::TextPhase::Verify,
                            GdnWorkspacePath::ReplayRecord, batch, width, width, text_envelope);
                const std::size_t accept =
                    ops::speculative_accept_sparse_drafts_workspace_capacity_bytes(
                        dimension(parameters.model.resources().public_token_count), {false},
                        round_drafts, round_drafts, batch, batch);
                out.dflash_round = std::max(
                    {out.dflash_round, finish(target), accept,
                     muse_glimmer::dflash2::append_context_workspace_bytes(muse, aggregate),
                     muse_glimmer::dflash2::propose_workspace_bytes(muse, round_drafts, batch,
                                                                    sliding_envelope)});
            }
        }
    } else if (plan.features.masked_draft()) {
        {
            const auto* draft                  = &*parameters.model.config().draft;
            const auto dflash_context_capacity = [&](std::int32_t width, std::int32_t batch,
                                                     bool compact_input) {
                const auto tokens = width * batch;
                WorkspaceLayoutBuilder layout;
                if (compact_input) {
                    matrix(layout, DType::BF16,
                           dimension(config.hidden_size *
                                     std::uint64_t(draft->target_layer_ids.size())),
                           tokens);
                }
                if (draft->dflash2.has_value()) {
                    const auto local_width =
                        std::min(width, dimension(draft->sliding_window.value_or(0)));
                    (void)workspace::dflash_context(layout, config, *draft, local_width * batch);
                    linear_scratch(layout, parameters.draft->feature_projection,
                                   local_width * batch, local_width * batch);
                    scratch(layout, ops::context_kv_materialize_workspace_capacity_bytes(
                                        batch, local_width, local_width));
                    return finish(layout);
                }
                (void)workspace::dflash_context(layout, config, *draft, tokens);
                linear_scratch(layout, parameters.draft->feature_projection, tokens, tokens);
                {
                    auto layer = layout.scope();
                    (void)workspace::dflash_context_layer(layout, config, *draft, tokens);
                }
                return finish(layout);
            };
            const auto dflash_proposal_capacity = [&](std::int32_t width, std::int32_t batch) {
                WorkspaceLayoutBuilder layout;
                const std::int32_t tokens = width * batch;
                matrix(layout, DType::BF16, dimension(config.hidden_size), tokens);
                if (draft->dflash2.has_value()) {
                    const auto prepare = [&] {
                        (void)workspace::dflash2_branch(layout, config, *draft, width, batch);
                        scratch(layout,
                                ops::rmsnorm_dynamic_grouped_conv_prepare_workspace_capacity_bytes(
                                    width, width, batch, batch));
                    };
                    {
                        auto attention = layout.scope();
                        prepare();
                        matrix(layout, DType::BF16, dimension(draft->attention.query_width()),
                               tokens);
                        matrix(layout, DType::BF16, dimension(draft->attention.key_width()),
                               tokens);
                        matrix(layout, DType::BF16, dimension(draft->attention.key_width()),
                               tokens);
                        matrix(layout, DType::BF16, dimension(draft->attention.query_width()),
                               tokens);
                        scratch(layout, ops::sliding_window_attention_workspace_capacity_bytes(
                                            {dimension(draft->attention.head_dim),
                                             dimension(draft->attention.num_attention_heads),
                                             dimension(draft->attention.num_key_value_heads)},
                                            dimension(draft->sliding_window.value_or(0)),
                                            {0, plan.capacity}, width, width, batch));
                        scratch(layout,
                                ops::linear_dynamic_grouped_conv_add_workspace_capacity_bytes(
                                    dimension(draft->attention.query_width()), width, width, batch,
                                    batch));
                    }
                    {
                        auto mlp = layout.scope();
                        prepare();
                        matrix(layout, DType::BF16, dimension(draft->intermediate_size), tokens);
                        for (const auto& block : parameters.draft->layers) {
                            const auto& p = block.mlp.gate_up;
                            scratch(layout, ops::linear_swiglu_workspace_capacity_bytes(
                                                p.weight.qtype, p.weight.n, p.weight.k, p.policy,
                                                tokens, tokens));
                        }
                        scratch(
                            layout,
                            ops::linear_dynamic_grouped_conv_add_workspace_capacity_bytes(
                                dimension(draft->intermediate_size), width, width, batch, batch));
                    }
                    const auto mask_columns = drafts * batch;
                    matrix(layout, DType::BF16, dimension(config.hidden_size), mask_columns);
                    matrix(layout, DType::FP32, dimension(draft->dflash2->selector_top_k),
                           mask_columns);
                    const auto& head = plan.proposal_head == ProposalHead::Optimized
                                           ? parameters.proposal->head
                                           : parameters.draft->output_head;
                    scratch(layout, ops::linear_topk_workspace_capacity_bytes(
                                        head.weight.qtype, head.weight.n, head.weight.k,
                                        mask_columns, mask_columns));
                    matrix(layout, DType::BF16, dimension(draft->dflash2->selector_rank),
                           mask_columns);
                    linear_scratch(layout, parameters.draft->selector->hidden_projection,
                                   mask_columns, mask_columns);
                    scratch(layout, ops::candidate_selector_path_workspace_capacity_bytes(
                                        drafts, drafts, batch, batch));
                    return finish(layout);
                }
                {
                    auto attention = layout.scope();
                    (void)workspace::dflash_attention(layout, config, *draft, tokens);
                    scratch(layout,
                            std::max(ops::sliding_window_attention_workspace_capacity_bytes(
                                         {dimension(draft->attention.head_dim),
                                          dimension(draft->attention.num_attention_heads),
                                          dimension(draft->attention.num_key_value_heads)},
                                         dimension(draft->sliding_window.value_or(0)),
                                         {0, plan.capacity}, width, width, batch),
                                     ops::context_softmax_attention_workspace_capacity_bytes(
                                         {dimension(draft->attention.head_dim),
                                          dimension(draft->attention.num_attention_heads),
                                          dimension(draft->attention.num_key_value_heads)},
                                         {0, plan.capacity}, width, width, batch)));
                    for (const auto& block : parameters.draft->layers) {
                        add_scratch(layout, block.output, tokens, tokens);
                    }
                }
                {
                    auto mlp = layout.scope();
                    (void)workspace::dflash_mlp(layout, config, *draft, tokens);
                    for (const auto& block : parameters.draft->layers) {
                        const auto& p = block.mlp.gate_up;
                        scratch(layout, ops::linear_swiglu_workspace_capacity_bytes(
                                            p.weight.qtype, p.weight.n, p.weight.k, p.policy,
                                            tokens, tokens));
                    }
                    for (const auto& block : parameters.draft->layers) {
                        add_scratch(layout, block.mlp.down, tokens, tokens);
                    }
                }
                matrix(layout, DType::BF16, dimension(config.hidden_size), drafts * batch);
                matrix(layout, DType::BF16, dimension(config.hidden_size), drafts * batch);
                if (plan.proposal_head == ProposalHead::Optimized) {
                    matrix(layout, DType::BF16, dimension(parameters.proposal->rows),
                           drafts * batch);
                } else {
                    matrix(layout, DType::BF16, dimension(config.vocab_size), drafts * batch);
                }
                if (plan.proposal_head == ProposalHead::Optimized) {
                    linear_scratch(layout, parameters.proposal->head, drafts * batch,
                                   drafts * batch);
                } else {
                    linear_scratch(layout, parameters.draft->output_head, drafts * batch,
                                 drafts * batch);
                }
                return finish(layout);
            };

            out.dflash_context = dflash_context_capacity(chunk, 1, false);
            for (std::int32_t batch = 1; batch <= static_cast<std::int32_t>(plan.max_concurrency);
                 ++batch) {
                const std::int32_t aggregate = verify * batch;
                WorkspaceLayoutBuilder target;
                matrix(target, DType::BF16, dimension(config.hidden_size), aggregate);
                target_body(target, aggregate, aggregate, qwen3_5::TextPhase::Verify,
                            GdnWorkspacePath::ReplayRecord, batch, verify, verify, text_envelope);
                const std::size_t accept =
                    draft->dflash2.has_value()
                        ? ops::speculative_accept_sparse_drafts_workspace_capacity_bytes(
                              dimension(parameters.model.resources().public_token_count), {false},
                              drafts, drafts, batch, batch)
                        : ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(
                              dimension(parameters.model.resources().public_token_count), drafts,
                              drafts, batch, batch);
                const std::size_t proposal = dflash_proposal_capacity(verify, batch);
                out.dflash_round =
                    std::max({out.dflash_round, finish(target), accept,
                              dflash_context_capacity(verify, batch, true), proposal});
            }
        }
    }

    out.general_capacity =
        std::max({out.text_prefill, out.ordinary_round, out.mtp_prefill, out.mtp_round,
                  out.dflash_context, out.dflash_round, out.causal_score});
    out.capacity = out.general_capacity;
    if (plan.features.vision) {
        // The workspace only needs to cover this fork's configured vision budget; the
        // frontend rejects larger media before it reaches the encoder.
        const std::uint32_t frontend_limit =
            plan.features.vision_max_tokens > 0 ? plan.features.vision_max_tokens : 8192;
        const std::uint32_t merged = static_cast<std::uint32_t>(std::min<std::uint64_t>(
            std::min<std::uint64_t>(plan.capacity, kMaximumVisionItemTokens), frontend_limit));
        out.vision = execution::VisionContext::plan_workspace(
            *parameters.model.config().vision, *parameters.vision, merged, out.general_capacity);
        out.capacity = std::max(out.capacity, out.vision->capacity_bytes);
    }
    return out;
}

void validate_target_options(const execution::Parameters& parameters, DeviceContext& device,
                             const EngineOptions& options) {
    if (!parameters.model.config().text.attention ||
        parameters.model.config().text.full_attention_layers == 0) {
        throw std::invalid_argument("Qwen3.5 Program requires at least one full-attention layer");
    }
    if (parameters.model.config().text.muse) {
        // Resolves or rejects the storage before any allocation.
        (void)qwen3_5::muse_global_kv_storage(options.kv_cache);
        if (options.kv_host) {
            throw std::invalid_argument("Muse Glimmer does not support host-resident KV");
        }
        if (options.speculative.backend != SpeculativeBackend::None &&
            (options.speculative.backend != SpeculativeBackend::DFlash2 ||
             options.speculative.proposal_head != ProposalHead::Full)) {
            throw std::invalid_argument(
                "Muse Glimmer supports DFlash2 speculative decoding over the full output head only");
        }
        if (options.global_attention.sparse()) {
            const GlobalAttentionOptions& g = options.global_attention;
            const std::uint32_t limit       = 1U << 18U;
            if (g.top_blocks < 1 || g.top_blocks > limit || g.sink_blocks > limit ||
                g.local_blocks < 1 || g.local_blocks > limit ||
                (g.tile_columns != 1 && g.tile_columns != 2 && g.tile_columns != 4 &&
                 g.tile_columns != 8) ||
                (g.summary_tokens != 16 && g.summary_tokens != 32 && g.summary_tokens != 64) ||
                (g.shortlist_blocks != 0 &&
                 (g.shortlist_blocks <= g.top_blocks || g.shortlist_blocks > limit))) {
                throw std::invalid_argument(
                    "sparse global attention: top_blocks in [1,262144], sink_blocks <= 262144, "
                    "local_blocks in [1,262144], tile_columns in {1,2,4,8}, summary_tokens in "
                    "{16,32,64} and shortlist_blocks 0 or in (top_blocks,262144] are required");
            }
        }
    } else if (options.global_attention.sparse()) {
        throw std::invalid_argument("sparse global attention requires a Muse Glimmer model");
    }
    if (parameters.model.options() != models::load_options(options)) {
        throw std::invalid_argument(
            "loaded components do not match the requested execution options");
    }
    if (parameters.model.config().draft &&
        options.max_context > parameters.model.config().draft->max_position_embeddings) {
        throw std::invalid_argument("max_context exceeds the selected draft position capacity");
    }
    if (options.max_context == 0 ||
        options.max_context > parameters.model.config().text.max_position_embeddings) {
        throw std::invalid_argument("max_context exceeds the configured position capacity");
    }
    if (options.kv_host) {
        const auto& text = parameters.model.config().text;
        if (!text.qsa || options.kv_cache != KvCacheStorage::Fp8E4M3Row256) {
            throw std::invalid_argument(
                "host-resident KV requires a query-sparse-attention model and fp8 KV");
        }
        if (options.purpose != EnginePurpose::Generation) {
            throw std::invalid_argument("host-resident KV is supported for generation only");
        }
        if (options.kv_host_cache_blocks != 0 && options.kv_host_cache_blocks < 64) {
            throw std::invalid_argument("kv_host_cache_blocks must be 0 or at least 64");
        }
        if (options.kv_host_stage_blocks != 0 && options.kv_host_stage_blocks < 64) {
            throw std::invalid_argument("kv_host_stage_blocks must be 0 or at least 64");
        }
    }
    if (const auto& text = parameters.model.config().text; text.qsa) {
        // Contexts beyond the dense-equivalent extent run query-sparse attention, which reads the
        // Main KV as BF16 or FP8 rows.
        if (options.max_context > text.qsa->dense_equivalent_extent() &&
            options.kv_cache != KvCacheStorage::BFloat16 &&
            options.kv_cache != KvCacheStorage::Fp8E4M3Row256) {
            throw std::invalid_argument("Qwen4 contexts beyond " +
                                        std::to_string(text.qsa->dense_equivalent_extent()) +
                                        " tokens require bf16 or fp8 KV");
        }
        if (options.speculative.backend != SpeculativeBackend::None &&
            options.speculative.backend != SpeculativeBackend::Mtp) {
            throw std::invalid_argument("Qwen4 supports only MTP speculative decoding");
        }
    }
    if (options.prefill_chunk == 0 || options.prefill_chunk % kPrefillChunkAlignment != 0) {
        throw std::invalid_argument("prefill_chunk must be a nonzero multiple of 128");
    }
    if (options.max_concurrency == 0 || options.max_concurrency > kMaximumConcurrency) {
        throw std::invalid_argument("max_concurrency must be in [1,8]");
    }
    const std::uint32_t logical_pages = page_count(options.max_context);
    const std::uint32_t minimum_pages = std::max(logical_pages, options.max_concurrency);
    const std::uint64_t maximum_pages64 =
        static_cast<std::uint64_t>(options.max_concurrency) * logical_pages;
    if (maximum_pages64 > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("maximum Main KV page count exceeds uint32");
    }
    switch (options.kv_capacity.mode) {
    case KvCapacityMode::Explicit: {
        if (options.kv_capacity.explicit_tokens < options.max_context) {
            throw std::invalid_argument("kv_capacity must be at least max_context");
        }
        const std::uint32_t requested_pages = page_count(options.kv_capacity.explicit_tokens);
        if (requested_pages < minimum_pages || requested_pages > maximum_pages64) {
            throw std::invalid_argument(
                "kv_capacity is outside the usable range for max_context and max_concurrency");
        }
        break;
    }
    case KvCapacityMode::Automatic:
        break;
    default:
        throw std::invalid_argument("unknown kv_capacity policy");
    }
    switch (options.speculative.backend) {
    case SpeculativeBackend::None:
        if (options.speculative.draft_tokens != 0 ||
            options.speculative.proposal_head != ProposalHead::Full) {
            throw std::invalid_argument(
                "disabled speculative decoding requires draft_tokens=0 and the full proposal head");
        }
        break;
    case SpeculativeBackend::Mtp:
        if (options.speculative.draft_tokens == 0 ||
            options.speculative.draft_tokens > kMaximumMtpDraftTokens) {
            throw std::invalid_argument("MTP draft window must be in [1,5]");
        }
        break;
    case SpeculativeBackend::DFlash:
    case SpeculativeBackend::DFlash2:
        if (!(parameters.draft || parameters.muse_draft) || (options.speculative.backend == SpeculativeBackend::DFlash2) !=
                                     parameters.model.config().draft->dflash2.has_value()) {
            throw std::invalid_argument(
                "selected masked draft backend is not supported by this target");
        }
        if (options.speculative.draft_tokens == 0 || options.speculative.draft_tokens > 15) {
            throw std::invalid_argument("masked draft window must be in [1,15]");
        }
        break;
    }
    if (options.speculative.min_draft_tokens != 0) {
        if (options.speculative.backend != SpeculativeBackend::DFlash2 ||
            options.speculative.min_draft_tokens >= options.speculative.draft_tokens) {
            throw std::invalid_argument(
                "min_draft_tokens requires DFlash2 and must be below draft_tokens");
        }
        // ReplaySSM records are laid out for one round width.
        if (parameters.model.config().text.linear_attention_layers != 0) {
            throw std::invalid_argument(
                "min_draft_tokens requires a target without recurrent layers");
        }
    }
    if (const NgramOptions& ngram = options.speculative.ngram; ngram.mode != NgramDraftMode::Off) {
        if (ngram.mode != NgramDraftMode::Chain) {
            throw std::invalid_argument("unknown n-gram draft mode");
        }
        if (options.speculative.backend != SpeculativeBackend::Mtp) {
            throw std::invalid_argument("n-gram drafts require the MTP backend");
        }
        if (ngram.max_drafts < options.speculative.draft_tokens + kNgramWideRoundMargin ||
            ngram.max_drafts > kMaximumMtpVerifyDrafts) {
            throw std::invalid_argument("n-gram verify window must be in [draft_tokens+3,15]");
        }
        if (ngram.match_tokens == 0 || ngram.match_tokens > NgramDraftPool::kMaximumMatchTokens) {
            throw std::invalid_argument("n-gram match length must be in [1,64]");
        }
        if (ngram.min_drafts == 0 || ngram.min_drafts > ngram.max_drafts) {
            throw std::invalid_argument("n-gram minimum draft must be in [1,max_drafts]");
        }
        if (ngram.pool_bytes < sizeof(std::uint32_t) || ngram.pool_bytes > (4ULL << 30U)) {
            throw std::invalid_argument("n-gram pool size must be in [4 B,4 GiB]");
        }
    }
    if (device.compute_capability() != 89) {
        throw std::invalid_argument("Qwen3.5 family runtime requires compute capability 8.9");
    }
    // Upstream's NVFP4-valued KV modes need FP4 tensor cores; the sm_89 build carries their
    // kernels only as stubs (ops/nvfp4_sm86_stubs.cpp), so refuse them before any allocation.
    if (options.kv_cache == KvCacheStorage::Nvfp4Group16 ||
        options.kv_cache == KvCacheStorage::Fp8KeyNvfp4Value) {
        throw std::invalid_argument(
            "nvfp4 and k8v4 KV-cache storage require compute capability 12.0");
    }
}

std::unique_ptr<SequencePlanImpl> build_sequence_candidate(const SequencePlanningInputs& inputs,
                                                           std::uint32_t main_page_groups) {
    if (main_page_groups == 0) {
        throw std::invalid_argument("Main KV physical page count must be positive");
    }
    auto impl                 = std::make_unique<SequencePlanImpl>();
    impl->parameters          = inputs.parameters;
    impl->capacity            = inputs.capacity;
    impl->main_page_groups    = main_page_groups;
    impl->kv_capacity         = static_cast<std::uint32_t>(checked_i32(
        static_cast<std::uint64_t>(main_page_groups) * static_cast<std::uint32_t>(kPagedKVPageSize),
        "resolved Paged KV capacity exceeds int32"));
    impl->max_concurrency     = inputs.max_concurrency;
    impl->prefill_chunk       = inputs.prefill_chunk;
    impl->draft_window        = inputs.draft_window;
    impl->narrow_draft_window = inputs.narrow_draft_window;
    impl->verify_window       = inputs.verify_window;
    impl->ngram               = inputs.ngram;
    // DFlash keeps checkpoint state in its own cyclic mirror that only covers the resident
    // checkpoint; older ring entries could not rebuild it, so the ring stays off there.
    impl->turn_checkpoint_ring =
        inputs.speculative_backend == SpeculativeBackend::DFlash ? 0 : inputs.turn_checkpoint_ring;
    impl->speculative_backend = inputs.speculative_backend;
    impl->proposal_head       = inputs.proposal_head;
    impl->features            = inputs.features;
    impl->use_cuda_graph      = inputs.use_cuda_graph;
    impl->causal_scoring      = inputs.causal_scoring;
    impl->device              = inputs.device;
    impl->context_cache       = inputs.context_cache;
    impl->kv_storage          = inputs.kv_storage;
    impl->kv_host             = inputs.kv_host;
    impl->kv_host_cache_blocks = inputs.kv_host_cache_blocks;
    impl->kv_host_stage_blocks = inputs.kv_host_stage_blocks;
    impl->global_attention     = inputs.global_attention;
    impl->persistent          = persistent_layout(*impl);
    impl->workspace           = build_workspace_plan(*impl);
    if (impl->use_cuda_graph) {
        // Definitions remain per execution profile, but only one executable is instantiated for
        // each reachable node-topology class. These bounds cover the largest profile installed in
        // each class and the driver/module state materialized while qualifying all definitions.
        if (impl->speculative_backend == SpeculativeBackend::None) {
            // One executable per topology class: dense, plus query-sparse attention for Qwen4.
            const auto& text_config = impl->parameters->model.config().text;
            const std::size_t per_batch = graph_topology_allowance(
                ordinary_graph_profiles(
                    impl->capacity,
                    text_config.qsa ? text_config.qsa->dense_equivalent_extent() : 0U),
                [](GraphExecutionProfile) { return 12ULL * kMiB; }, "ordinary graph allowance");
            impl->graph_allowance_bytes =
                checked_mul(per_batch, impl->max_concurrency, "ordinary exact-b graph allowance");
        } else if (impl->speculative_backend == SpeculativeBackend::Mtp) {
            // One graph set per round width: K+1, and V+1 when n-gram drafts widen the window.
            const auto width_allowance = [&](std::uint32_t verify_drafts,
                                             const std::vector<GraphExecutionProfile>& profiles) {
                return graph_topology_allowance(
                    profiles,
                    [&](GraphExecutionProfile profile) {
                        // The last AR step sees E+W-1+K keys (W-1 verified drafts, depth K).
                        const std::uint64_t final_visible = std::min<std::uint64_t>(
                            impl->capacity, static_cast<std::uint64_t>(profile.max) +
                                                verify_drafts + impl->draft_window);
#ifdef NINFER_SM86
                        if (final_visible <= 4096) {
                            // The reduced-startup graph set still consumes 35.8 MiB at C1/K3 and
                            // 43.1 MiB at C1/K4 on SM86. K2 retains the smaller qualified
                            // allowance; reserve one 64 MiB class for K3 and deeper captures.
                            return (impl->draft_window >= 3 ? 64ULL : 16ULL) * kMiB;
                        }
                        return 86ULL * kMiB;
#else
                        return (final_visible <= 4096 ? 12ULL : 82ULL) * kMiB;
#endif
                    },
                    "MTP graph allowance");
            };
            const auto& impl_qsa = impl->parameters->model.config().text.qsa;
            const std::uint32_t impl_sparse_threshold =
                impl_qsa ? impl_qsa->dense_equivalent_extent() : 0U;
            impl->graph_allowance_bytes = checked_mul(
                width_allowance(impl->draft_window,
                                mtp_graph_profiles(impl->capacity, impl->draft_window,
                                                   impl_sparse_threshold)),
                impl->max_concurrency, "MTP exact-b graph allowance");
            if (impl->verify_window > impl->draft_window) {
                for (std::uint32_t batch_size = 1; batch_size <= impl->max_concurrency;
                     ++batch_size) {
                    impl->graph_allowance_bytes = checked_add(
                        impl->graph_allowance_bytes,
                        width_allowance(impl->verify_window,
                                        mtp_wide_graph_profiles(
                                            impl->capacity, impl->draft_window,
                                            impl->verify_window, batch_size,
                                            text_attention_geometry(*impl->parameters),
                                            impl->kv_storage, impl_sparse_threshold)),
                        "MTP wide graph allowance");
                }
            }
        } else {
            // Muse Glimmer with DFlash-2, measured on the RTX 4090 (CUDA 13.4) as the lowest free
            // device memory while the graphs are prepared (`cuda_graph_measured_bytes`): 38 MiB at
            // one lane, 76 at two, 152 at four and 300 at eight with six topology classes per
            // batch size, and 124 MiB at four lanes with five. That is 6.2-6.4 MiB per class,
            // independent of the context capacity (32K to 1M) and of the draft window (7, 15).
            // 12 MiB per class keeps 1.9x of the measured need for driver and toolkit variation.
            // The 64/96 MiB classes below remain for the Qwen targets, which run a different
            // graph (GDN layers, their own drafter) and were qualified at those values.
            const bool muse_dflash2 =
                impl->speculative_backend == SpeculativeBackend::DFlash2 &&
                impl->parameters->model.config().text.architecture == Architecture::MuseGlimmer;
            const auto class_allowance = [&](std::uint32_t batch_size, std::uint32_t drafts) {
                const auto profiles = dflash_graph_profiles(impl->speculative_backend,
                                                            impl->capacity, drafts, batch_size);
                return graph_topology_allowance(
                    profiles,
                    [&](GraphExecutionProfile profile) {
                        if (muse_dflash2) { return 12ULL * kMiB; }
                        const std::uint64_t final_visible = std::min<std::uint64_t>(
                            impl->capacity,
                            static_cast<std::uint64_t>(profile.max) + drafts + 1ULL);
                        return (final_visible <= 4096 ? 64ULL : 96ULL) * kMiB;
                    },
                    "DFlash graph allowance");
            };
            for (std::uint32_t batch_size = 1; batch_size <= impl->max_concurrency; ++batch_size) {
                impl->graph_allowance_bytes = checked_add(
                    impl->graph_allowance_bytes, class_allowance(batch_size, impl->draft_window),
                    "DFlash exact-b graph allowance");
                if (impl->narrow_draft_window != impl->draft_window) {
                    impl->graph_allowance_bytes =
                        checked_add(impl->graph_allowance_bytes,
                                    class_allowance(batch_size, impl->narrow_draft_window),
                                    "DFlash narrow graph allowance");
                }
            }
        }
    }

    impl->device_reservation_bytes = checked_add(
        checked_add(impl->persistent.bytes, impl->workspace.capacity, "sequence memory plan"),
        impl->graph_allowance_bytes, "sequence graph allowance");
    return impl;
}

} // namespace

std::unique_ptr<qwen3_5::detail::SequencePlannerImpl>
make_sequence_planner_impl(const execution::Parameters& parameters, DeviceContext& device,
                           const EngineOptions& options) {
    validate_target_options(parameters, device, options);
    SequencePlanningInputs inputs{
        .parameters          = &parameters,
        .capacity            = options.max_context,
        .max_concurrency     = options.max_concurrency,
        .prefill_chunk       = std::min(options.prefill_chunk, options.max_context),
        .draft_window        = options.speculative.draft_tokens,
        .narrow_draft_window = options.speculative.min_draft_tokens != 0
                                   ? options.speculative.min_draft_tokens
                                   : options.speculative.draft_tokens,
        .verify_window       = options.speculative.backend != SpeculativeBackend::Mtp ? 0U
                               : options.speculative.ngram.mode != NgramDraftMode::Off
                                   ? options.speculative.ngram.max_drafts
                                   : options.speculative.draft_tokens,
        .ngram               = options.speculative.ngram,
        .turn_checkpoint_ring = options.turn_checkpoint_ring,
        .speculative_backend = options.speculative.backend,
        .kv_storage          = options.kv_cache,
        .proposal_head       = options.speculative.proposal_head,
        .features            = models::load_options(options),
        .use_cuda_graph      = options.use_cuda_graph,
        .causal_scoring      = options.purpose == EnginePurpose::CausalScoring,
        .device              = options.device,
        .context_cache       = options.context_cache,
        .kv_host             = options.kv_host,
        .kv_host_cache_blocks = options.kv_host_cache_blocks,
        .kv_host_stage_blocks = options.kv_host_stage_blocks,
        .global_attention     = options.global_attention,
    };
    const std::uint32_t logical_pages = page_count(inputs.capacity);
    const std::uint32_t minimum_pages = std::max(logical_pages, inputs.max_concurrency);
    const std::uint64_t maximum_pages64 =
        static_cast<std::uint64_t>(inputs.max_concurrency) * logical_pages;
    if (maximum_pages64 > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("maximum Main KV page count exceeds uint32");
    }
    // Host-resident KV sizes pinned host memory from the capacity, not from free Device memory,
    // so automatic growth beyond the one max_context sequence is not offered.
    const auto maximum_pages = options.kv_host && options.kv_capacity.mode == KvCapacityMode::Automatic
                                   ? minimum_pages
                                   : static_cast<std::uint32_t>(maximum_pages64);

    auto planner     = std::make_unique<qwen3_5::detail::SequencePlannerImpl>();
    planner->inputs  = inputs;
    planner->minimum = build_sequence_candidate(inputs, minimum_pages);
    planner->curve   = runtime::SequenceCapacityCurve{
          .main_page_tokens                     = static_cast<std::uint32_t>(kPagedKVPageSize),
          .minimum_main_page_groups             = minimum_pages,
          .maximum_main_page_groups             = maximum_pages,
          .minimum_device_reservation_bytes     = planner->minimum->device_reservation_bytes,
          .bytes_per_additional_main_page_group = 0,
    };
    if (minimum_pages < maximum_pages) {
        auto adjacent = build_sequence_candidate(inputs, minimum_pages + 1U);
        if (adjacent->device_reservation_bytes <= planner->minimum->device_reservation_bytes) {
            throw std::logic_error("Qwen3.5 sequence layout has a nonpositive KV capacity stride");
        }
        planner->curve.bytes_per_additional_main_page_group =
            adjacent->device_reservation_bytes - planner->minimum->device_reservation_bytes;
    }
    return planner;
}

std::unique_ptr<SequencePlanImpl>
finalize_sequence_plan_impl(std::unique_ptr<qwen3_5::detail::SequencePlannerImpl> planner,
                            std::uint32_t main_page_groups) {
    if (planner == nullptr || planner->minimum == nullptr) {
        throw std::invalid_argument("Qwen3.5 sequence planner is empty");
    }
    const std::size_t expected = planner->curve.reservation_bytes(main_page_groups);
    std::unique_ptr<SequencePlanImpl> plan;
    if (main_page_groups == planner->curve.minimum_main_page_groups) {
        plan = std::move(planner->minimum);
    } else {
        plan = build_sequence_candidate(planner->inputs, main_page_groups);
    }
    if (plan->device_reservation_bytes != expected) {
        throw std::logic_error(
            "Qwen3.5 physical sequence layout is not affine in Main KV page capacity");
    }
    return plan;
}

} // namespace ninfer::models::qwen3_5::detail
