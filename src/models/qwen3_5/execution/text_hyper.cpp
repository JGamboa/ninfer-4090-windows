// Qwen4 hyper-connection text execution (prefill and ordinary decode): S residual streams, gated
// residuals around every mixer and MoE, PLE, QSA. Mathematics: the Qwen4 model reference; the
// op-level contracts are in include/ninfer/ops/{hyper_connection,ple,qsa}.h.
#include "models/qwen3_5/execution/attention.h"
#include "models/qwen3_5/execution/ffn.h"
#include "models/qwen3_5/execution/gdn.h"
#include "models/qwen3_5/execution/hyper_connection.h"
#include "models/qwen3_5/execution/hyper_workspace.h"
#include "models/qwen3_5/execution/linear.h"
#include "models/qwen3_5/execution/ple_rows.h"
#include "models/qwen3_5/execution/text.h"
#include "models/qwen3_5/execution/workspace.h"

#include "core/layout.h"
#include "core/nvtx.h"
#include "ninfer/ops/attention_geometry.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/gated_delta_net.h"
#include "ninfer/ops/hyper_connection.h"
#include "ninfer/ops/kv_cache_append.h"
#include "ninfer/ops/ple.h"
#include "ninfer/ops/qsa.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/scatter.h"
#include "ninfer/ops/sigmoid_mul.h"
#include "ninfer/ops/softmax_attention.h"
#include "ninfer/ops/zero_fill.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::models::qwen3_5::execution {
namespace {

// Calls with more columns than this (prefill chunks) use the shared staging cache of a host-resident
// Main KV; decode and verify rounds (at most 8 sequences x 6 columns) use the per-layer caches.
constexpr int kHotStageMinColumns = 64;

ops::QsaGeometry qsa_geometry(const TextConfig& config) {
    const auto& qsa = *config.qsa;
    return {.compress_ratio = static_cast<std::int32_t>(qsa.compress_ratio),
            .block_budget   = static_cast<std::int32_t>(qsa.budget / qsa.compress_ratio),
            .rotary_dim     = dimension(config.rope_parameters->rotary_dim),
            .theta          = config.rope_parameters->rope_theta,
            .eps            = config.rms_norm_eps};
}

std::size_t linear_scratch(const LinearParameters& p, std::int32_t first, std::int32_t last) {
    return ops::linear_workspace_capacity_bytes(p.weight.qtype, p.weight.n, p.weight.k, p.policy,
                                                first, last);
}

// ---- Weight read-ahead spans ------------------------------------------------------------------
// Derived from iamwavecut/ninfer-all@dab19476 (Apache-2.0): src/models/qwen4_exp/executor.cpp
// (read_ahead_spans and the per-layer launch of run_segment).
// Changes: the spans come from this tree's Parameters (gated residuals, mixer projections with the
// QSA indexer key, router and shared expert Weights); a layer launches its own tail and the next
// layer's head; the launch is a decode step of one column only.
// The device weights one layer's decode kernels stream from DRAM that fit the L2 cache beside the
// step: the dense operands (gated residuals, mixer projections, router, shared expert). The routed
// experts are chosen on the device by the router and are not read ahead.

void add_spans(ReadAheadSpans& spans, const GatedResidualParameters& p) {
    spans.add(p.down.weight);
    if (p.inject) { spans.add(p.inject->weight); }
    spans.add(p.up.weight);
}

void add_spans(ReadAheadSpans& spans, const ops::ProjectionWeights& projection) {
    if (const auto* pair = std::get_if<ops::PairedProjectionWeights>(&projection)) {
        spans.add(pair->first);
        spans.add(pair->second);
    } else {
        spans.add(std::get<LinearParameters>(projection).weight);
    }
}

// What a layer's kernels read from the attention (or GDN) gated residual through the mixer's input
// projections, in the order they run.
void add_head_spans(ReadAheadSpans& spans, const BlockParameters& block) {
    const auto& hyper_b = *block.hyper;
    add_spans(spans, hyper_b.mixer_residual);
    if (const auto* attention = std::get_if<AttentionParameters>(&block.mixer)) {
        add_spans(spans, attention->projection);
        if (attention->indexer) { spans.add(attention->indexer->key.weight); }
    } else {
        const auto& gdn = std::get<GdnParameters>(block.mixer);
        add_spans(spans, gdn.control);
        add_spans(spans, gdn.projection);
    }
}

// What follows them: the mixer's output projection, the MoE gated residual, the router and the
// shared expert.
void add_tail_spans(ReadAheadSpans& spans, const BlockParameters& block) {
    const auto& hyper_b = *block.hyper;
    if (const auto* attention = std::get_if<AttentionParameters>(&block.mixer)) {
        spans.add(attention->output.weight);
    } else {
        spans.add(std::get<GdnParameters>(block.mixer).output.weight);
    }
    add_spans(spans, hyper_b.ffn_residual);
    if (const auto* moe = std::get_if<ops::SparseMoeWeights>(&block.ffn)) {
        spans.add(moe->router_shared_gate);
        spans.add(moe->shared_gate_up);
        spans.add(moe->shared_down);
    }
}

} // namespace

bool hyper_prime_read_ahead(const Parameters& parameters, ReadAheadLanes& lanes, cudaStream_t after,
                            int grid_blocks) {
    if (parameters.text.layers.empty() || !parameters.text.layers.front().hyper) { return false; }
    ReadAheadSpans spans;
    add_head_spans(spans, parameters.text.layers.front());
    return lanes.prime(spans, after, grid_blocks);
}

void TextContext::hyper_embed(const Tensor& ids, Tensor& x, Tensor& embedded,
                              const Tensor* visual_indices, const Tensor* visual_embeddings) {
    cudaStream_t s = ctx_.stream;
    const auto hc  = *config_.hyper_connection;
    const auto t   = ids.ne[0];
    ops::embedding(ids, *embed_, embedded, s);
    if (visual_indices != nullptr) {
        if (visual_embeddings == nullptr) {
            throw std::logic_error("visual indices without visual embeddings");
        }
        ops::scatter(*visual_embeddings, *visual_indices, embedded, s);
    }
    // Every stream starts as the token embedding.
    if (qwen4_ != nullptr && qwen4_->stream_ones.data != nullptr &&
        qwen4_->stream_ones.ne[1] >= t) {
        // Kernel form (zero, then a unit-weight injection, which is exact) keeps CUDA Graph
        // updates legal across workspace layouts.
        ops::zero_fill(x.data, x.bytes(), s);
        const Tensor ones = qwen4_->stream_ones.slice(1, 0, t);
        ops::hyper_connection_inject(embedded, ones, x, s);
        return;
    }
    const std::size_t row = static_cast<std::size_t>(dimension(config_.hidden_size)) *
                            dtype_size(DType::BF16);
    for (std::uint32_t stream = 0; stream < hc.streams; ++stream) {
        CUDA_CHECK(cudaMemcpy2DAsync(static_cast<std::byte*>(x.data) + stream * row,
                                     hc.streams * row, embedded.data, row, row,
                                     static_cast<std::size_t>(t), cudaMemcpyDeviceToDevice, s));
    }
}

void TextContext::hyper_final(const Tensor& streams, Tensor& mixed) {
    gated_residual(config_, *parameters_.text.final_residual, streams, mixed, nullptr, work_,
                   ctx_.stream);
}

void TextContext::hyper_publish_carried(const Tensor& x, Tensor& destination) {
    if (destination.dtype != x.dtype || destination.ne[0] != x.ne[0] || destination.ne[1] != x.ne[1] ||
        !destination.is_contiguous() || !x.is_contiguous() || destination.data == nullptr) {
        throw std::invalid_argument("carried hidden must be a contiguous [S*H,T] window");
    }
    CUDA_CHECK(cudaMemcpyAsync(destination.data, x.data, x.bytes(), cudaMemcpyDeviceToDevice,
                               ctx_.stream));
}

namespace {

// First prompt position a hash at `begin` reads.
std::size_t ple_history_start(const PleConfig& ple, std::size_t begin) {
    const std::size_t reach = ple.history();
    return begin >= reach ? begin - reach : 0;
}

// Gathers the rows of the prompt positions [begin, begin+len) into `ahead`, with the tokens they
// were hashed from.
void store_ple_lookahead(PleLookahead& ahead, const PleParameters& parameters, const PleConfig& ple,
                         std::span<const int> prompt, std::size_t begin, std::size_t len) {
    const std::size_t first = ple_history_start(ple, begin);
    ahead.count             = 0;
    ahead.rows.resize(len * ple.embed_dim);
    gather_ple_rows(parameters, ple, prompt, 0, begin, len, ahead.rows.data(), ple.embed_dim);
    ahead.tokens.assign(prompt.begin() + static_cast<std::ptrdiff_t>(first),
                        prompt.begin() + static_cast<std::ptrdiff_t>(begin + len));
    ahead.window_begin = first;
    ahead.begin        = begin;
    ahead.count        = len;
}

// Copies the stored rows into `staging` when they are the rows of [begin, begin+len) of this very
// token window; the stored rows are consumed either way.
bool take_ple_lookahead(PleLookahead* ahead, const PleConfig& ple, std::span<const int> prompt,
                        std::size_t begin, std::size_t len, std::uint8_t* staging) {
    if (ahead == nullptr) { return false; }
    const std::size_t count = std::exchange(ahead->count, 0);
    const std::size_t first = ple_history_start(ple, begin);
    const std::size_t span  = begin + len - first;
    if (count < len || ahead->begin != begin || ahead->window_begin != first ||
        ahead->tokens.size() < span || begin + len > prompt.size() ||
        !std::equal(ahead->tokens.begin(), ahead->tokens.begin() + static_cast<std::ptrdiff_t>(span),
                    prompt.begin() + static_cast<std::ptrdiff_t>(first))) {
        return false;
    }
    std::memcpy(staging, ahead->rows.data(), len * ple.embed_dim);
    return true;
}

} // namespace

void TextContext::hyper_stage_ple_rows(std::span<const int> prompt, std::uint32_t begin,
                                       std::int32_t len, Tensor& rows) {
    const auto& ple = *config_.ple;
    if (ple.layers.size() != 1) {
        throw std::logic_error("Qwen4 execution implements exactly one PLE layer");
    }
    const auto& parameters = *parameters_.text.layers[ple.layers[0].layer].hyper->ple;
    const std::size_t bytes = static_cast<std::size_t>(len) * ple.embed_dim;
    if (qwen4_ == nullptr || qwen4_->ple.staging == nullptr || qwen4_->ple.staging_bytes < bytes ||
        static_cast<std::size_t>(ple.heads()) * parameters.row_bytes > ple.embed_dim ||
        rows.bytes() != bytes) {
        throw std::logic_error("Qwen4 PLE staging is unavailable, too small or misshapen");
    }
    // The previous chunk gathered these rows while the device ran (hyper_prefetch_ple_rows); they
    // are used only if they were hashed from the same tokens this chunk reads.
    if (!take_ple_lookahead(qwen4_->ple.lookahead, ple, prompt, begin, static_cast<std::size_t>(len),
                            qwen4_->ple.staging)) {
        gather_ple_rows(parameters, ple, prompt, 0, begin, static_cast<std::size_t>(len),
                        qwen4_->ple.staging, ple.embed_dim);
    }
    CUDA_CHECK(cudaMemcpyAsync(rows.data, qwen4_->ple.staging, bytes, cudaMemcpyHostToDevice,
                               ctx_.stream));
}

void TextContext::hyper_prefetch_ple_rows(std::span<const int> prompt, std::uint32_t begin,
                                          std::uint32_t len) {
    if (begin >= prompt.size()) { return; }
    len = static_cast<std::uint32_t>(std::min<std::size_t>(len, prompt.size() - begin));
    const auto& ple        = *config_.ple;
    const auto& parameters = *parameters_.text.layers[ple.layers[0].layer].hyper->ple;
    if (qwen4_ != nullptr && qwen4_->ple.lookahead != nullptr) {
        // The device is busy with the current chunk: gather the next chunk's rows now, instead of
        // between the chunks where the device would wait for them.
        store_ple_lookahead(*qwen4_->ple.lookahead, parameters, ple, prompt, begin, len);
    } else {
        prefetch_ple_rows(parameters, ple, prompt, 0, begin, len);
    }
}

void TextContext::hyper_ple(const PleParameters& p, std::uint32_t ple_index, Tensor& x,
                            Phase ph) {
    if (qwen4_ == nullptr || ple_index >= qwen4_->ple.conv_states.size()) {
        throw std::logic_error("Qwen4 PLE convolution state is not bound");
    }
    if (active_ple_rows_ == nullptr) { throw std::logic_error("Qwen4 PLE rows are not bound"); }
    const Tensor pool = qwen4_->ple.conv_states[ple_index];
    if (ph == Phase::Verify) {
        if (gdn_state_action_ == GdnStateAction::RecordForReplay) {
            if (active_sequence_batch_ == 0 || active_linear_state_source_slots_ == nullptr ||
                ple_index >= qwen4_->ple.records.size()) {
                throw std::logic_error("Verify PLE records are not bound");
            }
            const std::int32_t channels = x.ne[0];
            const Tensor& storage       = qwen4_->ple.records[ple_index];
            const std::int64_t elements = static_cast<std::int64_t>(channels) *
                                          active_sequence_width_ * active_sequence_batch_;
            if (storage.data == nullptr || storage.numel() < elements) {
                throw std::logic_error("PLE record buffer is smaller than the verify window");
            }
            const PleRecordState state{
                pool, active_valid_columns_ != nullptr ? *active_valid_columns_ : Tensor{},
                *active_linear_state_source_slots_,
                Tensor(storage.data, DType::BF16,
                       {channels, active_sequence_width_, active_sequence_batch_}),
                active_sequence_width_, active_sequence_batch_};
            ple_layer(config_, p, *active_ple_rows_, x, state, work_, ctx_.stream);
            return;
        }
        if (active_sequence_batch_ == 0 || active_linear_state_source_slots_ == nullptr ||
            active_linear_state_destination_slots_ == nullptr) {
            throw std::logic_error("Verify PLE requires an explicit sequence batch and state slots");
        }
        const PleSnapshotState state{
            pool, active_valid_columns_ != nullptr ? *active_valid_columns_ : Tensor{},
            *active_linear_state_source_slots_, *active_linear_state_destination_slots_,
            active_sequence_width_, active_sequence_batch_};
        ple_layer(config_, p, *active_ple_rows_, x, state, work_, ctx_.stream);
        return;
    }
    const auto channels = x.ne[0];
    const PleSequenceState state{
        pool.slice(2, linear_state_source_slot_, 1).view({channels, ops::kPleConvState}),
        pool.slice(2, linear_state_destination_slot_, 1).view({channels, ops::kPleConvState})};
    ple_layer(config_, p, *active_ple_rows_, x, state, work_, ctx_.stream);
}

void TextContext::hyper_project_inject(const Tensor& input, const LinearParameters& output,
                                       Tensor& y, const Tensor& inject, Tensor& x) {
    cudaStream_t s = ctx_.stream;
    // One column of the main stack: the projection's kernel injects its rows itself. The draft
    // block and wider calls keep the projection and the injection as two launches.
    if (!mtp_block_ && ops::hyper_linear_inject_supported(input, output.weight)) {
        ops::hyper_linear_inject(input, output.weight, inject, x, s);
        return;
    }
    project(input, output, y, work_, s);
    ops::hyper_connection_inject(y, inject, x, s);
}

void TextContext::hyper_attention(const AttentionParameters& p, const Tensor& u, Tensor& y,
                                  int fidx, const Tensor& inject, Tensor& x) {
    const auto& a   = *config_.attention;
    const auto& qsa = *config_.qsa;
    cudaStream_t s  = ctx_.stream;
    const int T     = u.ne[1];
    if (!p.indexer) { throw std::logic_error("Qwen4 attention layer has no QSA indexer"); }
    if (active_causal_attention_envelope_ == nullptr) {
        throw std::logic_error("Text GQA execution envelope is not set");
    }
    if (qwen4_ == nullptr) { throw std::logic_error("Qwen4 runtime is not bound"); }
    const auto d   = dimension(a.head_dim);
    const auto qh  = dimension(a.num_attention_heads);
    const auto kvh = dimension(a.num_key_value_heads);
    const auto di  = dimension(qsa.index_head_dim);
    const auto ih  = dimension(qsa.index_heads);
    const std::int32_t width = active_sequence_batch_ != 0 ? active_sequence_width_ : T;
    const std::int32_t batch = active_sequence_batch_ != 0 ? active_sequence_batch_ : 1;
    if (width <= 0 || width * batch != T) {
        throw std::logic_error("Text sequence batch binding does not match aggregate columns");
    }

    const auto roots = workspace::hyper_attention(work_, config_, T);
    Tensor q         = roots.query.view({d, qh, T});
    Tensor gate      = roots.gate.view({d, qh, T});
    Tensor k         = roots.key.view({d, kvh, T});
    Tensor v         = roots.value.view({d, kvh, T});
    Tensor q_flat    = q.view({d * qh, T});
    Tensor gate_flat = gate.view({d * qh, T});
    Tensor k_flat    = k.view({d * kvh, T});
    Tensor v_flat    = v.view({d * kvh, T});
    attention_projection(u, p, q_flat, gate_flat, k_flat, v_flat, work_, s);

    Tensor qn = roots.normalized_query.view({d, qh, T});
    Tensor kn = roots.normalized_key.view({d, kvh, T});
    ops::rmsnorm(q, p.query_norm, config_.rms_norm_eps, true, qn, s);
    ops::rmsnorm(k, p.key_norm, config_.rms_norm_eps, true, kn, s);
    const Tensor& cache_positions =
        active_cache_positions_ != nullptr ? *active_cache_positions_ : io_.pos;
    const Tensor& rope_positions =
        active_rope_positions_ != nullptr ? *active_rope_positions_ : io_.rope_pos;
    const Tensor& kv_table_rows =
        active_kv_table_rows_ != nullptr ? *active_kv_table_rows_ : io_.text_kv_table_row;
    Tensor rope_for_op = active_sequence_batch_ != 0 ? rope_positions.view({T}) : rope_positions;
    text_rope(rope_for_op, *config_.rope_parameters, qn, kn, s);

    Tensor attended = roots.attention.view({d, qh, T});
    const Tensor positions_batch = cache_positions.view({width, batch});
    const auto cache             = attention_cache_view(fidx);
    const Tensor& index_pages =
        mtp_block_ ? qwen4_->mtp_index_pages : qwen4_->qsa.layer(static_cast<std::uint32_t>(fidx));
    const Tensor& pooled_pages = mtp_block_ ? qwen4_->mtp_pooled_pages
                                            : qwen4_->qsa.pooled_layer(static_cast<std::uint32_t>(fidx));
    const auto geometry        = qsa_geometry(config_);
    const Tensor valid_columns =
        active_valid_columns_ != nullptr ? *active_valid_columns_ : Tensor{};

    // Host-resident Main KV: this layer's Device block cache drops the blocks of the positions the
    // K/V append below overwrites (the dense and sparse routes both append), so a resident block
    // always equals the paged planes. The draft layer keeps its KV on the Device.
    const ops::QsaHotCacheLayer* hot =
        mtp_block_ ? nullptr : qwen4_->qsa.hot_layer(static_cast<std::uint32_t>(fidx));
    if (hot != nullptr) {
        ops::qsa_hot_invalidate(*hot, positions_batch, valid_columns, kv_table_rows,
                                cache.block_tables, s);
    }

    // Index keys are stored for every token so later long-context steps can select them.
    Tensor index_key = roots.index_key;
    project(u, p.indexer->key, index_key, work_, s);
    // The append also keeps the pooled key plane current: every block a live column completes is
    // re-pooled, so select reads cached pooled keys instead of re-pooling the whole context.
    ops::qsa_index_append(index_key.view({di, width, batch}), positions_batch, valid_columns,
                          kv_table_rows, index_pages, pooled_pages, cache.block_tables,
                          p.indexer->key_norm, geometry, Tensor{}, Tensor{}, s);

    const bool sparse = active_causal_attention_envelope_->max_visible_keys >
                        qsa.dense_equivalent_extent();
    if (!sparse) {
        // Every visible key is selected up to the dense-equivalent extent: QSA is dense attention.
        dense_causal_attention(qn, kn, v, attended, fidx);
    } else {
        // causal_softmax_attention appends K/V itself; the sparse route appends explicitly.
        if (active_sequence_batch_ != 0 || mtp_block_) {
            ops::kv_cache_append(kn.view({d, kvh, width, batch}), v.view({d, kvh, width, batch}),
                                 positions_batch, valid_columns, kv_table_rows, cache, s);
        } else {
            if (!kv_.valid()) {
                throw std::logic_error("QSA prefill requires the sequence KV view");
            }
            ops::kv_cache_append(kn, v, cache_positions,
                                 kv_.layer_view(static_cast<std::uint32_t>(fidx)), s);
        }
        const auto select   = workspace::qsa_selection(work_, config_, T);
        Tensor index_query  = select.index_query;
        project(u, p.indexer->query, index_query, work_, s);
        Tensor query4    = index_query.view({di, ih, width, batch});
        Tensor prepared4 = select.prepared_query.view({di, ih, width, batch});
        // The pooled index keys rotate with their 1-D sequence position (there is no RoPE-position
        // plane), so the query takes its sequence position too: relative offsets are then exact
        // within an image-free span and differ from MRoPE only across image spans (docs/maintainer/
        // qwen4-model.md, Vision). Without images sequence and RoPE positions are equal.
        ops::qsa_prepare_query(query4, p.indexer->query_norm, cache_positions.view({T}),
                               geometry.rotary_dim, geometry.theta, geometry.eps, prepared4, s);
        Tensor selected = select.selected.view({geometry.max_selected(), width, batch});
        Tensor counts   = select.counts.view({width, batch});
        ops::qsa_select(prepared4, positions_batch, kv_table_rows, pooled_pages, cache.block_tables,
                        geometry,
                        static_cast<std::int32_t>(active_causal_attention_envelope_->max_visible_keys),
                        work_, selected, counts, s);
        // Wide calls (prefill chunks) select most of the context across their columns, far more
        // blocks than a per-layer cache holds: they fill the one staging cache from empty for this
        // layer, so the union is read over PCIe once. Narrow calls (decode, verify) keep using the
        // layer's persistent cache.
        const ops::QsaHotCacheLayer* stage = hot != nullptr ? qwen4_->qsa.hot_stage() : nullptr;
        if (stage != nullptr && T > kHotStageMinColumns) {
            ops::qsa_hot_flush(*stage, s);
            hot = stage;
        }
        if (hot != nullptr) {
            // Make the selected blocks resident (misses are read from the host planes here, hits
            // cost nothing); attention then reads every resident block from the Device cache.
            ops::qsa_hot_resolve(*hot, *qwen4_->qsa.hot_scratch, selected, counts, kv_table_rows,
                                 cache, s);
        }
        Tensor q_batch = qn.view({d, qh, width, batch});
        Tensor a_batch = attended.view({d, qh, width, batch});
        ops::qsa_sparse_attention(
            q_batch, selected, counts, kv_table_rows, cache,
            static_cast<float>(1.0 / std::sqrt(static_cast<double>(a.head_dim))), work_, a_batch,
            s, hot);
    }
    ops::sigmoid_mul(gate, attended, s);
    hyper_project_inject(attended.view({d * qh, T}), p.output, y, inject, x);
}

void TextContext::hyper_gdn(const GdnParameters& p, const Tensor& u, Tensor& y, int gidx,
                            Phase ph, const Tensor& inject, Tensor& x) {
    const int T    = u.ne[1];
    const auto ctl = workspace::hyper_gdn_control(work_, config_, T);
    Tensor g       = ctl.g;
    Tensor beta    = ctl.beta;
    gdn_control(u, p, g, beta, work_, ctx_.execution_view());
    const Tensor normalized = gdn_core(p, u, g, beta, gidx, ph);
    hyper_project_inject(normalized, p.output, y, inject, x);
}

void TextContext::hyper_block(const BlockParameters& block, Tensor& x, Phase ph, std::size_t layer,
                              int compact, std::uint32_t& ple_index) {
    cudaStream_t s      = ctx_.stream;
    const auto& hyper_b = *block.hyper;
    const int T         = x.ne[1];
    if (hyper_b.ple) {
        auto scope = work_.scope();
        hyper_ple(*hyper_b.ple, ple_index++, x, ph);
    }
    {
        auto scope        = work_.scope();
        const auto branch = workspace::hyper_branch(work_, config_, T);
        Tensor mixed      = branch.mixed;
        Tensor inject     = branch.inject;
        gated_residual(config_, hyper_b.mixer_residual, x, mixed, &inject, work_, s);
        Tensor y = workspace::hyper_output(work_, config_, T);
        if (const auto* attention = std::get_if<AttentionParameters>(&block.mixer)) {
            hyper_attention(*attention, mixed, y, compact, inject, x);
        } else {
            hyper_gdn(std::get<GdnParameters>(block.mixer), mixed, y, compact, ph, inject, x);
        }
    }
    {
        auto scope        = work_.scope();
        const auto branch = workspace::hyper_branch(work_, config_, T);
        Tensor mixed      = branch.mixed;
        Tensor inject     = branch.inject;
        gated_residual(config_, hyper_b.ffn_residual, x, mixed, &inject, work_, s);
        Tensor y = workspace::hyper_output(work_, config_, T);
        // The sparse MoE stores its branch output; a dense FFN adds into a zeroed buffer.
        const auto* moe_weights = std::get_if<ops::SparseMoeWeights>(&block.ffn);
        const bool moe          = moe_weights != nullptr;
        if (moe && !mtp_block_ && ops::sparse_moe_inject_supported(T)) {
            // One column of the main stack: the MoE's last kernel injects its rows itself.
            auto call = work_.scope();
            WorkspaceArena scratch(work_.alloc_bytes(ffn_workspace_bytes(block.ffn, T, T)));
            ops::sparse_moe_inject(mixed, *moe_weights, inject, x,
                                   next_projection_hints(static_cast<int>(layer)), scratch, s);
            return;
        }
        if (!moe) { ops::zero_fill(y.data, y.bytes(), s); }
        ffn(mixed, block.ffn, y, next_projection_hints(static_cast<int>(layer)), work_, s, false,
            moe ? ops::SparseMoeEpilogue::Store : ops::SparseMoeEpilogue::AddResidual);
        ops::hyper_connection_inject(y, inject, x, s);
    }
}


void TextContext::hyper_layers(Tensor& x, Phase ph) {
    const bool prefill      = ph == Phase::Prefill;
    std::uint32_t ple_index = 0;
    // A decode or verify pass of few columns streams each layer's weights once beside the kernels
    // that leave the memory idle: at a layer's start a lane reads what the layer's kernels come
    // to after the mixer's input projections, then the next layer's first ones, into L2.
    ReadAheadLanes* const lanes = qwen4_ != nullptr ? qwen4_->read_ahead : nullptr;
    const bool ahead = lanes != nullptr && !prefill && lanes->reads(x.ne[1]);
    if (ahead) { lanes->begin(); }
    const std::size_t layer_count = parameters_.text.layers.size();
    for (std::size_t layer = 0; layer < layer_count; ++layer) {
        if (ahead) {
            ReadAheadSpans spans;
            const auto& own = parameters_.text.layers[layer];
            std::int64_t consumed_first = 0;
            // A PLE layer streams its two projections (42 MB) before its mixer: the launch before
            // it reads those instead of the layer's head, which would not survive them in L2, and
            // this launch reads the head first, while the PLE kernels run.
            if (own.hyper->ple) {
                add_head_spans(spans, own);
                for (int i = 0; i < spans.count; ++i) { consumed_first += spans.items[std::size_t(i)].bytes; }
            }
            add_tail_spans(spans, own);
            if (layer + 1 < layer_count) {
                const auto& next = parameters_.text.layers[layer + 1];
                if (next.hyper->ple) {
                    spans.add(next.hyper->ple->key_projection.weight);
                    spans.add(next.hyper->ple->value_projection.weight);
                } else {
                    add_head_spans(spans, next);
                }
            }
            lanes->launch(spans, ctx_.stream, consumed_first);
        }
        const auto& block  = parameters_.text.layers[layer];
        const bool full    = config_.layer_types[layer] == MixerKind::FullAttention;
        const auto compact = dimension(config_.compact_layer_indices[layer]);
        nvtx::ScopedRange layer_range(
            full ? (prefill ? nvtx::Name::PrefillLayerFull : nvtx::Name::VerifyLayerFull)
                 : (prefill ? nvtx::Name::PrefillLayerGdn : nvtx::Name::VerifyLayerGdn),
            full ? nvtx::Category::Attention : nvtx::Category::Gdn, layer);
        try {
            hyper_block(block, x, ph, layer, compact, ple_index);
        } catch (const std::exception& error) {
            throw std::runtime_error("text/layers/" + std::to_string(layer) +
                                     (prefill ? " prefill" : " verify") +
                                     " columns=" + std::to_string(x.ne[1]) + ": " + error.what());
        }
    }
    // A capture ends with every stream it forked joined.
    if (ahead) { lanes->join(ctx_.stream); }
}

// Derived from sybrix ninfer-flash-next@a2fd69b (Apache-2.0): qwen4_exp_mtp_core, the draft stem
// structure (embedding/hidden norms, one hidden projection over [H,S*T] plus a broadcast embedding
// projection injection, then one hyper block on the draft cache).
void TextContext::hyper_mtp_core(const Tensor& ids, const Tensor& hidden,
                                 const Tensor* input_embeddings, Tensor& streams) {
    const auto& m    = *mtp_->hyper;
    cudaStream_t s   = ctx_.stream;
    const auto h     = dimension(config_.hidden_size);
    const auto count = dimension(config_.hyper_connection->streams);
    const int T      = static_cast<int>(ids.numel());
    if (qwen4_ == nullptr || qwen4_->stream_ones.data == nullptr || qwen4_->stream_ones.ne[1] < T ||
        qwen4_->mtp_index_pages.data == nullptr || qwen4_->mtp_pooled_pages.data == nullptr) {
        throw std::logic_error("Qwen4 MTP requires the runtime stream broadcast and index plane");
    }
    {
        auto stem        = work_.scope();
        const auto roots = workspace::hyper_mtp_stem(work_, config_, T, input_embeddings == nullptr);
        Tensor emb;
        if (input_embeddings != nullptr) {
            emb = input_embeddings->view({h, T});
        } else {
            emb = roots.embedding;
            ops::embedding(ids.view({T}), *embed_, emb, s);
        }
        Tensor e          = roots.normalized_embedding;
        Tensor normalized = roots.normalized_hidden;
        ops::rmsnorm(emb, mtp_->embedding_norm, config_.rms_norm_eps, true, e, s);
        ops::rmsnorm(hidden.view({h * count, T}), mtp_->hidden_norm, config_.rms_norm_eps, true,
                     normalized, s);
        Tensor projected = roots.projected_embedding;
        project(e, m.embedding_projection, projected, work_, s);
        // Stream s of every column: hidden_projection(normalized_s) + embedding_projection(e).
        Tensor stream_columns = streams.view({h, count * T});
        project(normalized.view({h, count * T}), m.hidden_projection, stream_columns, work_, s);
        const Tensor ones = qwen4_->stream_ones.slice(1, 0, T);
        ops::hyper_connection_inject(projected, ones, streams, s);
    }
    const Tensor& kv_table_rows = active_backend_kv_table_rows_ != nullptr
                                      ? *active_backend_kv_table_rows_
                                      : io_.backend_kv_table_row;
    struct BlockBinding {
        bool& flag;
        const Tensor*& rows;
        const Tensor* previous;
        ~BlockBinding() {
            flag = false;
            rows = previous;
        }
    } block_binding{mtp_block_, active_kv_table_rows_, active_kv_table_rows_};
    mtp_block_            = true;
    active_kv_table_rows_ = &kv_table_rows;
    std::uint32_t no_ple = 0;
    hyper_block(m.layer, streams, Phase::Verify, parameters_.text.layers.size(), 0, no_ple);
}

// ---- Startup sizing ---------------------------------------------------------------------------

namespace {

std::size_t hyper_block_workspace_bytes(const TextConfig& config, const BlockParameters& block,
                                        const HyperWorkspaceQuery& q) {
    const auto& hyper_b = block.hyper.value();
    const auto first    = q.first;
    const auto last     = q.last;
    if (first <= 0 || last < first || q.batch <= 0 || q.min_width <= 0 ||
        q.max_width < q.min_width) {
        throw std::invalid_argument("hyper layer workspace: invalid column interval");
    }
    WorkspaceLayoutBuilder layout;
    const auto scratch = [&layout](std::size_t bytes) {
        if (bytes == 0) { return; }
        auto scope = layout.scope();
        (void)layout.alloc_bytes(bytes);
    };
    if (hyper_b.ple) {
        auto stage = layout.scope();
        (void)workspace::ple(layout, config, last);
        scratch(ple_scratch_bytes(*hyper_b.ple, first, last));
    }
    {
        auto stage = layout.scope();
        (void)workspace::hyper_branch(layout, config, last);
        {
            auto residual = layout.scope();
            (void)workspace::gated_residual(layout, config, last, true);
            scratch(gated_residual_scratch_bytes(hyper_b.mixer_residual, first, last));
        }
        (void)workspace::hyper_output(layout, config, last);
        if (const auto* attention = std::get_if<AttentionParameters>(&block.mixer)) {
            const auto& a   = *config.attention;
            const auto& qsa = *config.qsa;
            const ops::AttentionHeadGeometry geometry{dimension(a.head_dim),
                                                      dimension(a.num_attention_heads),
                                                      dimension(a.num_key_value_heads)};
            (void)workspace::hyper_attention(layout, config, last);
            scratch(attention_projection_workspace_bytes(*attention, first, last));
            scratch(linear_scratch(attention->indexer->key, first, last));
            const auto extent = qsa.dense_equivalent_extent();
            if (q.envelope.min_visible_keys <= extent) {
                const ops::CausalAttentionExecutionEnvelope dense{
                    q.envelope.min_visible_keys, std::min(q.envelope.max_visible_keys, extent)};
                scratch(ops::causal_softmax_attention_workspace_capacity_bytes(
                    geometry, q.kv_storage, dense, q.batch, q.min_width, q.max_width));
            }
            if (q.envelope.max_visible_keys > extent) {
                auto sparse = layout.scope();
                (void)workspace::qsa_selection(layout, config, last);
                scratch(linear_scratch(attention->indexer->query, first, last));
                scratch(ops::qsa_select_workspace_bytes(
                    qsa_geometry(config), last,
                    static_cast<std::int32_t>(q.envelope.max_visible_keys)));
                scratch(ops::qsa_sparse_attention_workspace_bytes(
                    geometry.query_heads, geometry.kv_heads, last));
            }
            scratch(linear_scratch(attention->output, first, last));
        } else {
            const auto& gdn = std::get<GdnParameters>(block.mixer);
            (void)workspace::hyper_gdn_control(layout, config, last);
            scratch(gdn_control_workspace_bytes(*config.gdn, dimension(config.hidden_size), first,
                                                last));
            (void)workspace::gdn_projection(layout, config, last);
            if (q.gdn_path == HyperGdnPath::Snapshot) {
                scratch(gdn_snapshot_workspace_bytes(gdn, *config.gdn, q.batch, q.min_width,
                                                     q.max_width));
            } else if (q.gdn_path == HyperGdnPath::Record) {
                scratch(gdn_record_workspace_bytes(gdn, *config.gdn, q.batch, q.min_width,
                                                   q.max_width));
            } else {
                (void)workspace::gdn_prefill_conv(layout, config, last);
                scratch(gdn_projection_workspace_bytes(gdn, first, last));
            }
            (void)workspace::gdn_recurrent_output(layout, config, last);
            if (q.gdn_path == HyperGdnPath::Prefill) {
                scratch(ops::gated_delta_net_workspace_capacity_bytes(
                    dimension(config.gdn->linear_num_key_heads),
                    dimension(config.gdn->linear_num_value_heads), true, first, last));
            }
            (void)workspace::gdn_normalized_output(layout, config, last);
            scratch(linear_scratch(gdn.output, first, last));
        }
    }
    {
        auto stage = layout.scope();
        (void)workspace::hyper_branch(layout, config, last);
        {
            auto residual = layout.scope();
            (void)workspace::gated_residual(layout, config, last, true);
            scratch(gated_residual_scratch_bytes(hyper_b.ffn_residual, first, last));
        }
        (void)workspace::hyper_output(layout, config, last);
        scratch(ffn_workspace_bytes(block.ffn, first, last));
    }
    return layout.peak_bytes(1);
}

} // namespace

std::size_t hyper_layer_workspace_bytes(const Parameters& parameters, std::size_t layer,
                                        const HyperWorkspaceQuery& q) {
    return hyper_block_workspace_bytes(parameters.model.config().text,
                                       parameters.text.layers.at(layer), q);
}

std::size_t hyper_mtp_block_workspace_bytes(const Parameters& parameters,
                                            const HyperWorkspaceQuery& q) {
    return hyper_block_workspace_bytes(parameters.model.config().text,
                                       parameters.mtp->hyper.value().layer, q);
}

std::size_t hyper_mtp_stem_workspace_bytes(const Parameters& parameters, std::int32_t first,
                                           std::int32_t last, bool allocate_embedding) {
    const auto& config = parameters.model.config().text;
    const auto& m      = parameters.mtp->hyper.value();
    const auto streams = static_cast<std::int32_t>(config.hyper_connection->streams);
    WorkspaceLayoutBuilder layout;
    (void)workspace::hyper_mtp_stem(layout, config, last, allocate_embedding);
    const auto scratch = std::max(linear_scratch(m.embedding_projection, first, last),
                                  linear_scratch(m.hidden_projection, first * streams,
                                                 last * streams));
    if (scratch != 0) {
        auto scope = layout.scope();
        (void)layout.alloc_bytes(scratch);
    }
    return layout.peak_bytes(1);
}

std::size_t hyper_mtp_final_workspace_bytes(const Parameters& parameters, std::int32_t first,
                                            std::int32_t last) {
    const auto& config = parameters.model.config().text;
    WorkspaceLayoutBuilder layout;
    (void)workspace::post_mixer_hidden(layout, config, last); // the [H,last] mixed output
    auto residual = layout.scope();
    (void)workspace::gated_residual(layout, config, last, false);
    const auto bytes =
        gated_residual_scratch_bytes(parameters.mtp->hyper.value().final_residual, first, last);
    if (bytes != 0) {
        auto scope = layout.scope();
        (void)layout.alloc_bytes(bytes);
    }
    return layout.peak_bytes(1);
}

std::size_t hyper_final_workspace_bytes(const Parameters& parameters, std::int32_t first,
                                        std::int32_t last) {
    const auto& config = parameters.model.config().text;
    WorkspaceLayoutBuilder layout;
    (void)workspace::post_mixer_hidden(layout, config, last); // the [H,last] mixed output
    auto residual = layout.scope();
    (void)workspace::gated_residual(layout, config, last, false);
    const auto bytes = gated_residual_scratch_bytes(*parameters.text.final_residual, first, last);
    if (bytes != 0) {
        auto scope = layout.scope();
        (void)layout.alloc_bytes(bytes);
    }
    return layout.peak_bytes(1);
}

} // namespace ninfer::models::qwen3_5::execution
