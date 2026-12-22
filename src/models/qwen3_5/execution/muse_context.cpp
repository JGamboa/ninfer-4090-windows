// Muse Glimmer text execution through the Program's TextContext: embedding, the 52 layers of
// muse_text.h, the final norm and the soft-capped fractional-Q4 output head, for prefill chunks and
// ordinary decode batches. docs/maintainer/muse-glimmer-model.md, "Execution".
#include "models/qwen3_5/program/internal.h"
#include "models/qwen3_5/execution/text.h"
#include "models/qwen3_5/execution/linear.h"
#include "models/qwen3_5/execution/muse_probe.h"
#include "models/qwen3_5/execution/muse_text.h"
#include "models/qwen3_5/execution/workspace.h"

#include "ninfer/ops/argmax.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/logit_softcap.h"
#include "ninfer/ops/position.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/rmsnorm_noweight.h"
#include "ninfer/ops/scalar.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace ninfer::models::qwen3_5::execution {
namespace {

void upload_i32(std::int32_t value, Tensor& destination, cudaStream_t stream) {
    CUDA_CHECK(cudaMemcpyAsync(destination.data, &value, sizeof(value), cudaMemcpyHostToDevice,
                               stream));
}

Tensor window(Tensor& t, std::int32_t cols) {
    if (cols <= 0 || t.ne[1] < cols || t.ne[2] != 1 || t.ne[3] != 1) {
        throw std::invalid_argument("Muse matrix window shape mismatch");
    }
    return t.slice(1, 0, cols);
}

MuseProbe g_probe;

} // namespace

void set_muse_probe(const MuseProbe& probe) noexcept { g_probe = probe; }

const MuseProbe& muse_probe() noexcept { return g_probe; }

MuseLayerGeometry TextContext::muse_geometry(std::size_t layer) const {
    const auto& muse = *config_.muse;
    MuseLayerGeometry g;
    g.hidden       = dimension(config_.hidden_size);
    g.intermediate = dimension(std::get<DenseConfig>(config_.ffn).intermediate_size);
    g.eps          = config_.rms_norm_eps;
    g.post_eps     = muse.post_norm_eps;
    g.q_scale      = muse.qk_scale_factor;
    g.rope_theta   = muse.rope_theta;
    g.window       = muse.sliding_window;
    g.sliding      = config_.layer_types[layer] == MixerKind::SlidingAttention;
    return g;
}

ops::MuseKvCacheView TextContext::muse_cache_view(std::size_t layer) const {
    const auto compact = static_cast<std::uint32_t>(config_.compact_layer_indices[layer]);
    ops::MuseKvCacheView view;
    if (config_.layer_types[layer] == MixerKind::SlidingAttention) {
        if (muse_rings_ == nullptr) {
            throw std::logic_error("Muse sliding-window rings are not bound to the TextContext");
        }
        const CyclicKVCacheLayerView ring = muse_rings_->layer_view(compact);
        view.storage       = ops::MuseKvStorage::SlidingRingBF16;
        view.k             = ring.k;
        view.v             = ring.v;
        view.ring_capacity = ring.padded_capacity;
        return view;
    }
    if (batch_text_kv_ == nullptr) {
        throw std::logic_error("Muse global KV pool is not bound to the TextContext");
    }
    const PagedKVBatchLayerView paged = batch_text_kv_->batch_layer_view(compact);
    view.k            = paged.k_pages;
    view.v            = paged.v_pages;
    view.block_tables = paged.block_tables;
    if (paged.storage == KvCacheStorage::MuseBFloat16) {
        view.storage = ops::MuseKvStorage::PagedBF16;
    } else if (paged.storage == KvCacheStorage::Int4Group32) {
        view.storage = ops::MuseKvStorage::PagedInt4G32;
        view.k_meta  = paged.k_scale_pages;
        view.v_meta  = paged.v_scale_pages;
    } else {
        throw std::logic_error("Muse global KV storage is neither bf16 nor int4");
    }
    return view;
}

void TextContext::muse_run_layers(Tensor& x, std::int32_t tokens, std::int32_t batch,
                                  const Tensor& positions, const Tensor& ring_rows,
                                  const Tensor& kv_rows, std::uint32_t max_keys,
                                  const Tensor* valid_columns, DFlashFeatureSink* sink) {
    const ops::MuseAttentionEnvelope envelope{max_keys};
    const MuseProbe& probe = muse_probe();
    const bool sparse_global =
        batch_text_kv_ != nullptr && batch_text_kv_->global_attention().sparse();
    for (std::size_t layer = 0; layer < parameters_.text.muse_layers.size(); ++layer) {
        const MuseLayerGeometry geometry = muse_geometry(layer);
        const ops::MuseKvCacheView cache = muse_cache_view(layer);
        MuseSparseGlobal sparse;
        if (sparse_global && !geometry.sliding) {
            const GlobalAttentionOptions& g = batch_text_kv_->global_attention();
            sparse.summary = batch_text_kv_->summary_pages(
                static_cast<std::uint32_t>(config_.compact_layer_indices[layer]));
            sparse.selection      = ops::MuseSparseSelection{.top_blocks   = g.top_blocks,
                                                             .sink_blocks  = g.sink_blocks,
                                                             .local_blocks = g.local_blocks,
                                                             .tile_columns = g.tile_columns,
                                                             .shortlist_blocks = g.shortlist_blocks};
        }
        try {
            muse_layer(geometry, parameters_.text.muse_layers[layer], tokens, batch, positions,
                       geometry.sliding ? ring_rows : kv_rows, cache, envelope, x, work_,
                       ctx_.stream, valid_columns,
                       sparse_global && !geometry.sliding ? &sparse : nullptr);
        } catch (const std::exception& error) {
            throw std::runtime_error("text/layers/" + std::to_string(layer) +
                                     " columns=" + std::to_string(x.ne[1]) + ": " + error.what());
        }
        if (sink != nullptr) { sink->capture_layer(static_cast<int>(layer), x, ctx_.stream); }
        if (probe.observe_summary != nullptr && sparse_global && !geometry.sliding) {
            probe.observe_summary(probe.summary_user, static_cast<int>(layer), positions, kv_rows,
                                  valid_columns, cache, sparse.summary, ctx_.stream);
        }
        if (probe.observe != nullptr) {
            probe.observe(probe.user, "layer", static_cast<int>(layer), muse_probe_position_, x,
                          ctx_.stream);
        }
    }
}

void TextContext::muse_embed(const Tensor& ids, Tensor& x) {
    auto scope      = work_.scope();
    Tensor gathered = work_.alloc(DType::BF16, {x.ne[0], x.ne[1]});
    ops::embedding(ids, *embed_, gathered, ctx_.stream);
    ops::rmsnorm_noweight(gathered, config_.rms_norm_eps, x, ctx_.stream);
}

void TextContext::muse_head(const Tensor& normalized, Tensor& logits) {
    project(normalized, *lm_head_, logits, work_, ctx_.stream);
    ops::logit_softcap(logits, config_.muse->output_multiplier, config_.muse->logit_softcap,
                       ctx_.stream);
}

PrefillChunkResult TextContext::muse_prefill(std::span<const int> ids, std::uint32_t chunk_base,
                                             bool finalize_at_end, DFlashFeatureSink* sink) {
    runtime::ExecutionTimingRecorder timing;
    if (ids.empty()) { throw std::invalid_argument("TextContext::prefill requires tokens"); }
    if (ids.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) ||
        static_cast<std::uint64_t>(chunk_base) + ids.size() >
            static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error("TextContext::prefill token count exceeds int32");
    }
    cudaStream_t s      = ctx_.stream;
    const int T         = static_cast<int>(ids.size());
    const int base_i    = static_cast<int>(chunk_base);
    const std::int64_t split_abs = prefill_split_frontier_;
    const std::int64_t base64    = base_i;
    const bool has_split = split_abs > base64 && split_abs <= base64 + static_cast<std::int64_t>(T);
    const int split_rel  = has_split ? static_cast<int>(split_abs - base64) : -1;
    int len              = std::min(static_cast<int>(prefill_chunk_), T);
    if (split_rel > 0 && split_rel < len) { len = split_rel; }
    work_.reset();
    const bool is_last = finalize_at_end && len == T;
    ops::set_i32_scalar(io_.rope_delta, 0, s);

    {
        const auto roots = workspace::text_prefill_roots(work_, config_, len, 0, 0);
        Tensor ids_device = roots.ids;
        CUDA_CHECK(cudaMemcpyAsync(ids_device.data, ids.data(), ids_device.bytes(),
                                   cudaMemcpyHostToDevice, s));
        Tensor positions = roots.positions;
        ops::fill_i32_positions(positions, base_i, s);
        Tensor positions_2d = positions.view({len, 1});
        Tensor ring_rows    = work_.alloc(DType::I32, {1});
        upload_i32(linear_state_destination_slot_, ring_rows, s);

        Tensor x = roots.residual;
        muse_probe_position_ = base_i;
        muse_embed(ids_device, x);
        if (muse_probe().observe != nullptr) {
            muse_probe().observe(muse_probe().user, "embedding", -1, base_i, x, s);
        }
        if (sink != nullptr) { sink->begin(x); }
        muse_run_layers(x, len, 1, positions_2d, ring_rows, io_.text_kv_table_row,
                        static_cast<std::uint32_t>(base_i + len), nullptr, sink);
        if (sink != nullptr) { sink->capture_positions(positions, s); }

        Tensor xf = prefill_hidden_.data != nullptr
                        ? window(prefill_hidden_, len)
                        : work_.alloc(DType::BF16, {dimension(config_.hidden_size), len});
        ops::rmsnorm(x, *final_norm_, config_.rms_norm_eps, false, xf, s);
        if (muse_probe().observe != nullptr) {
            muse_probe().observe(muse_probe().user, "final_norm", -1, base_i, xf, s);
        }
        if (is_last) {
            Tensor last_xf = xf.slice(1, len - 1, 1);
            Tensor logits  = window(io_.logits, 1);
            muse_head(last_xf, logits);
            if (muse_probe().observe != nullptr) {
                muse_probe().observe(muse_probe().user, "logits", -1, base_i + len - 1, logits, s);
            }
            ops::set_i32_scalar(io_.pos, base_i + T, s);
            ops::set_i32_scalar(io_.rope_pos, base_i + T, s);
            if (sampling_config_ != nullptr) {
                ops::sample(logits, io_.token,
                            dimension(parameters_.model.resources().public_token_count),
                            sampling_config_, io_.pos, ops::kSamplePurposePrefill, work_, s);
            } else {
                ops::argmax(logits, io_.token,
                            dimension(parameters_.model.resources().public_token_count), s);
            }
        }
        if (split_rel > 0 && len == split_rel && rewrite_checkpoint_hidden_output_ != nullptr) {
            const Tensor checkpoint_hidden = xf.slice(1, len - 1, 1);
            CUDA_CHECK(cudaMemcpyAsync(rewrite_checkpoint_hidden_output_->data,
                                       checkpoint_hidden.data, checkpoint_hidden.bytes(),
                                       cudaMemcpyDeviceToDevice, s));
        }
    }
    prefill_split_frontier_ = -1;
    if (sink != nullptr) {
        work_.reset();
        sink->consume_prefill_chunk(len, split_rel > 0 && len == split_rel);
    }

    timing.begin_wait();
    ctx_.synchronize();
    timing.end_wait();
    work_.reset();
    return PrefillChunkResult{.processed_tokens = static_cast<std::uint32_t>(len),
                              .finalized        = finalize_at_end && len == T,
                              .timing           = timing.finish()};
}

void TextContext::muse_decode_batch(const Tensor& ids, const Tensor& cache_positions,
                                    const Tensor& kv_table_rows,
                                    const Tensor& state_destination_slots,
                                    ops::CausalAttentionExecutionEnvelope envelope, Tensor& hidden,
                                    Tensor& logits) {
    const std::int32_t batch = ids.ne[0];
    cudaStream_t stream      = ctx_.stream;
    work_.reset();
    {
        Tensor x = work_.alloc(DType::BF16, {dimension(config_.hidden_size), batch});
        muse_probe_position_ = -1; // decode rows are not a contiguous prompt
        muse_embed(ids, x);
        const Tensor positions = cache_positions.view({1, batch});
        muse_run_layers(x, 1, batch, positions, state_destination_slots, kv_table_rows,
                        envelope.max_visible_keys);
        ops::rmsnorm(x, *final_norm_, config_.rms_norm_eps, false, hidden, stream);
        muse_head(hidden, logits);
        if (muse_probe().observe_step != nullptr) {
            muse_probe().observe_step(muse_probe().step_user, "decode", 1, positions, logits,
                                      stream);
        }
    }
    work_.reset();
}

void TextContext::muse_verify_batch(const Tensor& ids, const Tensor& cache_positions,
                                    const Tensor& valid_columns, const Tensor& kv_table_rows,
                                    const Tensor& ring_rows,
                                    ops::CausalAttentionExecutionEnvelope envelope, Tensor& hidden,
                                    Tensor& logits, Tensor& target_tokens,
                                    DFlashFeatureSink* sink) {
    const std::int32_t width   = ids.ne[0];
    const std::int32_t batch   = ids.ne[1];
    const std::int32_t columns = width * batch;
    cudaStream_t stream        = ctx_.stream;
    work_.reset();
    {
        Tensor x = work_.alloc(DType::BF16, {dimension(config_.hidden_size), columns});
        muse_probe_position_ = -1;
        muse_embed(ids.view({columns}), x);
        if (sink != nullptr) { sink->begin(x); }
        muse_run_layers(x, width, batch, cache_positions, ring_rows, kv_table_rows,
                        envelope.max_visible_keys, &valid_columns, sink);
        if (sink != nullptr) { sink->capture_positions(cache_positions, stream); }
        Tensor flat_hidden = hidden.view({dimension(config_.hidden_size), columns});
        ops::rmsnorm(x, *final_norm_, config_.rms_norm_eps, false, flat_hidden, stream);
        Tensor flat_logits = logits.view({dimension(config_.vocab_size), columns});
        muse_head(flat_hidden, flat_logits);
        if (muse_probe().observe_step != nullptr) {
            muse_probe().observe_step(muse_probe().step_user, "verify", width, cache_positions,
                                      flat_logits, stream);
        }
        Tensor flat_tokens = target_tokens.view({columns});
        ops::argmax(flat_logits, flat_tokens,
                    dimension(parameters_.model.resources().public_token_count), stream);
    }
    work_.reset();
}

std::size_t muse_text_workspace_bytes(const TextConfig& config, std::int32_t tokens,
                                      std::int32_t batch, std::uint32_t max_keys,
                                      const GlobalAttentionOptions& global_attention) {
    MuseLayerGeometry sliding;
    sliding.hidden       = dimension(config.hidden_size);
    sliding.intermediate = dimension(std::get<DenseConfig>(config.ffn).intermediate_size);
    sliding.window       = config.muse->sliding_window;
    sliding.sliding      = true;
    MuseLayerGeometry global = sliding;
    global.sliding           = false;
    const ops::MuseSparseSelection selection{.top_blocks   = global_attention.top_blocks,
                                             .sink_blocks  = global_attention.sink_blocks,
                                             .local_blocks = global_attention.local_blocks,
                                             .tile_columns = global_attention.tile_columns,
                                             .shortlist_blocks = global_attention.shortlist_blocks};
    return std::max(muse_layer_workspace_bytes(sliding, tokens, batch, max_keys),
                    muse_layer_workspace_bytes(global, tokens, batch, max_keys,
                                               global_attention.sparse() ? &selection : nullptr));
}

} // namespace ninfer::models::qwen3_5::execution
