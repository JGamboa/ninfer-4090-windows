#include "models/qwen3_5/state/qwen4_state.h"

#include "core/device.h"
#include "ninfer/ops/ple.h"

#include <limits>
#include <stdexcept>

namespace ninfer::models::qwen3_5 {
namespace {

std::int32_t checked_dimension(std::uint64_t value, const char* label) {
    if (value == 0 || value > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error(label);
    }
    return static_cast<std::int32_t>(value);
}

} // namespace

std::optional<PleStateSpec> qwen4_ple_state_spec(const TextConfig& config) {
    if (!config.ple) { return std::nullopt; }
    if (!config.hyper_connection) {
        throw std::invalid_argument("PLE requires hyper-connection residual streams");
    }
    if (config.ple->conv_kernel != static_cast<std::uint32_t>(ops::kPleConvTaps) ||
        config.ple->layers.empty()) {
        throw std::invalid_argument("PLE convolution geometry is unsupported");
    }
    return PleStateSpec{
        .layers   = static_cast<std::uint32_t>(config.ple->layers.size()),
        .channels = checked_dimension(config.residual_width(), "PLE channel count exceeds int32"),
        .window   = ops::kPleConvState,
    };
}

std::size_t qwen4_kv_bytes_per_token_layer(const TextConfig& config, KvCacheStorage storage) {
    if (!config.attention) { throw std::invalid_argument("model has no attention geometry"); }
    const PagedKVStorageLayout layer = paged_kv_storage_layout(
        storage, checked_dimension(config.attention->head_dim, "head dimension exceeds int32"));
    // Raw index key plus the pooled key plane (one pooled vector per compress_ratio tokens).
    const std::size_t index =
        config.qsa ? static_cast<std::size_t>(config.qsa->index_head_dim) * dtype_size(DType::BF16) +
                         static_cast<std::size_t>(config.qsa->index_head_dim /
                                                  config.qsa->compress_ratio) *
                             dtype_size(DType::BF16)
                   : 0U;
    return layer.physical_bytes_per_token_head() * config.attention->num_key_value_heads + index;
}

Qwen4StateLayout plan_qwen4_state(LayoutBuilder& builder, const TextConfig& config,
                                  std::uint32_t prefill_chunk, std::uint32_t ones_columns,
                                  std::uint32_t record_columns,
                                  const Qwen4HotCacheSpec& hot_cache) {
    if (!config.hyper_connection || prefill_chunk == 0 || ones_columns == 0) {
        throw std::invalid_argument("Qwen4 state geometry is invalid");
    }
    if (config.ple && config.ple->embed_dim != kPleRowBytes) {
        throw std::invalid_argument("PLE row width must equal the round ingress row width");
    }
    constexpr std::size_t kAlignment = 256;
    const auto streams =
        checked_dimension(config.hyper_connection->streams, "stream count exceeds int32");
    Qwen4StateLayout out;
    out.ones_columns = checked_dimension(ones_columns, "stream broadcast width exceeds int32");
    out.stream_ones =
        builder.add_tensor(DType::FP32, {streams, out.ones_columns}, kAlignment, "Qwen4 stream ones");
    out.read_ahead_state = builder.add_tensor(DType::I32, {ops::kWeightReadAheadStateWords},
                                              kAlignment, "Qwen4 weight read-ahead state");
    if (config.ple && record_columns != 0) {
        const auto channels =
            checked_dimension(config.residual_width(), "PLE channel count exceeds int32");
        const auto columns = checked_dimension(record_columns, "PLE record width exceeds int32");
        for (std::size_t layer = 0; layer < config.ple->layers.size(); ++layer) {
            out.ple_records.push_back(builder.add_tensor(DType::BF16, {channels, columns},
                                                         kAlignment, "Qwen4 PLE verify records"));
        }
    }
    out.ple_staging_bytes =
        config.ple ? static_cast<std::size_t>(config.ple->embed_dim) * prefill_chunk : 0U;
    if (hot_cache.slots != 0) {
        if (!config.attention || hot_cache.layers == 0 || hot_cache.kv_heads <= 0 ||
            hot_cache.physical_pages == 0 || hot_cache.miss_capacity == 0) {
            throw std::invalid_argument("Qwen4 hot cache geometry is invalid");
        }
        const auto d     = checked_dimension(config.attention->head_dim, "head dimension exceeds int32");
        const auto blocks = checked_dimension(static_cast<std::uint64_t>(hot_cache.physical_pages) * 16U,
                                              "hot cache block count exceeds int32");
        const auto heads = hot_cache.kv_heads;
        const std::uint32_t entries = hot_cache.layers + (hot_cache.stage_slots != 0 ? 1U : 0U);
        out.hot_stage               = hot_cache.stage_slots != 0;
        for (std::uint32_t layer = 0; layer < entries; ++layer) {
            const bool stage = layer == hot_cache.layers;
            const auto slots = stage ? checked_dimension(hot_cache.stage_slots,
                                                         "hot cache stage slots exceed int32")
                                     : checked_dimension(hot_cache.slots, "hot cache slots exceed int32");
            Qwen4HotCacheLayerLayout one;
            one.k = builder.add_tensor(DType::FP8_E4M3FN, {d, 4, heads, slots}, kAlignment,
                                       "Qwen4 hot cache K");
            one.v = builder.add_tensor(DType::FP8_E4M3FN, {d, 4, heads, slots}, kAlignment,
                                       "Qwen4 hot cache V");
            one.k_scale = builder.add_tensor(DType::FP16, {1, 4, heads, slots}, kAlignment,
                                             "Qwen4 hot cache K scales");
            one.v_scale = builder.add_tensor(DType::FP16, {1, 4, heads, slots}, kAlignment,
                                             "Qwen4 hot cache V scales");
            one.slot_of  = builder.add_tensor(DType::I32, {blocks}, kAlignment, "Qwen4 hot cache slot map");
            one.block_of = builder.add_tensor(DType::I32, {slots}, kAlignment, "Qwen4 hot cache block map");
            one.stamp    = builder.add_tensor(DType::I32, {slots}, kAlignment, "Qwen4 hot cache stamps");
            out.hot_layers.push_back(one);
        }
        out.hot_marker = builder.add_tensor(DType::I32, {blocks}, kAlignment, "Qwen4 hot cache marker");
        out.hot_misses = builder.add_tensor(
            DType::I32, {checked_dimension(hot_cache.miss_capacity, "hot cache miss list exceeds int32")},
            kAlignment, "Qwen4 hot cache miss list");
        out.hot_control = builder.add_tensor(DType::I32, {16}, kAlignment, "Qwen4 hot cache control");
    }
    return out;
}

Qwen4State::Qwen4State(DeviceSpan backing, const Qwen4StateLayout& layout,
                       const TextConfig& config, const StateImageDevicePool& states,
                       const PagedKVCache& text_kv, const PagedKVCache* mtp_kv,
                       cudaStream_t stream)
    : stream_ones_(layout.stream_ones.bind(backing)) {
    read_ahead_ = std::make_unique<ReadAheadLanes>(layout.read_ahead_state.bind(backing),
                                                   kReadAheadMaxColumns, stream);
    for (std::uint32_t index = 0; index < states.ple_layers(); ++index) {
        ple_conv_states_.push_back(states.ple_conv_layer(index));
    }
    if (config.qsa) {
        if (text_kv.index_head_dim() != static_cast<std::int32_t>(config.qsa->index_head_dim)) {
            throw std::invalid_argument("Main KV has no index plane of the configured width");
        }
        if (text_kv.index_compress_ratio() != static_cast<std::int32_t>(config.qsa->compress_ratio)) {
            throw std::invalid_argument("Main KV pooled index plane has another compress ratio");
        }
        for (std::uint32_t layer = 0; layer < text_kv.layers(); ++layer) {
            index_pages_.push_back(text_kv.index_pages(layer));
            pooled_index_pages_.push_back(text_kv.pooled_index_pages(layer));
        }
    }
    for (const auto& region : layout.ple_records) { ple_records_.push_back(region.bind(backing)); }
    for (const auto& one : layout.hot_layers) {
        ops::QsaHotCacheLayer layer;
        layer.k        = one.k.bind(backing);
        layer.v        = one.v.bind(backing);
        layer.k_scale  = one.k_scale.bind(backing);
        layer.v_scale  = one.v_scale.bind(backing);
        layer.slot_of  = one.slot_of.bind(backing);
        layer.block_of = one.block_of.bind(backing);
        layer.stamp    = one.stamp.bind(backing);
        hot_layers_.push_back(layer);
    }
    hot_stage_ = layout.hot_stage;
    if (!layout.hot_layers.empty()) {
        hot_scratch_.marker  = layout.hot_marker.bind(backing);
        hot_scratch_.misses  = layout.hot_misses.bind(backing);
        hot_scratch_.control = layout.hot_control.bind(backing);
        CUDA_CHECK(cudaMemsetAsync(hot_scratch_.marker.data, 0, hot_scratch_.marker.bytes(), stream));
        CUDA_CHECK(cudaMemsetAsync(hot_scratch_.control.data, 0, hot_scratch_.control.bytes(), stream));
        for (const auto& layer : hot_layers_) { ops::qsa_hot_flush(layer, stream); }
    }
    if (mtp_kv != nullptr && config.qsa) {
        if (mtp_kv->index_head_dim() != static_cast<std::int32_t>(config.qsa->index_head_dim) ||
            mtp_kv->layers() != 1) {
            throw std::invalid_argument("MTP KV has no index plane of the configured width");
        }
        if (mtp_kv->index_compress_ratio() != static_cast<std::int32_t>(config.qsa->compress_ratio)) {
            throw std::invalid_argument("MTP KV pooled index plane has another compress ratio");
        }
        mtp_index_pages_        = mtp_kv->index_pages(0);
        mtp_pooled_index_pages_ = mtp_kv->pooled_index_pages(0);
    }
    if (layout.ple_staging_bytes != 0) {
        ple_staging_.emplace(layout.ple_staging_bytes);
        ple_staging_pointer_ = static_cast<std::uint8_t*>(ple_staging_->data());
        ple_lookahead_       = std::make_unique<execution::PleLookahead>();
        ple_staging_bytes_   = layout.ple_staging_bytes;
    }
    const std::vector<float> ones(static_cast<std::size_t>(stream_ones_.numel()), 1.0F);
    CUDA_CHECK(cudaMemcpyAsync(stream_ones_.data, ones.data(), stream_ones_.bytes(),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

void Qwen4State::flush_hot_cache(cudaStream_t stream) const {
    for (const auto& layer : hot_layers_) { ops::qsa_hot_flush(layer, stream); }
}

ops::QsaHotCacheStats Qwen4State::hot_cache_stats(cudaStream_t stream) const {
    if (hot_layers_.empty()) { return {}; }
    return ops::qsa_hot_stats(hot_scratch_, stream);
}

} // namespace ninfer::models::qwen3_5
