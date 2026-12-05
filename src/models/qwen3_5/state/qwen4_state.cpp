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
                                  std::uint32_t record_columns) {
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
    return out;
}

Qwen4State::Qwen4State(DeviceSpan backing, const Qwen4StateLayout& layout,
                       const TextConfig& config, const StateImageDevicePool& states,
                       const PagedKVCache& text_kv, const PagedKVCache* mtp_kv,
                       cudaStream_t stream)
    : stream_ones_(layout.stream_ones.bind(backing)) {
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
        ple_staging_bytes_   = layout.ple_staging_bytes;
    }
    const std::vector<float> ones(static_cast<std::size_t>(stream_ones_.numel()), 1.0F);
    CUDA_CHECK(cudaMemcpyAsync(stream_ones_.data, ones.data(), stream_ones_.bytes(),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

} // namespace ninfer::models::qwen3_5
