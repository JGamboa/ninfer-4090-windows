#pragma once

#include "core/tensor.h"
#include "ninfer/ops/qsa.h"

#include <cstdint>
#include <span>
#include <stdexcept>

namespace ninfer::models::qwen3_5::execution {

/**
 * Qwen4 QSA index planes of the Main KV cache (include/ninfer/ops/qsa.h). KV planning (the state
 * owner) places per full-attention layer a BF16 raw index-key plane [Di,64,1,pages] and a pooled
 * key plane [Di/ratio,64,1,pages] next to that layer's K/V planes; the planes share the Main K/V
 * block tables, so execution takes the block tables from the layer's PagedKVBatchLayerView and
 * only the planes from here.
 */
struct QsaCacheView {
    // Indexed by the compact full-attention layer index (TextConfig::compact_layer_indices).
    std::span<const Tensor> index_pages;
    std::span<const Tensor> pooled_pages;

    [[nodiscard]] const Tensor& layer(std::uint32_t compact) const {
        if (compact >= index_pages.size()) {
            throw std::logic_error("QSA index plane is not bound for this attention layer");
        }
        return index_pages[compact];
    }

    // Host-resident Main KV only: the Device block cache of each attention layer in compact order
    // and the state they share (empty / null when the Main KV is Device-resident).
    std::span<const ops::QsaHotCacheLayer> hot_layers;
    const ops::QsaHotCacheScratch* hot_scratch = nullptr;
    bool hot_has_stage                          = false; // hot_layers ends with the staging cache

    [[nodiscard]] const ops::QsaHotCacheLayer* hot_layer(std::uint32_t compact) const {
        const std::size_t layers = hot_layers.size() - (hot_has_stage ? 1U : 0U);
        return compact < layers ? &hot_layers[compact] : nullptr;
    }
    // Shared prefill staging cache, or null.
    [[nodiscard]] const ops::QsaHotCacheLayer* hot_stage() const {
        return hot_has_stage ? &hot_layers.back() : nullptr;
    }

    [[nodiscard]] const Tensor& pooled_layer(std::uint32_t compact) const {
        if (compact >= pooled_pages.size()) {
            throw std::logic_error("QSA pooled-key plane is not bound for this attention layer");
        }
        return pooled_pages[compact];
    }
};

} // namespace ninfer::models::qwen3_5::execution
