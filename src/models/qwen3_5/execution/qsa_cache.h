#pragma once

#include "core/tensor.h"

#include <cstdint>
#include <span>
#include <stdexcept>

namespace ninfer::models::qwen3_5::execution {

/**
 * Qwen4 QSA index-key planes of the Main KV cache (include/ninfer/ops/qsa.h). KV planning (the
 * state owner) places one BF16 plane [Di,64,1,pages] per full-attention layer next to that
 * layer's K/V planes; the planes share the Main K/V block tables, so execution takes the block
 * tables from the layer's PagedKVBatchLayerView and only the plane from here.
 */
struct QsaCacheView {
    // Indexed by the compact full-attention layer index (TextConfig::compact_layer_indices).
    std::span<const Tensor> index_pages;

    [[nodiscard]] const Tensor& layer(std::uint32_t compact) const {
        if (compact >= index_pages.size()) {
            throw std::logic_error("QSA index plane is not bound for this attention layer");
        }
        return index_pages[compact];
    }
};

} // namespace ninfer::models::qwen3_5::execution
