#pragma once

// Muse Glimmer state geometry shared by Program planning, capacity accounting and tests. Host
// arithmetic only; see docs/maintainer/muse-glimmer-model.md ("Program and state").

#include "core/paged_kv_cache.h"
#include "core/paged_kv_storage.h"
#include "models/qwen3_5/config.h"
#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace ninfer::models::qwen3_5 {

// A sliding layer's ring is written with a whole call's columns before they are attended, so it
// must hold the window plus the widest call minus one (muse_qk_prepare / muse_attention
// contract: R >= window + T - 1). Rounded to the 128-position ring padding of CyclicKVCache so
// the ring extent seen by the Op equals the allocated one.
[[nodiscard]] inline std::uint32_t muse_ring_capacity(std::uint32_t window,
                                                      std::uint32_t max_columns) {
    if (window == 0 || max_columns == 0) {
        throw std::invalid_argument("Muse ring geometry must be positive");
    }
    const std::uint64_t need = std::uint64_t(window) + max_columns - 1U;
    const std::uint64_t r    = (need + 127U) / 128U * 128U;
    if (r > (1U << 20)) { throw std::overflow_error("Muse ring capacity is out of range"); }
    return static_cast<std::uint32_t>(r);
}

// The global-layer KV profile of a Muse model. `bf16` resolves to the BF16-V Muse profile (the
// generic BFloat16 storage keeps V as FP16); `int4` is the affine INT4 profile the model was
// trained with. Every other storage is rejected.
[[nodiscard]] inline KvCacheStorage muse_global_kv_storage(KvCacheStorage requested) {
    switch (requested) {
    case KvCacheStorage::BFloat16:
    case KvCacheStorage::MuseBFloat16:
        return KvCacheStorage::MuseBFloat16;
    case KvCacheStorage::Int4Group32:
        return KvCacheStorage::Int4Group32;
    default:
        throw std::invalid_argument("Muse Glimmer global KV supports only bf16 and int4");
    }
}

// Bytes of one sliding-window ring slot (K and V of every sliding layer).
[[nodiscard]] inline std::size_t muse_ring_slot_bytes(const TextConfig& config,
                                                      std::uint32_t ring_capacity) {
    const auto& a = *config.attention;
    return std::size_t(config.sliding_attention_layers) * 2U * a.head_dim * ring_capacity *
           a.num_key_value_heads * 2U;
}

// Bytes of one 64-token page group of every global layer.
[[nodiscard]] inline std::size_t muse_page_group_bytes(const TextConfig& config,
                                                       KvCacheStorage storage) {
    const auto& a      = *config.attention;
    const auto layout  = paged_kv_storage_layout(muse_global_kv_storage(storage), a.head_dim);
    return std::size_t(config.full_attention_layers) * kPagedKVPageSize *
           layout.physical_bytes_per_token_head() * a.num_key_value_heads;
}

} // namespace ninfer::models::qwen3_5
