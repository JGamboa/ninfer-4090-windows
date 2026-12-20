#pragma once

#include "ninfer/ops/muse_attention.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace ninfer::ops::detail {

// Device-side description of one layer's KV storage (raw pointers; dims in elements).
struct MuseKvDevice {
    void* k;
    void* v;
    __half* k_meta;
    __half* v_meta;
    const std::int32_t* block_tables;
    std::int32_t ring_capacity; // ring: slots per lane
    std::int32_t pages;         // paged: physical pages N
    std::int32_t table_stride;  // paged: logical blocks per row
};

inline MuseKvDevice muse_kv_device(const MuseKvCacheView& cache) {
    MuseKvDevice kv{};
    kv.k             = cache.k.data;
    kv.v             = cache.v.data;
    kv.k_meta        = static_cast<__half*>(cache.k_meta.data);
    kv.v_meta        = static_cast<__half*>(cache.v_meta.data);
    kv.block_tables  = static_cast<const std::int32_t*>(cache.block_tables.data);
    kv.ring_capacity = static_cast<std::int32_t>(cache.ring_capacity);
    if (cache.storage != MuseKvStorage::SlidingRingBF16) {
        kv.pages        = cache.k.ne[2];
        kv.table_stride = cache.block_tables.ne[0];
    }
    return kv;
}

// Element offset of dimension 0 of (position, kv head) in a BF16 K/V plane.
template <bool Ring>
__device__ __forceinline__ std::int64_t muse_bf16_vector_offset(const MuseKvDevice& kv, int row,
                                                                int head, int position) {
    if constexpr (Ring) {
        const int slot = position % kv.ring_capacity;
        return 128LL * (slot + static_cast<std::int64_t>(kv.ring_capacity) * (head + 2LL * row));
    } else {
        const int page = kv.block_tables[(position >> 6) + static_cast<std::int64_t>(kv.table_stride) * row];
        return 128LL * ((position & 63) + 64LL * (page + static_cast<std::int64_t>(kv.pages) * head));
    }
}

// Linear index of the (position, kv head) vector in the paged INT4 planes (token-head units).
__device__ __forceinline__ std::int64_t muse_int4_vector_index(const MuseKvDevice& kv, int row,
                                                               int head, int position) {
    const int page = kv.block_tables[(position >> 6) + static_cast<std::int64_t>(kv.table_stride) * row];
    return (position & 63) + 64LL * (page + static_cast<std::int64_t>(kv.pages) * head);
}

} // namespace ninfer::ops::detail
