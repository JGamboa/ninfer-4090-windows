// Derived from sybrix ninfer-flash-next@a2fd69b (Apache-2.0): src/models/qwen3_5/state/decoder_state.cpp.
// Changes: per-layer BF16 QSA index-key planes and pooled-key planes after the K/V planes (no RoPE-position plane); bytes_per_token_layer().
#include "models/qwen3_5/state/decoder_state.h"

#include <limits>
#include <stdexcept>
#include <utility>

namespace ninfer::models::qwen3_5 {
namespace {

std::uint32_t page_count(std::uint32_t capacity) {
    if (capacity == 0) { throw std::invalid_argument("Paged KV capacity must be positive"); }
    return 1U + (capacity - 1U) / static_cast<std::uint32_t>(kPagedKVPageSize);
}

PagedKVCacheLayout plan_cache(LayoutBuilder& builder, std::uint32_t layers, std::uint32_t capacity,
                              std::int32_t kv_heads, std::int32_t head_dim, KvCacheStorage storage,
                              std::int32_t table_rows, std::uint32_t physical_page_groups,
                              std::int32_t index_head_dim, std::int32_t index_compress_ratio,
                              bool host_resident = false, LayoutBuilder* host_builder = nullptr,
                              const GlobalAttentionOptions& global_attention = {}) {
    if (layers == 0 ||
        layers > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()) ||
        kv_heads <= 0 || head_dim <= 0 || table_rows <= 0 || index_head_dim < 0) {
        throw std::invalid_argument("Paged KV cache geometry is invalid");
    }
    if (index_head_dim > 0 &&
        (index_compress_ratio <= 0 || kPagedKVPageSize % index_compress_ratio != 0 ||
         index_head_dim % index_compress_ratio != 0)) {
        throw std::invalid_argument("QSA compress ratio must divide the page size and index width");
    }
    const PagedKVStorageLayout layer_storage = paged_kv_storage_layout(storage, head_dim);

    const std::uint32_t logical_pages = page_count(capacity);
    if (physical_page_groups < logical_pages) {
        throw std::invalid_argument("Paged KV physical pages are below logical capacity");
    }

    KVPageGeometry geometry;
    // The Muse attention Ops address the planes head-major, [X,P,N,H] (muse_attention.h).
    if (storage == KvCacheStorage::MuseBFloat16 || storage == KvCacheStorage::Int4Group32) {
        geometry.device_plane_order = PagedKVPlaneOrder::HeadMajor;
    }
    geometry.planes.reserve(static_cast<std::size_t>(layers) * layer_storage.planes_per_layer());
    for (std::uint32_t layer = 0; layer < layers; ++layer) {
        geometry.planes.push_back(
            {layer_storage.key.data_dtype, layer_storage.key.data_leading_extent, kv_heads, 256});
        geometry.planes.push_back({layer_storage.value.data_dtype,
                                   layer_storage.value.data_leading_extent, kv_heads, 256});
        if (layer_storage.key.has_scale()) {
            geometry.planes.push_back({layer_storage.key.scale_dtype,
                                       layer_storage.key.scale_leading_extent, kv_heads, 256});
        }
        if (layer_storage.value.has_scale()) {
            geometry.planes.push_back({layer_storage.value.scale_dtype,
                                       layer_storage.value.scale_leading_extent, kv_heads, 256});
        }
    }
    // Index-key planes follow every layer's K/V planes, so the K/V plane ordinals of a layer do
    // not depend on whether the model has an index.
    for (std::uint32_t layer = 0; index_head_dim > 0 && layer < layers; ++layer) {
        geometry.planes.push_back({DType::BF16, index_head_dim, 1, 256});
    }
    // Pooled-key planes follow the index planes: page_tokens / ratio pooled vectors per page, laid
    // out as a [index_head_dim / ratio, page_tokens] BF16 plane so the page payload is exact.
    for (std::uint32_t layer = 0; index_head_dim > 0 && layer < layers; ++layer) {
        geometry.planes.push_back({DType::BF16, index_head_dim / index_compress_ratio, 1, 256});
    }
    // Key summary planes (block-sparse global attention) follow every other plane.
    std::int32_t summary_sub_blocks = 0;
    if (global_attention.sparse()) {
        const std::uint32_t tokens = global_attention.summary_tokens;
        if (storage != KvCacheStorage::MuseBFloat16 && storage != KvCacheStorage::Int4Group32) {
            throw std::invalid_argument("Sparse global attention requires a Muse KV storage");
        }
        if (tokens != 16 && tokens != 32 && tokens != 64) {
            throw std::invalid_argument("Sparse global attention summary_tokens must be 16, 32 or 64");
        }
        summary_sub_blocks = kPagedKVPageSize / static_cast<std::int32_t>(tokens);
        for (std::uint32_t layer = 0; layer < layers; ++layer) {
            geometry.planes.push_back({DType::FP16, 2 * summary_sub_blocks, kv_heads, 256});
        }
    }
    std::vector<std::uint8_t> host_planes;
    if (host_resident) {
        // K/V data and scale planes, then the raw index keys; the pooled keys stay on the Device.
        const std::size_t kv_planes =
            static_cast<std::size_t>(layers) * layer_storage.planes_per_layer();
        const std::size_t resident = kv_planes + (index_head_dim > 0 ? layers : 0U);
        host_planes.assign(geometry.planes.size(), 0);
        for (std::size_t i = 0; i < resident; ++i) { host_planes[i] = 1; }
    }
    return PagedKVCacheLayout{
        .pages = plan_device_kv_page_pool(
            builder,
            DeviceKVPagePoolSpec{.page_group_count     = physical_page_groups,
                                 .geometry             = std::move(geometry),
                                 .host_resident_planes = std::move(host_planes)},
            host_builder),
        .execution_tables = plan_kv_execution_tables(
            builder,
            KVExecutionTableSpec{.logical_page_capacity = logical_pages, .table_rows = table_rows}),
        .layers        = layers,
        .max_context   = capacity,
        .kv_heads       = kv_heads,
        .layer_storage  = layer_storage,
        .index_head_dim = index_head_dim,
        .index_compress_ratio = index_head_dim > 0 ? index_compress_ratio : 0,
        .global_attention     = global_attention,
    };
}

} // namespace

std::size_t PagedKVCacheLayout::bytes_per_token_layer() const {
    return layer_storage.physical_bytes_per_token_head() * static_cast<std::size_t>(kv_heads) +
           static_cast<std::size_t>(index_head_dim) * dtype_size(DType::BF16) +
           (index_head_dim > 0
                ? static_cast<std::size_t>(index_head_dim / index_compress_ratio) *
                      dtype_size(DType::BF16)
                : 0U) +
           (global_attention.sparse()
                ? static_cast<std::size_t>(2 * kPagedKVPageSize / global_attention.summary_tokens) *
                      static_cast<std::size_t>(kv_heads) * dtype_size(DType::FP16)
                : 0U);
}

DecoderStateLayout plan_decoder_state(LayoutBuilder& builder, const DecoderStateSpec& spec) {
    DecoderStateLayout layout;
    layout.text_kv = plan_cache(builder, spec.full_attention_layers, spec.capacity, spec.kv_heads,
                                spec.attention_head_dim, spec.kv_storage, spec.kv_table_rows,
                                spec.text_physical_page_groups, spec.index_head_dim,
                                spec.index_compress_ratio, spec.text_kv_host_resident,
                                spec.host_builder, spec.global_attention);
    if (spec.enable_mtp) {
        layout.mtp_kv = plan_cache(builder, spec.mtp_layers, spec.capacity, spec.kv_heads,
                                   spec.attention_head_dim, spec.kv_storage, spec.kv_table_rows,
                                   spec.mtp_physical_page_groups, spec.index_head_dim,
                                   spec.index_compress_ratio);
    }
    return layout;
}

PagedKVCache::PagedKVCache(DeviceSpan backing, const PagedKVCacheLayout& layout,
                           DeviceSpan host_backing)
    : pages_(backing, layout.pages, host_backing), execution_tables_(backing, layout.execution_tables, pages_),
      layers_(layout.layers), max_context_(layout.max_context), kv_heads_(layout.kv_heads),
      layer_storage_(layout.layer_storage), index_head_dim_(layout.index_head_dim),
      index_compress_ratio_(layout.index_compress_ratio),
      global_attention_(layout.global_attention) {
    if (pages_.plane_count() !=
        static_cast<std::size_t>(layers_) *
            (layer_storage_.planes_per_layer() + (index_head_dim_ > 0 ? 2U : 0U) +
             (global_attention_.sparse() ? 1U : 0U))) {
        throw std::invalid_argument("Paged KV layer plane inventory is inconsistent");
    }
}

PagedKVCacheView::PagedKVCacheView(const PagedKVCache& cache, Tensor block_table) noexcept
    : cache_(&cache), block_table_(block_table) {}

std::uint32_t PagedKVCacheView::max_context() const noexcept {
    return cache_ == nullptr ? 0 : cache_->max_context();
}

PagedKVLayerView PagedKVCacheView::layer_view(std::uint32_t layer) const {
    if (cache_ == nullptr) { throw std::logic_error("Paged KV execution view is empty"); }
    return cache_->layer_view(layer, block_table_);
}

PagedKVCacheView PagedKVCache::execution_view(const KVExecutionRowLease& row) const {
    if (!row.belongs_to(execution_tables_)) {
        throw std::invalid_argument("Paged KV execution row belongs to another cache");
    }
    return PagedKVCacheView(*this, execution_tables_.row(row.handle()));
}

PagedKVLayerView PagedKVCache::layer_view(std::uint32_t layer, Tensor block_table) const {
    if (layer >= layers_) { throw std::out_of_range("Paged KV layer is out of range"); }
    const std::size_t stride        = layer_storage_.planes_per_layer();
    const std::size_t base          = static_cast<std::size_t>(layer) * stride;
    const std::size_t k_scale_index = base + 2;
    const std::size_t v_scale_index =
        k_scale_index + static_cast<std::size_t>(layer_storage_.key.has_scale());
    return PagedKVLayerView{
        .k_pages       = pages_.plane(base),
        .v_pages       = pages_.plane(base + 1),
        .k_scale_pages = layer_storage_.key.has_scale() ? pages_.plane(k_scale_index) : Tensor(),
        .v_scale_pages = layer_storage_.value.has_scale() ? pages_.plane(v_scale_index) : Tensor(),
        .block_table   = block_table,
        .head_dim      = layer_storage_.head_dim,
        .num_kv_heads  = kv_heads_,
        .storage       = layer_storage_.storage,
    };
}

PagedKVBatchLayerView PagedKVCache::batch_layer_view(std::uint32_t layer) const {
    const PagedKVLayerView direct = layer_view(layer, Tensor());
    return PagedKVBatchLayerView{
        .k_pages       = direct.k_pages,
        .v_pages       = direct.v_pages,
        .k_scale_pages = direct.k_scale_pages,
        .v_scale_pages = direct.v_scale_pages,
        .block_tables  = execution_tables_.matrix(),
        .head_dim      = direct.head_dim,
        .num_kv_heads  = direct.num_kv_heads,
        .storage       = direct.storage,
    };
}

Tensor PagedKVCache::index_pages(std::uint32_t layer) const {
    if (index_head_dim_ <= 0 || layer >= layers_) {
        throw std::out_of_range("Paged KV has no index plane for this layer");
    }
    return pages_.plane(static_cast<std::size_t>(layers_) * layer_storage_.planes_per_layer() +
                        layer);
}

Tensor PagedKVCache::pooled_index_pages(std::uint32_t layer) const {
    if (index_head_dim_ <= 0 || layer >= layers_) {
        throw std::out_of_range("Paged KV has no pooled index plane for this layer");
    }
    return pages_.plane(static_cast<std::size_t>(layers_) * (layer_storage_.planes_per_layer() + 1U) +
                        layer);
}

Tensor PagedKVCache::summary_pages(std::uint32_t layer) const {
    if (!global_attention_.sparse() || layer >= layers_) {
        throw std::out_of_range("Paged KV has no key summary plane for this layer");
    }
    const Tensor& plane = pages_.plane(
        static_cast<std::size_t>(layers_) *
            (layer_storage_.planes_per_layer() + (index_head_dim_ > 0 ? 2U : 0U)) +
        layer);
    // Pool plane [2R, page_tokens, pages, kv_heads] holds 128 * R elements per (page, head).
    return plane.view({128, plane.ne[0] / 2, plane.ne[2], plane.ne[3]});
}

std::size_t DecoderStateLayout::kv_payload_bytes() const noexcept {
    return text_kv.payload_bytes() + (mtp_kv ? mtp_kv->payload_bytes() : 0);
}

DecoderState::DecoderState(DeviceSpan backing, const DecoderStateLayout& layout,
                           DeviceSpan host_backing)
    : text_kv(backing, layout.text_kv, host_backing) {
    if (layout.mtp_kv) { mtp_kv.emplace(backing, *layout.mtp_kv); }
}

PagedKVCache* DecoderState::mtp_cache() noexcept { return mtp_kv ? &*mtp_kv : nullptr; }

const PagedKVCache* DecoderState::mtp_cache() const noexcept { return mtp_kv ? &*mtp_kv : nullptr; }

} // namespace ninfer::models::qwen3_5
