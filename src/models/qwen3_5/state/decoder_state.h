// Derived from sybrix ninfer-flash-next@a2fd69b (Apache-2.0): src/models/qwen3_5/state/decoder_state.h.
// Changes: per-layer BF16 QSA index-key planes and pooled-key planes after the K/V planes (no RoPE-position plane); bytes_per_token_layer().
#pragma once

#include "core/layout.h"
#include "core/paged_kv_cache.h"

#include <cstddef>
#include <cstdint>
#include <optional>

namespace ninfer::models::qwen3_5 {

inline constexpr std::int32_t kKvInt8QuantGroup = 64;
inline constexpr std::int32_t kKvFp8QuantGroup  = 256;

struct DecoderStateSpec {
    std::uint32_t full_attention_layers     = 0;
    std::uint32_t mtp_layers                = 0;
    std::uint32_t capacity                  = 0;
    std::int32_t kv_heads                   = 0;
    std::int32_t attention_head_dim         = 0;
    KvCacheStorage kv_storage               = KvCacheStorage::BFloat16;
    bool enable_mtp                         = false;
    std::int32_t kv_table_rows              = 1;
    std::uint32_t text_physical_page_groups = 0;
    std::uint32_t mtp_physical_page_groups  = 0;
    // Qwen4 QSA: width of the per-token raw index key stored beside every attention layer's K/V
    // as one BF16 plane [index_head_dim, page_tokens, 1, pages] (0 = none). The plane has no
    // block table of its own: it shares the layer's pages, frontier, replicas and prefix reuse.
    std::int32_t index_head_dim = 0;
    // Tokens per pooled index block (QsaConfig::compress_ratio). Every layer with an index plane
    // also has a pooled-key plane of BF16 [index_head_dim / ratio, page_tokens, 1, pages], i.e.
    // page_tokens / ratio pooled vectors of index_head_dim elements per page, maintained by
    // qsa_index_append. Must divide page_tokens and index_head_dim; Qwen4State checks it against
    // the model config.
    std::int32_t index_compress_ratio = 4;
    // Main (text) pool only: place the K/V (and scale) planes and the raw index-key planes of every
    // layer in pinned host memory read zero-copy by the kernels; `host_builder` plans them. The
    // pooled-key planes stay on the Device. The MTP pool is always Device-resident.
    bool text_kv_host_resident  = false;
    LayoutBuilder* host_builder = nullptr;
    // Muse Glimmer block-sparse global attention (Main pool only). Sparse adds one FP16 key
    // summary plane per layer after every other plane: leading extent 2 * R per token with
    // R = 64 / summary_tokens sub-blocks per page, i.e. 128 * R elements per (page, kv head),
    // addressed as [128, R, pages, kv_heads] (ninfer/ops/muse_sparse_attention.h). Like the index
    // planes it shares the layer's pages, frontier, replicas and prefix reuse.
    GlobalAttentionOptions global_attention;
};

struct PagedKVCacheLayout {
    DeviceKVPagePoolLayout pages;
    KVExecutionTableLayout execution_tables;
    std::uint32_t layers      = 0;
    std::uint32_t max_context = 0;
    std::int32_t kv_heads     = 0;
    PagedKVStorageLayout layer_storage;
    std::int32_t index_head_dim       = 0;
    std::int32_t index_compress_ratio = 0; // 0 without an index plane
    GlobalAttentionOptions global_attention; // Sparse: one key summary plane per layer

    // Physical bytes one token occupies in one layer: K and V planes (with scales) of every KV
    // head plus the index key and its share of the pooled key plane. Page payload is this times
    // the page token count.
    [[nodiscard]] std::size_t bytes_per_token_layer() const;

    [[nodiscard]] std::size_t payload_bytes() const noexcept { return pages.payload_bytes(); }
    [[nodiscard]] std::size_t host_resident_bytes() const noexcept {
        return pages.host_resident_bytes();
    }
};

class PagedKVCache;

class PagedKVCacheView {
public:
    PagedKVCacheView() noexcept = default;

    [[nodiscard]] bool valid() const noexcept { return cache_ != nullptr; }

    [[nodiscard]] std::uint32_t max_context() const noexcept;
    [[nodiscard]] PagedKVLayerView layer_view(std::uint32_t layer) const;

private:
    friend class PagedKVCache;
    PagedKVCacheView(const PagedKVCache& cache, Tensor block_table) noexcept;

    const PagedKVCache* cache_ = nullptr;
    Tensor block_table_;
};

class PagedKVCache {
public:
    PagedKVCache(DeviceSpan backing, const PagedKVCacheLayout& layout,
                 DeviceSpan host_backing = {});

    PagedKVCache(const PagedKVCache&)            = delete;
    PagedKVCache& operator=(const PagedKVCache&) = delete;
    PagedKVCache(PagedKVCache&&)                 = delete;
    PagedKVCache& operator=(PagedKVCache&&)      = delete;

    [[nodiscard]] std::uint32_t max_context() const noexcept { return max_context_; }

    [[nodiscard]] std::uint32_t layers() const noexcept { return layers_; }

    [[nodiscard]] DeviceKVPagePool& page_pool() noexcept { return pages_; }

    [[nodiscard]] const DeviceKVPagePool& page_pool() const noexcept { return pages_; }

    [[nodiscard]] KVExecutionTablePool& execution_tables() noexcept { return execution_tables_; }

    [[nodiscard]] const KVExecutionTablePool& execution_tables() const noexcept {
        return execution_tables_;
    }

    [[nodiscard]] PagedKVCacheView execution_view(const KVExecutionRowLease& row) const;

    [[nodiscard]] PagedKVBatchLayerView batch_layer_view(std::uint32_t layer) const;

    [[nodiscard]] std::int32_t index_head_dim() const noexcept { return index_head_dim_; }
    [[nodiscard]] std::int32_t index_compress_ratio() const noexcept { return index_compress_ratio_; }
    // BF16 [index_head_dim, page_tokens, 1, pages] raw (pre-norm, pre-RoPE) index keys of one
    // layer. Requires index_head_dim() > 0. Pair with block_tables().
    [[nodiscard]] Tensor index_pages(std::uint32_t layer) const;
    // BF16 [index_head_dim / ratio, page_tokens, 1, pages] pooled index keys of one layer
    // (page_tokens / ratio vectors of index_head_dim elements per page). Requires
    // index_head_dim() > 0.
    [[nodiscard]] Tensor pooled_index_pages(std::uint32_t layer) const;
    // I32 [logical_pages, rows] block tables shared by every plane of every layer.
    [[nodiscard]] const Tensor& block_tables() const { return execution_tables_.matrix(); }

    // Muse Glimmer block-sparse global attention: the startup-fixed selection and, when sparse,
    // the FP16 [128, R, pages, kv_heads] key summary plane of one layer.
    [[nodiscard]] const GlobalAttentionOptions& global_attention() const noexcept {
        return global_attention_;
    }
    [[nodiscard]] Tensor summary_pages(std::uint32_t layer) const;

private:
    friend class PagedKVCacheView;
    [[nodiscard]] PagedKVLayerView layer_view(std::uint32_t layer, Tensor block_table) const;

    DeviceKVPagePool pages_;
    KVExecutionTablePool execution_tables_;
    std::uint32_t layers_      = 0;
    std::uint32_t max_context_ = 0;
    std::int32_t kv_heads_     = 0;
    PagedKVStorageLayout layer_storage_;
    std::int32_t index_head_dim_       = 0;
    std::int32_t index_compress_ratio_ = 0;
    GlobalAttentionOptions global_attention_;
};

struct DecoderStateLayout {
    PagedKVCacheLayout text_kv;
    std::optional<PagedKVCacheLayout> mtp_kv;

    [[nodiscard]] std::size_t kv_payload_bytes() const noexcept;
    [[nodiscard]] std::size_t host_resident_bytes() const noexcept {
        return text_kv.host_resident_bytes();
    }
};

[[nodiscard]] DecoderStateLayout plan_decoder_state(LayoutBuilder& builder,
                                                    const DecoderStateSpec& spec);

struct DecoderState {
    PagedKVCache text_kv;
    std::optional<PagedKVCache> mtp_kv;

    DecoderState(DeviceSpan backing, const DecoderStateLayout& layout, DeviceSpan host_backing = {});

    [[nodiscard]] PagedKVCache* mtp_cache() noexcept;
    [[nodiscard]] const PagedKVCache* mtp_cache() const noexcept;
};

} // namespace ninfer::models::qwen3_5
