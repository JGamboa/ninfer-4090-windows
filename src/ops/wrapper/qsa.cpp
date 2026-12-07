// Derived from sybrix ninfer-flash-next@a2fd69b (Apache-2.0): src/ops/wrapper/qsa.cpp.
// Changes: index append maintains the pooled-key plane and select reads it; sparse attention takes a WorkspaceArena (split partials) plus qsa_sparse_attention_workspace_bytes; select validates Di%32==0 (<=128) and heads in {1,2,4}.
// ninfer::ops - QSA wrappers: validate the public contracts and dispatch to the launcher.
#include "ninfer/ops/qsa.h"

#include "core/device.h"
#include "ops/launcher/qsa.h"

#include <cstddef>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

void require(const Tensor& t, DType dtype, std::initializer_list<std::int32_t> shape,
             const char* op, const char* name) {
    int i = 0;
    bool ok = t.dtype == dtype && t.is_contiguous() && t.data != nullptr;
    for (const auto extent : shape) { ok = ok && t.ne[i++] == extent; }
    for (; i < 4; ++i) { ok = ok && t.ne[i] == 1; }
    if (!ok) { throw std::invalid_argument(std::string(op) + ": invalid " + name); }
}

void require_hot_layer(const QsaHotCacheLayer& hot, const PagedKVBatchLayerView& cache,
                       const char* op) {
    const auto heads = cache.num_kv_heads;
    const bool ok = hot.k.dtype == DType::FP8_E4M3FN && hot.v.dtype == DType::FP8_E4M3FN &&
                    hot.k.ne[0] == 256 && hot.k.ne[1] == 4 && hot.k.ne[2] == heads &&
                    hot.v.ne[0] == 256 && hot.v.ne[1] == 4 && hot.v.ne[2] == heads &&
                    hot.k.ne[3] == hot.v.ne[3] && hot.k_scale.dtype == DType::FP16 &&
                    hot.v_scale.dtype == DType::FP16 && hot.k_scale.ne[3] == hot.k.ne[3] &&
                    hot.v_scale.ne[3] == hot.k.ne[3] && hot.slot_of.dtype == DType::I32 &&
                    hot.block_of.dtype == DType::I32 && hot.block_of.numel() == hot.k.ne[3] &&
                    hot.stamp.dtype == DType::I32 && hot.stamp.numel() == hot.k.ne[3] &&
                    hot.slot_of.numel() ==
                        std::int64_t(cache.k_pages.ne[3]) * (kPagedKVPageSize / 4) &&
                    hot.k.data && hot.v.data && hot.k_scale.data && hot.v_scale.data &&
                    hot.slot_of.data && hot.block_of.data && hot.stamp.data &&
                    hot.k.is_contiguous() && hot.v.is_contiguous() &&
                    hot.k_scale.is_contiguous() && hot.v_scale.is_contiguous();
    if (!ok) { throw std::invalid_argument(std::string(op) + ": invalid hot cache layer"); }
}

void require_rope(std::int32_t rotary_dim, std::int32_t di, float theta, float eps,
                  const char* op) {
    if (rotary_dim <= 0 || rotary_dim % 2 || rotary_dim > di || !(theta > 0.0f) ||
        !std::isfinite(theta) || !(eps > 0.0f) || !std::isfinite(eps)) {
        throw std::invalid_argument(std::string(op) + ": invalid RoPE or norm parameters");
    }
}

void require_index_cache(const Tensor& pages, const Tensor& tables, std::int32_t di,
                         const char* op) {
    if (pages.dtype != DType::BF16 || pages.ne[0] != di || pages.ne[1] != kPagedKVPageSize ||
        pages.ne[2] != 1 || !pages.is_contiguous() || pages.data == nullptr ||
        tables.dtype != DType::I32 || tables.ne[2] != 1 || !tables.is_contiguous() ||
        tables.data == nullptr) {
        throw std::invalid_argument(std::string(op) + ": invalid index cache or block tables");
    }
}

// Pooled plane: BF16 [Di/R, 64, 1, pages] holding 64/R pooled vectors of Di elements per page.
void require_pooled_pages(const Tensor& pooled, const Tensor& index_pages, std::int32_t ratio,
                          const char* op) {
    const bool ok = ratio > 0 && kPagedKVPageSize % ratio == 0 && index_pages.ne[0] % ratio == 0 &&
                    pooled.dtype == DType::BF16 && pooled.ne[0] == index_pages.ne[0] / ratio &&
                    pooled.ne[1] == kPagedKVPageSize && pooled.ne[2] == 1 &&
                    pooled.ne[3] == index_pages.ne[3] && pooled.is_contiguous() &&
                    pooled.data != nullptr;
    if (!ok) { throw std::invalid_argument(std::string(op) + ": invalid pooled-key plane"); }
}

void require_pooled_cache(const Tensor& pooled, const Tensor& tables, std::int32_t di,
                          std::int32_t ratio, const char* op) {
    const bool ok = ratio > 0 && kPagedKVPageSize % ratio == 0 && di % ratio == 0 &&
                    pooled.dtype == DType::BF16 && pooled.ne[0] == di / ratio &&
                    pooled.ne[1] == kPagedKVPageSize && pooled.ne[2] == 1 &&
                    pooled.is_contiguous() && pooled.data != nullptr &&
                    tables.dtype == DType::I32 && tables.ne[2] == 1 && tables.is_contiguous() &&
                    tables.data != nullptr;
    if (!ok) { throw std::invalid_argument(std::string(op) + ": invalid pooled-key plane or block tables"); }
}

void require_position_pages(const Tensor& positions, const Tensor& index_pages, const char* op) {
    if (positions.dtype != DType::I32 || positions.ne[0] != 4 ||
        positions.ne[1] != kPagedKVPageSize || positions.ne[2] != 1 ||
        positions.ne[3] != index_pages.ne[3] || !positions.is_contiguous()) {
        throw std::invalid_argument(std::string(op) + ": position pages must be I32 [4,P,1,pages]");
    }
}

} // namespace

void qsa_prepare_query(const Tensor& q, const Tensor& weight, const Tensor& positions,
                       std::int32_t rotary_dim, float theta, float eps, Tensor& out,
                       cudaStream_t stream) {
    constexpr const char* op = "qsa_prepare_query";
    const auto di = q.ne[0], heads = q.ne[1], width = q.ne[2], seqs = q.ne[3];
    if (di <= 0 || di > 128 || heads <= 0 || width <= 0 || seqs <= 0) {
        throw std::invalid_argument("qsa_prepare_query: q must be BF16 [Di<=128,H,W,B]");
    }
    require_rope(rotary_dim, di, theta, eps, op);
    require(q, DType::BF16, {di, heads, width, seqs}, op, "q");
    require(out, DType::BF16, {di, heads, width, seqs}, op, "out");
    require(weight, DType::BF16, {di}, op, "weight");
    if (positions.dtype != DType::I32 || !positions.is_contiguous() || positions.data == nullptr ||
        (positions.numel() != std::int64_t(width) * seqs &&
         positions.numel() != 3 * std::int64_t(width) * seqs)) {
        throw std::invalid_argument("qsa_prepare_query: positions must be I32 [W*B] or [W*B,3]");
    }
    if (q.data == out.data) { throw std::invalid_argument("qsa_prepare_query: out aliases q"); }
    detail::qsa_prepare_query_launch(q, weight, positions, rotary_dim, theta, eps, out, stream);
}

void qsa_index_append(const Tensor& keys, const Tensor& positions, const Tensor& valid_columns,
                      const Tensor& rows, const Tensor& index_pages, const Tensor& pooled_pages,
                      const Tensor& block_tables, const Tensor& key_norm,
                      const QsaGeometry& geometry, const Tensor& rope_positions,
                      const Tensor& position_pages, cudaStream_t stream) {
    constexpr const char* op = "qsa_index_append";
    const auto di = keys.ne[0], width = keys.ne[1], seqs = keys.ne[2];
    if (di <= 0 || di > 128 || width <= 0 || seqs <= 0) {
        throw std::invalid_argument("qsa_index_append: keys must be BF16 [Di<=128,W,B]");
    }
    require(keys, DType::BF16, {di, width, seqs}, op, "keys");
    require(positions, DType::I32, {width, seqs}, op, "positions");
    require(rows, DType::I32, {seqs}, op, "rows");
    require(key_norm, DType::BF16, {di}, op, "key_norm");
    if (valid_columns.data != nullptr) { require(valid_columns, DType::I32, {seqs}, op, "valid_columns"); }
    require_index_cache(index_pages, block_tables, di, op);
    require_pooled_pages(pooled_pages, index_pages, geometry.compress_ratio, op);
    require_rope(geometry.rotary_dim, di, geometry.theta, geometry.eps, op);
    if ((position_pages.data != nullptr) != (rope_positions.data != nullptr)) {
        throw std::invalid_argument("qsa_index_append: rope positions and position pages go together");
    }
    if (position_pages.data != nullptr) {
        require_position_pages(position_pages, index_pages, op);
        if (rope_positions.dtype != DType::I32 || !rope_positions.is_contiguous() ||
            (rope_positions.numel() != std::int64_t(width) * seqs &&
             rope_positions.numel() != 3 * std::int64_t(width) * seqs)) {
            throw std::invalid_argument("qsa_index_append: rope positions must be I32 [W*B] or [W*B,3]");
        }
    }
    detail::qsa_index_append_launch(keys, positions, valid_columns, rows, index_pages, pooled_pages,
                                    block_tables, key_norm, geometry.compress_ratio,
                                    geometry.rotary_dim, geometry.theta, geometry.eps,
                                    rope_positions, position_pages, stream);
}

std::size_t qsa_select_workspace_bytes(const QsaGeometry& geometry, std::int32_t columns,
                                       std::int32_t max_visible) {
    if (geometry.compress_ratio <= 0 || geometry.block_budget <= 0 || columns <= 0 ||
        max_visible <= 0) {
        throw std::invalid_argument("qsa_select workspace: invalid geometry");
    }
    return detail::qsa_select_workspace_launch_bytes(geometry.compress_ratio, columns, max_visible);
}

void qsa_select(const Tensor& query, const Tensor& positions, const Tensor& rows,
                const Tensor& pooled_pages, const Tensor& block_tables,
                const QsaGeometry& geometry, std::int32_t max_visible, WorkspaceArena& workspace,
                Tensor& selected, Tensor& counts, cudaStream_t stream) {
    constexpr const char* op = "qsa_select";
    const auto di = query.ne[0], heads = query.ne[1], width = query.ne[2], seqs = query.ne[3];
    if (di <= 0 || di > 128 || di % 32 || (heads != 1 && heads != 2 && heads != 4) || width <= 0 ||
        seqs <= 0 || max_visible <= 0) {
        throw std::invalid_argument("qsa_select: query must be BF16 [Di in {32,64,96,128},H in {1,2,4},W,B]");
    }
    require(query, DType::BF16, {di, heads, width, seqs}, op, "query");
    require(positions, DType::I32, {width, seqs}, op, "positions");
    require(rows, DType::I32, {seqs}, op, "rows");
    require(selected, DType::I32, {geometry.max_selected(), width, seqs}, op, "selected");
    require(counts, DType::I32, {width, seqs}, op, "counts");
    require_pooled_cache(pooled_pages, block_tables, di, geometry.compress_ratio, op);
    const std::size_t bytes = qsa_select_workspace_bytes(geometry, width * seqs, max_visible);
    if (workspace.base() == nullptr || workspace.used() > workspace.capacity() ||
        workspace.capacity() - workspace.used() < bytes) {
        throw std::invalid_argument("qsa_select: insufficient workspace capacity");
    }
    auto scope = workspace.scope();
    void* scratch = workspace.alloc_bytes(bytes).data;
    detail::qsa_select_launch(query, positions, rows, pooled_pages, block_tables,
                              geometry.compress_ratio, geometry.block_budget, max_visible, scratch,
                              selected, counts, stream);
}

std::size_t qsa_sparse_attention_workspace_bytes(std::int32_t q_heads, std::int32_t kv_heads,
                                                 std::int32_t columns) {
    if (q_heads <= 0 || kv_heads <= 0 || q_heads % kv_heads || columns <= 0) {
        throw std::invalid_argument("qsa_sparse_attention workspace: invalid geometry");
    }
    return detail::qsa_sparse_attention_workspace_launch_bytes(q_heads, kv_heads, columns);
}

void qsa_sparse_attention(const Tensor& q, const Tensor& selected, const Tensor& counts,
                          const Tensor& rows, const PagedKVBatchLayerView& cache, float scale,
                          WorkspaceArena& workspace, Tensor& out, cudaStream_t stream,
                          const QsaHotCacheLayer* hot) {
    constexpr const char* op = "qsa_sparse_attention";
    if (hot != nullptr) {
        require_hot_layer(*hot, cache, op);
        if (cache.storage != KvCacheStorage::Fp8E4M3Row256) {
            throw std::invalid_argument("qsa_sparse_attention: a hot cache requires fp8 KV");
        }
    }
    const auto d = q.ne[0], heads = q.ne[1], width = q.ne[2], seqs = q.ne[3];
    if (d != 256 || cache.head_dim != 256 || cache.num_kv_heads <= 0 ||
        heads % cache.num_kv_heads || heads / cache.num_kv_heads > 16 || width <= 0 ||
        seqs <= 0 || !(scale > 0.0f)) {
        throw std::invalid_argument("qsa_sparse_attention: unsupported head geometry");
    }
    if (cache.storage != KvCacheStorage::BFloat16 &&
        cache.storage != KvCacheStorage::Fp8E4M3Row256) {
        throw std::invalid_argument("qsa_sparse_attention: KV storage must be bf16 or fp8");
    }
    require(q, DType::BF16, {d, heads, width, seqs}, op, "q");
    require(out, DType::BF16, {d, heads, width, seqs}, op, "out");
    require(counts, DType::I32, {width, seqs}, op, "counts");
    require(rows, DType::I32, {seqs}, op, "rows");
    if (selected.dtype != DType::I32 || selected.ne[1] != width || selected.ne[2] != seqs ||
        !selected.is_contiguous()) {
        throw std::invalid_argument("qsa_sparse_attention: invalid selected");
    }
    const std::size_t bytes = qsa_sparse_attention_workspace_bytes(heads, cache.num_kv_heads, width * seqs);
    void* scratch           = nullptr;
    auto scope              = workspace.scope();
    if (bytes > 0) {
        if (workspace.base() == nullptr || workspace.used() > workspace.capacity() ||
            workspace.capacity() - workspace.used() < bytes) {
            throw std::invalid_argument("qsa_sparse_attention: insufficient workspace capacity");
        }
        scratch = workspace.alloc_bytes(bytes).data;
    }
    detail::qsa_sparse_attention_launch(q, selected, counts, rows, cache, scale, scratch, out, stream,
                                        hot);
}

void qsa_hot_invalidate(const QsaHotCacheLayer& layer, const Tensor& positions,
                        const Tensor& valid_columns, const Tensor& rows, const Tensor& block_tables,
                        cudaStream_t stream) {
    constexpr const char* op = "qsa_hot_invalidate";
    const auto seqs = positions.ne[1];
    if (layer.slot_of.data == nullptr || positions.dtype != DType::I32 || !positions.is_contiguous() ||
        positions.data == nullptr || positions.ne[2] != 1 || rows.dtype != DType::I32 ||
        rows.numel() != seqs || rows.data == nullptr || block_tables.dtype != DType::I32 ||
        block_tables.data == nullptr || block_tables.ne[2] != 1) {
        throw std::invalid_argument(std::string(op) + ": invalid operands");
    }
    if (valid_columns.data != nullptr &&
        (valid_columns.dtype != DType::I32 || valid_columns.numel() != seqs)) {
        throw std::invalid_argument(std::string(op) + ": invalid valid columns");
    }
    detail::qsa_hot_invalidate_launch(layer, positions, valid_columns, rows, block_tables, stream);
}

void qsa_hot_resolve(const QsaHotCacheLayer& layer, const QsaHotCacheScratch& scratch,
                     const Tensor& selected, const Tensor& counts, const Tensor& rows,
                     const PagedKVBatchLayerView& host_cache, cudaStream_t stream) {
    constexpr const char* op = "qsa_hot_resolve";
    require_hot_layer(layer, host_cache, op);
    if (host_cache.storage != KvCacheStorage::Fp8E4M3Row256 || scratch.marker.data == nullptr ||
        scratch.misses.data == nullptr || scratch.control.data == nullptr ||
        scratch.control.numel() < 16 || scratch.marker.numel() != layer.slot_of.numel() ||
        selected.dtype != DType::I32 || !selected.is_contiguous() ||
        counts.dtype != DType::I32 || rows.dtype != DType::I32 || selected.ne[1] != counts.ne[0] ||
        selected.ne[2] != counts.ne[1]) {
        throw std::invalid_argument(std::string(op) + ": invalid operands");
    }
    detail::qsa_hot_resolve_launch(layer, scratch, selected, counts, rows, host_cache, stream);
}

void qsa_hot_flush(const QsaHotCacheLayer& layer, cudaStream_t stream) {
    if (layer.slot_of.data == nullptr || layer.block_of.data == nullptr ||
        layer.stamp.data == nullptr) {
        throw std::invalid_argument("qsa_hot_flush: invalid cache");
    }
    detail::qsa_hot_flush_launch(layer, stream);
}

QsaHotCacheStats qsa_hot_stats(const QsaHotCacheScratch& scratch, cudaStream_t stream) {
    if (scratch.control.data == nullptr || scratch.control.numel() < 16) {
        throw std::invalid_argument("qsa_hot_stats: invalid scratch");
    }
    std::uint64_t values[4] = {};
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(values, static_cast<const std::byte*>(scratch.control.data) + 32,
                          sizeof(values), cudaMemcpyDeviceToHost));
    return {values[0], values[1], values[2], values[3]};
}

} // namespace ninfer::ops
