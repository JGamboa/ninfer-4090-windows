// Derived from sybrix ninfer-flash-next@a2fd69b (Apache-2.0): src/ops/launcher/qsa.h.
// Changes: pooled-key plane maintained by index append, select reads it; sparse attention takes a WorkspaceArena (split partials) plus qsa_sparse_attention_workspace_bytes; select validates Di%4==0 and heads in {1,2,4}.
#pragma once

// ninfer::ops::detail - private launch prototypes for the QSA Ops.

#include "core/paged_kv_cache.h"
#include "core/tensor.h"
#include "ninfer/ops/qsa.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail {

void qsa_prepare_query_launch(const Tensor& q, const Tensor& weight, const Tensor& positions,
                              std::int32_t rotary_dim, float theta, float eps, Tensor& out,
                              cudaStream_t stream);
void qsa_index_append_launch(const Tensor& keys, const Tensor& positions,
                             const Tensor& valid_columns, const Tensor& rows,
                             const Tensor& index_pages, const Tensor& pooled_pages,
                             const Tensor& block_tables, const Tensor& key_norm,
                             std::int32_t ratio, std::int32_t rotary_dim, float theta, float eps,
                             const Tensor& rope_positions, const Tensor& position_pages,
                             cudaStream_t stream);
[[nodiscard]] std::size_t qsa_select_workspace_launch_bytes(std::int32_t ratio,
                                                            std::int32_t columns,
                                                            std::int32_t max_visible);
void qsa_select_launch(const Tensor& query, const Tensor& positions, const Tensor& rows,
                       const Tensor& pooled_pages, const Tensor& block_tables, std::int32_t ratio,
                       std::int32_t budget, std::int32_t max_visible, void* workspace,
                       Tensor& selected, Tensor& counts, cudaStream_t stream);
[[nodiscard]] std::size_t qsa_sparse_attention_workspace_launch_bytes(std::int32_t q_heads,
                                                                      std::int32_t kv_heads,
                                                                      std::int32_t columns);
void qsa_sparse_attention_launch(const Tensor& q, const Tensor& selected, const Tensor& counts,
                                 const Tensor& rows, const PagedKVBatchLayerView& cache,
                                 float scale, void* workspace, Tensor& out, cudaStream_t stream,
                                 const QsaHotCacheLayer* hot);
void qsa_hot_invalidate_launch(const QsaHotCacheLayer& layer, const Tensor& positions,
                               const Tensor& valid_columns, const Tensor& rows,
                               const Tensor& block_tables, cudaStream_t stream);
void qsa_hot_resolve_launch(const QsaHotCacheLayer& layer, const QsaHotCacheScratch& scratch,
                            const Tensor& selected, const Tensor& counts, const Tensor& rows,
                            const PagedKVBatchLayerView& host_cache, cudaStream_t stream);
void qsa_hot_flush_launch(const QsaHotCacheLayer& layer, cudaStream_t stream);

} // namespace ninfer::ops::detail
