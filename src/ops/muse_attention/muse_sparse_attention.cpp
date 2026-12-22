#include "ninfer/ops/muse_sparse_attention.h"

#include "ops/muse_attention/sparse_launch.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

[[noreturn]] void fail(const char* op, const std::string& what) {
    throw std::invalid_argument(std::string(op) + ": " + what);
}

bool aligned(const void* p, std::uintptr_t a) {
    return p != nullptr && (reinterpret_cast<std::uintptr_t>(p) & (a - 1)) == 0;
}

void require(const char* op, const Tensor& t, DType dtype, std::int32_t e0, std::int32_t e1,
             std::int32_t e2, std::int32_t e3, const char* label, std::uintptr_t align = 16) {
    if (t.dtype != dtype || t.ne[0] != e0 || t.ne[1] != e1 || t.ne[2] != e2 || t.ne[3] != e3 ||
        !t.is_contiguous() || !aligned(t.data, align)) {
        fail(op, std::string("invalid ") + label);
    }
}

// Paged cache and its summary plane.
void require_paged(const char* op, const MuseKvCacheView& c, const Tensor& summary) {
    const std::int32_t pages = c.k.ne[2];
    if (c.storage == MuseKvStorage::PagedBF16) {
        require(op, c.k, DType::BF16, 128, 64, pages, 2, "paged K");
        require(op, c.v, DType::BF16, 128, 64, pages, 2, "paged V");
    } else if (c.storage == MuseKvStorage::PagedInt4G32) {
        require(op, c.k, DType::U8, 64, 64, pages, 2, "INT4 K codes");
        require(op, c.v, DType::U8, 64, 64, pages, 2, "INT4 V codes");
        require(op, c.k_meta, DType::FP16, 8, 64, pages, 2, "INT4 K meta", 4);
        require(op, c.v_meta, DType::FP16, 8, 64, pages, 2, "INT4 V meta", 4);
    } else {
        fail(op, "requires a paged (global) KV storage");
    }
    const Tensor& bt = c.block_tables;
    if (bt.dtype != DType::I32 || !bt.is_contiguous() || bt.ne[0] < 1 || bt.ne[1] < 1 ||
        bt.ne[2] != 1 || bt.ne[3] != 1 || !aligned(bt.data, 4)) {
        fail(op, "invalid block_tables");
    }
    const std::int32_t sub = summary.ne[1];
    if (sub != 1 && sub != 2 && sub != 4) fail(op, "summary sub-blocks must be 1, 2 or 4");
    require(op, summary, DType::FP16, kMuseSummaryWidth, sub, pages, 2, "summary");
}

void require_selection(const char* op, const MuseSparseSelection& s) {
    const auto tc = s.tile_columns;
    if (s.top_blocks < 1 || s.local_blocks < 1 || (tc != 1 && tc != 2 && tc != 4 && tc != 8) ||
        s.shortlist_blocks > (1U << 18) ||
        (s.shortlist_blocks != 0 && s.shortlist_blocks <= s.top_blocks) ||
        s.top_blocks > (1U << 18) || s.sink_blocks > (1U << 18) || s.local_blocks > (1U << 18)) {
        fail(op, "invalid selection");
    }
}

std::size_t up(std::size_t n) { return (n + 255) / 256 * 256; }

std::size_t workspace_total(const detail::MuseSparseWorkspace& ws) {
    return 2 * up(ws.row_bytes) + up(ws.score_bytes) + up(ws.list_bytes) + up(ws.count_bytes) +
           up(ws.acc_bytes) + 2 * up(ws.m_bytes) + 2 * up(ws.short_row_bytes) +
           up(ws.short_score_bytes) + up(ws.short_list_bytes) + up(ws.short_count_bytes);
}

} // namespace

void muse_key_summary_update(const Tensor& positions, const Tensor& rows,
                             const MuseKvCacheView& cache, const MuseKeySummaryParams& params,
                             Tensor& summary, cudaStream_t stream) {
    constexpr const char* op = "muse_key_summary_update";
    const std::int32_t tokens = positions.ne[0];
    const std::int32_t batch  = positions.ne[1];
    if (tokens < 1 || batch < 1) fail(op, "T and B must be positive");
    require(op, positions, DType::I32, tokens, batch, 1, 1, "positions", 4);
    require(op, rows, DType::I32, batch, 1, 1, 1, "rows", 4);
    require_paged(op, cache, summary);
    if (params.valid_columns != nullptr) {
        require(op, *params.valid_columns, DType::I32, batch, 1, 1, 1, "valid_columns", 4);
    }
    detail::muse_key_summary_launch(positions, rows, cache, params, summary, stream);
}

bool muse_sparse_attention_is_exact(const MuseSparseSelection& s,
                                    MuseAttentionEnvelope envelope) noexcept {
    if (envelope.max_keys == 0) return true;
    const std::int64_t max_block = (static_cast<std::int64_t>(envelope.max_keys) - 1) >> 6;
    const std::int64_t max_lb    = std::max<std::int64_t>(0, max_block - s.local_blocks + 1);
    return max_lb - static_cast<std::int64_t>(s.sink_blocks) <=
           static_cast<std::int64_t>(s.top_blocks);
}

void muse_sparse_attention(const Tensor& q, const Tensor& gate, const Tensor& positions,
                           const Tensor& rows, const MuseKvCacheView& cache, const Tensor& summary,
                           const MuseSparseSelection& selection, float scale,
                           MuseAttentionEnvelope envelope, WorkspaceArena& workspace, Tensor& out,
                           cudaStream_t stream) {
    constexpr const char* op = "muse_sparse_attention";
    require_selection(op, selection);
    if (q.ne[2] > kMuseSparseFixedSequenceTokens &&
        muse_sparse_attention_is_exact(selection, envelope)) {
        muse_attention(q, gate, positions, rows, cache, 0U, scale, envelope, workspace, out,
                       stream);
        return;
    }
    const std::int32_t tokens = q.ne[2];
    const std::int32_t batch  = q.ne[3];
    if (tokens < 1 || batch < 1) fail(op, "T and B must be positive");
    require(op, q, DType::BF16, 128, 32, tokens, batch, "q");
    require(op, gate, DType::BF16, 128, 32, tokens, batch, "gate");
    require(op, out, DType::BF16, 128, 32, tokens, batch, "out");
    require(op, positions, DType::I32, tokens, batch, 1, 1, "positions", 4);
    require(op, rows, DType::I32, batch, 1, 1, 1, "rows", 4);
    require_paged(op, cache, summary);
    if (!(scale > 0.0F)) fail(op, "scale must be positive");
    if (envelope.max_keys > static_cast<std::uint32_t>(kMuseMaxPositions)) {
        fail(op, "invalid envelope");
    }

    const detail::MuseSparsePlan plan =
        detail::muse_sparse_plan(selection, tokens, batch, envelope.max_keys);
    const detail::MuseSparseWorkspace ws = detail::muse_sparse_workspace(plan, batch);
    auto scope = workspace.scope();
    detail::MuseSparseLaunch launch{};
    launch.q         = &q;
    launch.gate      = &gate;
    launch.positions = &positions;
    launch.rows      = &rows;
    launch.cache     = &cache;
    launch.summary   = &summary;
    launch.selection = selection;
    launch.scale     = scale;
    launch.plan      = plan;
    launch.row_m     = static_cast<float*>(workspace.alloc_bytes(ws.row_bytes).data);
    launch.row_l     = static_cast<float*>(workspace.alloc_bytes(ws.row_bytes).data);
    launch.scores    = static_cast<float*>(workspace.alloc_bytes(ws.score_bytes).data);
    launch.lists     = static_cast<std::int32_t*>(workspace.alloc_bytes(ws.list_bytes).data);
    launch.counts    = static_cast<std::int32_t*>(workspace.alloc_bytes(ws.count_bytes).data);
    if (plan.nsplit > 1) {
        launch.ws_acc = static_cast<float*>(workspace.alloc_bytes(ws.acc_bytes).data);
        launch.ws_m   = static_cast<float*>(workspace.alloc_bytes(ws.m_bytes).data);
        launch.ws_l   = static_cast<float*>(workspace.alloc_bytes(ws.m_bytes).data);
    }
    if (plan.short_blocks > 0) {
        launch.short_row_m  = static_cast<float*>(workspace.alloc_bytes(ws.short_row_bytes).data);
        launch.short_row_l  = static_cast<float*>(workspace.alloc_bytes(ws.short_row_bytes).data);
        launch.short_scores = static_cast<float*>(workspace.alloc_bytes(ws.short_score_bytes).data);
        launch.short_lists =
            static_cast<std::int32_t*>(workspace.alloc_bytes(ws.short_list_bytes).data);
        launch.short_counts =
            static_cast<std::int32_t*>(workspace.alloc_bytes(ws.short_count_bytes).data);
    }
    launch.out = &out;
    detail::muse_sparse_attention_launch(launch, stream);
}

std::size_t muse_sparse_attention_workspace_capacity_bytes(const MuseSparseSelection& selection,
                                                           MuseAttentionEnvelope envelope,
                                                           std::int32_t min_tokens,
                                                           std::int32_t max_tokens,
                                                           std::int32_t batch_size) {
    constexpr const char* op = "muse_sparse_attention workspace";
    require_selection(op, selection);
    if (min_tokens < 1 || max_tokens < min_tokens || batch_size < 1 || envelope.max_keys < 1) {
        fail(op, "invalid interval");
    }
    const bool exact  = muse_sparse_attention_is_exact(selection, envelope);
    std::size_t worst = 0;
    if (exact && max_tokens > kMuseSparseFixedSequenceTokens) {
        worst = muse_attention_workspace_capacity_bytes(
            0U, envelope, std::max(min_tokens, kMuseSparseFixedSequenceTokens + 1), max_tokens,
            batch_size);
    }
    const std::int32_t sparse_last =
        exact ? std::min(max_tokens, kMuseSparseFixedSequenceTokens) : max_tokens;
    for (std::int32_t t = min_tokens; t <= sparse_last; ++t) {
        const auto plan = detail::muse_sparse_plan(selection, t, batch_size, envelope.max_keys);
        worst = std::max(worst, workspace_total(detail::muse_sparse_workspace(plan, batch_size)));
    }
    return worst;
}

} // namespace ninfer::ops
