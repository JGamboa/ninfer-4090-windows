#pragma once

#include "ninfer/ops/muse_attention.h"

namespace ninfer::ops {

/**
 * Block-sparse global attention for the Muse Glimmer NoPE layers (opt-in; the exact Op
 * muse_attention stays the default). A training-free approximation: each tile of query columns
 * attends a bounded set of 64-token KV pages instead of every key. See
 * docs/maintainer/muse-attention.md, "Block-sparse global attention".
 *
 * Key summary plane (one per global layer, page-indexed like the K/V planes):
 *   summary FP16 [128, R, N, 2]; element (d, s, page, h). A page holds R sub-blocks of G = 64/R
 *   tokens (R in {1, 2, 4}); sub-block s covers page offsets [s*G, (s+1)*G). For the n keys K[j]
 *   stored so far in a sub-block (decoded cache values), per dim d:
 *     summary[d] = FP16_RNE(sum_j K[j][d] / n)      (the mean key; FP32 sum in position order)
 */
inline constexpr std::int32_t kMuseSummaryWidth = 128;

struct MuseKeySummaryParams {
    // Optional I32 [B], as MuseQkPrepareParams::valid_columns: only columns t < valid_columns[b]
    // were written to the cache by this call.
    const Tensor* valid_columns = nullptr;
};

/**
 * Op: muse_key_summary_update - recomputes the summary of every sub-block that this call's
 * positions touch, from the keys already stored in the cache.
 *
 *   positions I32 [T,B] (sequential per row), rows I32 [B], cache: PagedBF16 or PagedInt4G32
 *   (already written by muse_qk_prepare for these positions; every earlier position of a touched
 *   sub-block is populated). With p0 = positions[0,b] and plast the last written position of row
 *   b, every sub-block that intersects [p0, plast] is recomputed over its positions <= plast.
 * Numeric: FP32 decode ((code + offset) * scale for INT4), FP32 min/max/sum, one FP16 rounding.
 * Effects: the summary rows of the touched (sub-block, kv head) pairs are completely
 *   overwritten; nothing else is written. Idempotent, so a rejected speculative suffix needs no
 *   restore: the next call that writes those positions recomputes the same sub-blocks.
 * Workspace: none.
 */
void muse_key_summary_update(const Tensor& positions, const Tensor& rows,
                             const MuseKvCacheView& cache, const MuseKeySummaryParams& params,
                             Tensor& summary, cudaStream_t stream);

struct MuseSparseSelection {
    std::uint32_t top_blocks   = 0;  // K: selected 64-token blocks per (tile, kv head); > 0
    std::uint32_t sink_blocks  = 1;  // S: blocks 0..S-1 are always attended
    std::uint32_t local_blocks = 32; // W >= 1: the query's block and the W-1 blocks before it
    std::uint32_t tile_columns = 8;  // 1, 2, 4 or 8: most query columns that share one selection
    // M: 0, or > top_blocks. Calls wider than kMuseSparseFixedSequenceTokens columns first reduce
    // the candidates of the whole call to its M best blocks (see "Call shortlist").
    std::uint32_t shortlist_blocks = 0;
};

/**
 * Op: muse_sparse_attention - muse_attention (global, window = 0) restricted per query tile to a
 * selected set of 64-token blocks.
 *
 * Tiling: the T columns of a row are split into consecutive tiles of
 *   w = min(selection.tile_columns, T<=1 ? 1 : T<=2 ? 2 : T<=4 ? 4 : 8) columns.
 * For one tile of row b (first/last positions pfirst/plast) and kv head h, with block(j) = j/64:
 *   L          = max(0, block(pfirst) - W + 1)
 *   sink       = blocks [0, min(S, L))
 *   local      = blocks [L, block(plast)]
 *   candidates = blocks [S, L)                       (empty when L <= S)
 *   Row r = (column of the tile, query head of kv head h), q its query vector. For a candidate
 *   block c and its sub-block summaries mean[c,s] (q rounded to FP16):
 *     u[r,c,s]  = scale * sum_d q[d] * mean[c,s][d]
 *     Z[r]      = sum over all candidates c and sub-blocks s of exp(u[r,c,s])
 *     score[c]  = sum_r sum_s exp(u[r,c,s]) / Z[r]
 *   selected   = the min(K, |candidates|) candidates of largest score; equal scores resolve to the
 *                lower block index.
 * Call shortlist (M = selection.shortlist_blocks > 0 and T > kMuseSparseFixedSequenceTokens):
 *   with p0 the first position of row b, L0 = max(0, block(p0) - W + 1) and C0 = blocks [S, L0),
 *   when |C0| > M the candidates of every tile of the row are replaced, per kv head h, by
 *     shortlist  = the M blocks of C0 of largest score0, equal scores to the lower block, where
 *                  score0 is the score above over the rows of the columns at offsets
 *                  0, T/16, 2T/16, ..., 15T/16 (integer division) of the call, with Z over C0;
 *     candidates = shortlist + blocks [max(L0, S), L)   (blocks that left the local window
 *                  since p0), and Z of the tile's score is over these candidates.
 *   When |C0| <= M the candidates are unchanged.
 * Every query of the tile then attends, causally (key position <= query position), the keys of
 * sink, selected and local blocks, exactly as muse_attention does over that key set. When
 * |candidates| <= K the key set is every key <= the query position (exact attention).
 *
 * Numeric: scores use FP16 operands with FP32 accumulation and a 2-ulp exp2; attention as
 *   muse_attention over the selected keys (INT4 storage with an 8-column tile: its integer-code
 *   route, otherwise its generic route). The selection is a discrete function of FP32 scores:
 *   candidates whose scores differ by less than FP32 rounding may resolve either way, and
 *   results depend on the tiling (call shape).
 * Supported domain: PagedBF16 or PagedInt4G32 storage, T >= 1, B >= 1.
 * Effects: out completely overwritten; everything else unchanged.
 * Workspace: see muse_sparse_attention_workspace_capacity_bytes.
 * Execution: the caller guarantees max(position)+1 <= envelope.max_keys. An envelope that makes
 *   every tile exact (no position can have more than K candidates) runs muse_attention when
 *   T > kMuseSparseFixedSequenceTokens. Narrower calls (decode and speculative-verify shapes)
 *   launch the same kernel sequence for every envelope, so CUDA Graph envelope profiles of one
 *   call shape share a topology; inside the budget that sequence attends every key.
 */
inline constexpr std::int32_t kMuseSparseFixedSequenceTokens = 16;

void muse_sparse_attention(const Tensor& q, const Tensor& gate, const Tensor& positions,
                           const Tensor& rows, const MuseKvCacheView& cache, const Tensor& summary,
                           const MuseSparseSelection& selection, float scale,
                           MuseAttentionEnvelope envelope, WorkspaceArena& workspace, Tensor& out,
                           cudaStream_t stream);

/** True when the envelope makes muse_sparse_attention identical to exact attention. */
[[nodiscard]] bool muse_sparse_attention_is_exact(const MuseSparseSelection& selection,
                                                  MuseAttentionEnvelope envelope) noexcept;

/** Capacity for every T in [min_tokens,max_tokens] at the exact batch size and envelope. */
[[nodiscard]] std::size_t
muse_sparse_attention_workspace_capacity_bytes(const MuseSparseSelection& selection,
                                               MuseAttentionEnvelope envelope,
                                               std::int32_t min_tokens, std::int32_t max_tokens,
                                               std::int32_t batch_size);

} // namespace ninfer::ops
