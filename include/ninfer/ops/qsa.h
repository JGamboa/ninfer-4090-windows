// Derived from sybrix ninfer-flash-next@a2fd69b (Apache-2.0): include/ninfer/ops/qsa.h.
// Changes: index append maintains a pooled-key plane and select reads it (QsaGeometry); sparse attention takes a WorkspaceArena (split partials) plus qsa_sparse_attention_workspace_bytes; select validates Di%32==0 (<=128) and heads in {1,2,4}.
#pragma once

#include "core/arena.h"
#include "core/paged_kv_cache.h"
#include "core/tensor.h"

#include <cuda_runtime.h> // cudaStream_t

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

/**
 * Qwen4Exp query-sparse attention (QSA); see docs/maintainer/qwen4_exp-model.md.
 *
 * Execution columns are grouped per sequence: a [.., W, B] operand holds W consecutive columns of
 * each of B sequences, `positions` is contiguous I32 [W,B] of absolute cache positions, and `rows`
 * is contiguous I32 [B] selecting each sequence's block-table row. A column at position p sees
 * the p+1 tokens [0,p] of its sequence. Paged raw index keys live in a BF16 plane
 * [Di,64,1,pages] and their pooled blocks in a second plane (see qsa_index_append), both sharing
 * the Main K/V block tables (I32 [logical_pages, rows]).
 *
 * RoPE here is Text 1-D split-half NeoX over the first `rotary_dim` dimensions with angle
 * position * theta^(-2i/rotary_dim); the remaining dimensions are unchanged. RMSNorm is
 * zero-centred: x / sqrt(mean(x^2) + eps) * (1 + w). Oracles evaluate the stated formulas in FP64
 * from the represented inputs, rounding to BF16 where noted.
 */

/// Index queries: out[:,h,c] = BF16(RoPE_{pos(c)}(BF16(RMSNorm(q[:,h,c]; weight)))).
/// `q`/`out` contiguous BF16 [Di,Hi,W,B]; weight BF16 [Di]. `positions` are the RoPE positions of
/// the columns: I32 [W*B] (1-D) or [W*B,3] axis-major Text MRoPE, where pair i uses axis i%3.
void qsa_prepare_query(const Tensor& q, const Tensor& weight, const Tensor& positions,
                       std::int32_t rotary_dim, float theta, float eps, Tensor& out,
                       cudaStream_t stream);

struct QsaGeometry {
    std::int32_t compress_ratio = 4;    // tokens per pooled block
    std::int32_t block_budget   = 512;  // selected blocks (token budget / ratio)
    std::int32_t rotary_dim     = 64;
    float theta                 = 1.0e7F;
    float eps                   = 1.0e-6F;

    [[nodiscard]] constexpr std::int32_t max_selected() const noexcept {
        return block_budget * compress_ratio + compress_ratio - 1;
    }
};

/**
 * Index-key append with incremental pooling. Writes the raw index keys `keys` (contiguous BF16
 * [Di,W,B]) to the slots of their positions in `index_pages`, then re-pools every block that a
 * written column completes into `pooled_pages`:
 *
 *   kbar_b = BF16(RoPE_{bR}(BF16(RMSNorm(BF16(mean_{j<R} key[bR+j]); key_norm))))      R = compress_ratio
 *
 * so that after any append the pooled plane holds, for every block b < floor(V/R) of a sequence
 * whose newest written token is V-1, the kbar_b of the raw keys currently stored (V = tokens
 * written so far). Pooled blocks are a pure function of the stored raw keys, which makes the
 * plane valid under every state transition of the index plane: a speculative window that writes
 * rejected tokens is repaired when the live token takes the slot (it completes the same block
 * again), prefix reuse and context checkpoints copy both planes with the page, and slots of a
 * partial block carry no pooled value until the block completes. Slots past the newest written
 * token are never read.
 *
 * `index_pages` is BF16 [Di,64,1,pages]. `pooled_pages` is BF16 [Di/R,64,1,pages], i.e. Di*64/R
 * elements per page holding 64/R pooled vectors of Di elements: block b of a sequence lives in
 * page block_tables[row][b / (64/R)] at vector b % (64/R). Both planes share the Main K/V block
 * tables (I32 [logical_pages, rows]); R must divide 64. `valid_columns` is contiguous device
 * I32 [B] or an empty Tensor (all W columns live): column c of sequence b is written (and may
 * complete a block) only when c < valid_columns[b], so a speculative verify window whose tail
 * columns repeat a live position leaves that slot to its live column.
 * `rope_positions` (I32 [W*B] or [W*B,3]) and `position_pages` (I32 [4,64,1,pages]: three axes
 * and a zero pad) are both given or both empty; when given each column's RoPE position is
 * recorded and pooled blocks rotate with their first token's recorded position instead of bR.
 */
void qsa_index_append(const Tensor& keys, const Tensor& positions, const Tensor& valid_columns,
                      const Tensor& rows, const Tensor& index_pages, const Tensor& pooled_pages,
                      const Tensor& block_tables, const Tensor& key_norm,
                      const QsaGeometry& geometry, const Tensor& rope_positions,
                      const Tensor& position_pages, cudaStream_t stream);

/// Workspace for qsa_select over at most `columns` columns whose visible extents do not exceed
/// `max_visible` (the same bound passed to qsa_select).
[[nodiscard]] std::size_t qsa_select_workspace_bytes(const QsaGeometry& geometry,
                                                     std::int32_t columns,
                                                     std::int32_t max_visible);

/**
 * Token selection. For column c at position p with V=p+1 visible tokens and nb=floor(V/R)
 * complete blocks b covering tokens [bR, bR+R):
 *
 *   score  = sum_h relu(<query[:,h,c], kbar_b>) / sqrt(Di)          (FP32)
 *   chosen = the min(nb, block_budget) blocks of largest score; ties prefer lower b
 *   tokens = every token of each chosen block, then the V - nb*R tail tokens
 *
 * kbar_b is read from `pooled_pages` (see qsa_index_append) through the block-table row of the
 * column's sequence. `selected` (I32 [max_selected, W, B]) receives the chosen positions in
 * ascending order and `counts` (I32 [W,B]) their number; slots past a count are unspecified.
 * When nb <= block_budget every visible token is selected. `query` is the prepared BF16
 * [Di,Hi,W,B] index query; `positions` are the columns' cache positions (visibility), ascending
 * within each sequence.
 * `max_visible` bounds every column's p+1 and fixes the launch shape (CUDA Graph stable).
 */
void qsa_select(const Tensor& query, const Tensor& positions, const Tensor& rows,
                const Tensor& pooled_pages, const Tensor& block_tables,
                const QsaGeometry& geometry, std::int32_t max_visible, WorkspaceArena& workspace,
                Tensor& selected, Tensor& counts, cudaStream_t stream);

/**
 * Attention over selected tokens for grouped heads (Hq query heads per Hkv KV heads, D=256):
 *
 *   s_j        = scale * <q[:,h,c], K[sel_j, h/(Hq/Hkv)]>        j < counts[c]
 *   out[:,h,c] = sum_j softmax_j(s) * V[sel_j, h/(Hq/Hkv)]
 *
 * K/V are read from the paged Main cache `cache` (BFloat16 or Fp8E4M3Row256 storage) through
 * the block-table row of each column's sequence; FP8 K is stored Hadamard-transformed and the
 * transform is applied to q. `q`/`out` contiguous BF16 [D,Hq,W,B].
 *
 * Narrow calls (few columns) split each selected set over several CTAs and merge the partial
 * softmax states; the split depends only on the column count, so the launch shape is CUDA Graph
 * stable. The workspace holds those partials (0 bytes for wide calls).
 */
[[nodiscard]] std::size_t qsa_sparse_attention_workspace_bytes(std::int32_t q_heads,
                                                               std::int32_t kv_heads,
                                                               std::int32_t columns);

/**
 * Device block cache of one layer of a host-resident Main KV (FP8-row256 only; docs/maintainer/
 * paged-kv-cache.md 4.6). Blocks are 4 tokens of a page: physical block id = page * 16 +
 * block-in-page, where `page` comes from the block tables. A cached block holds the same bytes as
 * the paged planes (K, V, scales of every KV head), so attention that reads through the cache is
 * bit-identical to attention over the paged planes. All planes are Device memory.
 *
 *   k, v            FP8_E4M3FN [D, 4, Hkv, slots]  token (slot, o), head h at ((slot*Hkv + h)*4 + o)
 *   k_scale/v_scale FP16       [1, 4, Hkv, slots]
 *   slot_of         I32 [pages*16]  physical block -> slot or -1
 *   block_of        I32 [slots]     slot -> physical block or -1
 *   stamp           I32 [slots]     last step a slot was used (0 = free)
 *
 * Coherence: every write to the paged planes of a position goes through qsa_hot_invalidate first
 * (it drops the block that holds the position); writers that bypass it (page copy, restore, zero)
 * flush the whole cache.
 */
struct QsaHotCacheLayer {
    Tensor k, v, k_scale, v_scale;
    Tensor slot_of, block_of, stamp;
};

/// State shared by the layers (one layer is resolved at a time). `marker` I32 [pages*16] de-duplicates
/// misses within a step, `misses` I32 [capacity] lists them, `control` I32 [16] holds the step, the
/// miss count, the replacement hand, the completion counter and, from byte 32, four u64 statistics
/// (selected blocks, cache hits, blocks fetched, blocks that did not fit). All zero-initialised.
struct QsaHotCacheScratch {
    Tensor marker, misses, control;
};

/// Statistics block of QsaHotCacheScratch::control.
struct QsaHotCacheStats {
    std::uint64_t selected_blocks = 0; // selected blocks summed over columns (once per column)
    std::uint64_t hit_blocks      = 0; // of those, resident in the cache
    std::uint64_t fetched_blocks  = 0; // distinct missing blocks copied from the host planes
    std::uint64_t dropped_blocks  = 0; // distinct missing blocks left uncached (read from the host planes)
};

/// Drops the cached block of every position the columns are about to write. Same operands as
/// qsa_index_append: `positions` I32 [W,B], `valid_columns` I32 [B] or empty, `rows` I32 [B].
void qsa_hot_invalidate(const QsaHotCacheLayer& layer, const Tensor& positions,
                        const Tensor& valid_columns, const Tensor& rows, const Tensor& block_tables,
                        cudaStream_t stream);

/// Makes the blocks of the selected tokens resident where capacity allows (blocks that do not fit
/// stay readable from the paged planes), copying misses from `host_cache` zero-copy. Run after the
/// layer's K/V were written and before qsa_sparse_attention with the same `hot`.
void qsa_hot_resolve(const QsaHotCacheLayer& layer, const QsaHotCacheScratch& scratch,
                     const Tensor& selected, const Tensor& counts, const Tensor& rows,
                     const PagedKVBatchLayerView& host_cache, cudaStream_t stream);

/// Empties the cache (all slots free, no block resident).
void qsa_hot_flush(const QsaHotCacheLayer& layer, cudaStream_t stream);

/// Reads the statistics block (synchronises the stream first).
[[nodiscard]] QsaHotCacheStats qsa_hot_stats(const QsaHotCacheScratch& scratch, cudaStream_t stream);

/// `workspace` capacity must cover qsa_sparse_attention_workspace_bytes(Hq, Hkv, W*B). With `hot`
/// (FP8 `cache` only) tokens whose block is resident in the Device block cache are read from it.
void qsa_sparse_attention(const Tensor& q, const Tensor& selected, const Tensor& counts,
                          const Tensor& rows, const PagedKVBatchLayerView& cache, float scale,
                          WorkspaceArena& workspace, Tensor& out, cudaStream_t stream,
                          const QsaHotCacheLayer* hot = nullptr);

} // namespace ninfer::ops
