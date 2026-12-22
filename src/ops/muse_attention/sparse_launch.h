#pragma once

#include "ninfer/ops/muse_sparse_attention.h"

namespace ninfer::ops::detail {

struct MuseSparsePlan {
    std::int32_t tile_columns; // 1, 2, 4 or 8 query columns per selection tile
    std::int32_t tiles;
    std::int32_t nsplit;       // attend key splits per tile
    std::int32_t score_splits; // candidate splits per tile of the score passes
    std::int32_t max_cand;     // candidate blocks any position of the envelope can have
    std::int32_t list_stride;  // blocks one tile can attend
    // Call shortlist (short_blocks == 0: none; max_cand is then the envelope's candidate count).
    std::int32_t short_blocks;
    std::int32_t short_splits;   // candidate splits of the shortlist score passes
    std::int32_t short_max_cand; // candidate blocks the first position of a call can have
    std::int32_t short_stride;   // entries of one shortlist block list
};

[[nodiscard]] MuseSparsePlan muse_sparse_plan(const MuseSparseSelection& selection,
                                              std::int32_t tokens, std::int32_t batch,
                                              std::uint32_t max_keys);

// Workspace partitions (bytes, unaligned) for one plan.
struct MuseSparseWorkspace {
    std::size_t row_bytes;   // row_m and row_l each
    std::size_t score_bytes;
    std::size_t list_bytes;
    std::size_t count_bytes;
    std::size_t acc_bytes;   // attend split partials (0 when nsplit == 1)
    std::size_t m_bytes;     // ws_m and ws_l each
    std::size_t short_row_bytes; // shortlist row_m and row_l each (0 without a shortlist)
    std::size_t short_score_bytes;
    std::size_t short_list_bytes;
    std::size_t short_count_bytes;
};
[[nodiscard]] MuseSparseWorkspace muse_sparse_workspace(const MuseSparsePlan& plan,
                                                        std::int32_t batch);

struct MuseSparseLaunch {
    const Tensor* q;
    const Tensor* gate;
    const Tensor* positions;
    const Tensor* rows;
    const MuseKvCacheView* cache;
    const Tensor* summary;
    MuseSparseSelection selection;
    float scale;
    MuseSparsePlan plan;
    float* row_m;
    float* row_l;
    float* scores;
    std::int32_t* lists;
    std::int32_t* counts;
    float* ws_acc;
    float* ws_m;
    float* ws_l;
    float* short_row_m;
    float* short_row_l;
    float* short_scores;
    std::int32_t* short_lists;
    std::int32_t* short_counts;
    Tensor* out;
};

void muse_sparse_attention_launch(const MuseSparseLaunch& launch, cudaStream_t stream);

void muse_key_summary_launch(const Tensor& positions, const Tensor& rows,
                             const MuseKvCacheView& cache, const MuseKeySummaryParams& params,
                             Tensor& summary, cudaStream_t stream);

} // namespace ninfer::ops::detail
