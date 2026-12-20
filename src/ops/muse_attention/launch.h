#pragma once

#include "ninfer/ops/muse_attention.h"

namespace ninfer::ops::detail {

struct MuseAttentionPlan {
    std::int32_t tile_columns; // 1, 2, 4 or 8 query columns per CTA (rows = 16 * columns)
    std::int32_t tiles;
    std::int32_t nsplit;
};

[[nodiscard]] MuseAttentionPlan muse_attention_plan(std::uint32_t window, std::int32_t tokens,
                                                    std::int32_t batch, std::uint32_t max_keys);

// Workspace partitions (bytes, unaligned) for one plan.
struct MuseAttentionWorkspace {
    std::size_t acc_bytes;
    std::size_t m_bytes;
};
[[nodiscard]] MuseAttentionWorkspace muse_attention_workspace(const MuseAttentionPlan& plan,
                                                              std::int32_t batch);

struct MuseAttentionLaunch {
    const Tensor* q;
    const Tensor* gate;
    const Tensor* positions;
    const Tensor* rows;
    const MuseKvCacheView* cache;
    std::uint32_t window;
    float scale;
    MuseAttentionPlan plan;
    float* ws_acc;
    float* ws_m;
    float* ws_l;
    Tensor* out;
};

void muse_attention_launch(const MuseAttentionLaunch& launch, cudaStream_t stream);

void muse_qk_prepare_launch(const Tensor& positions, const Tensor& rows, Tensor& q, const Tensor& k,
                            const Tensor& v, const MuseQkPrepareParams& params,
                            const MuseKvCacheView& cache, cudaStream_t stream);

} // namespace ninfer::ops::detail
