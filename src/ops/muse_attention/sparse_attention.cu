#include "core/device.h"
#include "ops/muse_attention/sparse_kernels.cuh"
#include "ops/muse_attention/sparse_launch.h"

#include <algorithm>
#include <mutex>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

using namespace sparse;

constexpr int kMaxSplits           = 512;
constexpr int kMinKeysPerSplit     = 32;
constexpr int kTargetCtas          = 512;
constexpr int kWideDecodeColumns   = 8;
constexpr int kWideDecodeMaxTokens = 64;
constexpr int kWideDecodeCtas      = 128;
// Score passes: one CTA per SM, at least 64 summary keys per CTA, at most 64 splits (pass 2 folds
// every split's row partials in its prologue).
constexpr int kScoreCtas         = 128;
constexpr int kScoreMinKeys      = 64;
constexpr int kScoreMaxSplits    = 64;

template <int QT, int Pass>
void launch_score(const SparseArgs& args, dim3 grid, cudaStream_t stream) {
    using Shape = SpShape<QT>;
    static std::once_flag once;
    std::call_once(once, [] {
        CUDA_CHECK(cudaFuncSetAttribute(sp_score_kernel<QT, Pass>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(Shape::kScoreSmem)));
    });
    sp_score_kernel<QT, Pass><<<grid, Shape::kThreads, Shape::kScoreSmem, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

template <int QT, MuseKvStorage Storage, bool Direct>
void launch_attend(const SparseArgs& args, dim3 grid, cudaStream_t stream) {
    using Shape = SpShape<QT>;
    static std::once_flag once;
    std::call_once(once, [] {
        CUDA_CHECK(cudaFuncSetAttribute(sp_attend_kernel<QT, Storage, Direct>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(Shape::kAttendSmem)));
    });
    sp_attend_kernel<QT, Storage, Direct>
        <<<grid, Shape::kThreads, Shape::kAttendSmem, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

template <int QT, MuseKvStorage Storage>
void launch_storage(const SparseArgs& args, const MuseSparsePlan& plan, std::int32_t batch,
                    cudaStream_t stream) {
    const dim3 grid(plan.tiles, plan.nsplit, batch * 2);
    if (plan.nsplit == 1) {
        launch_attend<QT, Storage, true>(args, grid, stream);
        return;
    }
    launch_attend<QT, Storage, false>(args, grid, stream);
    sp_reduce_kernel<QT><<<dim3(16 * QT, plan.tiles * 2, batch), 256, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

template <int QT>
void launch_tile(const SparseArgs& args, const MuseSparsePlan& plan, MuseKvStorage storage,
                 std::int32_t batch, cudaStream_t stream) {
    const dim3 score_grid(plan.tiles, plan.score_splits, batch * 2);
    launch_score<QT, 1>(args, score_grid, stream);
    launch_score<QT, 2>(args, score_grid, stream);
    sp_select_kernel<<<dim3(plan.tiles, 2, batch), 256, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
    if (storage == MuseKvStorage::PagedBF16) {
        launch_storage<QT, MuseKvStorage::PagedBF16>(args, plan, batch, stream);
    } else {
        launch_storage<QT, MuseKvStorage::PagedInt4G32>(args, plan, batch, stream);
    }
}

int sub_shift_of(const Tensor& summary) {
    switch (summary.ne[1]) {
    case 1: return 0;
    case 2: return 1;
    case 4: return 2;
    default: throw std::invalid_argument("muse sparse attention: summary sub-blocks must be 1, 2 or 4");
    }
}

} // namespace

MuseSparsePlan muse_sparse_plan(const MuseSparseSelection& sel, std::int32_t tokens,
                                std::int32_t batch, std::uint32_t max_keys) {
    if (tokens < 1 || batch < 1 || max_keys < 1) {
        throw std::invalid_argument("muse_sparse_attention: invalid plan inputs");
    }
    MuseSparsePlan plan{};
    const int want    = std::min(tokens, 8);
    const int natural = want <= 1 ? 1 : want <= 2 ? 2 : want <= 4 ? 4 : 8;
    plan.tile_columns = std::min<int>(natural, static_cast<int>(sel.tile_columns));
    plan.tiles        = (tokens + plan.tile_columns - 1) / plan.tile_columns;
    const std::int64_t max_block = (static_cast<std::int64_t>(max_keys) - 1) >> 6;
    const std::int64_t max_lb    = std::max<std::int64_t>(0, max_block - sel.local_blocks + 1);
    plan.max_cand    = static_cast<std::int32_t>(std::max<std::int64_t>(1, max_lb - sel.sink_blocks));
    plan.list_stride = static_cast<std::int32_t>(sel.sink_blocks + sel.top_blocks + sel.local_blocks + 1);

    const std::int64_t base_ctas = static_cast<std::int64_t>(plan.tiles) * 2 * batch;
    const bool wide_decode =
        plan.tile_columns == kWideDecodeColumns && tokens <= kWideDecodeMaxTokens;
    const std::int64_t target     = wide_decode ? kWideDecodeCtas : kTargetCtas;
    const std::int64_t want_split = (target + base_ctas - 1) / base_ctas;
    const std::int64_t by_keys =
        std::max<std::int64_t>(1, static_cast<std::int64_t>(plan.list_stride) * 64 / kMinKeysPerSplit);
    plan.nsplit = static_cast<std::int32_t>(
        std::clamp<std::int64_t>(std::min(want_split, by_keys), 1, kMaxSplits));

    const std::int64_t score_want = (kScoreCtas + base_ctas - 1) / base_ctas;
    // Sub-block count is not known here; one summary key per block is the conservative bound.
    const std::int64_t score_keys = std::max<std::int64_t>(1, plan.max_cand / kScoreMinKeys);
    plan.score_splits = static_cast<std::int32_t>(
        std::clamp<std::int64_t>(std::min(score_want, score_keys), 1, kScoreMaxSplits));
    return plan;
}

MuseSparseWorkspace muse_sparse_workspace(const MuseSparsePlan& plan, std::int32_t batch) {
    const std::size_t rows  = static_cast<std::size_t>(plan.tile_columns) * 16;
    const std::size_t parts = static_cast<std::size_t>(batch) * plan.tiles * 2;
    MuseSparseWorkspace ws{};
    ws.row_bytes   = parts * plan.score_splits * rows * sizeof(float);
    ws.score_bytes = parts * static_cast<std::size_t>(plan.max_cand) * sizeof(float);
    ws.list_bytes  = parts * static_cast<std::size_t>(plan.list_stride) * sizeof(std::int32_t);
    ws.count_bytes = parts * sizeof(std::int32_t);
    if (plan.nsplit > 1) {
        ws.acc_bytes = parts * plan.nsplit * rows * 128 * sizeof(float);
        ws.m_bytes   = parts * plan.nsplit * rows * sizeof(float);
    }
    return ws;
}

void muse_sparse_attention_launch(const MuseSparseLaunch& l, cudaStream_t stream) {
    SparseArgs args{};
    args.q            = static_cast<const __nv_bfloat16*>(l.q->data);
    args.gate         = static_cast<const __nv_bfloat16*>(l.gate->data);
    args.positions    = static_cast<const std::int32_t*>(l.positions->data);
    args.rows         = static_cast<const std::int32_t*>(l.rows->data);
    args.kv           = muse_kv_device(*l.cache);
    args.summary      = static_cast<const __half*>(l.summary->data);
    args.sub_shift    = sub_shift_of(*l.summary);
    args.tokens       = l.q->ne[2];
    args.tile_columns = l.plan.tile_columns;
    args.top_blocks   = static_cast<int>(l.selection.top_blocks);
    args.sink_blocks  = static_cast<int>(l.selection.sink_blocks);
    args.local_blocks = static_cast<int>(l.selection.local_blocks);
    args.score_splits = l.plan.score_splits;
    args.max_cand     = l.plan.max_cand;
    args.list_stride  = l.plan.list_stride;
    args.nsplit       = l.plan.nsplit;
    args.scale_log2   = l.scale * 1.4426950408889634F;
    args.row_m        = l.row_m;
    args.row_l        = l.row_l;
    args.scores       = l.scores;
    args.lists        = l.lists;
    args.counts       = l.counts;
    args.ws_acc       = l.ws_acc;
    args.ws_m         = l.ws_m;
    args.ws_l         = l.ws_l;
    args.out          = static_cast<__nv_bfloat16*>(l.out->data);
    const std::int32_t batch = l.q->ne[3];
    switch (l.plan.tile_columns) {
    case 1: launch_tile<1>(args, l.plan, l.cache->storage, batch, stream); break;
    case 2: launch_tile<2>(args, l.plan, l.cache->storage, batch, stream); break;
    case 4: launch_tile<4>(args, l.plan, l.cache->storage, batch, stream); break;
    default: launch_tile<8>(args, l.plan, l.cache->storage, batch, stream); break;
    }
}

void muse_key_summary_launch(const Tensor& positions, const Tensor& rows,
                             const MuseKvCacheView& cache, const MuseKeySummaryParams& params,
                             Tensor& summary, cudaStream_t stream) {
    SummaryArgs args{};
    args.positions     = static_cast<const std::int32_t*>(positions.data);
    args.rows          = static_cast<const std::int32_t*>(rows.data);
    args.valid_columns = params.valid_columns != nullptr
                             ? static_cast<const std::int32_t*>(params.valid_columns->data)
                             : nullptr;
    args.kv            = muse_kv_device(cache);
    args.summary       = static_cast<__half*>(summary.data);
    args.sub_shift     = sub_shift_of(summary);
    args.tokens        = positions.ne[0];
    args.int4          = cache.storage == MuseKvStorage::PagedInt4G32;
    const int group    = 64 >> args.sub_shift;
    const std::int32_t batch = positions.ne[1];
    // Sub-blocks a run of T sequential positions can touch.
    const unsigned span = static_cast<unsigned>((args.tokens + group - 1) / group + 1);
    sp_summary_kernel<<<dim3(span, static_cast<unsigned>(batch) * 2U), 128, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
