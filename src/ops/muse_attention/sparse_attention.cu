#include "core/device.h"
#include "ops/muse_attention/sparse_int4_kernel.cuh"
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
// The 8-column tile runs 8 warps: one CTA per SM (the integer-code INT4 kernel uses 240
// registers per thread). More key splits only add partial-result traffic for the reduce kernel,
// and a prefill chunk of 512 columns or more needs none (it writes the result directly).
constexpr int kWideColumns = 8;
constexpr int kWideCtas    = 128;
// Score passes: one CTA per SM, at least 64 summary keys per CTA, at most 64 splits (pass 2 folds
// every split's row partials in its prologue).
constexpr int kScoreCtas         = 128;
constexpr int kScoreMinKeys      = 64;
constexpr int kScoreMaxSplits    = 64;
// The shortlist pass scores the candidates of the whole call with 16 of its columns.
constexpr int kShortlistColumns  = 16;

template <int NW, int Pass>
void launch_score(const SparseArgs& args, dim3 grid, cudaStream_t stream) {
    using Shape = SpScoreShape<NW>;
    static std::once_flag once;
    std::call_once(once, [] {
        CUDA_CHECK(cudaFuncSetAttribute(sp_score_kernel<NW, Pass>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(Shape::kSmem)));
    });
    sp_score_kernel<NW, Pass><<<grid, Shape::kThreads, Shape::kSmem, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

template <int NW>
void launch_scores(const SparseArgs& args, dim3 grid, cudaStream_t stream) {
    launch_score<NW, 1>(args, grid, stream);
    launch_score<NW, 2>(args, grid, stream);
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

template <bool Direct>
void launch_attend_int4(const SparseArgs& args, dim3 grid, cudaStream_t stream) {
    static std::once_flag once;
    std::call_once(once, [] {
        CUDA_CHECK(cudaFuncSetAttribute(sp_attend_int4_kernel<Direct>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(SpInt4Shape::kSmemBytes)));
    });
    sp_attend_int4_kernel<Direct>
        <<<grid, SpInt4Shape::kThreads, SpInt4Shape::kSmemBytes, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

template <int QT, MuseKvStorage Storage, bool Direct>
void launch_partial(const SparseArgs& args, dim3 grid, cudaStream_t stream) {
    if constexpr (Storage == MuseKvStorage::PagedInt4G32 && QT == kSpInt4Columns) {
        launch_attend_int4<Direct>(args, grid, stream);
    } else {
        launch_attend<QT, Storage, Direct>(args, grid, stream);
    }
}

template <int QT, MuseKvStorage Storage>
void launch_storage(const SparseArgs& args, const MuseSparsePlan& plan, std::int32_t batch,
                    cudaStream_t stream) {
    const dim3 grid(plan.tiles, plan.nsplit, batch * 2);
    if (plan.nsplit == 1) {
        launch_partial<QT, Storage, true>(args, grid, stream);
        return;
    }
    launch_partial<QT, Storage, false>(args, grid, stream);
    // The partial layout is the exact kernel's, and so is the merge.
    muse_attention_reduce_kernel<QT>
        <<<dim3(16 * QT, plan.tiles * 2, batch), 256, 0, stream>>>(sp_exact_args(args));
    CUDA_CHECK(cudaGetLastError());
}

template <int QT>
void launch_tile(const SparseArgs& args, const MuseSparsePlan& plan, MuseKvStorage storage,
                 std::int32_t batch, cudaStream_t stream) {
    launch_scores<QT>(args, dim3(plan.tiles, plan.score_splits, batch * 2), stream);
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

    // Call shortlist: only wide calls, and only when the envelope can exceed it.
    const std::int32_t call_blocks = (tokens + 63) / 64 + 1; // blocks a call can span
    if (sel.shortlist_blocks > 0 && tokens > kMuseSparseFixedSequenceTokens &&
        plan.max_cand > static_cast<std::int32_t>(sel.shortlist_blocks)) {
        plan.short_blocks   = static_cast<std::int32_t>(sel.shortlist_blocks);
        plan.short_max_cand = plan.max_cand;
        plan.short_stride   = static_cast<std::int32_t>(sel.sink_blocks + sel.shortlist_blocks +
                                                        sel.local_blocks) + call_blocks;
        const std::int64_t ctas = 2LL * batch;
        plan.short_splits = static_cast<std::int32_t>(std::clamp<std::int64_t>(
            std::min<std::int64_t>((kScoreCtas + ctas - 1) / ctas,
                                   std::max<std::int64_t>(1, plan.short_max_cand / kScoreMinKeys)),
            1, kScoreMaxSplits));
        // A tile's candidates: the shortlist and the blocks that left the local window since the
        // call's first position.
        plan.max_cand = plan.short_blocks + call_blocks;
    }

    const std::int64_t base_ctas = static_cast<std::int64_t>(plan.tiles) * 2 * batch;
    const std::int64_t target     = plan.tile_columns == kWideColumns ? kWideCtas : kTargetCtas;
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
    if (plan.short_blocks > 0) {
        const std::size_t calls = static_cast<std::size_t>(batch) * 2;
        ws.short_row_bytes   = calls * plan.short_splits * (kShortlistColumns * 16) * sizeof(float);
        ws.short_score_bytes = calls * static_cast<std::size_t>(plan.short_max_cand) * sizeof(float);
        ws.short_list_bytes  = calls * static_cast<std::size_t>(plan.short_stride) * sizeof(std::int32_t);
        ws.short_count_bytes = calls * sizeof(std::int32_t);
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
    if (l.plan.short_blocks > 0) {
        // The shortlist is the top-`short_blocks` selection of one tile that spans the call,
        // scored by kShortlistColumns evenly spaced columns: the same kernels with other extents.
        SparseArgs call   = args;
        call.tile_columns = args.tokens;
        call.top_blocks   = l.plan.short_blocks;
        call.score_splits = l.plan.short_splits;
        call.max_cand     = l.plan.short_max_cand;
        call.list_stride  = l.plan.short_stride;
        call.row_m        = l.short_row_m;
        call.row_l        = l.short_row_l;
        call.scores       = l.short_scores;
        call.lists        = l.short_lists;
        call.counts       = l.short_counts;
        launch_scores<kShortlistColumns>(call, dim3(1, l.plan.short_splits, batch * 2), stream);
        sp_select_kernel<<<dim3(1, 2, batch), 256, 0, stream>>>(call);
        CUDA_CHECK(cudaGetLastError());
        args.short_list   = l.short_lists;
        args.short_blocks = l.plan.short_blocks;
        args.short_stride = l.plan.short_stride;
    }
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
