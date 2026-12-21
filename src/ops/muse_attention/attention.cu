#include "core/device.h"
#include "ops/muse_attention/attention_int4_kernel.cuh"
#include "ops/muse_attention/attention_kernel.cuh"
#include "ops/muse_attention/launch.h"

#include <algorithm>
#include <mutex>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

constexpr int kMaxSplits       = 512;
constexpr int kMinKeysPerSplit = 32;
constexpr int kTargetCtas      = 512; // ~4 resident CTAs per SM on a 128-SM device
// A speculative verify block (5..16 columns per row, up to 64 columns) runs the 8-warp tile: one
// CTA per SM. More key splits only add partial-result traffic for the reduce kernel.
constexpr int kWideDecodeColumns   = 8;
constexpr int kWideDecodeMaxTokens = 64;
constexpr int kWideDecodeCtas      = 128;

template <int QT, MuseKvStorage Storage, bool Direct>
void launch_kernel(const MuseAttnArgs& args, dim3 grid, cudaStream_t stream) {
    using Shape = MuseMmaShape<QT>;
    static std::once_flag once;
    std::call_once(once, [] {
        CUDA_CHECK(cudaFuncSetAttribute(muse_attention_kernel<QT, Storage, Direct>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(Shape::kSmemBytes)));
    });
    muse_attention_kernel<QT, Storage, Direct>
        <<<grid, Shape::kThreads, Shape::kSmemBytes, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

template <int QT, bool Direct>
void launch_int4_kernel(const MuseAttnArgs& args, dim3 grid, cudaStream_t stream) {
    constexpr int KT = kMuseInt4KeyTile;
    using Shape      = MuseInt4Shape<QT, KT>;
    static std::once_flag once;
    std::call_once(once, [] {
        CUDA_CHECK(cudaFuncSetAttribute(muse_attention_int4_kernel<QT, Direct, KT>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(Shape::kSmemBytes)));
    });
    muse_attention_int4_kernel<QT, Direct, KT>
        <<<grid, Shape::kThreads, Shape::kSmemBytes, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

template <int QT, MuseKvStorage Storage, bool Direct>
void launch_partial(const MuseAttnArgs& args, dim3 grid, cudaStream_t stream) {
    if constexpr (Storage == MuseKvStorage::PagedInt4G32 && kMuseInt4CodeKernel<QT>) {
        launch_int4_kernel<QT, Direct>(args, grid, stream);
    } else {
        launch_kernel<QT, Storage, Direct>(args, grid, stream);
    }
}

template <int QT, MuseKvStorage Storage>
void launch_storage(const MuseAttnArgs& args, const MuseAttentionPlan& plan, std::int32_t batch,
                    cudaStream_t stream) {
    const dim3 grid(plan.tiles, plan.nsplit, batch * 2);
    if (plan.nsplit == 1) {
        launch_partial<QT, Storage, true>(args, grid, stream);
        return;
    }
    launch_partial<QT, Storage, false>(args, grid, stream);
    muse_attention_reduce_kernel<QT><<<dim3(16 * QT, plan.tiles * 2, batch), 256, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

template <int QT>
void launch_rows(const MuseAttnArgs& args, const MuseAttentionPlan& plan, MuseKvStorage storage,
                 std::int32_t batch, cudaStream_t stream) {
    switch (storage) {
    case MuseKvStorage::SlidingRingBF16:
        launch_storage<QT, MuseKvStorage::SlidingRingBF16>(args, plan, batch, stream);
        break;
    case MuseKvStorage::PagedBF16:
        launch_storage<QT, MuseKvStorage::PagedBF16>(args, plan, batch, stream);
        break;
    case MuseKvStorage::PagedInt4G32:
        launch_storage<QT, MuseKvStorage::PagedInt4G32>(args, plan, batch, stream);
        break;
    }
}

} // namespace

MuseAttentionPlan muse_attention_plan(std::uint32_t window, std::int32_t tokens,
                                      std::int32_t batch, std::uint32_t max_keys) {
    if (tokens < 1 || batch < 1 || max_keys < 1) {
        throw std::invalid_argument("muse_attention: invalid plan inputs");
    }
    MuseAttentionPlan plan{};
    const int want = std::min(tokens, 8);
    plan.tile_columns = want <= 1 ? 1 : want <= 2 ? 2 : want <= 4 ? 4 : 8;
    plan.tiles        = (tokens + plan.tile_columns - 1) / plan.tile_columns;
    const std::uint32_t span =
        window > 0 ? std::min<std::uint32_t>(max_keys, window + plan.tile_columns - 1) : max_keys;
    const std::int64_t base_ctas = static_cast<std::int64_t>(plan.tiles) * 2 * batch;
    const bool wide_decode =
        plan.tile_columns == kWideDecodeColumns && tokens <= kWideDecodeMaxTokens;
    const std::int64_t target     = wide_decode ? kWideDecodeCtas : kTargetCtas;
    const std::int64_t want_split = (target + base_ctas - 1) / base_ctas;
    const std::int64_t by_keys    = std::max<std::int64_t>(1, span / kMinKeysPerSplit);
    plan.nsplit = static_cast<std::int32_t>(
        std::clamp<std::int64_t>(std::min(want_split, by_keys), 1, kMaxSplits));
    return plan;
}

MuseAttentionWorkspace muse_attention_workspace(const MuseAttentionPlan& plan,
                                                std::int32_t batch) {
    if (plan.nsplit == 1) return {0, 0};
    const std::size_t rows  = static_cast<std::size_t>(plan.tile_columns) * 16;
    const std::size_t parts = static_cast<std::size_t>(batch) * plan.tiles * 2 * plan.nsplit;
    return {parts * rows * 128 * sizeof(float), parts * rows * sizeof(float)};
}

void muse_attention_launch(const MuseAttentionLaunch& l, cudaStream_t stream) {
    MuseAttnArgs args{};
    args.q         = static_cast<const __nv_bfloat16*>(l.q->data);
    args.gate      = static_cast<const __nv_bfloat16*>(l.gate->data);
    args.positions = static_cast<const std::int32_t*>(l.positions->data);
    args.rows      = static_cast<const std::int32_t*>(l.rows->data);
    args.kv        = muse_kv_device(*l.cache);
    args.tokens    = l.q->ne[2];
    args.window    = static_cast<int>(l.window);
    args.nsplit    = l.plan.nsplit;
    args.scale_log2 = l.scale * 1.4426950408889634F;
    args.ws_acc    = l.ws_acc;
    args.ws_m      = l.ws_m;
    args.ws_l      = l.ws_l;
    args.out       = static_cast<__nv_bfloat16*>(l.out->data);
    const std::int32_t batch = l.q->ne[3];
    switch (l.plan.tile_columns) {
    case 1: launch_rows<1>(args, l.plan, l.cache->storage, batch, stream); break;
    case 2: launch_rows<2>(args, l.plan, l.cache->storage, batch, stream); break;
    case 4: launch_rows<4>(args, l.plan, l.cache->storage, batch, stream); break;
    default: launch_rows<8>(args, l.plan, l.cache->storage, batch, stream); break;
    }
}

} // namespace ninfer::ops::detail
