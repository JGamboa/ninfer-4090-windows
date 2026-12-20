#include "ninfer/ops/muse_attention.h"

#include "ops/muse_attention/launch.h"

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

void require_cache(const char* op, const MuseKvCacheView& c, std::int32_t batch) {
    switch (c.storage) {
    case MuseKvStorage::SlidingRingBF16: {
        if (c.ring_capacity == 0) fail(op, "ring_capacity must be positive");
        const std::int32_t lanes = c.k.ne[3];
        require(op, c.k, DType::BF16, 128, static_cast<std::int32_t>(c.ring_capacity), 2, lanes,
                "ring K");
        require(op, c.v, DType::BF16, 128, static_cast<std::int32_t>(c.ring_capacity), 2, lanes,
                "ring V");
        break;
    }
    case MuseKvStorage::PagedBF16: {
        const std::int32_t pages = c.k.ne[2];
        require(op, c.k, DType::BF16, 128, 64, pages, 2, "paged K");
        require(op, c.v, DType::BF16, 128, 64, pages, 2, "paged V");
        break;
    }
    case MuseKvStorage::PagedInt4G32: {
        const std::int32_t pages = c.k.ne[2];
        require(op, c.k, DType::U8, 64, 64, pages, 2, "INT4 K codes");
        require(op, c.v, DType::U8, 64, 64, pages, 2, "INT4 V codes");
        require(op, c.k_meta, DType::FP16, 8, 64, pages, 2, "INT4 K meta", 4);
        require(op, c.v_meta, DType::FP16, 8, 64, pages, 2, "INT4 V meta", 4);
        break;
    }
    }
    if (c.storage != MuseKvStorage::SlidingRingBF16) {
        const Tensor& bt = c.block_tables;
        if (bt.dtype != DType::I32 || !bt.is_contiguous() || bt.ne[0] < 1 || bt.ne[1] < 1 ||
            bt.ne[2] != 1 || bt.ne[3] != 1 || !aligned(bt.data, 4)) {
            fail(op, "invalid block_tables");
        }
    }
    (void)batch;
}

void require_common(const char* op, const Tensor& positions, const Tensor& rows,
                    std::int32_t tokens, std::int32_t batch) {
    require(op, positions, DType::I32, tokens, batch, 1, 1, "positions", 4);
    require(op, rows, DType::I32, batch, 1, 1, 1, "rows", 4);
}

std::int32_t ring_lanes_or_rows(const MuseKvCacheView& c) {
    return c.storage == MuseKvStorage::SlidingRingBF16 ? c.k.ne[3] : c.block_tables.ne[1];
}

} // namespace

void muse_qk_prepare(const Tensor& positions, const Tensor& rows, Tensor& q, const Tensor& k,
                     const Tensor& v, const MuseQkPrepareParams& params,
                     const MuseKvCacheView& cache, cudaStream_t stream) {
    constexpr const char* op = "muse_qk_prepare";
    const std::int32_t tokens = q.ne[2];
    const std::int32_t batch  = q.ne[3];
    if (tokens < 1 || batch < 1) fail(op, "T and B must be positive");
    require(op, q, DType::BF16, 128, 32, tokens, batch, "q");
    require(op, k, DType::BF16, 128, 2, tokens, batch, "k");
    require(op, v, DType::BF16, 128, 2, tokens, batch, "v");
    require_common(op, positions, rows, tokens, batch);
    require_cache(op, cache, batch);
    if (!(params.eps > 0.0F) || !(params.rope_theta > 0.0F)) fail(op, "invalid params");
    if (params.valid_columns != nullptr) {
        require(op, *params.valid_columns, DType::I32, batch, 1, 1, 1, "valid_columns", 4);
    }
    if (cache.storage == MuseKvStorage::SlidingRingBF16 &&
        static_cast<std::uint32_t>(tokens) > cache.ring_capacity) {
        fail(op, "T exceeds ring capacity");
    }
    detail::muse_qk_prepare_launch(positions, rows, q, k, v, params, cache, stream);
}

void muse_attention(const Tensor& q, const Tensor& gate, const Tensor& positions,
                    const Tensor& rows, const MuseKvCacheView& cache, std::uint32_t window,
                    float scale, MuseAttentionEnvelope envelope, WorkspaceArena& workspace,
                    Tensor& out, cudaStream_t stream) {
    constexpr const char* op = "muse_attention";
    const std::int32_t tokens = q.ne[2];
    const std::int32_t batch  = q.ne[3];
    if (tokens < 1 || batch < 1) fail(op, "T and B must be positive");
    require(op, q, DType::BF16, 128, 32, tokens, batch, "q");
    require(op, gate, DType::BF16, 128, 32, tokens, batch, "gate");
    require(op, out, DType::BF16, 128, 32, tokens, batch, "out");
    require_common(op, positions, rows, tokens, batch);
    require_cache(op, cache, batch);
    if (!(scale > 0.0F)) fail(op, "scale must be positive");
    if (envelope.max_keys < 1 || envelope.max_keys > static_cast<std::uint32_t>(kMuseMaxPositions)) {
        fail(op, "invalid envelope");
    }
    if (cache.storage == MuseKvStorage::SlidingRingBF16) {
        if (window == 0) fail(op, "ring storage requires a sliding window");
        if (window > cache.ring_capacity ||
            static_cast<std::uint64_t>(tokens) + window - 1 > cache.ring_capacity) {
            fail(op, "ring_capacity must be at least window + T - 1");
        }
    } else if (window != 0) {
        fail(op, "paged storage is global (window must be 0)");
    }
    (void)ring_lanes_or_rows;

    detail::MuseAttentionPlan plan =
        detail::muse_attention_plan(window, tokens, batch, envelope.max_keys);
    const detail::MuseAttentionWorkspace ws = detail::muse_attention_workspace(plan, batch);
    auto scope = workspace.scope();
    float* acc = nullptr;
    float* m   = nullptr;
    float* l   = nullptr;
    if (plan.nsplit > 1) {
        acc = static_cast<float*>(workspace.alloc_bytes(ws.acc_bytes).data);
        m   = static_cast<float*>(workspace.alloc_bytes(ws.m_bytes).data);
        l   = static_cast<float*>(workspace.alloc_bytes(ws.m_bytes).data);
    }
    detail::MuseAttentionLaunch launch{};
    launch.q         = &q;
    launch.gate      = &gate;
    launch.positions = &positions;
    launch.rows      = &rows;
    launch.cache     = &cache;
    launch.window    = window;
    launch.scale     = scale;
    launch.plan      = plan;
    launch.ws_acc    = acc;
    launch.ws_m      = m;
    launch.ws_l      = l;
    launch.out       = &out;
    detail::muse_attention_launch(launch, stream);
}

std::size_t muse_attention_workspace_capacity_bytes(std::uint32_t window,
                                                    MuseAttentionEnvelope envelope,
                                                    std::int32_t min_tokens,
                                                    std::int32_t max_tokens,
                                                    std::int32_t batch_size) {
    if (min_tokens < 1 || max_tokens < min_tokens || batch_size < 1 || envelope.max_keys < 1) {
        throw std::invalid_argument("muse_attention workspace: invalid interval");
    }
    const auto up = [](std::size_t n) { return (n + 255) / 256 * 256; };
    std::size_t worst = 0;
    for (std::int32_t t = min_tokens; t <= max_tokens; ++t) {
        const auto plan = detail::muse_attention_plan(window, t, batch_size, envelope.max_keys);
        const auto ws   = detail::muse_attention_workspace(plan, batch_size);
        if (ws.acc_bytes == 0) continue;
        worst = std::max(worst, up(ws.acc_bytes) + up(ws.m_bytes) + ws.m_bytes);
    }
    return worst;
}

} // namespace ninfer::ops
