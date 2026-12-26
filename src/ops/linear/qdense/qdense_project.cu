// Derived from branch `densequant` of this repository (40a1e464..117affe7), same path.
// Changes: the one-column decode kernel (qdense_decode.cuh) for every one-column call, the
// fused hyper-connection injection, and the A8 prefill route of a Q5 or Q6 parent.

#include "ops/linear/qdense/qdense_project.h"

#include "core/arena.h"
#include "core/device.h"
#include "core/layout.h"
#include "ops/common/rowsplit_a8_quantize.h"
#include "ops/common/rowsplit_tall_a8_mma.cuh"
#include "ops/linear/q5/q5_dispatch.h"
#include "ops/linear/q5/q5_rowsplit_gemm_simt.cuh"
#include "ops/linear/q6/q6_dispatch.h"
#include "ops/linear/q6/q6_rowsplit_gemm_simt_split4.cuh"
#include "ops/linear/qdense/qdense_decode.cuh"
#include "ops/linear/qdense/qdense_epilogue.cuh"

#include <stdexcept>
#include <type_traits>

namespace ninfer::ops::detail {
namespace {

constexpr std::int64_t kGroupK           = 64;
constexpr std::int64_t kCodeBytesPerGrp  = 32;
constexpr std::int64_t kScaleBytesPerGrp = 2;
constexpr std::int32_t kMaxSegmentedT    = 6;

std::int64_t high_bytes_per_group(QType qtype) { return qtype == QType::Q5_G64_FP16 ? 8 : 16; }

template <int K, int T, class Store>
void launch_store_q6(const Tensor& x, const Weight& w, const Store& store, cudaStream_t stream) {
    q6_rowsplit_gemm_simt_split4_kernel<T, K / 1024, K, Store>
        <<<w.n, 128, 0, stream>>>(static_cast<const __nv_bfloat16*>(x.data),
                                  static_cast<const std::uint8_t*>(w.qdata),
                                  static_cast<const std::uint8_t*>(w.qhigh),
                                  static_cast<const std::uint8_t*>(w.scales), nullptr, w.n, 0,
                                  w.padded_shape[1], store);
    CUDA_CHECK(cudaGetLastError());
}

template <int K, int T, class Store>
void launch_store_q5(const Tensor& x, const Weight& w, const Store& store, cudaStream_t stream) {
    q5_rowsplit_gemm_simt_split4_kernel<Q5RowSplitSimtSchedule, T, K / 1024, K, false, 0,
                                        Store><<<w.n, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const std::uint8_t*>(w.qdata),
        static_cast<const std::uint8_t*>(w.qhigh), static_cast<const std::uint8_t*>(w.scales),
        nullptr, nullptr, w.n, 0, K, T, w.padded_shape[1], K / 1024, store);
    CUDA_CHECK(cudaGetLastError());
}

template <class Launch>
void select_segmented(std::int32_t tokens, Launch&& launch) {
    switch (tokens) {
    case 1: launch(std::integral_constant<int, 1>{}); return;
    case 2: launch(std::integral_constant<int, 2>{}); return;
    case 3: launch(std::integral_constant<int, 3>{}); return;
    case 4: launch(std::integral_constant<int, 4>{}); return;
    case 5: launch(std::integral_constant<int, 5>{}); return;
    case 6: launch(std::integral_constant<int, 6>{}); return;
    default: break;
    }
    throw std::logic_error("dense Q5/Q6 segmented projection: T out of range");
}

// One warp per output row, RowsPerCta rows a CTA (qdense_decode.cuh).
template <int K, int T, int RowsPerCta, class Store>
void launch_decode(const Tensor& x, const Weight& w, const Store& store, cudaStream_t stream) {
    if (w.padded_shape[1] != K || (reinterpret_cast<std::uintptr_t>(x.data) & 0xfu) != 0) {
        throw std::invalid_argument("dense Q5/Q6 decode: unsupported padded K or x alignment");
    }
    const unsigned grid = static_cast<unsigned>((w.n + RowsPerCta - 1) / RowsPerCta);
    const auto* xp      = static_cast<const __nv_bfloat16*>(x.data);
    const auto* codes   = static_cast<const std::uint8_t*>(w.qdata);
    const auto* high    = static_cast<const std::uint8_t*>(w.qhigh);
    const auto* scales  = static_cast<const std::uint8_t*>(w.scales);
    if (w.qtype == QType::Q5_G64_FP16) {
        qdense_decode_kernel<QDenseQ5Codec, K, T, RowsPerCta, Store>
            <<<grid, RowsPerCta * 32, 0, stream>>>(xp, codes, high, scales, w.n, store);
    } else {
        qdense_decode_kernel<QDenseQ6Codec, K, T, RowsPerCta, Store>
            <<<grid, RowsPerCta * 32, 0, stream>>>(xp, codes, high, scales, w.n, store);
    }
    CUDA_CHECK(cudaGetLastError());
}

// One launch for 1..6 columns with a custom output mapping: the one-warp-per-row decode kernel for
// one column, the four-warp split-K kernel for two to six (measured faster there on the 4090).
template <int K, class Store>
void launch_store(const Tensor& x, const Weight& parent, const Store& store, cudaStream_t stream) {
    select_segmented(x.ne[1], [&](auto token_tag) {
        constexpr int kT = decltype(token_tag)::value;
        if constexpr (kT == 1 || K % 1024 != 0) {
            // The split-K kernels need K in multiples of 1024 (Qwen3.5-4B: 2560).
            launch_decode<K, kT, 8>(x, parent, store, stream);
        } else if (parent.qtype == QType::Q5_G64_FP16) {
            launch_store_q5<K, kT>(x, parent, store, stream);
        } else {
            launch_store_q6<K, kT>(x, parent, store, stream);
        }
    });
}

void require_gdn_parent(const Tensor& x, const Weight& parent, std::int32_t channels,
                        const Tensor& z) {
    if (!qdense_is_dense_qtype(parent.qtype) || (parent.k != 2048 && parent.k != 2560) ||
        parent.n != channels + z.ne[0] || x.ne[0] != parent.k || x.ne[1] < 1 ||
        x.ne[1] > kMaxSegmentedT || x.ne[2] != 1 || x.ne[3] != 1 || !x.is_contiguous() ||
        z.ne[1] != x.ne[1] || !z.is_contiguous() || z.dtype != DType::BF16) {
        throw std::invalid_argument("dense Q5/Q6 GDN conv projection: invalid operands");
    }
}

} // namespace

bool qdense_gdn_conv_fused(std::int32_t tokens) noexcept {
    return tokens >= 1 && tokens <= kMaxSegmentedT;
}

void qdense_gdn_conv_snapshot(const Tensor& x, const Weight& parent, const Tensor& conv_weight,
                              Tensor& conv_states, const Tensor& valid_columns,
                              const Tensor& initial_state_slots,
                              const Tensor& snapshot_base_slots, Tensor& query, Tensor& key,
                              Tensor& value, Tensor& z, cudaStream_t stream) {
    const std::int32_t channels = query.ne[0] + key.ne[0] + value.ne[0];
    require_gdn_parent(x, parent, channels, z);
    auto* state = static_cast<__nv_bfloat16*>(conv_states.data);
    QDenseGdnConvStore<SnapshotHistoryPublish> store{
        {static_cast<const __nv_bfloat16*>(conv_weight.data), state,
         static_cast<const std::int32_t*>(initial_state_slots.data),
         static_cast<const std::int32_t*>(valid_columns.data),
         static_cast<__nv_bfloat16*>(query.data), static_cast<__nv_bfloat16*>(key.data),
         static_cast<__nv_bfloat16*>(value.data), channels, query.ne[0], key.ne[0], value.ne[0], 0,
         static_cast<std::int32_t>(x.ne[1]), 0,
         SnapshotHistoryPublish{state, static_cast<const std::int32_t*>(snapshot_base_slots.data),
                                channels}},
        static_cast<__nv_bfloat16*>(z.data), channels, static_cast<std::int32_t>(z.ne[0])};
    if (parent.k == 2560) {
        launch_store<2560>(x, parent, store, stream);
    } else {
        launch_store<2048>(x, parent, store, stream);
    }
}

void qdense_gdn_conv_record(const Tensor& x, const Weight& parent, const Tensor& conv_weight,
                            const Tensor& conv_states, const Tensor& valid_columns,
                            const Tensor& initial_state_slots, Tensor& conv_record, Tensor& query,
                            Tensor& key, Tensor& value, Tensor& z, cudaStream_t stream) {
    const std::int32_t channels = query.ne[0] + key.ne[0] + value.ne[0];
    require_gdn_parent(x, parent, channels, z);
    QDenseGdnConvStore<RecordColumnPublish> store{
        {static_cast<const __nv_bfloat16*>(conv_weight.data),
         static_cast<const __nv_bfloat16*>(conv_states.data),
         static_cast<const std::int32_t*>(initial_state_slots.data),
         static_cast<const std::int32_t*>(valid_columns.data),
         static_cast<__nv_bfloat16*>(query.data), static_cast<__nv_bfloat16*>(key.data),
         static_cast<__nv_bfloat16*>(value.data), channels, query.ne[0], key.ne[0], value.ne[0], 0,
         static_cast<std::int32_t>(x.ne[1]), 0,
         RecordColumnPublish{static_cast<__nv_bfloat16*>(conv_record.data), channels,
                             static_cast<std::int32_t>(x.ne[1])}},
        static_cast<__nv_bfloat16*>(z.data), channels, static_cast<std::int32_t>(z.ne[0])};
    if (parent.k == 2560) {
        launch_store<2560>(x, parent, store, stream);
    } else {
        launch_store<2048>(x, parent, store, stream);
    }
}


bool qdense_is_dense_qtype(QType qtype) noexcept {
    return qtype == QType::Q5_G64_FP16 || qtype == QType::Q6_G64_FP16;
}

Weight qdense_row_segment(const Weight& parent, std::int32_t row_begin, std::int32_t rows) {
    if (!qdense_is_dense_qtype(parent.qtype) || parent.layout != QuantLayout::RowSplit ||
        parent.group != 64 || parent.padded_shape[1] % kGroupK != 0) {
        throw std::invalid_argument(
            "dense Q5/Q6 segment: parent must be a Q5/Q6 RowSplit G64 weight");
    }
    if (row_begin < 0 || rows <= 0 || row_begin > parent.n - rows) {
        throw std::invalid_argument("dense Q5/Q6 segment: rows exceed the parent");
    }
    const std::int64_t groups = parent.padded_shape[1] / kGroupK;
    const auto advance        = [](const void* base, std::int64_t bytes) {
        return static_cast<const void*>(static_cast<const std::uint8_t*>(base) + bytes);
    };
    Weight segment        = parent;
    segment.qdata         = advance(parent.qdata, row_begin * groups * kCodeBytesPerGrp);
    segment.qhigh         = advance(parent.qhigh,
                                    row_begin * groups * high_bytes_per_group(parent.qtype));
    segment.scales        = advance(parent.scales, row_begin * groups * kScaleBytesPerGrp);
    segment.n             = rows;
    segment.shape[0]      = rows;
    segment.padded_shape[0] = rows;
    return segment;
}

void qdense_project(const Tensor& x, const Weight& parent, Tensor* const* outputs,
                    std::int32_t count, cudaStream_t stream) {
    if (!qdense_is_dense_qtype(parent.qtype)) {
        throw std::invalid_argument("dense Q5/Q6 projection: parent is not Q5/Q6");
    }
    if (count <= 0 || count > kQDenseMaxSegments) {
        throw std::invalid_argument("dense Q5/Q6 projection: unsupported output count");
    }
    const std::int32_t tokens = x.ne[1];
    QDenseSegmentedStore store{};
    store.segments = count;
    std::int32_t rows = 0;
    for (std::int32_t i = 0; i < count; ++i) {
        const Tensor& out = *outputs[i];
        if (out.dtype != DType::BF16 || out.ne[1] != tokens || out.ne[2] != 1 || out.ne[3] != 1 ||
            !out.is_contiguous() || out.data == nullptr) {
            throw std::invalid_argument("dense Q5/Q6 projection: invalid output tensor");
        }
        store.begin[i] = rows;
        store.base[i]  = static_cast<__nv_bfloat16*>(out.data);
        rows += out.ne[0];
    }
    store.begin[count] = rows;
    if (rows != parent.n || x.ne[0] != parent.k || x.ne[2] != 1 || x.ne[3] != 1 ||
        !x.is_contiguous()) {
        throw std::invalid_argument("dense Q5/Q6 projection: operand shapes do not match parent");
    }
    const bool q5 = parent.qtype == QType::Q5_G64_FP16;

    if (count > 1 && tokens <= kMaxSegmentedT && parent.k == 2048) {
        launch_store<2048>(x, parent, store, stream);
        return;
    }
    if (count > 1 && tokens <= kMaxSegmentedT && parent.k == 2560) {
        launch_store<2560>(x, parent, store, stream);
        return;
    }

    std::int32_t begin = 0;
    for (std::int32_t i = 0; i < count; ++i) {
        const Weight segment = qdense_row_segment(parent, begin, outputs[i]->ne[0]);
        if (q5) {
            q5_dispatch(x, segment, *outputs[i], LinearPolicy::A16Only, stream);
        } else {
            q6_dispatch(x, segment, *outputs[i], LinearPolicy::A16Only, stream);
        }
        begin += outputs[i]->ne[0];
    }
}

bool qdense_decode_linear_supported(const Tensor& x, const Weight& weight) noexcept {
    return x.ne[1] == 1 &&
           (reinterpret_cast<std::uintptr_t>(x.data) & 0xfu) == 0 &&
           qdense_is_dense_qtype(weight.qtype) && weight.layout == QuantLayout::RowSplit &&
           (((weight.n == 2048 || weight.n == 2560) && weight.k == 4096) || weight.k == 2560) &&
           weight.padded_shape[1] == weight.k &&
           weight.qdata != nullptr && weight.qhigh != nullptr && weight.scales != nullptr;
}

void qdense_decode_linear(const Tensor& x, const Weight& weight, Tensor& out,
                          cudaStream_t stream) {
    const QDenseContiguousStore store{static_cast<__nv_bfloat16*>(out.data), weight.n};
    if (weight.k == 2560) {
        launch_decode<2560, 1, 16>(x, weight, store, stream);
    } else {
        launch_decode<4096, 1, 16>(x, weight, store, stream);
    }
}

void qdense_hyper_inject(const Tensor& x, const Weight& weight, const Tensor& inject,
                         Tensor& state, cudaStream_t stream) {
    const QDenseHyperInjectStore store{static_cast<const float*>(inject.data),
                                       static_cast<__nv_bfloat16*>(state.data), weight.n};
    launch_decode<4096, 1, 16>(x, weight, store, stream);
}

bool qdense_a8_admits(QType qtype, std::int32_t tokens, LinearPolicy policy) noexcept {
    constexpr std::int32_t kA8MinTokens = 129; // as the Q8 and Q4/Q5 prefill routes
    return qdense_is_dense_qtype(qtype) && tokens >= kA8MinTokens && allows_a8(policy);
}

std::size_t qdense_a8_workspace_bytes(QType qtype, std::int32_t k, std::int32_t max_tokens,
                                      LinearPolicy policy) {
    if (!qdense_a8_admits(qtype, max_tokens, policy)) { return 0; }
    WorkspaceLayoutBuilder layout;
    (void)allocate_a8_g64_activation(layout, k, max_tokens);
    return layout.peak_bytes(1);
}

void qdense_project_a8(const Tensor& x, const Weight& parent, Tensor* const* outputs,
                       std::int32_t count, WorkspaceArena& workspace, cudaStream_t stream) {
    if (!qdense_is_dense_qtype(parent.qtype) || count <= 0 || count > kQDenseMaxSegments ||
        x.ne[0] != parent.k || !x.is_contiguous()) {
        throw std::invalid_argument("dense Q5/Q6 A8 projection: invalid operands");
    }
    rowsplit_tall::GroupedProblem problem{};
    std::int32_t rows = 0;
    for (std::int32_t i = 0; i < count; ++i) {
        Tensor& out = *outputs[i];
        if (out.dtype != DType::BF16 || out.ne[1] != x.ne[1] || !out.is_contiguous()) {
            throw std::invalid_argument("dense Q5/Q6 A8 projection: invalid output tensor");
        }
        problem.jobs[i] = rowsplit_tall::grouped_job(
            parent, rows, out.ne[0], static_cast<__nv_bfloat16*>(out.data), out.ne[0], 0);
        rows += out.ne[0];
    }
    if (rows != parent.n) {
        throw std::invalid_argument("dense Q5/Q6 A8 projection: outputs do not cover the parent");
    }
    auto scope            = workspace.scope();
    A8G64Activation quant = allocate_a8_g64_activation(workspace, parent.k, x.ne[1]);
    a8_g64_quantize(x, quant, stream);
    rowsplit_tall_a8::launch<128, false>(problem, rows / rowsplit_tall::kRows,
                                         static_cast<const std::int8_t*>(quant.q.data),
                                         static_cast<const float*>(quant.scale.data), parent.k,
                                         x.ne[1], stream);
}

} // namespace ninfer::ops::detail
