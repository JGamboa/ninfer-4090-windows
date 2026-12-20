#include "models/muse_glimmer/dflash2/drafter.h"

#include "core/device.h"
#include "ninfer/ops/candidate_selector.h"
#include "ninfer/ops/dflash2_dense.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/linear_fq4.h"
#include "ninfer/ops/prepare_masked_block.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/rmsnorm_noweight.h"
#include "ninfer/ops/rope.h"
#include "ninfer/ops/silu_mul.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ninfer::models::muse_glimmer::dflash2 {
namespace {

using ops::Int8Activation;

constexpr std::size_t kAlign = 256;

std::size_t round_up(std::size_t bytes) { return (bytes + kAlign - 1) / kAlign * kAlign; }

// Conservative accounting of WorkspaceArena::alloc (256-byte aligned) with slack per allocation.
struct Sizer {
    std::size_t total = 0;
    void tensor(std::size_t elements, std::size_t element_bytes = 2) {
        total += round_up(elements * element_bytes) + kAlign;
    }
    void raw(std::size_t bytes) { total += round_up(bytes) + kAlign; }
    void activation(std::int32_t k, std::int32_t tokens) {
        total += round_up(ops::int8_activation_bytes(k, tokens)) + 4 * kAlign;
    }
};

// out[n,t] = linear_fq4(quantized x): quantizes `x` [K,T] once into `act` (caller-owned).
Int8Activation quantize(const Tensor& x, WorkspaceArena& work, cudaStream_t stream) {
    Int8Activation act = ops::int8_activation_alloc(work, x.ne[0], x.ne[1]);
    ops::quantize_activation_int8(x, act, stream);
    return act;
}

void project(const Int8Activation& act, const Weight& weight, Tensor& out, cudaStream_t stream) {
    ops::linear_fq4(act, ops::fq4_weight(weight), out, stream);
}

void require_i32(const Tensor& t, std::int32_t extent, const char* what) {
    if (t.dtype != DType::I32 || t.ne[0] != extent || t.ne[1] != 1 || !t.is_contiguous() ||
        t.data == nullptr) {
        throw std::invalid_argument(std::string("dflash2 drafter: invalid ") + what);
    }
}

} // namespace

std::size_t append_context_workspace_bytes(const Config& c, std::int32_t max_columns) {
    const std::size_t cols = static_cast<std::size_t>(max_columns);
    Sizer s;
    s.tensor(c.hidden * cols);                                   // projected
    s.tensor(c.hidden * cols);                                   // normalized context
    s.activation(static_cast<std::int32_t>(c.feature_width()), max_columns);
    s.activation(static_cast<std::int32_t>(c.hidden), max_columns);
    s.tensor(c.kv_rows() * cols);                                // key_raw
    s.tensor(c.kv_rows() * cols);                                // value
    s.tensor(c.kv_rows() * cols);                                // key
    return s.total;
}

std::size_t propose_workspace_bytes(const Config& c, std::int32_t max_drafts,
                                    std::int32_t max_batch,
                                    ops::SlidingWindowAttentionExecutionEnvelope envelope) {
    const std::size_t w_max = static_cast<std::size_t>(max_drafts) + 1;
    const std::size_t cols  = w_max * static_cast<std::size_t>(max_batch);
    const std::size_t mask  = static_cast<std::size_t>(max_drafts) * max_batch;
    const std::int32_t icols = static_cast<std::int32_t>(cols);
    Sizer persistent; // ids, positions, residual live across the whole forward
    persistent.tensor(cols, 4);
    persistent.tensor(cols, 4);
    persistent.tensor(c.hidden * cols);
    Sizer layer; // the largest per-branch scope
    layer.tensor(c.hidden * cols);                  // normalized input
    layer.tensor(c.conv_rows() * cols);             // delta
    layer.tensor(c.hidden * cols);                  // prepared
    layer.activation(static_cast<std::int32_t>(c.hidden), icols);
    layer.tensor(c.query_rows() * cols);            // q
    layer.tensor(c.query_rows() * cols);            // q (normalized)
    layer.tensor(c.kv_rows() * cols, 2);            // k raw
    layer.tensor(c.kv_rows() * cols, 2);            // k
    layer.tensor(c.kv_rows() * cols, 2);            // v
    layer.tensor(c.query_rows() * cols);            // attention
    layer.activation(static_cast<std::int32_t>(c.query_rows()), icols);
    layer.tensor(c.hidden * cols);                  // o_proj output
    layer.raw(ops::sliding_window_attention_workspace_capacity_bytes(
        {static_cast<std::int32_t>(c.head_dim), static_cast<std::int32_t>(c.heads),
         static_cast<std::int32_t>(c.kv_heads)},
        static_cast<std::uint32_t>(c.window), envelope, 2, static_cast<std::int32_t>(w_max),
        max_batch));
    Sizer mlp;
    mlp.tensor(c.hidden * cols);
    mlp.tensor(c.conv_rows() * cols);
    mlp.tensor(c.hidden * cols);
    mlp.activation(static_cast<std::int32_t>(c.hidden), icols);
    mlp.tensor(c.intermediate * cols, 2); // gate
    mlp.tensor(c.intermediate * cols, 2); // up
    mlp.tensor(c.intermediate * cols, 2); // product
    mlp.activation(static_cast<std::int32_t>(c.intermediate), icols);
    mlp.tensor(c.hidden * cols);
    Sizer tail;
    tail.tensor(c.hidden * cols);
    tail.tensor(c.hidden * mask);
    tail.activation(static_cast<std::int32_t>(c.hidden), static_cast<std::int32_t>(mask));
    tail.tensor(c.vocab * mask);
    tail.tensor(kCandidates * mask, 4);
    tail.tensor(c.selector_rank * mask);
    std::size_t selector = 0;
    for (std::int32_t k = 1; k <= max_drafts; ++k) {
        selector = std::max(selector,
                            ops::candidate_selector_path_workspace_capacity_bytes(k, k, max_batch, max_batch));
    }
    tail.raw(selector);
    return persistent.total + std::max({layer.total, mlp.total, tail.total}) + 4 * kAlign;
}

void append_context(const Config& c, const Weights& w, Rings rings, const ContextAppend& in,
                    WorkspaceArena& work, cudaStream_t stream) {
    const std::int32_t width = in.features.ne[1], batch = in.features.ne[2];
    const std::int32_t window = static_cast<std::int32_t>(c.window);
    if (rings.size() != c.layers || w.layers.size() != c.layers) {
        throw std::invalid_argument("dflash2 append_context: ring/weight count differs from layers");
    }
    if (in.features.dtype != DType::BF16 || in.features.ne[0] != static_cast<std::int32_t>(c.feature_width()) ||
        in.features.ne[3] != 1 || width <= 0 || batch <= 0 || !in.features.is_contiguous() ||
        in.positions.dtype != DType::I32 || in.positions.ne[0] != width || in.positions.ne[1] != batch) {
        throw std::invalid_argument("dflash2 append_context: invalid features/positions");
    }
    require_i32(in.counts, batch, "counts");
    require_i32(in.lanes, batch, "lanes");
    const bool oversized = width > window;
    if (oversized && (batch != 1 || in.full_window_count == nullptr ||
                      in.envelope.min_count != static_cast<std::uint32_t>(width) ||
                      in.envelope.max_count != static_cast<std::uint32_t>(width))) {
        throw std::invalid_argument(
            "dflash2 append_context: a block wider than the window needs B=1, an exact full "
            "commit and full_window_count");
    }
    const std::int32_t offset = oversized ? width - window : 0;
    const std::int32_t live   = oversized ? window : width;
    const std::int32_t cols   = live * batch;
    const Tensor features     = oversized ? in.features.slice(1, offset, live) : in.features;
    const Tensor positions    = oversized ? in.positions.slice(0, offset, live) : in.positions;
    const Tensor& counts      = oversized ? *in.full_window_count : in.counts;
    const ops::KVCacheAppendPrefixExecutionEnvelope envelope =
        oversized ? ops::KVCacheAppendPrefixExecutionEnvelope{static_cast<std::uint32_t>(window),
                                                              static_cast<std::uint32_t>(window)}
                  : in.envelope;
    const std::int32_t h = static_cast<std::int32_t>(c.hidden);
    const std::int32_t d = static_cast<std::int32_t>(c.head_dim);
    const std::int32_t kv = static_cast<std::int32_t>(c.kv_heads);

    auto scope = work.scope();
    Tensor projected = work.alloc(DType::BF16, {h, cols});
    Tensor context   = work.alloc(DType::BF16, {h, cols});
    {
        const Int8Activation act = quantize(features.view({static_cast<std::int32_t>(c.feature_width()), cols}),
                                            work, stream);
        project(act, w.feature_projection, projected, stream);
    }
    ops::rmsnorm(projected, w.context_norm, c.eps, false, context, stream);
    const Int8Activation act = quantize(context, work, stream);
    for (std::uint32_t layer = 0; layer < c.layers; ++layer) {
        auto layer_scope = work.scope();
        const auto& lw   = w.layers[layer];
        Tensor key_raw   = work.alloc(DType::BF16, {d, kv, cols});
        Tensor value     = work.alloc(DType::BF16, {d, kv, cols});
        Tensor key       = work.alloc(DType::BF16, {d, kv, cols});
        Tensor key_flat   = key_raw.view({d * kv, cols});
        Tensor value_flat = value.view({d * kv, cols});
        project(act, lw.key, key_flat, stream);
        project(act, lw.value, value_flat, stream);
        ops::rmsnorm(key_raw, lw.key_norm, c.eps, false, key, stream);
        ops::rope(positions.view({cols}), d, c.rope_theta, key, stream);
        Tensor key_batch      = key.view({d, kv, live, batch});
        Tensor value_batch    = value.view({d, kv, live, batch});
        Tensor position_batch = positions.view({live, batch});
        ops::kv_cache_append_prefix(key_batch, value_batch, position_batch, counts, in.lanes,
                                    envelope, rings[layer], stream);
    }
}

void propose(const Config& c, const Weights& w, const TargetOperands& target, Rings rings,
             const Proposal& io, std::int32_t k, std::int32_t batch, WorkspaceArena& work,
             cudaStream_t stream) {
    if (k < 1 || k > static_cast<std::int32_t>(kMaxDrafts) || batch < 1 || batch > 8) {
        throw std::invalid_argument("dflash2 propose: K must be in [1,15] and B in [1,8]");
    }
    if (rings.size() != c.layers || w.layers.size() != c.layers) {
        throw std::invalid_argument("dflash2 propose: ring/weight count differs from layers");
    }
    require_i32(io.anchors, batch, "anchors");
    require_i32(io.frontiers, batch, "frontiers");
    require_i32(io.valid_columns, batch, "valid_columns");
    require_i32(io.lanes, batch, "lanes");
    const std::int32_t width = k + 1, cols = width * batch, mask_cols = k * batch;
    const std::int32_t h = static_cast<std::int32_t>(c.hidden);
    const std::int32_t d = static_cast<std::int32_t>(c.head_dim);
    const std::int32_t heads = static_cast<std::int32_t>(c.heads), kv = static_cast<std::int32_t>(c.kv_heads);
    const std::int32_t qw = heads * d, kw = kv * d;
    const std::int32_t rows = static_cast<std::int32_t>(c.conv_rows());
    const std::int32_t ffn = static_cast<std::int32_t>(c.intermediate);
    const std::int32_t vocab = static_cast<std::int32_t>(c.vocab);
    const std::int32_t rank = static_cast<std::int32_t>(c.selector_rank);
    const ops::AttentionHeadGeometry geometry{d, heads, kv};
    const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(d)));

    auto scope = work.scope();
    Tensor ids       = work.alloc(DType::I32, {width, batch});
    Tensor positions = work.alloc(DType::I32, {width, batch});
    ops::prepare_masked_block(io.anchors, io.frontiers, io.valid_columns,
                              static_cast<std::int32_t>(c.mask_token), ids, positions, stream);
    Tensor residual      = work.alloc(DType::BF16, {h, width, batch});
    Tensor flat_residual = residual.view({h, cols});
    ops::embedding(ids.view({cols}), target.token_embedding, flat_residual, stream);
    if (c.embedding_norm) {
        auto norm_scope = work.scope();
        Tensor normalized = work.alloc(DType::BF16, {h, cols});
        ops::rmsnorm_noweight(flat_residual, c.embedding_norm_eps, normalized, stream);
        CUDA_CHECK(cudaMemcpyAsync(flat_residual.data, normalized.data, normalized.bytes(),
                                   cudaMemcpyDeviceToDevice, stream));
    }

    if (io.residual_trace.data != nullptr &&
        (io.residual_trace.dtype != DType::BF16 || io.residual_trace.ne[0] != h ||
         io.residual_trace.ne[1] != cols || io.residual_trace.ne[2] != 2 * c.layers ||
         !io.residual_trace.is_contiguous())) {
        throw std::invalid_argument("dflash2 propose: invalid residual_trace");
    }
    // Diagnostic: copy of the residual stream after attention (2l) and MLP (2l+1) of layer l.
    const auto trace = [&](std::uint32_t slot) {
        if (io.residual_trace.data != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(
                static_cast<std::byte*>(io.residual_trace.data) + residual.bytes() * slot,
                residual.data, residual.bytes(), cudaMemcpyDeviceToDevice, stream));
        }
    };
    for (std::uint32_t layer = 0; layer < c.layers; ++layer) {
        const auto& lw = w.layers[layer];
        {
            auto branch = work.scope();
            Tensor n        = work.alloc(DType::BF16, {h, width, batch});
            Tensor delta    = work.alloc(DType::BF16, {rows, width, batch});
            Tensor prepared = work.alloc(DType::BF16, {h, width, batch});
            ops::rmsnorm(residual, lw.input_norm, c.eps, false, n, stream);
            Tensor delta_flat = delta.view({rows, cols});
            ops::linear_bf16_dense(n.view({h, cols}), lw.attention_conv.kernel_projection,
                                   delta_flat, stream);
            ops::dynamic_conv_input(n, lw.attention_conv.base_kernel, delta, prepared, stream);

            Tensor query_raw = work.alloc(DType::BF16, {d, heads, cols});
            Tensor key_raw   = work.alloc(DType::BF16, {d, kv, cols});
            Tensor value     = work.alloc(DType::BF16, {d, kv, cols});
            Tensor query     = work.alloc(DType::BF16, {d, heads, cols});
            Tensor key       = work.alloc(DType::BF16, {d, kv, cols});
            {
                const Int8Activation act = quantize(prepared.view({h, cols}), work, stream);
                Tensor q_flat = query_raw.view({qw, cols}), k_flat = key_raw.view({kw, cols}),
                       v_flat = value.view({kw, cols});
                project(act, lw.query, q_flat, stream);
                project(act, lw.key, k_flat, stream);
                project(act, lw.value, v_flat, stream);
            }
            ops::rmsnorm(query_raw, lw.query_norm, c.eps, false, query, stream);
            ops::rmsnorm(key_raw, lw.key_norm, c.eps, false, key, stream);
            ops::rope(positions.view({cols}), d, c.rope_theta, query, key, stream);
            Tensor attention = work.alloc(DType::BF16, {d, heads, width, batch});
            ops::sliding_window_attention(
                query.view({d, heads, width, batch}), key.view({d, kv, width, batch}),
                value.view({d, kv, width, batch}), positions, io.valid_columns, io.lanes, geometry,
                static_cast<std::uint32_t>(c.window), scale, rings[layer], io.envelope, work,
                attention, stream);
            Tensor z = work.alloc(DType::BF16, {h, width, batch});
            {
                const Int8Activation act = quantize(attention.view({qw, cols}), work, stream);
                Tensor z_flat = z.view({h, cols});
                project(act, lw.output, z_flat, stream);
            }
            ops::dynamic_conv_output_add(z, lw.attention_conv.base_kernel, delta, residual, stream);
        }
        trace(2 * layer);
        {
            auto branch = work.scope();
            Tensor m        = work.alloc(DType::BF16, {h, width, batch});
            Tensor delta    = work.alloc(DType::BF16, {rows, width, batch});
            Tensor prepared = work.alloc(DType::BF16, {h, width, batch});
            ops::rmsnorm(residual, lw.post_attention_norm, c.eps, false, m, stream);
            Tensor delta_flat = delta.view({rows, cols});
            ops::linear_bf16_dense(m.view({h, cols}), lw.mlp_conv.kernel_projection, delta_flat,
                                   stream);
            ops::dynamic_conv_input(m, lw.mlp_conv.base_kernel, delta, prepared, stream);
            Tensor gate    = work.alloc(DType::BF16, {ffn, cols});
            Tensor up      = work.alloc(DType::BF16, {ffn, cols});
            Tensor product = work.alloc(DType::BF16, {ffn, cols});
            {
                const Int8Activation act = quantize(prepared.view({h, cols}), work, stream);
                project(act, lw.gate, gate, stream);
                project(act, lw.up, up, stream);
            }
            ops::silu_mul(gate, up, product, stream);
            Tensor z = work.alloc(DType::BF16, {h, width, batch});
            {
                const Int8Activation act = quantize(product, work, stream);
                Tensor z_flat = z.view({h, cols});
                project(act, lw.down, z_flat, stream);
            }
            ops::dynamic_conv_output_add(z, lw.mlp_conv.base_kernel, delta, residual, stream);
        }
        trace(2 * layer + 1);
    }

    // Final norm over every column, then keep the K mask columns of each row (the anchor column
    // is conditioning only and is never decoded).
    Tensor normed = work.alloc(DType::BF16, {h, width, batch});
    ops::rmsnorm(residual, w.final_norm, c.eps, false, normed, stream);
    Tensor hidden = work.alloc(DType::BF16, {h, mask_cols});
    {
        const std::size_t row_bytes   = static_cast<std::size_t>(h) * k * 2;
        const std::size_t source_pitch = static_cast<std::size_t>(h) * width * 2;
        CUDA_CHECK(cudaMemcpy2DAsync(hidden.data, row_bytes,
                                     static_cast<const std::byte*>(normed.data) + static_cast<std::size_t>(h) * 2,
                                     source_pitch, row_bytes, static_cast<std::size_t>(batch),
                                     cudaMemcpyDeviceToDevice, stream));
    }
    if (io.mask_hidden.data != nullptr) {
        if (io.mask_hidden.dtype != DType::BF16 || io.mask_hidden.ne[0] != h ||
            io.mask_hidden.ne[1] != mask_cols || !io.mask_hidden.is_contiguous()) {
            throw std::invalid_argument("dflash2 propose: invalid mask_hidden");
        }
        CUDA_CHECK(cudaMemcpyAsync(io.mask_hidden.data, hidden.data, hidden.bytes(),
                                   cudaMemcpyDeviceToDevice, stream));
    }
    // Unary scores: RAW target-head logits (the drafter config has no output multiplier and no
    // soft cap; the ranking is monotone in the target's capped logits either way).
    Tensor logits = work.alloc(DType::BF16, {vocab, mask_cols});
    {
        const Int8Activation act = quantize(hidden, work, stream);
        project(act, target.output_head, logits, stream);
    }
    Tensor drafts     = io.drafts;
    Tensor proposal_q = io.proposal_q;
    Tensor candidates = io.candidate_ids.view({static_cast<std::int32_t>(kCandidates), mask_cols});
    Tensor scores     = work.alloc(DType::FP32, {static_cast<std::int32_t>(kCandidates), mask_cols});
    ops::topk16_logits(logits, target.public_token_count, candidates, scores, stream);
    Tensor projected = work.alloc(DType::BF16, {rank, mask_cols});
    ops::linear_bf16_dense(hidden, w.selector_projection, projected, stream);
    ops::candidate_selector_path(
        io.candidate_ids, scores.view({static_cast<std::int32_t>(kCandidates), k, batch}),
        projected.view({rank, k, batch}), io.anchors, w.predecessor_codebook, w.successor_codebook,
        io.frontiers, io.sampling, drafts, proposal_q, work, stream);
}

} // namespace ninfer::models::muse_glimmer::dflash2
