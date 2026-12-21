#include "models/qwen3_5/execution/muse_text.h"

#include "ninfer/ops/logit_softcap.h"
#include "ninfer/ops/rmsnorm.h"

#include <stdexcept>

namespace ninfer::models::qwen3_5::execution {
namespace {

constexpr std::int32_t kHeadDim = ops::kMuseHeadDim;
constexpr std::int32_t kQWidth  = kHeadDim * ops::kMuseQueryHeads;
constexpr std::int32_t kKvWidth = kHeadDim * ops::kMuseKvHeads;

std::size_t aligned_bytes(std::size_t bytes) { return (bytes + 255U) / 256U * 256U; }

std::size_t bf16_bytes(std::int64_t rows, std::int64_t columns) {
    return aligned_bytes(static_cast<std::size_t>(rows * columns) * 2U);
}

void require_layer(const MuseLayerGeometry& g, const MuseLayerWeights& w, std::int32_t tokens,
                   std::int32_t batch) {
    if (g.hidden <= 0 || g.intermediate <= 0 || g.hidden % 256 || g.intermediate % 256 ||
        tokens <= 0 || batch <= 0) {
        throw std::invalid_argument("muse_layer: invalid geometry");
    }
    const bool fused = w.gate_up.codes != nullptr;
    if (w.qkvg.codes != nullptr && (w.qkvg.n != 2 * (kQWidth + kKvWidth) ||
                                    w.qkvg.k != g.hidden)) {
        throw std::invalid_argument("muse_layer: fused q/k/v/gate shape differs from the geometry");
    }
    if (w.q.n != kQWidth || w.k.n != kKvWidth || w.v.n != kKvWidth || w.gate.n != kQWidth ||
        w.o.n != g.hidden || w.o.k != kQWidth || w.q.k != g.hidden || w.k.k != g.hidden ||
        w.v.k != g.hidden || w.gate.k != g.hidden || w.down.n != g.hidden ||
        w.down.k != g.intermediate ||
        (fused ? (w.gate_up.n != 2 * g.intermediate || w.gate_up.k != g.hidden)
               : (w.mlp_gate.n != g.intermediate || w.mlp_up.n != g.intermediate ||
                  w.mlp_gate.k != g.hidden || w.mlp_up.k != g.hidden))) {
        throw std::invalid_argument("muse_layer: projection shapes differ from the geometry");
    }
    for (const Tensor* norm : {&w.input_norm, &w.post_attention_norm, &w.pre_feedforward_norm,
                               &w.post_feedforward_norm}) {
        if (norm->dtype != DType::BF16 || norm->ne[0] != g.hidden || !norm->is_contiguous()) {
            throw std::invalid_argument("muse_layer: norm weights must be BF16 [hidden]");
        }
    }
}

} // namespace

std::size_t muse_layer_workspace_bytes(const MuseLayerGeometry& g, std::int32_t max_tokens,
                                       std::int32_t batch, std::uint32_t max_keys,
                                       const ops::MuseSparseSelection* sparse) {
    const std::int64_t c = std::int64_t(max_tokens) * batch;
    std::size_t scratch  = ops::int8_activation_bytes(g.hidden, max_tokens * batch) + 3U * 256U +
                          bf16_bytes(kQWidth, c)                 // q
                          + bf16_bytes(kKvWidth, c) * 2U         // k, v
                          + bf16_bytes(kQWidth, c) * 2U          // gate, attention out
                          + bf16_bytes(g.hidden, c)              // y
                          + bf16_bytes(2 * std::int64_t(g.intermediate), c)  // gate/up
                          + ops::int8_activation_bytes(g.intermediate, max_tokens * batch) +
                          3U * 256U;                             // h (INT8)
    std::size_t nested = ops::linear_fq4_workspace_capacity_bytes(kQWidth, max_tokens * batch);
    nested = std::max(nested, ops::muse_attention_workspace_capacity_bytes(
                                  g.sliding ? g.window : 0U, ops::MuseAttentionEnvelope{max_keys},
                                  1, max_tokens, batch));
    if (sparse != nullptr && !g.sliding) {
        nested = std::max(nested, ops::muse_sparse_attention_workspace_capacity_bytes(
                                      *sparse, ops::MuseAttentionEnvelope{max_keys}, 1, max_tokens,
                                      batch));
    }
    return scratch + nested + 16U * 256U;
}

void muse_layer(const MuseLayerGeometry& g, const MuseLayerWeights& w, std::int32_t tokens,
                std::int32_t batch, const Tensor& positions, const Tensor& rows,
                const ops::MuseKvCacheView& cache, ops::MuseAttentionEnvelope envelope,
                Tensor& x, WorkspaceArena& work, cudaStream_t stream,
                const Tensor* valid_columns, const MuseSparseGlobal* sparse) {
    require_layer(g, w, tokens, batch);
    if (sparse != nullptr && g.sliding) {
        throw std::invalid_argument("muse_layer: sparse attention applies to global layers only");
    }
    const std::int32_t columns = tokens * batch;
    if (x.dtype != DType::BF16 || x.ne[0] != g.hidden || x.ne[1] != columns ||
        !x.is_contiguous()) {
        throw std::invalid_argument("muse_layer: x must be contiguous BF16 [hidden, tokens*batch]");
    }
    auto scope = work.scope();

    Tensor y = work.alloc(DType::BF16, {g.hidden, columns});

    // ---- attention ------------------------------------------------------------------------
    const ops::Int8Activation act = ops::int8_activation_alloc(work, g.hidden, columns);
    ops::rmsnorm_quantize_activation_int8(x, {w.input_norm, g.eps, true}, act, stream);

    Tensor q    = work.alloc(DType::BF16, {kHeadDim, ops::kMuseQueryHeads, tokens, batch});
    Tensor k    = work.alloc(DType::BF16, {kHeadDim, ops::kMuseKvHeads, tokens, batch});
    Tensor v    = work.alloc(DType::BF16, {kHeadDim, ops::kMuseKvHeads, tokens, batch});
    Tensor gate = work.alloc(DType::BF16, {kHeadDim, ops::kMuseQueryHeads, tokens, batch});
    Tensor q2   = q.view({kQWidth, columns});
    Tensor k2   = k.view({kKvWidth, columns});
    Tensor v2   = v.view({kKvWidth, columns});
    Tensor g2   = gate.view({kQWidth, columns});
    if (w.qkvg.codes != nullptr) {
        Tensor* const parts[] = {&q2, &k2, &v2, &g2};
        ops::linear_fq4_split(act, w.qkvg, parts, stream);
    } else {
        ops::linear_fq4(act, w.q, q2, stream);
        ops::linear_fq4(act, w.k, k2, stream);
        ops::linear_fq4(act, w.v, v2, stream);
        ops::linear_fq4(act, w.gate, g2, stream);
    }

    const ops::MuseQkPrepareParams prepare{.q_scale    = g.q_scale,
                                           .eps        = g.eps,
                                           .rope_theta = g.rope_theta,
                                           .rope       = g.sliding,
                                           .valid_columns = valid_columns};
    ops::muse_qk_prepare(positions, rows, q, k, v, prepare, cache, stream);

    Tensor attended = work.alloc(DType::BF16, {kHeadDim, ops::kMuseQueryHeads, tokens, batch});
    if (sparse != nullptr) {
        Tensor summary = sparse->summary;
        ops::muse_key_summary_update(positions, rows, cache,
                                     {.valid_columns = valid_columns},
                                     summary, stream);
        ops::muse_sparse_attention(q, gate, positions, rows, cache, summary, sparse->selection,
                                   g.attention_scale, envelope, work, attended, stream);
    } else {
        ops::muse_attention(q, gate, positions, rows, cache, g.sliding ? g.window : 0U,
                            g.attention_scale, envelope, work, attended, stream);
    }

    Tensor attended2 = attended.view({kQWidth, columns});
    ops::linear_fq4(attended2, w.o, y, work, stream);
    // Residual update and the feed-forward input (norm + INT8) in one pass over x.
    ops::rmsnorm_residual_add_quantize_activation_int8(
        y, {w.post_attention_norm, g.post_eps, true}, x, {w.pre_feedforward_norm, g.eps, true}, act,
        stream);

    // ---- feed-forward ---------------------------------------------------------------------
    const ops::Int8Activation h = ops::int8_activation_alloc(work, g.intermediate, columns);
    if (w.gate_up.codes != nullptr) {
        Tensor gu = work.alloc(DType::BF16, {2 * g.intermediate, columns});
        ops::linear_fq4(act, w.gate_up, gu, stream);
        const Tensor gate_rows = gu.slice(0, 0, g.intermediate);
        const Tensor up_rows   = gu.slice(0, g.intermediate, g.intermediate);
        ops::silu_mul_quantize_activation_int8(gate_rows, up_rows, h, stream);
    } else {
        Tensor gate_out = work.alloc(DType::BF16, {g.intermediate, columns});
        Tensor up_out   = work.alloc(DType::BF16, {g.intermediate, columns});
        ops::linear_fq4(act, w.mlp_gate, gate_out, stream);
        ops::linear_fq4(act, w.mlp_up, up_out, stream);
        ops::silu_mul_quantize_activation_int8(gate_out, up_out, h, stream);
    }
    ops::linear_fq4(h, w.down, y, stream);
    ops::rmsnorm_residual_add(y, {w.post_feedforward_norm, g.post_eps, true}, x, stream);
}

void muse_embed_norm(const Tensor& gathered, const Tensor& zero_weight, float eps, Tensor& out,
                     cudaStream_t stream) {
    ops::rmsnorm(gathered, zero_weight, eps, true, out, stream);
}

std::size_t muse_head_workspace_bytes(std::int32_t hidden, std::int32_t columns) {
    return bf16_bytes(hidden, columns) + ops::linear_fq4_workspace_capacity_bytes(hidden, columns) +
           2U * 256U;
}

void muse_output_head(const MuseHeadGeometry& g, const Tensor& final_norm,
                      const ops::Fq4Weight& lm_head, const Tensor& hidden, Tensor& logits,
                      WorkspaceArena& work, cudaStream_t stream) {
    auto scope = work.scope();
    Tensor n   = work.alloc(DType::BF16, {hidden.ne[0], hidden.ne[1]});
    ops::rmsnorm(hidden, final_norm, g.eps, false, n, stream);
    ops::linear_fq4(n, lm_head, logits, work, stream);
    ops::logit_softcap(logits, g.output_multiplier, g.softcap, stream);
}

} // namespace ninfer::models::qwen3_5::execution
