#pragma once

// Muse Glimmer 1.5 text execution: one decoder layer, the embedding norm and the output head as
// finite compositions of Ops (docs/maintainer/muse-glimmer-model.md, "Execution"). This file
// depends only on Core and Ops so it can be qualified without a Program or an artifact.
//
// Layout contract: the hidden state is BF16 [hidden, C] with C = tokens * batch and column
// c = b * tokens + t, i.e. exactly the [hidden, T, B] order the muse_attention Ops address.

#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/linear_fq4.h"
#include "ninfer/ops/muse_attention.h"
#include "ninfer/ops/muse_sparse_attention.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::models::qwen3_5::execution {

struct MuseLayerGeometry {
    std::int32_t hidden       = 0;
    std::int32_t intermediate = 0;
    float eps                 = 1.0e-5F; // input and pre-feed-forward norms and the QK norm
    float post_eps            = 1.0e-8F; // post-attention and post-feed-forward norms
    float q_scale             = 3.87F;
    float rope_theta          = 500000.0F;
    float attention_scale     = 0.08838834764831845F; // 128^-0.5
    std::uint32_t window      = 2048;                 // sliding layers only
    bool sliding              = true;                 // false: global NoPE layer, paged KV
};

// Logical parameters of one layer. This struct is the single place that decides how the
// checkpoint's projections are grouped:
//  - q, k, v and gate are fused (rows q, k, v, gate of one parent) when `qkvg.codes` is set: one
//    GEMM reads the parent and delivers each row range into its own contiguous [128,heads,T,B]
//    operand (linear_fq4_split). Otherwise the four separate weights are used. The shared INT8
//    activation is quantized once for all four.
//  - gate and up are fused (rows [0,I) gate, [I,2I) up) when `gate_up.codes` is set, else the two
//    separate weights are used. SwiGLU reads the fused output through strided views.
// Norm weights are BF16 [hidden] with the checkpoint's centered convention (gain 1 + w).
struct MuseLayerWeights {
    Tensor input_norm;
    Tensor post_attention_norm;
    Tensor pre_feedforward_norm;
    Tensor post_feedforward_norm;
    ops::Fq4Weight q;
    ops::Fq4Weight k;
    ops::Fq4Weight v;
    ops::Fq4Weight gate;
    ops::Fq4Weight qkvg;
    ops::Fq4Weight o;
    ops::Fq4Weight gate_up;
    ops::Fq4Weight mlp_gate;
    ops::Fq4Weight mlp_up;
    ops::Fq4Weight down;
};

// Opt-in block-sparse attention of one global layer (ninfer/ops/muse_sparse_attention.h): the
// layer's key summary plane, kept current by muse_layer after every cache write, and the
// startup-fixed selection. A training-free approximation of the layer's exact attention.
struct MuseSparseGlobal {
    Tensor summary; // FP16 [128, R, pages, 2]
    ops::MuseSparseSelection selection;
};

// Transient workspace one muse_layer call needs for `max_tokens` columns per row, `batch` rows and
// at most `max_keys` visible keys. `sparse` (optional) is the selection of a block-sparse global
// layer.
[[nodiscard]] std::size_t muse_layer_workspace_bytes(const MuseLayerGeometry& geometry,
                                                     std::int32_t max_tokens, std::int32_t batch,
                                                     std::uint32_t max_keys,
                                                     const ops::MuseSparseSelection* sparse = nullptr);

// Runs one layer in place over x. positions I32 [tokens,batch], rows I32 [batch] address the
// layer's cache exactly as muse_qk_prepare / muse_attention define them. The cache is written
// with this call's K/V before attention reads it. valid_columns (I32 [batch], optional): columns
// t >= valid_columns[b] of row b do not write the cache (a speculative verify block's dead tail,
// whose positions repeat the last live position). sparse (optional, global layers only): the
// layer runs muse_sparse_attention and updates its key summaries instead of exact attention.
void muse_layer(const MuseLayerGeometry& geometry, const MuseLayerWeights& weights,
                std::int32_t tokens, std::int32_t batch, const Tensor& positions,
                const Tensor& rows, const ops::MuseKvCacheView& cache,
                ops::MuseAttentionEnvelope envelope, Tensor& x, WorkspaceArena& work,
                cudaStream_t stream, const Tensor* valid_columns = nullptr,
                const MuseSparseGlobal* sparse = nullptr);

// Embedding epilogue: weightless RMSNorm (eps) of the gathered rows. `zero_weight` is a BF16
// [hidden] vector of zeros (gain 1 + 0); no sqrt(hidden) scaling. out must not alias gathered.
void muse_embed_norm(const Tensor& gathered, const Tensor& zero_weight, float eps, Tensor& out,
                     cudaStream_t stream);

struct MuseHeadGeometry {
    float eps               = 1.0e-5F;
    float output_multiplier = 0.19611613513818404F;
    float softcap           = 20.0F;
};

[[nodiscard]] std::size_t muse_head_workspace_bytes(std::int32_t hidden, std::int32_t columns);

// final RMSNorm (plain weight), fractional-Q4 output head, then the logit transform in place.
// logits BF16 [vocab, columns] receives the final (softcapped) logits that every sampling,
// argmax, logprob and scoring consumer reads.
void muse_output_head(const MuseHeadGeometry& geometry, const Tensor& final_norm,
                      const ops::Fq4Weight& lm_head, const Tensor& hidden, Tensor& logits,
                      WorkspaceArena& work, cudaStream_t stream);

} // namespace ninfer::models::qwen3_5::execution
