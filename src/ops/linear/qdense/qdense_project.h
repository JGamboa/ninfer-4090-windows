#pragma once

// Derived from branch `densequant` of this repository (40a1e464..117affe7), same path.
// Changes: decode, hyper-connection injection and Q5/Q6 A8 entry points.

// Dense Q5/Q6 projections of the H=2048 Qwen4 parents (GDN input [12288,2048], attention input
// [9216,2048], output [2048,4096]).
//
// The fused input Ops (gdn_input_proj, attn_input_proj) store several projections as the rows of
// one RowSplit parent. One to six activation columns (decode and the one-to-five-draft verify
// steps) stream the parent once and write every projection straight into its own tensor: one
// column with the one-warp-per-row decode kernel (qdense_decode.cuh), two to six with the
// four-warp split-K kernel. Wider calls project one row segment at a time with the generic Q5/Q6
// Linear routes (a segment is a Weight whose plane pointers start at the segment's first row, so
// every weight byte is still streamed once), or, for a parent whose every use grants AllowA8,
// from 129 columns on, with the documented A8 route below.

#include "core/arena.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "ninfer/ops/linear.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

// True for the Q5/Q6 RowSplit parents the dense input Ops accept.
[[nodiscard]] bool qdense_is_dense_qtype(QType qtype) noexcept;

// Rows [row_begin, row_begin + rows) of a Q5/Q6 RowSplit G64 FP16 parent as a standalone Weight.
[[nodiscard]] Weight qdense_row_segment(const Weight& parent, std::int32_t row_begin,
                                        std::int32_t rows);

// outputs[i] is a contiguous BF16 [rows_i, T] tensor; the rows of all outputs, in order, are the
// rows of `parent`. x is the contiguous BF16 [K, T] activation. At most four outputs.
void qdense_project(const Tensor& x, const Weight& parent, Tensor* const* outputs,
                    std::int32_t count, cudaStream_t stream);

// True when a one-request GDN input call of `tokens` columns runs projection, causal conv and
// state publication in a single launch (1..6 columns).
[[nodiscard]] bool qdense_gdn_conv_fused(std::int32_t tokens) noexcept;

// Fused GDN input parent [query | key | value | z] (conv channels first) -> conv + SiLU outputs,
// z, and the published conv state. Batch is one; valid_columns may be a null tensor.
void qdense_gdn_conv_snapshot(const Tensor& x, const Weight& parent, const Tensor& conv_weight,
                              Tensor& conv_states, const Tensor& valid_columns,
                              const Tensor& initial_state_slots,
                              const Tensor& snapshot_base_slots, Tensor& query, Tensor& key,
                              Tensor& value, Tensor& z, cudaStream_t stream);

void qdense_gdn_conv_record(const Tensor& x, const Weight& parent, const Tensor& conv_weight,
                            const Tensor& conv_states, const Tensor& valid_columns,
                            const Tensor& initial_state_slots, Tensor& conv_record, Tensor& query,
                            Tensor& key, Tensor& value, Tensor& z, cudaStream_t stream);

// One column of the [2048,4096] mixer output projection (a decode step): one warp per row, 16 rows
// a CTA. `supported` also requires a 16-byte aligned x.
[[nodiscard]] bool qdense_decode_linear_supported(const Tensor& x, const Weight& weight) noexcept;
void qdense_decode_linear(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream);
// The same kernel injecting its rows into the four hyper-connection streams (FP32 inject [4,1],
// BF16 state [4 * 2048, 1]); requires qdense_decode_linear_supported.
void qdense_hyper_inject(const Tensor& x, const Weight& weight, const Tensor& inject, Tensor& state,
                         cudaStream_t stream);

// Prefill A8 route of a Q5 or Q6 parent: the activation is quantized per token and 64-column
// group (rowsplit_a8_quantize) and multiplied by the exact Q5/Q6 codes with the pipelined int8
// tensor-core GEMM of the 27B Q4/Q5 projections (rowsplit_tall_a8_mma.cuh). Admitted from
// 129 columns on under AllowA8. Every output's row count is a multiple of 128.
[[nodiscard]] bool qdense_a8_admits(QType qtype, std::int32_t tokens, LinearPolicy policy) noexcept;
[[nodiscard]] std::size_t qdense_a8_workspace_bytes(QType qtype, std::int32_t k,
                                                    std::int32_t max_tokens, LinearPolicy policy);
void qdense_project_a8(const Tensor& x, const Weight& parent, Tensor* const* outputs,
                       std::int32_t count, WorkspaceArena& workspace, cudaStream_t stream);

} // namespace ninfer::ops::detail
