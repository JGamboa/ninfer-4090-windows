#pragma once

// Q8G32 x A8G32 prefill route shared by Linear, the GDN and attention input projections and the
// shared expert (docs/maintainer/op-development.md section 6.5).

#include "core/arena.h"
#include "core/weight.h"
#include "core/tensor.h"
#include "ninfer/ops/linear.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail {

// With an AllowA8 permission the Q8 prefill routes quantize their activation from this width on;
// narrower widths (decode, speculative verification) keep the A16 routes.
inline constexpr std::int32_t kQ8A8MinTokens = 129;

// Transient scratch of one A8G32 activation [k, tokens].
[[nodiscard]] std::size_t q8_a8_workspace_bytes(std::int32_t k, std::int32_t tokens);

// Whether Linear admits the A8 route for this registered Q8 geometry, policy and width.
[[nodiscard]] bool q8_linear_a8_admits(std::int32_t n, std::int32_t k, std::int32_t tokens,
                                       LinearPolicy policy) noexcept;

// Contiguous [n, tokens] output. `ws` supplies the quantized activation.
void q8_linear_a8_launch(const Tensor& x, const Weight& w, Tensor& out, WorkspaceArena& ws,
                         cudaStream_t stream);

// The four-output attention input projection (query, key, gate, value of the Qwen4 target).
void q8_attn_input_a8_launch(const Tensor& x, const Weight& w, Tensor& q, Tensor& gate, Tensor& k,
                             Tensor& v, WorkspaceArena& ws, cudaStream_t stream);

// The GDN input projection [12288, 2048] split into qkv [8192] and z [4096].
void q8_gdn_input_a8_launch(const Tensor& x, const Weight& w, Tensor& qkv, Tensor& z,
                            WorkspaceArena& ws, cudaStream_t stream);

} // namespace ninfer::ops::detail
