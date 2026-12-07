#pragma once

#include "core/arena.h"
#include "core/weight.h"
#include "ninfer/ops/linear.h"
#include "ops/linear/q8/q8_launch.h"

#include <cstdint>

namespace ninfer::ops::detail {

Q8Launch select_q8_a16_launch(std::int32_t n, std::int32_t k, std::int32_t t);
Q8Launch select_q8_launch(std::int32_t n, std::int32_t k, std::int32_t t, LinearPolicy policy);

// `workspace` may be null only when no A8 route can be selected.
void q8_dispatch(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
                 WorkspaceArena* workspace, cudaStream_t stream);

// The transient scratch of the route chosen for every T in [min_tokens, max_tokens].
std::size_t q8_linear_workspace_bytes(std::int32_t n, std::int32_t k, LinearPolicy policy,
                                      std::int32_t max_tokens);

} // namespace ninfer::ops::detail
