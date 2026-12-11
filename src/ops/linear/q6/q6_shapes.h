#pragma once

#include "ops/linear/q6/q6_launch.h"

namespace ninfer::ops::detail {

[[nodiscard]] Q6Launch select_q6_n248320_k5120(std::int32_t tokens);
[[nodiscard]] Q6Launch select_q6_n248320_k2048(std::int32_t tokens);
[[nodiscard]] Q6Launch select_q6_n1152_k1536(std::int32_t tokens);
// Qwen4 H=2048 dense projections: the GDN/attention input parents and their row segments,
// and the output projection. Each row count has its own split-K / tensor-core crossover.
[[nodiscard]] Q6Launch select_q6_dense_n12288_k2048(std::int32_t tokens);
[[nodiscard]] Q6Launch select_q6_dense_n8192_k2048(std::int32_t tokens);
[[nodiscard]] Q6Launch select_q6_dense_n9216_k2048(std::int32_t tokens);
[[nodiscard]] Q6Launch select_q6_dense_n4096_k2048(std::int32_t tokens);
[[nodiscard]] Q6Launch select_q6_dense_n512_k2048(std::int32_t tokens);
[[nodiscard]] Q6Launch select_q6_dense_n2048_k4096(std::int32_t tokens);

} // namespace ninfer::ops::detail
