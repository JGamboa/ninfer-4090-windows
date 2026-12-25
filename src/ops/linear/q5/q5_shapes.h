#pragma once

#include "ops/linear/q5/q5_launch.h"

namespace ninfer::ops::detail {

[[nodiscard]] Q5Launch select_q5_n1024_k5120(std::int32_t tokens);
[[nodiscard]] Q5Launch select_q5_n6144_k5120(std::int32_t tokens);
[[nodiscard]] Q5Launch select_q5_n7168_k5120(std::int32_t tokens);
[[nodiscard]] Q5Launch select_q5_n14336_k5120(std::int32_t tokens);
[[nodiscard]] Q5Launch select_q5_n34816_k5120(std::int32_t tokens);
[[nodiscard]] Q5Launch select_q5_n5120_k6144(std::int32_t tokens);
[[nodiscard]] Q5Launch select_q5_n5120_k17408(std::int32_t tokens);
[[nodiscard]] Q5Launch select_q5_n1152_k1152(std::int32_t tokens);
[[nodiscard]] Q5Launch select_q5_n1152_k4304(std::int32_t tokens);
// Qwen4 H=2048 dense projections: the GDN/attention input parents and their row segments,
// and the output projection. Each row count has its own split-K / tensor-core crossover.
[[nodiscard]] Q5Launch select_q5_dense_n12288_k2048(std::int32_t tokens);
[[nodiscard]] Q5Launch select_q5_dense_n8192_k2048(std::int32_t tokens);
[[nodiscard]] Q5Launch select_q5_dense_n9216_k2048(std::int32_t tokens);
[[nodiscard]] Q5Launch select_q5_dense_n4096_k2048(std::int32_t tokens);
[[nodiscard]] Q5Launch select_q5_dense_n512_k2048(std::int32_t tokens);
[[nodiscard]] Q5Launch select_q5_dense_n2048_k4096(std::int32_t tokens);

// Qwen3.5-4B H=2560 dense projections (every row count) and its MLP down projection.
[[nodiscard]] Q5Launch select_q5_dense_k2560(std::int32_t tokens);
[[nodiscard]] Q5Launch select_q5_dense_n2560_k9216(std::int32_t tokens);
[[nodiscard]] Q5Launch select_q5_dense_n2560_k20480(std::int32_t tokens);

} // namespace ninfer::ops::detail
