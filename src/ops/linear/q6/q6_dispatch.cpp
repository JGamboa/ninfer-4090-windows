#include "ops/linear/q6/q6_dispatch.h"
#include "ops/linear/q6/q6_shapes.h"
#include <array>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {
struct ShapeEntry {
    std::int32_t n, k;
    Q6Launch (*select)(std::int32_t);
};

constexpr std::array kShapes{
    ShapeEntry{248320, 5120, select_q6_n248320_k5120},
    ShapeEntry{248320, 2048, select_q6_n248320_k2048},
    ShapeEntry{248320, 2560, select_q6_n248320_k2048}, // Qwen3.5-4B: runtime-K routes
    ShapeEntry{1152, 1536, select_q6_n1152_k1536},
    ShapeEntry{12288, 2048, select_q6_dense_n12288_k2048},
    ShapeEntry{9216, 2048, select_q6_dense_n9216_k2048},
    ShapeEntry{8192, 2048, select_q6_dense_n8192_k2048},
    ShapeEntry{4096, 2048, select_q6_dense_n4096_k2048},
    ShapeEntry{512, 2048, select_q6_dense_n512_k2048},
    ShapeEntry{2048, 4096, select_q6_dense_n2048_k4096},
};
} // namespace

Q6Launch select_q6_a16_launch(std::int32_t n, std::int32_t k, std::int32_t t) {
    if (t <= 0) throw std::invalid_argument("q6 linear: T must be positive");
    for (const auto& entry : kShapes) {
        if (entry.n == n && entry.k == k) return entry.select(t);
    }
    throw std::invalid_argument("q6 linear: unsupported shape");
}

Q6Launch select_q6_launch(std::int32_t n, std::int32_t k, std::int32_t t, LinearPolicy policy) {
    if (!valid_linear_policy(policy)) throw std::invalid_argument("q6 linear: unsupported policy");
    return select_q6_a16_launch(n, k, t);
}

void q6_dispatch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                 cudaStream_t stream) {
    select_q6_launch(weight.n, weight.k, x.ne[1], policy)(x, weight, out, stream);
}
} // namespace ninfer::ops::detail
