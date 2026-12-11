// Derived from branch `densequant` of this repository (40a1e464..117affe7), same path.
// Changes: the one-column [2048,4096] call takes the one-warp-per-row decode kernel.

#include "ops/linear/q6/q6_ksplit_launch.cuh"
#include "ops/linear/q6/q6_shapes.h"
#include "ops/linear/qdense/qdense_project.h"

#include <array>
#include <cstddef>
#include <utility>

namespace ninfer::ops::detail {
namespace {

constexpr std::int32_t kKsplitMaxTokens = 16;

template <int K, std::size_t... I>
constexpr std::array<Q6Launch, sizeof...(I)> ksplit_table(std::index_sequence<I...>) {
    return {launch_q6_ksplit<K, I + 1>...};
}

// Qwen4 H=2048 dense projections. The four-warp split-K kernel (one CTA per output row) wins for
// small column counts, down to the decode and verify widths; wider calls take the tensor-core tiles of the 248320 x 2048 output head.
// `KsplitMax` is the measured crossover for that row count (graph timing, cold L2).
template <int K, int KsplitMax>
Q6Launch select_dense(std::int32_t tokens) {
    static_assert(KsplitMax >= 1 && KsplitMax <= kKsplitMaxTokens);
    static constexpr auto kKsplit = ksplit_table<K>(std::make_index_sequence<kKsplitMaxTokens>{});
    if (tokens <= KsplitMax) return kKsplit[static_cast<std::size_t>(tokens - 1)];
    if (tokens <= 16) return launch_q6_mma_r64_c16_k128;
    if (tokens <= 24) return launch_q6_mma_r64_c24_k128;
    if (tokens <= 32) return launch_q6_mma_r64_c32_k128;
    if (tokens <= 40) return launch_q6_mma_r64_c40_k128;
    if (tokens <= 48) return launch_q6_mma_r64_c48_k128;
    if (tokens <= 56) return launch_q6_mma_r64_c56_k128;
    if (tokens <= 64) return launch_q6_mma_r64_c64_k128;
    if (tokens <= 72) return launch_q6_mma_r64_c72_k128;
    if (tokens <= 80) return launch_q6_mma_r64_c80;
    if (tokens <= 96) return launch_q6_mma_r64_c96;
    if (tokens <= 112) return launch_q6_mma_r64_c112;
    return launch_q6_mma_r64_c128;
}

} // namespace

Q6Launch select_q6_dense_n12288_k2048(std::int32_t tokens) { return select_dense<2048, 7>(tokens); }

Q6Launch select_q6_dense_n8192_k2048(std::int32_t tokens) { return select_dense<2048, 8>(tokens); }

Q6Launch select_q6_dense_n9216_k2048(std::int32_t tokens) { return select_dense<2048, 10>(tokens); }

Q6Launch select_q6_dense_n4096_k2048(std::int32_t tokens) { return select_dense<2048, 16>(tokens); }

Q6Launch select_q6_dense_n512_k2048(std::int32_t tokens) { return select_dense<2048, 16>(tokens); }

namespace {
// One column (the mixer output projection of a decode step): one warp per row, 16 rows a CTA.
void launch_dense_out_decode(const Tensor& x, const Weight& weight, Tensor& out,
                             cudaStream_t stream) {
    if (qdense_decode_linear_supported(x, weight)) {
        qdense_decode_linear(x, weight, out, stream);
        return;
    }
    launch_q6_ksplit<4096, 1>(x, weight, out, stream);
}
} // namespace

Q6Launch select_q6_dense_n2048_k4096(std::int32_t tokens) {
    if (tokens == 1) return launch_dense_out_decode;
    return select_dense<4096, 16>(tokens);
}

} // namespace ninfer::ops::detail
