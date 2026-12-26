// Derived from branch `densequant` of this repository (40a1e464..117affe7), same path.
// Changes: the one-column [2048,4096] call takes the one-warp-per-row decode kernel.

#include "ops/linear/q5/q5_ksplit_launch.cuh"
#include "ops/linear/q5/q5_shapes.h"
#include "ops/linear/qdense/qdense_project.h"

#include <array>
#include <cstddef>
#include <utility>

namespace ninfer::ops::detail {
namespace {

constexpr std::int32_t kKsplitMaxTokens = 16;

template <int K, std::size_t... I>
constexpr std::array<Q5Launch, sizeof...(I)> ksplit_table(std::index_sequence<I...>) {
    return {launch_q5_ksplit<K, I + 1, 4>...};
}

// Qwen4 H=2048 dense projections. The four-warp split-K kernel (one CTA per output row) wins for
// small column counts, down to the decode and verify widths; wider calls take the row-split SIMT and tensor-core tiles of the Q5 27B parents.
// `KsplitMax` is the measured crossover for that row count (graph timing, cold L2).
template <int K, int KsplitMax>
Q5Launch select_dense(std::int32_t tokens) {
    static_assert(KsplitMax >= 1 && KsplitMax <= kKsplitMaxTokens);
    static constexpr auto kKsplit = ksplit_table<K>(std::make_index_sequence<kKsplitMaxTokens>{});
    if (tokens <= KsplitMax) return kKsplit[static_cast<std::size_t>(tokens - 1)];
    if (tokens <= 8) return launch_q5_simt_r8_c8;
    if (tokens <= 16) return launch_q5_mma_r64_c16;
    if (tokens <= 32) return launch_q5_mma_r64_c32_s3;
    if (tokens <= 112) return launch_q5_mma_r64_c64;
    return launch_q5_mma_r64_c128;
}

} // namespace

Q5Launch select_q5_dense_n12288_k2048(std::int32_t tokens) { return select_dense<2048, 9>(tokens); }

Q5Launch select_q5_dense_n8192_k2048(std::int32_t tokens) { return select_dense<2048, 9>(tokens); }

Q5Launch select_q5_dense_n9216_k2048(std::int32_t tokens) { return select_dense<2048, 12>(tokens); }

Q5Launch select_q5_dense_n4096_k2048(std::int32_t tokens) { return select_dense<2048, 16>(tokens); }

Q5Launch select_q5_dense_n512_k2048(std::int32_t tokens) { return select_dense<2048, 16>(tokens); }

namespace {
// One column (the mixer output projection of a decode step): one warp per row, 16 rows a CTA.
void launch_dense_out_decode(const Tensor& x, const Weight& weight, Tensor& out,
                             cudaStream_t stream) {
    if (qdense_decode_linear_supported(x, weight)) {
        qdense_decode_linear(x, weight, out, stream);
        return;
    }
    launch_q5_ksplit<4096, 1, 4>(x, weight, out, stream);
}
} // namespace

Q5Launch select_q5_dense_n2048_k4096(std::int32_t tokens) {
    if (tokens == 1) return launch_dense_out_decode;
    return select_dense<4096, 16>(tokens);
}

// ---- Qwen3.5-4B (H=2560) ----------------------------------------------------------------------
// The split-K kernels give each of four warps whole 256-column slabs, so they need a K that is a
// multiple of 1024. At K=2560 one column takes the one-warp-per-row decode kernel and two or
// more take the row-split tiles.
namespace {
template <std::int32_t Unused = 0>
void launch_h2560_decode(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    if (qdense_decode_linear_supported(x, weight)) {
        qdense_decode_linear(x, weight, out, stream);
        return;
    }
    launch_q5_simt_r8_c8(x, weight, out, stream); // an unaligned activation column
}
} // namespace

Q5Launch select_q5_dense_k2560(std::int32_t tokens) {
    if (tokens == 1) return launch_h2560_decode<>;
    if (tokens <= 8) return launch_q5_simt_r8_c8;
    if (tokens <= 16) return launch_q5_mma_r64_c16;
    if (tokens <= 32) return launch_q5_mma_r64_c32_s3;
    if (tokens <= 112) return launch_q5_mma_r64_c64;
    return launch_q5_mma_r64_c128;
}

// The MLP down projection [2560,9216].
Q5Launch select_q5_dense_n2560_k9216(std::int32_t tokens) { return select_dense<9216, 9>(tokens); }

// The DFlash draft's feature projection: eight captured 2560-wide target layers to [2560].
Q5Launch select_q5_dense_n2560_k20480(std::int32_t tokens) {
    return select_dense<20480, 9>(tokens);
}

} // namespace ninfer::ops::detail
