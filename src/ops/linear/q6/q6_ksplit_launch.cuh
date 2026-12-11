#pragma once

// Derived from branch `densequant` of this repository (40a1e464..117affe7), unchanged.

#include "core/device.h"
#include "ops/linear/q6/q6_launch.h"
#include "ops/linear/q6/q6_rowsplit_gemm_simt_split4.cuh"

namespace ninfer::ops::detail {

// Exact column counts keep the measured register footprint, as for Q5 (q5_ksplit_launch.cuh).
// The activation columns must be contiguous with stride InputRows (the Linear contract).
template <int InputRows, int Tokens>
void launch_q6_ksplit(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    static_assert(InputRows % 1024 == 0);
    q6_rowsplit_gemm_simt_split4_kernel<Tokens, InputRows / 1024, InputRows>
        <<<weight.n, 128, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const std::uint8_t*>(weight.qdata),
            static_cast<const std::uint8_t*>(weight.qhigh),
            static_cast<const std::uint8_t*>(weight.scales), static_cast<__nv_bfloat16*>(out.data),
            weight.n, static_cast<int>(out.nb[1] / sizeof(__nv_bfloat16)), weight.padded_shape[1]);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
