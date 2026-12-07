#pragma once

// Int8 activation (A8) for the Q4/Q5 RowSplit prefill GEMMs, aligned with their 64-value weight
// groups. Per token t and 64-column group g of x [K, T]: amax = max |x|, scale = amax / 127 and
// q = rint(x * (127 / amax)) clamped to [-127, 127], all in FP32 with IEEE division and
// round-to-nearest-even (scale 0 and q 0 for an all-zero group). The weights' codes multiply q
// exactly; see rowsplit_tall_a8_mma.cuh.

#include "core/dtype.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

struct A8G64Activation {
    Tensor q;     // int8 [K, T], token-major like x
    Tensor scale; // FP32 [T, K / 64]: the scales of group g are contiguous over tokens
};

template <class Allocator>
A8G64Activation allocate_a8_g64_activation(Allocator& allocator, std::int32_t k,
                                           std::int32_t tokens) {
    return {allocator.alloc(DType::I8, {k, tokens}), allocator.alloc(DType::FP32, {tokens, k / 64})};
}

// Q8G32 activation (A8G32): the same quantization over 32-column groups, aligned with the 32-value
// groups of Q8 weights (int8pf, docs/maintainer/op-development.md section 6.5). The scales of
// group g are contiguous over tokens: FP32 [T, K / 32].
using A8G32Activation = A8G64Activation;

template <class Allocator>
A8G32Activation allocate_a8_g32_activation(Allocator& allocator, std::int32_t k,
                                           std::int32_t tokens) {
    return {allocator.alloc(DType::I8, {k, tokens}), allocator.alloc(DType::FP32, {tokens, k / 32})};
}

// x: contiguous BF16 [K, T], K a multiple of 32; `out` allocated for the same K and T.
void a8_g32_quantize(const Tensor& x, A8G32Activation& out, cudaStream_t stream);

// x: contiguous BF16 [K, T], K a multiple of 64; `out` allocated for the same K and T.
void a8_g64_quantize(const Tensor& x, A8G64Activation& out, cudaStream_t stream);

// The A8 activation of n = rmsnorm(x, weight, eps, unit_offset) for x contiguous 16-byte aligned
// BF16 [5120, T]: n is rounded to BF16 exactly as ops::rmsnorm stores it (the same 5120-wide CTA
// row kernel) and quantized as a8_g64_quantize, without materializing n.
void rmsnorm_a8_g64_quantize(const Tensor& x, const Tensor& weight, float eps, bool unit_offset,
                             A8G64Activation& out, cudaStream_t stream);

} // namespace ninfer::ops::detail
