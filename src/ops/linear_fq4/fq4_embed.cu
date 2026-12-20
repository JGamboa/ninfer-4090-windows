// ninfer::ops - fractional-Q4 embedding gather (Muse embed_tokens): row gather + dequantization.
#include "core/device.h" // CUDA_CHECK
#include "core/weight.h"
#include "ops/launcher/embed_gather.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace ninfer::ops::detail {
namespace {

constexpr int kThreads = 256;

// One CTA per (token, 1024-byte slice): each thread owns one code byte, i.e. the adjacent columns
// 2j and 2j+1 of one 256-group (the scale/offset word is shared by 128 consecutive bytes).
__global__ __launch_bounds__(kThreads) void fq4_embed_kernel(
    const std::int32_t* __restrict__ ids, const std::uint8_t* __restrict__ codes,
    const std::uint32_t* __restrict__ scale_offset, __nv_bfloat162* __restrict__ out, int d,
    int bytes_per_slice) {
    const int token      = blockIdx.x;
    const int byte_index = blockIdx.y * bytes_per_slice + threadIdx.x;
    const int row_bytes  = d / 2;
    if (byte_index >= row_bytes) { return; }
    const std::int64_t row = ids[token];
    const std::uint32_t b  = codes[row * row_bytes + byte_index];
    const std::uint32_t w  = scale_offset[row * (d / 256) + byte_index / 128];
    const float scale      = __half2float(__ushort_as_half(static_cast<unsigned short>(w & 0xFFFFu)));
    const float offset     = __half2float(__ushort_as_half(static_cast<unsigned short>(w >> 16)));
    const float lo         = (static_cast<float>(b & 15u) + offset) * scale;
    const float hi         = (static_cast<float>(b >> 4) + offset) * scale;
    out[static_cast<std::int64_t>(token) * row_bytes + byte_index] =
        __floats2bfloat162_rn(lo, hi);
}

} // namespace

void embed_gather_fq4_launch(const Tensor& ids, const Weight& table, Tensor& out,
                             cudaStream_t stream) {
    const int d      = out.ne[0];
    const int tokens = ids.ne[0];
    const int slices = (d / 2 + kThreads - 1) / kThreads;
    const dim3 grid(static_cast<unsigned>(tokens), static_cast<unsigned>(slices));
    fq4_embed_kernel<<<grid, kThreads, 0, stream>>>(
        static_cast<const std::int32_t*>(ids.data), static_cast<const std::uint8_t*>(table.qdata),
        static_cast<const std::uint32_t*>(table.scales),
        static_cast<__nv_bfloat162*>(out.data), d, kThreads);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
