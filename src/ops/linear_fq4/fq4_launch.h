#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

// Private GEMM launch routes. A route fixes the CTA geometry: rows per CTA = 16*MT*WM, tokens per
// CTA = 8*NT*WN, and WK warps splitting the K groups of each tile.
enum class Fq4Route : std::uint8_t {
    Decode1, // T <= 8
    Decode2, // T <= 16
    Decode4, // T <= 32
    Decode8, // T <= 64 and N*K < 2^26: too few 128-row tiles to fill the SMs
    Prefill, // otherwise
};

constexpr Fq4Route select_fq4_route(std::int32_t rows, std::int32_t k, std::int32_t tokens) {
    if (tokens <= 8) { return Fq4Route::Decode1; }
    if (tokens <= 16) { return Fq4Route::Decode2; }
    if (tokens <= 32) { return Fq4Route::Decode4; }
    if (tokens <= 64 && static_cast<std::int64_t>(rows) * k < (std::int64_t{1} << 26)) { return Fq4Route::Decode8; }
    return Fq4Route::Prefill;
}

struct Fq4GemmArgs {
    const std::uint8_t* codes;
    const std::uint32_t* scale_offset;
    const std::int8_t* xq;
    const void* x_scale; // __half[T]
    const std::int32_t* group_sum;
    void* out; // __nv_bfloat16[T][N]
    std::int32_t n;
    std::int32_t k;
    std::int32_t tokens;
};

void launch_fq4_gemm(Fq4Route route, const Fq4GemmArgs& args, cudaStream_t stream);

void launch_fq4_quantize(const void* x_bf16, std::int32_t k, std::int32_t tokens,
                         std::int8_t* q, void* scale_f16, std::int32_t* group_sum,
                         cudaStream_t stream);

} // namespace ninfer::ops::detail
