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
    Decode8,   // T <= 64 and fewer than kFq4MidMinRows rows
    MidNarrow, // T below the tiled threshold, few rows: 64 rows x 32 tokens, registers only
    Mid,       // T below the tiled threshold: 128 rows x 32 tokens, registers only
    Prefill,   // otherwise: shared-memory pipelined 128 x 128 tile
};

// Below this many rows a 128-row tile leaves most SMs without a CTA.
constexpr std::int32_t kFq4MidMinRows = 2048;

// Smallest T served by the 128-token shared-memory tile; below it the token padding of that tile
// costs more than the staging saves.
constexpr std::int32_t kFq4TiledMinTokens = 256;

constexpr Fq4Route select_fq4_route(std::int32_t rows, std::int32_t tokens) {
    if (tokens <= 8) { return Fq4Route::Decode1; }
    if (tokens <= 16) { return Fq4Route::Decode2; }
    if (tokens <= 32) { return Fq4Route::Decode4; }
    if (tokens < kFq4TiledMinTokens) {
        if (rows >= kFq4MidMinRows) { return Fq4Route::Mid; }
        return tokens <= 64 ? Fq4Route::Decode8 : Fq4Route::MidNarrow;
    }
    return Fq4Route::Prefill;
}

inline constexpr int kFq4MaxParts              = 4;
inline constexpr std::int32_t kFq4SplitRowAlign = 128; // the largest register-route row tile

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
    // Tiled route only, set by launch_fq4_gemm: rows of the output tensor, which exceeds n when a
    // launch covers a row range.
    std::int32_t out_stride;
    // Split output (register routes only): with parts > 1, rows [part_end[p-1], part_end[p]) go to
    // part_out[p-1] as a dense [T][rows] matrix for p = 1..parts-1 (the last part ends at n) and
    // rows [0, part_end[0]) go to `out`. Every boundary is a multiple of kFq4SplitRowAlign.
    std::int32_t parts;
    std::int32_t part_end[kFq4MaxParts - 1];
    void* part_out[kFq4MaxParts - 1];
};

void launch_fq4_gemm(Fq4Route route, const Fq4GemmArgs& args, cudaStream_t stream);

void launch_fq4_quantize(const void* x_bf16, std::int32_t k, std::int32_t tokens,
                         std::int8_t* q, void* scale_f16, std::int32_t* group_sum,
                         cudaStream_t stream);

// Largest K of the fused producer + quantize kernels (32 warps x 3 register-resident groups).
constexpr std::int32_t kFq4FusedQuantizeMaxK = 32 * 3 * 256;

void launch_fq4_rmsnorm_quantize(const void* x_bf16, const void* weight_bf16, std::int32_t k,
                                 std::int32_t tokens, float eps, bool unit_offset, std::int8_t* q,
                                 void* scale_f16, std::int32_t* group_sum, cudaStream_t stream);

// gate_stride / up_stride: elements between consecutive token columns.
void launch_fq4_silu_mul_quantize(const void* gate_bf16, const void* up_bf16,
                                  std::int64_t gate_stride, std::int64_t up_stride, std::int32_t k,
                                  std::int32_t tokens, std::int8_t* q, void* scale_f16,
                                  std::int32_t* group_sum, cudaStream_t stream);

struct Fq4NormArgs {
    const void* weight_bf16;
    float eps;
    bool unit_offset;
};

// x += rmsnorm(y, post); when `pre` is non-null also quantizes rmsnorm(x, *pre) of the updated x.
void launch_fq4_rmsnorm_residual(const void* y_bf16, const Fq4NormArgs& post, void* x_bf16,
                                 std::int32_t k, std::int32_t tokens, const Fq4NormArgs* pre,
                                 std::int8_t* q, void* scale_f16, std::int32_t* group_sum,
                                 cudaStream_t stream);

} // namespace ninfer::ops::detail
