#pragma once

// Derived from branch `densequant` of this repository (40a1e464..117affe7), same path.
// Changes: segment selection over constant indices (no local-memory spill), and the
// contiguous and hyper-connection injection stores of the one-column decode kernel.

// Output mapping of the four-warp split-K Q5/Q6 kernels for a parent whose rows are several
// independent projections (GDN input: qkv | z; attention input: query | key | gate | value).
// Segment i covers parent rows [begin[i], begin[i + 1]) and is a contiguous [rows, T] tensor, so
// the kernel writes every projection straight into its own allocation in one launch.

#include "ops/gdn_input_proj/gdn_conv.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops::detail {

inline constexpr int kQDenseMaxSegments = 4;

struct QDenseSegmentedStore {
    std::int32_t begin[kQDenseMaxSegments + 1];
    __nv_bfloat16* base[kQDenseMaxSegments];
    std::int32_t segments;

    template <int Tokens>
    __device__ __forceinline__ void store(std::int32_t row, const float (&values)[Tokens]) const {
        // Selects over constant indices: indexing the kernel-parameter arrays by a runtime segment
        // makes every thread spill the whole struct to local memory (attention input, one column:
        // 12.1 us against 7.x us).
        std::int32_t first    = begin[0];
        std::int32_t last     = begin[1];
        __nv_bfloat16* target = base[0];
#pragma unroll
        for (int i = 1; i < kQDenseMaxSegments; ++i) {
            if (i < segments && row >= begin[i]) {
                first  = begin[i];
                last   = begin[i + 1];
                target = base[i];
            }
        }
        const std::int32_t rows  = last - first;
        const std::int32_t local = row - first;
#pragma unroll
        for (int token = 0; token < Tokens; ++token) {
            target[static_cast<std::int64_t>(token) * rows + local] =
                __float2bfloat16_rn(values[token]);
        }
    }

    // Q5 split4 call shape (q5_rowsplit_gemm_simt.cuh).
    template <bool SplitOutput, int SplitRow, int Tokens>
    __device__ __forceinline__ void
    operator()(__nv_bfloat16* /*out*/, __nv_bfloat16* /*out_tail*/, std::int32_t /*n*/,
               std::int32_t /*out_ld*/, std::int32_t row, const float (&values)[Tokens]) const {
        store(row, values);
    }

    // Q6 split4 call shape (q6_rowsplit_gemm_simt_split4.cuh).
    template <int Tokens>
    __device__ __forceinline__ void operator()(__nv_bfloat16* /*out*/, std::int32_t /*out_ld*/,
                                               std::int32_t row,
                                               const float (&values)[Tokens]) const {
        store(row, values);
    }
};

// One contiguous [rows, T] output.
struct QDenseContiguousStore {
    __nv_bfloat16* out;
    std::int32_t rows;

    template <int Tokens>
    __device__ __forceinline__ void store(std::int32_t row, const float (&values)[Tokens]) const {
#pragma unroll
        for (int token = 0; token < Tokens; ++token) {
            out[static_cast<std::int64_t>(token) * rows + row] = __float2bfloat16_rn(values[token]);
        }
    }
};

// One column whose BF16 projection is injected into the four hyper-connection streams:
// state[s * rows + row] += inject[s] * bf16(row), the arithmetic of hyper_connection_inject_kernel
// (and of Q8DecodeHyperInjectEpilogue).
struct QDenseHyperInjectStore {
    const float* inject;
    __nv_bfloat16* state;
    std::int32_t rows;

    template <int Tokens>
    __device__ __forceinline__ void store(std::int32_t row, const float (&values)[Tokens]) const {
        static_assert(Tokens == 1);
        const __nv_bfloat16 y = __float2bfloat16_rn(values[0]);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            __nv_bfloat16* slot = state + static_cast<std::int64_t>(s) * rows + row;
            const float v       = __bfloat162float(*slot) + inject[s] * __bfloat162float(y);
            *slot               = __float2bfloat16_rn(v);
        }
    }
};

// GDN input parent [query | key | value | z]: rows below `split_row` (the conv channels) feed the
// causal conv + SiLU of GdnConvEpilogue straight from the fp32 accumulators and publish their state
// (snapshot history or record column); the remaining rows are the z projection, a contiguous
// [n - split_row, T] tensor. One launch replaces projection + conv for T <= 6.
template <class Publish>
struct QDenseGdnConvStore {
    GdnConvEpilogue<Publish> conv;
    __nv_bfloat16* z;
    std::int32_t split_row;
    std::int32_t z_stride; // rows of z

    template <int Tokens>
    __device__ __forceinline__ void store(std::int32_t row, const float (&values)[Tokens]) const {
        if (row < split_row) {
            conv.template store<Tokens>(row, values);
            return;
        }
#pragma unroll
        for (int token = 0; token < Tokens; ++token) {
            z[static_cast<std::int64_t>(token) * z_stride + (row - split_row)] =
                __float2bfloat16_rn(values[token]);
        }
    }

    template <bool SplitOutput, int SplitRow, int Tokens>
    __device__ __forceinline__ void
    operator()(__nv_bfloat16*, __nv_bfloat16*, std::int32_t, std::int32_t, std::int32_t row,
               const float (&values)[Tokens]) const {
        store(row, values);
    }

    template <int Tokens>
    __device__ __forceinline__ void operator()(__nv_bfloat16*, std::int32_t, std::int32_t row,
                                               const float (&values)[Tokens]) const {
        store(row, values);
    }
};

} // namespace ninfer::ops::detail
