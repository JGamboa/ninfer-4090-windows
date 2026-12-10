// Implements: include/ninfer/ops/hyper_connection.h (hyper_gated_residual)
//
// Fused Qwen4 gated residual for narrow column counts (decode and verify rounds). The composed
// route (grouped_rmsnorm, two projections, gates, mix) is seven small launches whose cost is
// launch and tail latency, not bytes. Here the whole residual is three launches (two for one
// column) and the normalized stream state N is never materialized:
//
//   stats kernel: per-(token, group) RMS statistics; for one column the down kernel computes them
//                 itself (every CTA, in the same order) and CTA 0 publishes them, so the launch
//                 is dropped;
//   down kernel:  N on the fly into (a) the Q8 down mixer [256,8192] with the SiLU gate in its
//                 epilogue and (b) the BF16 inject mixer [4,8192] with the 2*sigmoid epilogue;
//   up+mix kernel: the Q8 up mixer [8192,256] for the four streams of one column, then the
//                 sigmoid-weighted stream mean with N recomputed from the state.
//
// Every value is computed with the arithmetic order and BF16 rounding points of the composed
// route (grouped_rmsnorm_kernel, q8_few_rows_gemv_kernel, bf16_few_rows_kernel and the gate and
// mix kernels in hyper_connection.cu), so the results are bitwise equal to it.
#include "ops/launcher/hyper_connection.h"

#include "core/device.h" // CUDA_CHECK
#include "core/weight.h"
#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/warp.cuh"
#include "ops/linear/bf16/bf16_gemv.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

constexpr int kH       = 2048;         // hidden width
constexpr int kS       = 4;            // streams
constexpr int kWidth   = kS * kH;      // 8192, K of the down and inject mixers
constexpr int kR       = 256;          // low-rank width, N of the down mixer, K of the up mixer
constexpr int kThreads = 256;          // eight warps, every kernel here
constexpr int kWarps   = kThreads / 32;

__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + __expf(-x)); }

__device__ __forceinline__ float bf16_round(float v) {
    return __bfloat162float(__float2bfloat16_rn(v));
}

// ---- Statistics kernel -------------------------------------------------------------------------

// Thread i0 of a group's 256: the squares of elements i0, i0 + 256, ... of the group, in that order.
__device__ __forceinline__ float group_square_sum(const __nv_bfloat16* __restrict__ in, int i0) {
    float v[kH / 256];
#pragma unroll
    for (int j = 0; j < kH / 256; ++j) { v[j] = __bfloat162float(in[i0 + 256 * j]); }
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < kH / 256; ++j) { sum += v[j] * v[j]; }
    return sum;
}

// inv[t, g] = rsqrt(mean(x[g*H:(g+1)*H, t]^2) + eps), bitwise as grouped_rmsnorm_kernel computes it:
// thread i of a group's 256 accumulates elements i, i + 256, ..., warps then reduce in shuffle-down
// order and the eight warp totals reduce through one more warp reduction. One CTA per token, one
// 256-thread slice per group.
__global__ __launch_bounds__(kS * 256) void hyper_gr_stats_kernel(
    const __nv_bfloat16* __restrict__ x, float* __restrict__ inv_out, float eps) {
    __shared__ float partials[kS][kWarps];
    const int tid  = static_cast<int>(threadIdx.x);
    const int g    = tid >> 8;
    const int i0   = tid & 255;
    const int lane = tid & 31;
    const int wig  = i0 >> 5;
    const __nv_bfloat16* in = x + static_cast<std::int64_t>(blockIdx.x) * kWidth + g * kH;
    float sum = group_square_sum(in, i0);
    sum = warp_reduce_sum(sum);
    if (lane == 0) { partials[g][wig] = sum; }
    __syncthreads();
    if (wig == 0) {
        float total = lane < kWarps ? partials[g][lane] : 0.0f;
        total       = warp_reduce_sum(total);
        if (lane == 0) { inv_out[blockIdx.x * kS + g] = rsqrtf(total / static_cast<float>(kH) + eps); }
    }
}

// ---- Down kernel -------------------------------------------------------------------------------

// Blocks [0, kR / RC) each own RC adjacent down-mixer rows; the remaining `tokens` blocks (when the
// inject mixer is present) each own one token of the inject mixer. Tokens beyond `tokens` are
// padding. RC > 1 (one column only) shares a CTA's statistics, state loads and normalization
// between its rows; every row keeps its own accumulation order.
template <int TM, int RC>
__global__ __launch_bounds__(kThreads, 3) void hyper_gr_down_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ norm_weight,
    const std::uint8_t* __restrict__ codes, const std::uint8_t* __restrict__ scales,
    const __nv_bfloat16* __restrict__ inject_weight, __nv_bfloat16* __restrict__ hidden,
    float* __restrict__ inject, const float* __restrict__ inv_in, std::int32_t tokens,
    float* __restrict__ inv_out, float eps) {
    constexpr int V        = 16;                    // Q8 codes per lane and phase
    constexpr int kPerWarp = 32 * V;                // 512
    constexpr int kPhases  = kWidth / (kWarps * kPerWarp); // 2

    static_assert(RC == 1 || TM == 1, "several rows a CTA is the one-column schedule");
    static_assert(kR % RC == 0 && RC <= 32);
    constexpr int kDownBlocks = kR / RC;
    constexpr int kSlots      = TM * RC > kS ? TM * RC : kS;
    __shared__ float reduce_partials[kWarps][kSlots];

    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const bool inject_block = blockIdx.x >= kDownBlocks;
    const int only_token    = inject_block ? static_cast<int>(blockIdx.x) - kDownBlocks : -1;

    // Issue the weight loads first: they do not depend on the normalization statistics.
    uint4 packed[RC][kPhases];
    float scale[RC][kPhases];
    const unsigned long long once = l2_evict_first_policy(); // last use of the lines in the step
    if (!inject_block) {
#pragma unroll
        for (int r = 0; r < RC; ++r) {
            const std::int64_t row = static_cast<std::int64_t>(blockIdx.x) * RC + r;
#pragma unroll
            for (int phase = 0; phase < kPhases; ++phase) {
                const int k0 = (phase * kWarps + warp) * kPerWarp + lane * V;
                packed[r][phase] = load_vec_l2<uint4>(codes + row * kWidth + k0, once);
                const std::uint16_t bits = load_vec_l2<std::uint16_t>(
                    scales + (row * (kWidth / 32) + (k0 >> 5)) * 2, once);
                scale[r][phase] = __half2float(__ushort_as_half(bits));
            }
        }
    }

    // One column: every CTA computes the four group statistics itself, in the order of
    // hyper_gr_stats_kernel (its 256 threads are one group's 256), so no statistics launch
    // precedes this kernel; CTA 0 publishes them for the up-and-mix kernel.
    __shared__ float stat_partials[kS][kWarps];
    __shared__ float stat_inv[kS];
    if constexpr (TM == 1) {
        float sums[kS];
#pragma unroll
        for (int g = 0; g < kS; ++g) { sums[g] = group_square_sum(x + g * kH, tid); }
#pragma unroll
        for (int g = 0; g < kS; ++g) { sums[g] = warp_reduce_sum(sums[g]); }
        if (lane == 0) {
#pragma unroll
            for (int g = 0; g < kS; ++g) { stat_partials[g][warp] = sums[g]; }
        }
        __syncthreads();
        if (warp == 0) {
#pragma unroll
            for (int g = 0; g < kS; ++g) {
                float total = lane < kWarps ? stat_partials[g][lane] : 0.0f;
                total       = warp_reduce_sum(total);
                if (lane == 0) {
                    const float inv = rsqrtf(total / static_cast<float>(kH) + eps);
                    stat_inv[g]     = inv;
                    if (blockIdx.x == 0) { inv_out[g] = inv; }
                }
            }
        }
        __syncthreads();
    }

    // N[k] = bf16(x[k] * inv * (1 + w[k])), as grouped_rmsnorm_kernel rounds it.
    const float inv_streams = 1.0f / static_cast<float>(kS);
    if (!inject_block) {
        float acc[TM * RC]; // slot t * RC + r: token t, row blockIdx.x * RC + r
#pragma unroll
        for (int t = 0; t < TM * RC; ++t) { acc[t] = 0.0f; }
#pragma unroll
        for (int phase = 0; phase < kPhases; ++phase) {
            const int k0 = (phase * kWarps + warp) * kPerWarp + lane * V;
            const int g  = k0 / kH;
            float w[V];
#pragma unroll
            for (int v = 0; v < V; v += 8) {
                const uint4 raw              = __ldg(reinterpret_cast<const uint4*>(norm_weight + k0 + v));
                const std::uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    w[v + 2 * q]     = 1.0f + __uint_as_float(words[q] << 16);
                    w[v + 2 * q + 1] = 1.0f + __uint_as_float(words[q] & 0xffff0000u);
                }
            }
#pragma unroll
            for (int t = 0; t < TM; ++t) {
                const int column        = t < tokens ? t : 0;
                const float inv         = TM == 1 ? stat_inv[g] : __ldg(inv_in + column * kS + g);
                const __nv_bfloat16* xp = x + static_cast<std::int64_t>(column) * kWidth + k0;
                float xv[V];
#pragma unroll
                for (int v = 0; v < V; v += 8) {
                    const uint4 raw              = __ldg(reinterpret_cast<const uint4*>(xp + v));
                    const std::uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        xv[v + 2 * q]     = bf16_round(__uint_as_float(words[q] << 16) * inv * w[v + 2 * q]);
                        xv[v + 2 * q + 1] = bf16_round(__uint_as_float(words[q] & 0xffff0000u) * inv *
                                                       w[v + 2 * q + 1]);
                    }
                }
#pragma unroll
                for (int r = 0; r < RC; ++r) {
                    const std::uint32_t* word =
                        reinterpret_cast<const std::uint32_t*>(&packed[r][phase]);
                    float partial = 0.0F;
#pragma unroll
                    for (int i = 0; i < V; ++i) {
                        const auto code = static_cast<std::int8_t>(word[i >> 2] >> ((i & 3) * 8));
                        partial         = fmaf(static_cast<float>(code), xv[i], partial);
                    }
                    acc[t * RC + r] = fmaf(partial, scale[r][phase], acc[t * RC + r]);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < TM * RC; ++t) { acc[t] = warp_reduce_sum(acc[t]); }
        if (lane == 0) {
#pragma unroll
            for (int t = 0; t < TM * RC; ++t) { reduce_partials[warp][t] = acc[t]; }
        }
        __syncthreads();
        if (warp == 0) {
            for (int slot = lane; slot < TM * RC; slot += 32) {
                const int t = slot / RC;
                const int r = slot - t * RC;
                float total = 0.0F;
#pragma unroll
                for (int s = 0; s < kWarps; ++s) { total += reduce_partials[s][slot]; }
                if (t < tokens) {
                    // down (BF16) -> hidden = SiLU(down / S), BF16.
                    const float v = __bfloat162float(__float2bfloat16_rn(total)) * inv_streams;
                    hidden[static_cast<std::int64_t>(t) * kR + blockIdx.x * RC + r] =
                        __float2bfloat16_rn(v * sigmoidf_(v));
                }
            }
        }
        return;
    }

    // Inject mixer for one token: four BF16 rows over K = 8192 in the order of
    // bf16_few_rows_kernel (eight K warps, eight values per lane, two accumulator chains).
    constexpr int kInjV      = 8;
    constexpr int kInjPhases = kWidth / (kWarps * 32 * kInjV); // 4
    const int token          = only_token;
    float accumulators[kS][2] = {};
#pragma unroll
    for (int phase = 0; phase < kInjPhases; ++phase) {
        const int offset = (phase * kWarps + warp) * 32 * kInjV + lane * kInjV;
        const int g      = offset / kH;
        const float inv  = TM == 1 ? stat_inv[g] : __ldg(inv_in + token * kS + g);
        const uint4 raw  = __ldg(reinterpret_cast<const uint4*>(
            x + static_cast<std::int64_t>(token) * kWidth + offset));
        const uint4 wraw = __ldg(reinterpret_cast<const uint4*>(norm_weight + offset));
        const std::uint32_t xin[4] = {raw.x, raw.y, raw.z, raw.w};
        const std::uint32_t win[4] = {wraw.x, wraw.y, wraw.z, wraw.w};
        Bf16GemvPack<kInjV> x_values;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const __nv_bfloat16 lo = __float2bfloat16_rn(__uint_as_float(xin[q] << 16) * inv *
                                                         (1.0f + __uint_as_float(win[q] << 16)));
            const __nv_bfloat16 hi = __float2bfloat16_rn(__uint_as_float(xin[q] & 0xffff0000u) * inv *
                                                         (1.0f + __uint_as_float(win[q] & 0xffff0000u)));
            x_values.words[q] = static_cast<std::uint32_t>(__bfloat16_as_ushort(lo)) |
                                (static_cast<std::uint32_t>(__bfloat16_as_ushort(hi)) << 16);
        }
#pragma unroll
        for (int row = 0; row < kS; ++row) {
            const Bf16GemvPack<kInjV> w_values =
                load_bf16_pack<kInjV>(inject_weight + static_cast<std::int64_t>(row) * kWidth + offset);
            accumulate_bf16_packs(w_values, x_values, accumulators[row]);
        }
    }
    float totals[kS];
#pragma unroll
    for (int row = 0; row < kS; ++row) {
        float sum = 0.0F;
#pragma unroll
        for (int chain = 0; chain < 2; ++chain) { sum += accumulators[row][chain]; }
        totals[row] = warp_reduce_sum(sum);
    }
    if (lane == 0) {
#pragma unroll
        for (int row = 0; row < kS; ++row) { reduce_partials[warp][row] = totals[row]; }
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int row = 0; row < kS; ++row) {
            const float partial = lane < kWarps ? reduce_partials[lane][row] : 0.0F;
            const float total   = warp_reduce_sum(partial);
            if (lane == 0) {
                const float logit = __bfloat162float(__float2bfloat16_rn(total));
                inject[static_cast<std::int64_t>(token) * kS + row] =
                    2.0f * sigmoidf_(logit * inv_streams);
            }
        }
    }
}

// ---- Up and mix kernel -------------------------------------------------------------------------

// One warp per output column c: rows c + s * H (s = 0..3) of the Q8 up mixer share the hidden
// vector, and the mix needs exactly those four logits.
template <int TM>
__global__ __launch_bounds__(kThreads) void hyper_gr_up_mix_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ norm_weight,
    const float* __restrict__ inv_in, const __nv_bfloat16* __restrict__ hidden,
    const std::uint8_t* __restrict__ codes, const std::uint8_t* __restrict__ scales,
    __nv_bfloat16* __restrict__ out, std::int32_t tokens) {
    constexpr int V = 8; // one 256-code phase per row: 32 lanes x 8 codes
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int col   = static_cast<int>(blockIdx.x) * kWarps + warp;
    const int k0    = lane * V;

    uint2 packed[kS];
    float scale[kS];
    const unsigned long long once = l2_evict_first_policy(); // last use of the lines in the step
#pragma unroll
    for (int s = 0; s < kS; ++s) {
        const std::int64_t row = static_cast<std::int64_t>(s) * kH + col;
        packed[s] = load_vec_l2<uint2>(codes + row * kR + k0, once);
        const std::uint16_t bits =
            load_vec_l2<std::uint16_t>(scales + (row * (kR / 32) + (k0 >> 5)) * 2, once);
        scale[s] = __half2float(__ushort_as_half(bits));
    }

    // Lane (t, s) owns the term of stream s of token t: fetch its state element, norm weight and
    // statistic now so the loads overlap the projection arithmetic.
    const int lt = lane / kS;
    const int ls = lane - lt * kS;
    float state_value = 0.0f, norm_value = 0.0f, inv_value = 0.0f;
    if (lt < tokens) {
        state_value = __bfloat162float(x[static_cast<std::int64_t>(lt) * kWidth + ls * kH + col]);
        norm_value  = 1.0f + __bfloat162float(norm_weight[ls * kH + col]);
        inv_value   = __ldg(inv_in + lt * kS + ls);
    }

    float acc[kS][TM];
#pragma unroll
    for (int s = 0; s < kS; ++s) {
#pragma unroll
        for (int t = 0; t < TM; ++t) { acc[s][t] = 0.0F; }
    }
#pragma unroll
    for (int t = 0; t < TM; ++t) {
        const int column        = t < tokens ? t : 0;
        const __nv_bfloat16* hp = hidden + static_cast<std::int64_t>(column) * kR + k0;
        float xv[V];
        const uint4 raw              = __ldg(reinterpret_cast<const uint4*>(hp));
        const std::uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            xv[2 * q]     = __uint_as_float(words[q] << 16);
            xv[2 * q + 1] = __uint_as_float(words[q] & 0xffff0000u);
        }
#pragma unroll
        for (int s = 0; s < kS; ++s) {
            const std::uint32_t* word = reinterpret_cast<const std::uint32_t*>(&packed[s]);
            float partial             = 0.0F;
#pragma unroll
            for (int i = 0; i < V; ++i) {
                const auto code = static_cast<std::int8_t>(word[i >> 2] >> ((i & 3) * 8));
                partial         = fmaf(static_cast<float>(code), xv[i], partial);
            }
            acc[s][t] = fmaf(partial, scale[s], acc[s][t]);
        }
    }
#pragma unroll
    for (int s = 0; s < kS; ++s) {
#pragma unroll
        for (int t = 0; t < TM; ++t) { acc[s][t] = warp_reduce_sum(acc[s][t]); }
    }

    // Lane (t, s) owns the term of stream s of token t; lane 0 of a token's four lanes would be
    // enough, but the broadcast keeps every lane on the same instruction stream. Terms are then
    // folded in stream order, as hyper_connection_mix_kernel does.
    float mine = 0.0F; // this lane's logit after the BF16 rounding of the up projection
#pragma unroll
    for (int s = 0; s < kS; ++s) {
#pragma unroll
        for (int t = 0; t < TM; ++t) {
            const float total = __shfl_sync(kFullWarpMask, acc[s][t], 0);
            if (lane == t * kS + s) { mine = bf16_round(total); }
        }
    }
    float sig  = 0.0F;
    float norm = 0.0F;
    if (lt < tokens) {
        sig  = sigmoidf_(mine);
        norm = bf16_round(state_value * inv_value * norm_value);
    }
    float total_mix = 0.0f;
#pragma unroll
    for (int s = 0; s < kS; ++s) {
        const float sg = __shfl_sync(kFullWarpMask, sig, (lane & ~(kS - 1)) | s);
        const float nm = __shfl_sync(kFullWarpMask, norm, (lane & ~(kS - 1)) | s);
        total_mix += sg * nm;
    }
    if (lt < tokens && ls == 0 && lt < TM) {
        out[static_cast<std::int64_t>(lt) * kH + col] =
            __float2bfloat16_rn(total_mix * (1.0f / static_cast<float>(kS)));
    }
}

template <int TM, int RC = 1>
void launch_tm(const GatedResidualArgs& a, cudaStream_t stream) {
    const std::int32_t tokens = a.x.ne[1];
    if (TM != 1) {
        hyper_gr_stats_kernel<<<static_cast<unsigned>(tokens), kS * 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(a.x.data), static_cast<float*>(a.inv.data), a.eps);
        CUDA_CHECK(cudaGetLastError());
    }
    // 257+ CTAs of 256 threads must all be resident at once (launch bounds: three per SM, 128 SMs),
    // or the inject block waits for a second wave behind the whole down projection.
    const unsigned down_blocks =
        kR / RC + (a.inject_weight != nullptr ? static_cast<unsigned>(tokens) : 0u);
    hyper_gr_down_kernel<TM, RC><<<down_blocks, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(a.x.data),
        static_cast<const __nv_bfloat16*>(a.norm_weight.data),
        static_cast<const std::uint8_t*>(a.down->qdata),
        static_cast<const std::uint8_t*>(a.down->scales),
        a.inject_weight != nullptr ? static_cast<const __nv_bfloat16*>(a.inject_weight->qdata) : nullptr,
        static_cast<__nv_bfloat16*>(a.hidden.data), static_cast<float*>(a.inject.data),
        static_cast<const float*>(a.inv.data), tokens, static_cast<float*>(a.inv.data), a.eps);
    CUDA_CHECK(cudaGetLastError());
    hyper_gr_up_mix_kernel<TM><<<kH / kWarps, kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(a.x.data),
        static_cast<const __nv_bfloat16*>(a.norm_weight.data),
        static_cast<const float*>(a.inv.data), static_cast<const __nv_bfloat16*>(a.hidden.data),
        static_cast<const std::uint8_t*>(a.up->qdata),
        static_cast<const std::uint8_t*>(a.up->scales), static_cast<__nv_bfloat16*>(a.mixed.data),
        tokens);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void hyper_gated_residual_launch(const GatedResidualArgs& args, cudaStream_t stream) {
    const std::int32_t tokens = args.x.ne[1];
    if (tokens <= 1) {
        // One column: two rows a CTA, 128 CTAs. The rows share the loads of the normalized input
        // and each keeps its own summation order (measured against one and four rows a CTA).
        launch_tm<1, 2>(args, stream);
    } else if (tokens <= 2) {
        launch_tm<2>(args, stream);
    } else if (tokens <= 4) {
        launch_tm<4>(args, stream);
    } else if (tokens <= kGatedResidualMaxTokens) {
        launch_tm<8>(args, stream);
    } else {
        throw std::invalid_argument("hyper_gated_residual: T exceeds the fused column capacity");
    }
}

} // namespace ninfer::ops::detail
