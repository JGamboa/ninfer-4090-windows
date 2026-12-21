// ninfer::ops - geometry-generic DFlash2 drafter Ops (public validation and kernels).
#include "ninfer/ops/dflash2_dense.h"

#include "core/device.h" // CUDA_CHECK

#include <cuda_bf16.h>
#include <mma.h>

#include <climits>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

using nvcuda::wmma::accumulator;
using nvcuda::wmma::col_major;
using nvcuda::wmma::fill_fragment;
using nvcuda::wmma::fragment;
using nvcuda::wmma::load_matrix_sync;
using nvcuda::wmma::matrix_a;
using nvcuda::wmma::matrix_b;
using nvcuda::wmma::mem_col_major;
using nvcuda::wmma::mma_sync;
using nvcuda::wmma::row_major;
using nvcuda::wmma::store_matrix_sync;

void require(bool ok, const char* op, const char* what) {
    if (!ok) { throw std::invalid_argument(std::string(op) + ": " + what); }
}

bool aligned(const void* p, std::uintptr_t a) {
    return p != nullptr && (reinterpret_cast<std::uintptr_t>(p) & (a - 1)) == 0;
}

bool overlaps(const Tensor& a, const Tensor& b) {
    const auto ab = reinterpret_cast<std::uintptr_t>(a.data), bb = reinterpret_cast<std::uintptr_t>(b.data);
    return ab < bb + b.bytes() && bb < ab + a.bytes();
}

// ---- linear_bf16_dense ---------------------------------------------------------------------

// Block: 4 warps, one 16-row x 16-column output tile; warp w owns k-steps w, w+4, ... and the four
// partial tiles are reduced through shared memory.
__global__ void __launch_bounds__(128)
    linear_bf16_dense_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                             __nv_bfloat16* __restrict__ out, int k, int t, int n) {
    __shared__ __align__(32) __nv_bfloat16 stage[4][256];
    __shared__ __align__(32) float partial[4][256];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = blockIdx.x * 16, col0 = blockIdx.y * 16;
    fragment<accumulator, 16, 16, 16, float> c;
    fill_fragment(c, 0.0f);
    const __nv_bfloat16* wrow = w + static_cast<std::int64_t>(row0) * k;
    for (int step = warp; step < k / 16; step += 4) {
        fragment<matrix_a, 16, 16, 16, __nv_bfloat16, row_major> a;
        fragment<matrix_b, 16, 16, 16, __nv_bfloat16, col_major> b;
        load_matrix_sync(a, wrow + step * 16, k);
        const int col = lane >> 1, half = (lane & 1) * 8;
        uint4 v       = make_uint4(0, 0, 0, 0);
        if (col0 + col < t) {
            v = *reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(col0 + col) * k +
                                                step * 16 + half);
        }
        *reinterpret_cast<uint4*>(&stage[warp][col * 16 + half]) = v;
        __syncwarp();
        load_matrix_sync(b, stage[warp], 16);
        mma_sync(c, a, b, c);
        __syncwarp();
    }
    store_matrix_sync(partial[warp], c, 16, mem_col_major);
    __syncthreads();
    for (int i = threadIdx.x; i < 256; i += 128) {
        const int r = i & 15, cc = i >> 4;
        if (col0 + cc < t) {
            const float sum = partial[0][i] + partial[1][i] + partial[2][i] + partial[3][i];
            out[static_cast<std::int64_t>(col0 + cc) * n + row0 + r] = __float2bfloat16_rn(sum);
        }
    }
}

// ---- dynamic grouped convolution -----------------------------------------------------------

__device__ __forceinline__ float bf(const __nv_bfloat16* p, std::int64_t i) {
    return __bfloat162float(p[i]);
}

// side 0: prepared = conv(x). Row convention of delta: (side*2+tap)*G+group.
template <bool kOutputSide>
__global__ void dynamic_conv_kernel(const __nv_bfloat16* __restrict__ x,
                                    const __nv_bfloat16* __restrict__ base,
                                    const __nv_bfloat16* __restrict__ delta,
                                    __nv_bfloat16* __restrict__ out, int h_size, int width,
                                    std::int64_t total) {
    const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) { return; }
    const int h         = static_cast<int>(idx % h_size);
    const std::int64_t column = idx / h_size; // b*W + i
    const int i         = static_cast<int>(column % width);
    const int groups    = h_size / 16;
    const int g         = h / 16;
    constexpr int side  = kOutputSide ? 1 : 0;
    const std::int64_t rows = 4 * groups;
    const float c0 = bf(base, h + static_cast<std::int64_t>(h_size) * (0 + 2 * side)) +
                     bf(delta, column * rows + (side * 2 + 0) * groups + g);
    float acc = c0 * bf(x, idx);
    if (i > 0) {
        const float c1 = bf(base, h + static_cast<std::int64_t>(h_size) * (1 + 2 * side)) +
                         bf(delta, column * rows + (side * 2 + 1) * groups + g);
        acc = fmaf(c1, bf(x, idx - h_size), acc);
    }
    if constexpr (kOutputSide) { acc += __bfloat162float(out[idx]); }
    out[idx] = __float2bfloat16_rn(acc);
}

void check_conv(const char* op, const Tensor& x, const Tensor& base, const Tensor& delta,
                const Tensor& out) {
    require(x.dtype == DType::BF16 && base.dtype == DType::BF16 && delta.dtype == DType::BF16 &&
                out.dtype == DType::BF16,
            op, "all tensors must be BF16");
    const int h = x.ne[0], w = x.ne[1], b = x.ne[2];
    require(h > 0 && h % 16 == 0 && w >= 1 && b >= 1 && x.ne[3] == 1, op,
            "x must be [H,W,B] with H % 16 == 0");
    require(out.ne[0] == h && out.ne[1] == w && out.ne[2] == b && out.ne[3] == 1, op,
            "output shape must match x");
    require(base.ne[0] == h && base.ne[1] == 2 && base.ne[2] == 2 && base.ne[3] == 1, op,
            "base_kernel must be [H,2,2]");
    require(delta.ne[0] == 4 * (h / 16) && delta.ne[1] == w && delta.ne[2] == b && delta.ne[3] == 1,
            op, "delta must be [4*H/16,W,B]");
    for (const Tensor* t : {&x, &base, &delta, &out}) {
        require(t->is_contiguous() && aligned(t->data, 16), op,
                "tensors must be contiguous and 16-byte aligned");
    }
    require(static_cast<std::int64_t>(h) * w * b <= INT_MAX, op, "tensor too large");
}

// ---- topk16_logits -------------------------------------------------------------------------

constexpr int kTopkThreads = 256;
constexpr int kTop         = 16;
constexpr int kTopkBatch   = 4; // 16-byte loads in flight per thread

struct Candidate {
    float score;
    int id;
};

__device__ __forceinline__ bool better(float s0, int i0, float s1, int i1) {
    return s0 > s1 || (s0 == s1 && i0 < i1);
}

__global__ void __launch_bounds__(kTopkThreads)
    topk16_kernel(const __nv_bfloat16* __restrict__ logits, int rows, int valid,
                  int* __restrict__ ids, float* __restrict__ scores) {
    __shared__ float list_score[kTopkThreads][kTop];
    __shared__ int list_id[kTopkThreads][kTop];
    __shared__ float warp_score[kTopkThreads / 32];
    __shared__ int warp_id[kTopkThreads / 32];
    __shared__ int warp_owner[kTopkThreads / 32];
    __shared__ int winner;
    __shared__ float group_floor[kTopkThreads / 16];
    const __nv_bfloat16* column = logits + static_cast<std::int64_t>(blockIdx.x) * rows;

    float s[kTop];
    int id[kTop];
#pragma unroll
    for (int p = 0; p < kTop; ++p) {
        s[p]  = -INFINITY;
        id[p] = INT_MAX;
    }
    const auto bits_at = [&](int i) {
        return static_cast<std::uint32_t>(*reinterpret_cast<const std::uint16_t*>(column + i));
    };
    // The column is read as 16-byte vectors (8 logits) with kTopkBatch of them in
    // flight per thread: thread t owns vectors t, t + 256, ...; the unaligned lead goes to thread
    // 0 before its vectors and the tail to the thread that would own the next vector, so every
    // thread visits its ids in ascending order.
    const int lead = min(
        valid, static_cast<int>(((16u - (reinterpret_cast<std::uintptr_t>(column) & 15u)) & 15u) >> 1));
    const int vectors = (valid - lead) >> 3;
    const auto scan   = [&](bool sample, auto&& visit) {
        if (threadIdx.x == 0 && !sample) {
            for (int i = 0; i < lead; ++i) { visit(__uint_as_float(bits_at(i) << 16), i); }
        }
        for (int j = threadIdx.x; j < vectors; j += kTopkBatch * kTopkThreads) {
            uint4 raw[kTopkBatch];
#pragma unroll
            for (int u = 0; u < kTopkBatch; ++u) {
                const int ju = min(j + u * kTopkThreads, vectors - 1);
                raw[u]       = *reinterpret_cast<const uint4*>(column + lead + 8 * ju);
            }
#pragma unroll
            for (int u = 0; u < kTopkBatch; ++u) {
                const int ju = j + u * kTopkThreads;
                if (ju >= vectors) { break; }
                const std::uint32_t words[4] = {raw[u].x, raw[u].y, raw[u].z, raw[u].w};
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    visit(__uint_as_float(((words[e >> 1] >> (16 * (e & 1))) & 0xffffu) << 16),
                          lead + 8 * ju + e);
                }
            }
            if (sample) { break; }
        }
        if (threadIdx.x == vectors % kTopkThreads && !sample) {
            for (int i = lead + 8 * vectors; i < valid; ++i) {
                visit(__uint_as_float(bits_at(i) << 16), i);
            }
        }
    };

    // A lower bound of the 16th largest logit from the first kTopkBatch vectors of every thread
    // (about 4 % of a Muse column): the maxima of the 16 half-warps are 16 different elements, so
    // at least 16 elements are >= the smallest of them (-inf when a half-warp saw nothing, which
    // admits everything).
    float group_max = -INFINITY;
    scan(true, [&](float v, int) { group_max = fmaxf(group_max, v); });
#pragma unroll
    for (int offset = 8; offset >= 1; offset >>= 1) {
        group_max = fmaxf(group_max, __shfl_xor_sync(0xffffffffu, group_max, offset));
    }
    if ((threadIdx.x & 15) == 0) { group_floor[threadIdx.x >> 4] = group_max; }
    __syncthreads();
    float floor_value = group_floor[0];
#pragma unroll
    for (int i = 1; i < kTopkThreads / 16; ++i) { floor_value = fminf(floor_value, group_floor[i]); }

    // The pass over the column: only the elements at or above the bound (under 1 % of a column of
    // distinct values) enter the per-thread sorted lists. Ids ascend per thread, so a tie never
    // displaces an earlier id.
    scan(false, [&](float v, int i) {
        if (v >= floor_value && v > s[kTop - 1]) {
#pragma unroll
            for (int p = kTop - 1; p >= 1; --p) {
                if (v > s[p - 1]) {
                    s[p]  = s[p - 1];
                    id[p] = id[p - 1];
                } else if (v > s[p]) {
                    s[p]  = v;
                    id[p] = i;
                }
            }
            if (v > s[0]) {
                s[0]  = v;
                id[0] = i;
            }
        }
    });
#pragma unroll
    for (int p = 0; p < kTop; ++p) {
        list_score[threadIdx.x][p] = s[p];
        list_id[threadIdx.x][p]    = id[p];
    }
    __syncthreads();

    int head = 0;
    for (int round = 0; round < kTop; ++round) {
        float best_score = head < kTop ? list_score[threadIdx.x][head] : -INFINITY;
        int best_id      = head < kTop ? list_id[threadIdx.x][head] : INT_MAX;
        int owner        = threadIdx.x;
#pragma unroll
        for (int offset = 16; offset >= 1; offset >>= 1) {
            const float os = __shfl_down_sync(0xffffffffu, best_score, offset);
            const int oi   = __shfl_down_sync(0xffffffffu, best_id, offset);
            const int oo   = __shfl_down_sync(0xffffffffu, owner, offset);
            if (better(os, oi, best_score, best_id)) {
                best_score = os;
                best_id    = oi;
                owner      = oo;
            }
        }
        if ((threadIdx.x & 31) == 0) {
            warp_score[threadIdx.x >> 5] = best_score;
            warp_id[threadIdx.x >> 5]    = best_id;
            warp_owner[threadIdx.x >> 5] = owner;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int w = 0;
            for (int i = 1; i < kTopkThreads / 32; ++i) {
                if (better(warp_score[i], warp_id[i], warp_score[w], warp_id[w])) { w = i; }
            }
            ids[blockIdx.x * kTop + round]    = warp_id[w];
            scores[blockIdx.x * kTop + round] = warp_score[w];
            winner                            = warp_owner[w];
        }
        __syncthreads();
        if (threadIdx.x == winner) { ++head; }
    }
}

} // namespace

void linear_bf16_dense(const Tensor& x, const Tensor& w, Tensor& out, cudaStream_t stream) {
    constexpr const char* op = "linear_bf16_dense";
    require(x.dtype == DType::BF16 && w.dtype == DType::BF16 && out.dtype == DType::BF16, op,
            "x, w and out must be BF16");
    const int k = x.ne[0], t = x.ne[1], n = w.ne[1];
    require(k > 0 && k % 16 == 0 && n > 0 && n % 16 == 0 && t >= 1, op,
            "K and N must be multiples of 16 and T positive");
    require(x.ne[2] == 1 && x.ne[3] == 1 && w.ne[0] == k && w.ne[2] == 1 && w.ne[3] == 1 &&
                out.ne[0] == n && out.ne[1] == t && out.ne[2] == 1 && out.ne[3] == 1,
            op, "shapes must be x[K,T], w[K,N], out[N,T]");
    require(x.is_contiguous() && w.is_contiguous() && out.is_contiguous(), op,
            "tensors must be contiguous");
    require(aligned(x.data, 16) && aligned(w.data, 32) && aligned(out.data, 16), op,
            "x/out must be 16-byte and w 32-byte aligned");
    require(!overlaps(out, x) && !overlaps(out, w), op, "out overlaps an input");
    require((t + 15) / 16 <= 65535, op, "T too large");
    const dim3 grid(n / 16, (t + 15) / 16);
    linear_bf16_dense_kernel<<<grid, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const __nv_bfloat16*>(w.data),
        static_cast<__nv_bfloat16*>(out.data), k, t, n);
    CUDA_CHECK(cudaGetLastError());
}

void dynamic_conv_input(const Tensor& x, const Tensor& base_kernel, const Tensor& delta,
                        Tensor& prepared, cudaStream_t stream) {
    check_conv("dynamic_conv_input", x, base_kernel, delta, prepared);
    require(!overlaps(prepared, x) && !overlaps(prepared, base_kernel) && !overlaps(prepared, delta),
            "dynamic_conv_input", "prepared overlaps an input");
    const std::int64_t total = static_cast<std::int64_t>(x.ne[0]) * x.ne[1] * x.ne[2];
    dynamic_conv_kernel<false><<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const __nv_bfloat16*>(base_kernel.data),
        static_cast<const __nv_bfloat16*>(delta.data), static_cast<__nv_bfloat16*>(prepared.data),
        x.ne[0], x.ne[1], total);
    CUDA_CHECK(cudaGetLastError());
}

void dynamic_conv_output_add(const Tensor& z, const Tensor& base_kernel, const Tensor& delta,
                             Tensor& residual, cudaStream_t stream) {
    check_conv("dynamic_conv_output_add", z, base_kernel, delta, residual);
    require(!overlaps(residual, z) && !overlaps(residual, base_kernel) && !overlaps(residual, delta),
            "dynamic_conv_output_add", "residual overlaps an input");
    const std::int64_t total = static_cast<std::int64_t>(z.ne[0]) * z.ne[1] * z.ne[2];
    dynamic_conv_kernel<true><<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(z.data), static_cast<const __nv_bfloat16*>(base_kernel.data),
        static_cast<const __nv_bfloat16*>(delta.data), static_cast<__nv_bfloat16*>(residual.data),
        z.ne[0], z.ne[1], total);
    CUDA_CHECK(cudaGetLastError());
}

void topk16_logits(const Tensor& logits, std::int32_t valid_rows, Tensor& candidate_ids,
                   Tensor& candidate_scores, cudaStream_t stream) {
    constexpr const char* op = "topk16_logits";
    require(logits.dtype == DType::BF16 && candidate_ids.dtype == DType::I32 &&
                candidate_scores.dtype == DType::FP32,
            op, "dtypes must be BF16 logits, I32 ids, FP32 scores");
    const int rows = logits.ne[0], u = logits.ne[1];
    require(logits.ne[2] == 1 && logits.ne[3] == 1 && u >= 1 && valid_rows >= kTop &&
                valid_rows <= rows,
            op, "logits must be [V,U] with 16 <= valid_rows <= V");
    require(candidate_ids.ne[0] == kTop && candidate_ids.ne[1] == u && candidate_ids.ne[2] == 1 &&
                candidate_scores.ne[0] == kTop && candidate_scores.ne[1] == u &&
                candidate_scores.ne[2] == 1,
            op, "outputs must be [16,U]");
    require(logits.is_contiguous() && candidate_ids.is_contiguous() &&
                candidate_scores.is_contiguous() && aligned(logits.data, 4) &&
                aligned(candidate_ids.data, 4) && aligned(candidate_scores.data, 4),
            op, "tensors must be contiguous and aligned");
    require(!overlaps(candidate_ids, logits) && !overlaps(candidate_scores, logits) &&
                !overlaps(candidate_ids, candidate_scores),
            op, "outputs overlap");
    topk16_kernel<<<u, kTopkThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(logits.data), rows, valid_rows,
        static_cast<int*>(candidate_ids.data), static_cast<float*>(candidate_scores.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
