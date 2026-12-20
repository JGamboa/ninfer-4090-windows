#pragma once

#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

/**
 * Attention block Ops for the Muse Glimmer dense profile: D=128, Hq=32, Hkv=2 (group 16),
 * weightless per-head QK RMSNorm, sliding-window (ring KV) or global NoPE (paged KV, BF16 or
 * INT4-G32) causal attention, sigmoid output gate. See docs/maintainer/muse-attention.md.
 */

inline constexpr std::int32_t kMuseHeadDim      = 128;
inline constexpr std::int32_t kMuseQueryHeads   = 32;
inline constexpr std::int32_t kMuseKvHeads      = 2;
inline constexpr std::int32_t kMusePageTokens   = 64;
inline constexpr std::int32_t kMuseInt4Group    = 32;
inline constexpr std::int32_t kMuseMaxPositions = 1 << 24;

enum class MuseKvStorage : std::uint8_t {
    SlidingRingBF16, // BF16 K and V in a per-lane ring, slot = position mod ring_capacity
    PagedBF16,       // BF16 K and V in 64-token pages, head-major plane order
    PagedInt4G32,    // asymmetric INT4, one (scale, offset) FP16 pair per 32 dims per token-head
};

/**
 * Non-owning view of one layer's KV storage. All tensors are contiguous.
 *
 *  SlidingRingBF16: k, v BF16 [128, R, 2, lanes]; element (d,slot,h,lane). R=ring_capacity.
 *  PagedBF16:       k, v BF16 [128, 64, N, 2]; element (d,offset,page,h) (head-major plane
 *                   order [X,P,N,H] of docs/maintainer/paged-kv-cache.md).
 *  PagedInt4G32:    k, v U8 [64, 64, N, 2] code planes (byte c holds dim 2c in the low nibble
 *                   and dim 2c+1 in the high nibble) and k_meta, v_meta FP16 [8, 64, N, 2]
 *                   (entries 2g and 2g+1 are scale and offset of dim group g, g=0..3).
 *  Paged storages: block_tables I32 [Nlogical, rows] maps logical block (position/64) to the
 *                   page group, exactly as PagedKVBatchLayerView.
 */
struct MuseKvCacheView {
    MuseKvStorage storage = MuseKvStorage::SlidingRingBF16;
    Tensor k;
    Tensor v;
    Tensor k_meta;
    Tensor v_meta;
    Tensor block_tables;
    std::uint32_t ring_capacity = 0;
};

struct MuseQkPrepareParams {
    float q_scale    = 3.87F;
    float eps        = 1.0e-5F;
    float rope_theta = 500000.0F;
    bool rope        = true; // false: NoPE layer
    // Optional I32 [B]: column t of row b writes its K/V to the cache only when t < valid_columns[b]
    // (q is normalized for every column). A speculative verify block whose tail is not live reuses
    // the last live position for its tail columns; without this mask those columns would overwrite
    // the K/V of the live column that shares the position.
    const Tensor* valid_columns = nullptr;
};

/**
 * Op: muse_qk_prepare - weightless QK RMSNorm, query scale, optional RoPE, KV-cache write.
 *
 * Math / indexing:
 *   q is BF16 [128,32,T,B], k and v are BF16 [128,2,T,B], positions I32 [T,B] (sequential
 *   nonnegative per row), rows I32 [B] (ring lane / block-table row of row b).
 *   For each head vector x of q or k:
 *     n[d]  = x[d] / sqrt(mean_d(x^2) + eps)                       (FP32 math, no weight)
 *     n[d] *= q_scale                                              (q only)
 *     RoPE (rope=true): angle(i)=position*theta^(-2i/128), i<64;
 *       out[i]=n[i]cos-n[i+64]sin, out[i+64]=n[i+64]cos+n[i]sin    (rotate_half layout)
 *     q'  = BF16_RNE(out)                                          (written in place over q)
 *     k'  = BF16_RNE(out)
 *   Cache write for token (t,b) at position p, kv head h: K from k', V from the BF16 input v.
 *     ring:       slot p mod R, BF16 bit-for-bit.
 *     paged BF16: page block_tables[p/64,row], offset p%64, BF16 bit-for-bit.
 *     paged INT4: per 32-dim group of the BF16 vector x (lo=min,hi=max, FP32):
 *       span=(hi-lo>0)?hi-lo:|hi|; scale=FP16_RNE(max(span/15,2^-24)); s=FP32(scale);
 *       offset=FP16_RNE(lo/s); o=FP32(offset); code=clamp(RNE(x/s-o),0,15).
 *       Decode is (code+o)*s.
 *
 * Numeric: the angle is evaluated in FP64. Norm, scale and RoPE form one operation with no
 * observable BF16 intermediate; k' and v are the quantizer inputs.
 * Effects: q completely overwritten; k, v, positions, rows unchanged; the addressed cache rows
 * (all planes) are completely overwritten; nothing else is written. Inputs and cache must not
 * overlap. With params.valid_columns, cache rows of columns t >= valid_columns[b] are not written
 * (the other cache rows and all outputs are unaffected). For ring storage the caller guarantees T <= R - window + 1 for the attention window
 * that will read the ring, so that no key still needed by a column of this call is overwritten.
 * Workspace: none.
 */
void muse_qk_prepare(const Tensor& positions, const Tensor& rows, Tensor& q, const Tensor& k,
                     const Tensor& v, const MuseQkPrepareParams& params,
                     const MuseKvCacheView& cache, cudaStream_t stream);

/**
 * Host launch/workspace promise: every live column has position+1 <= max_keys.
 */
struct MuseAttentionEnvelope {
    std::uint32_t max_keys = 0;
};

/**
 * Op: muse_attention - causal (sliding-window or global) grouped-query attention with a
 * sigmoid output gate, reading an already populated KV cache.
 *
 * Math / indexing:
 *   q BF16 [128,32,T,B] (already normalized/scaled/rotated), gate BF16 [128,32,T,B],
 *   positions I32 [T,B], rows I32 [B], window = 0 (global) or W>0 (sliding).
 *   Query head h reads KV head h/16. Key at position j is visible to the query at position p
 *   iff j<=p and (window==0 or p-j<window)   (window includes the query itself).
 *     score[j]   = scale * dot(q, K[j]); P = stable softmax over the visible set
 *     out[:,h,t] = BF16( (sum_j P[j] V[j]) * sigmoid(gate[:,h,t]) )
 *   K and V are the decoded cache values (ring/BF16 exact, INT4 (code+offset)*scale).
 *   The query's own key must already be in the cache (muse_qk_prepare runs first).
 * Supported domain: T>=1 and B>=1 (columns are tiled by up to 8); sliding
 *   requires SlidingRingBF16 with ring_capacity >= window+T-1 and window<=ring_capacity;
 *   global requires a paged storage and window==0.
 * Numeric: FP32 accumulation and online softmax; INT4 K/V dequantized in registers/shared
 *   memory; out rounded once to BF16.
 * Effects: out completely overwritten; everything else unchanged.
 * Workspace: split-KV partials, see muse_attention_workspace_capacity_bytes.
 * Execution: the caller guarantees max(position)+1 <= envelope.max_keys.
 */
void muse_attention(const Tensor& q, const Tensor& gate, const Tensor& positions,
                    const Tensor& rows, const MuseKvCacheView& cache, std::uint32_t window,
                    float scale, MuseAttentionEnvelope envelope, WorkspaceArena& workspace,
                    Tensor& out, cudaStream_t stream);

/** Capacity for every T in [min_tokens,max_tokens] at the exact batch size and envelope. */
[[nodiscard]] std::size_t muse_attention_workspace_capacity_bytes(std::uint32_t window,
                                                                  MuseAttentionEnvelope envelope,
                                                                  std::int32_t min_tokens,
                                                                  std::int32_t max_tokens,
                                                                  std::int32_t batch_size);

} // namespace ninfer::ops
