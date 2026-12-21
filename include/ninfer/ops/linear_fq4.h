#pragma once

#include "core/arena.h"
#include "core/weight.h"
#include "core/tensor.h"
#include "ninfer/ops/rmsnorm.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer::ops {

/**
 * @brief Persistent fractional-Q4 (group 256, FP16 scale, FP16 fractional zero point) weight.
 *
 * Logical matrix `W[N,K]`, `K % 256 == 0`, `N % 16 == 0`. With `G = K / 256` and group
 * `g = k / 256`:
 *
 * @f[
 *   W_{n,k} = (q_{n,k} + \mathrm{offset}_{n,g}) \cdot \mathrm{scale}_{n,g},\quad q \in [0,15].
 * @f]
 *
 * Stored planes (both dense, row-major, row `n` fastest in `k`/`g`; no padding):
 *  - `codes`: uint8 `[N, K/2]`. Byte `j` of row `n` holds `q[n,2j]` in its low nibble and
 *    `q[n,2j+1]` in its high nibble (the packing of the Meta checkpoint).
 *  - `scale_offset`: uint32 `[N, G]`. Element `(n,g)` has the IEEE binary16 bits of `scale` in
 *    bits 15:0 and of `offset` in bits 31:16.
 * Both pointers must be 16-byte aligned. Neither plane is padded or repacked at run time.
 */
struct Fq4Weight {
    const void* codes        = nullptr;
    const void* scale_offset = nullptr;
    std::int32_t n           = 0;
    std::int32_t k           = 0;
};

/**
 * @brief Dynamic per-token symmetric INT8 activation matrix produced by quantize_activation_int8().
 *
 *  - `q`: I8 `[K,T]` (dimension 0 fastest). Token `t` occupies `K` contiguous bytes. Within every
 *    aligned run of 8 consecutive logical elements `e0..e7` the bytes are stored in the order
 *    `e0,e2,e4,e6,e1,e3,e5,e7`. This order is part of the representation and is consumed by
 *    linear_fq4().
 *  - `scale`: FP16 `[T]`, the per-token scale.
 *  - `group_sum`: I32 `[K/256, T]`, the exact integer sum of the 256 quantized values of each
 *    group.
 * All three tensors must be contiguous and 16-byte aligned.
 */
struct Int8Activation {
    Tensor q;
    Tensor scale;
    Tensor group_sum;
};

/** Caller-owned bytes needed by int8_activation_alloc() / linear_fq4 for `K` and `T`. */
[[nodiscard]] std::size_t int8_activation_bytes(std::int32_t k, std::int32_t tokens);

/**
 * Suballocates (256-byte aligned) the three tensors of an Int8Activation from `workspace`; the
 * layout is exactly the one documented on Int8Activation.
 */
[[nodiscard]] Int8Activation int8_activation_alloc(WorkspaceArena& workspace, std::int32_t k,
                                                   std::int32_t tokens);

/**
 * Op: dynamic per-token symmetric INT8 activation quantization.
 *
 * Math: for token `t` with BF16 input `x[:,t]`, `amax = max_k |x[k,t]|`,
 *   `scale_t = fp16(max(amax / 127, 2^-24))` (float division, then round-to-nearest-even to
 *   binary16), `q[k,t] = clamp(rtne(x[k,t] / float(scale_t)), -127, 127)` using IEEE float
 *   division, and `group_sum[g,t] = sum_{k in group g} q[k,t]`.
 *
 * Domain: `x` contiguous BF16 `[K,T]`, `K % 256 == 0`, `T >= 1`, 16-byte aligned, finite values
 * (NaN/Inf inputs give unspecified output). `act` tensors must have the shapes and dtypes
 * documented on Int8Activation. The result is bit exact with the formula above.
 */
void quantize_activation_int8(const Tensor& x, const Int8Activation& act, cudaStream_t stream);

/** Largest `K` accepted by the fused producer + quantize Ops below. */
inline constexpr std::int32_t kFusedQuantizeMaxK = 24576;

/**
 * Op: RMSNorm followed by dynamic per-token symmetric INT8 activation quantization.
 *
 * Math: for token `t`, with rmsnorm() semantics over `K` (`norm.weight` BF16 `[K]`, `norm.eps`,
 *   `norm.unit_offset`),
 *     n[k,t] = BF16(x[k,t] * inv_t * gain[k]),  inv_t = 1 / sqrt(mean_k x[k,t]^2 + eps),
 *   and `act = quantize_activation_int8(n)`.
 *
 * Numeric: `n` is not materialized. Its evaluation is private FP32 arithmetic rounded once to
 *   BF16 (the rmsnorm() output criterion); the quantization of that BF16 value is exact with the
 *   quantize_activation_int8() formula, including the scale and the group sums.
 *
 * Domain: `x` contiguous 16-byte-aligned BF16 `[K,T]`, `K % 256 == 0`, `K <= kFusedQuantizeMaxK`,
 *   `T >= 1`; `norm.weight` contiguous 16-byte-aligned BF16 `[K]`; `norm.eps` positive and finite;
 *   `act` as documented on Int8Activation, not overlapping the inputs. No workspace.
 */
void rmsnorm_quantize_activation_int8(const Tensor& x, const RmsNormPrologue& norm,
                                      const Int8Activation& act, cudaStream_t stream);

/**
 * Op: RMSNorm residual update.
 *
 * Math: for token `t`, with rmsnorm() semantics of `norm` over `K`,
 *     ideal[k,t] = x[k,t] + y[k,t] * inv_t * gain[k],  inv_t = 1 / sqrt(mean_k y[k,t]^2 + eps).
 *
 * Numeric: private FP32 arithmetic; the normalized rows are not materialized and the updated `x`
 *   is rounded once to BF16.
 *
 * Domain: `y` and `x` contiguous 16-byte-aligned BF16 `[K,T]`, `K % 256 == 0`,
 *   `K <= kFusedQuantizeMaxK`, `T >= 1`, not overlapping; `norm.weight` contiguous
 *   16-byte-aligned BF16 `[K]`; `norm.eps` positive and finite.
 *
 * Effects: updates all of `x` in place; `y` is unchanged. No workspace.
 */
void rmsnorm_residual_add(const Tensor& y, const RmsNormPrologue& norm, Tensor& x,
                          cudaStream_t stream);

/**
 * Op: RMSNorm residual update followed by RMSNorm + INT8 activation quantization of the result.
 *
 * Math: `rmsnorm_residual_add(y, post, x)` and then
 *   `rmsnorm_quantize_activation_int8(x, pre, act)` on the updated BF16 `x`; both contracts
 *   apply unchanged (the second reads exactly the BF16 values the first stored).
 *
 * Domain / effects: the union of the two Ops; `act` overlaps neither `y` nor `x`. No workspace.
 */
void rmsnorm_residual_add_quantize_activation_int8(const Tensor& y, const RmsNormPrologue& post,
                                                   Tensor& x, const RmsNormPrologue& pre,
                                                   const Int8Activation& act,
                                                   cudaStream_t stream);

/**
 * Op: SwiGLU activation followed by dynamic per-token symmetric INT8 activation quantization.
 *
 * Math: with silu_mul() semantics,
 *     h[k,t] = BF16((gate[k,t] / (1 + exp(-gate[k,t]))) * up[k,t]),
 *   and `act = quantize_activation_int8(h)`.
 *
 * Numeric: `h` is not materialized. Its evaluation is private FP32 arithmetic rounded once to
 *   BF16 (the silu_mul() output criterion); the quantization of that BF16 value is exact with the
 *   quantize_activation_int8() formula, including the scale and the group sums.
 *
 * Domain: `gate` and `up` BF16 `[K,T]`, `K % 256 == 0`, `K <= kFusedQuantizeMaxK`, `T >= 1`, each
 *   token column dense and 16-byte aligned (dimension 0 has stride 2 bytes; dimension 1 may have
 *   any stride that is a multiple of 16 bytes, so two row ranges of one `[2K,T]` tensor are
 *   valid); finite values. `act` as documented on Int8Activation, not overlapping the inputs. No
 *   workspace.
 */
void silu_mul_quantize_activation_int8(const Tensor& gate, const Tensor& up,
                                       const Int8Activation& act, cudaStream_t stream);

/**
 * Op: fractional-Q4 weight x INT8 activation linear projection (bias free).
 *
 * Math: for `out[n,t]`,
 * @f[
 *   \mathrm{out}_{n,t} \approx \mathrm{BF16}\Big(\mathrm{scale}^{a}_t \sum_{g}
 *     \mathrm{scale}_{n,g}\big(\sum_{k \in g} q_{n,k}\, a_{k,t} + \mathrm{offset}_{n,g}\,
 *     \mathrm{group\_sum}_{g,t}\big)\Big)
 * @f]
 * where `a` is the INT8 activation. This equals the dot product of the dequantized weight with
 * the dequantized activation `scale^a_t * a[:,t]`. The inner integer sums are exact; the group
 * combination and the output rounding are private FP32 arithmetic.
 *
 * Domain: `act` from quantize_activation_int8 with `act.q` `[K,T]`; `w.k == K`; `out` contiguous
 * BF16 `[N,T]`, 16-byte aligned, not overlapping inputs. Every positive `T` is supported.
 */
void linear_fq4(const Int8Activation& act, const Fq4Weight& w, Tensor& out, cudaStream_t stream);

inline constexpr int kLinearFq4MaxParts              = 4;
inline constexpr std::int32_t kLinearFq4PartRowAlign = 128;

/**
 * Op: linear_fq4() of one weight whose output rows are delivered as consecutive row ranges.
 *
 * Math: with `B_0 = 0`, `B_{p+1} = B_p + N_p` and `N_p = outs[p]->ne[0]`,
 *   `outs[p][n,t] = linear_fq4(act, w)[B_p + n, t]`; the linear_fq4() contract and private
 *   arithmetic apply unchanged to every row.
 *
 * Domain: `act` and `w` as for linear_fq4(); 1 to kLinearFq4MaxParts outputs, each contiguous
 *   16-byte-aligned BF16 `[N_p,T]` with `N_p` a positive multiple of kLinearFq4PartRowAlign,
 *   `sum_p N_p == w.n`, overlapping neither each other nor the inputs. Every positive `T` is
 *   supported. No workspace.
 *
 * The weight stream of the whole parent is read by one launch (one launch per range on the
 * shared-memory prefill route).
 */
void linear_fq4_split(const Int8Activation& act, const Fq4Weight& w,
                      std::span<Tensor* const> outs, cudaStream_t stream);

/**
 * Caller-owned transient capacity for linear_fq4(x, ...) for every `T` in `[1, max_tokens]`.
 */
[[nodiscard]] std::size_t linear_fq4_workspace_capacity_bytes(std::int32_t k,
                                                              std::int32_t max_tokens);

/**
 * Op: BF16 input projection with the Muse-style A8 recipe: quantize_activation_int8(x) followed
 * by linear_fq4(). The ideal result is `sum_k W[n,k] * x[k,t]` with the dequantized weight; the
 * INT8 activation quantization is a private (recipe) approximation. `workspace` is sized by
 * linear_fq4_workspace_capacity_bytes().
 */
void linear_fq4(const Tensor& x, const Fq4Weight& w, Tensor& out, WorkspaceArena& workspace,
                cudaStream_t stream);

/**
 * Adapter from the native bound Weight (QType::FQ4_G256_FP16, QuantLayout::Fq4RowK256) to the
 * Op's plane pointers. `w.qdata` is the code plane of the selected rows and `w.scales` the
 * matching scale_offset words; a row sub-range of a concatenated parent is a valid Weight.
 * Throws std::invalid_argument for any other qtype/layout, a null plane, K % 256 != 0 or
 * N % 16 != 0. ops::linear() dispatches this qtype to linear_fq4(x, ...) and requires a policy
 * that allows A8 (the INT8 per-token activation is part of the format's recipe).
 */
[[nodiscard]] Fq4Weight fq4_weight(const Weight& weight);

} // namespace ninfer::ops
