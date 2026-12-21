#include "ninfer/ops/linear_fq4.h"

#include "ops/linear_fq4/fq4_launch.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

constexpr std::size_t align_up(std::size_t v, std::size_t a) { return (v + a - 1) / a * a; }

bool aligned16(const void* p) { return p != nullptr && (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0; }

void require(bool ok, const char* message) {
    if (!ok) { throw std::invalid_argument(std::string("linear_fq4: ") + message); }
}

bool is_plain(const Tensor& t, DType dtype, std::int32_t ne0, std::int32_t ne1) {
    return t.dtype == dtype && t.ne[0] == ne0 && t.ne[1] == ne1 && t.ne[2] == 1 && t.ne[3] == 1 &&
           t.is_contiguous() && aligned16(t.data);
}

void validate_activation(const Int8Activation& act, std::int32_t k, std::int32_t tokens) {
    require(k > 0 && k % 256 == 0, "K must be a positive multiple of 256");
    require(tokens > 0, "T must be positive");
    require(is_plain(act.q, DType::I8, k, tokens), "activation q must be I8 [K,T]");
    require(is_plain(act.scale, DType::FP16, tokens, 1), "activation scale must be FP16 [T]");
    require(is_plain(act.group_sum, DType::I32, k / 256, tokens),
            "activation group_sum must be I32 [K/256,T]");
}

} // namespace

std::size_t int8_activation_bytes(std::int32_t k, std::int32_t tokens) {
    require(k > 0 && k % 256 == 0 && tokens > 0, "invalid activation extents");
    const std::size_t t = static_cast<std::size_t>(tokens);
    return align_up(static_cast<std::size_t>(k) * t, 256) + align_up(t * 2, 256) +
           align_up(static_cast<std::size_t>(k / 256) * t * 4, 256);
}

Int8Activation int8_activation_alloc(WorkspaceArena& workspace, std::int32_t k,
                                     std::int32_t tokens) {
    require(k > 0 && k % 256 == 0 && tokens > 0, "invalid activation extents");
    Int8Activation act;
    act.q         = workspace.alloc(DType::I8, {k, tokens});
    act.scale     = workspace.alloc(DType::FP16, {tokens});
    act.group_sum = workspace.alloc(DType::I32, {k / 256, tokens});
    return act;
}

void quantize_activation_int8(const Tensor& x, const Int8Activation& act, cudaStream_t stream) {
    require(x.dtype == DType::BF16 && x.ne[2] == 1 && x.ne[3] == 1 && x.is_contiguous() &&
                aligned16(x.data),
            "x must be contiguous 16-byte-aligned BF16 [K,T]");
    const std::int32_t k = x.ne[0];
    const std::int32_t t = x.ne[1];
    validate_activation(act, k, t);
    detail::launch_fq4_quantize(x.data, k, t, static_cast<std::int8_t*>(act.q.data),
                                act.scale.data, static_cast<std::int32_t*>(act.group_sum.data),
                                stream);
}

void rmsnorm_quantize_activation_int8(const Tensor& x, const RmsNormPrologue& norm,
                                      const Int8Activation& act, cudaStream_t stream) {
    require(x.dtype == DType::BF16 && x.ne[2] == 1 && x.ne[3] == 1 && x.is_contiguous() &&
                aligned16(x.data),
            "x must be contiguous 16-byte-aligned BF16 [K,T]");
    const std::int32_t k = x.ne[0];
    const std::int32_t t = x.ne[1];
    validate_activation(act, k, t);
    static_assert(kFusedQuantizeMaxK == detail::kFq4FusedQuantizeMaxK);
    require(k <= kFusedQuantizeMaxK, "K exceeds the fused quantize domain");
    require(is_plain(norm.weight, DType::BF16, k, 1), "norm weight must be BF16 [K]");
    require(norm.eps > 0.0F && std::isfinite(norm.eps), "norm eps must be positive and finite");
    detail::launch_fq4_rmsnorm_quantize(x.data, norm.weight.data, k, t, norm.eps,
                                        norm.unit_offset, static_cast<std::int8_t*>(act.q.data),
                                        act.scale.data,
                                        static_cast<std::int32_t*>(act.group_sum.data), stream);
}

namespace {

detail::Fq4NormArgs norm_args(const RmsNormPrologue& norm, std::int32_t k) {
    require(is_plain(norm.weight, DType::BF16, k, 1), "norm weight must be BF16 [K]");
    require(norm.eps > 0.0F && std::isfinite(norm.eps), "norm eps must be positive and finite");
    return {norm.weight.data, norm.eps, norm.unit_offset};
}

void validate_residual(const Tensor& y, const Tensor& x) {
    require(x.ne[2] == 1 && x.ne[3] == 1 && x.ne[0] > 0 && x.ne[0] % 256 == 0 && x.ne[1] > 0 &&
                x.ne[0] <= kFusedQuantizeMaxK,
            "x must be [K,T] with K a multiple of 256 inside the fused domain");
    require(is_plain(x, DType::BF16, x.ne[0], x.ne[1]) && is_plain(y, DType::BF16, x.ne[0], x.ne[1]),
            "y/x must be same-shaped contiguous 16-byte-aligned BF16 [K,T]");
}

} // namespace

void rmsnorm_residual_add(const Tensor& y, const RmsNormPrologue& norm, Tensor& x,
                          cudaStream_t stream) {
    validate_residual(y, x);
    detail::launch_fq4_rmsnorm_residual(y.data, norm_args(norm, x.ne[0]), x.data, x.ne[0], x.ne[1],
                                        nullptr, nullptr, nullptr, nullptr, stream);
}

void rmsnorm_residual_add_quantize_activation_int8(const Tensor& y, const RmsNormPrologue& post,
                                                   Tensor& x, const RmsNormPrologue& pre,
                                                   const Int8Activation& act,
                                                   cudaStream_t stream) {
    validate_residual(y, x);
    validate_activation(act, x.ne[0], x.ne[1]);
    const detail::Fq4NormArgs pre_args = norm_args(pre, x.ne[0]);
    detail::launch_fq4_rmsnorm_residual(y.data, norm_args(post, x.ne[0]), x.data, x.ne[0], x.ne[1],
                                        &pre_args, static_cast<std::int8_t*>(act.q.data),
                                        act.scale.data,
                                        static_cast<std::int32_t*>(act.group_sum.data), stream);
}

void silu_mul_quantize_activation_int8(const Tensor& gate, const Tensor& up,
                                       const Int8Activation& act, cudaStream_t stream) {
    const auto columns = [](const Tensor& t) {
        return t.dtype == DType::BF16 && t.ne[2] == 1 && t.ne[3] == 1 && t.nb[0] == 2 &&
               (t.ne[1] == 1 || (t.nb[1] > 0 && t.nb[1] % 16 == 0)) && aligned16(t.data);
    };
    require(columns(gate) && columns(up),
            "gate/up must be BF16 [K,T] with dense 16-byte-aligned token columns");
    const std::int32_t k = gate.ne[0];
    const std::int32_t t = gate.ne[1];
    require(up.ne[0] == k && up.ne[1] == t, "gate/up shapes must match");
    validate_activation(act, k, t);
    require(k <= kFusedQuantizeMaxK, "K exceeds the fused quantize domain");
    detail::launch_fq4_silu_mul_quantize(gate.data, up.data, gate.nb[1] / 2, up.nb[1] / 2, k, t,
                                         static_cast<std::int8_t*>(act.q.data), act.scale.data,
                                         static_cast<std::int32_t*>(act.group_sum.data), stream);
}

void linear_fq4(const Int8Activation& act, const Fq4Weight& w, Tensor& out, cudaStream_t stream) {
    const std::int32_t k = act.q.ne[0];
    const std::int32_t t = act.q.ne[1];
    validate_activation(act, k, t);
    require(w.k == k, "weight K does not match activation K");
    require(w.n > 0 && w.n % 16 == 0, "N must be a positive multiple of 16");
    require(aligned16(w.codes) && aligned16(w.scale_offset), "weight planes must be 16-byte aligned");
    require(is_plain(out, DType::BF16, w.n, t), "out must be contiguous BF16 [N,T]");

    detail::Fq4GemmArgs args{};
    args.codes        = static_cast<const std::uint8_t*>(w.codes);
    args.scale_offset = static_cast<const std::uint32_t*>(w.scale_offset);
    args.xq           = static_cast<const std::int8_t*>(act.q.data);
    args.x_scale      = act.scale.data;
    args.group_sum    = static_cast<const std::int32_t*>(act.group_sum.data);
    args.out          = out.data;
    args.n            = w.n;
    args.k            = k;
    args.tokens       = t;
    detail::launch_fq4_gemm(detail::select_fq4_route(w.n, t), args, stream);
}

void linear_fq4_split(const Int8Activation& act, const Fq4Weight& w,
                      std::span<Tensor* const> outs, cudaStream_t stream) {
    static_assert(kLinearFq4MaxParts == detail::kFq4MaxParts);
    static_assert(kLinearFq4PartRowAlign == detail::kFq4SplitRowAlign);
    const std::int32_t k = act.q.ne[0];
    const std::int32_t t = act.q.ne[1];
    validate_activation(act, k, t);
    require(w.k == k, "weight K does not match activation K");
    require(aligned16(w.codes) && aligned16(w.scale_offset), "weight planes must be 16-byte aligned");
    require(!outs.empty() && outs.size() <= static_cast<std::size_t>(kLinearFq4MaxParts),
            "split needs 1..4 outputs");
    std::int32_t rows = 0;
    for (const Tensor* out : outs) {
        require(out != nullptr && out->ne[0] > 0 && out->ne[0] % kLinearFq4PartRowAlign == 0 &&
                    is_plain(*out, DType::BF16, out->ne[0], t),
                "every split output must be contiguous BF16 [N_p,T] with N_p a multiple of 128");
        rows += out->ne[0];
    }
    require(rows == w.n, "split output rows must add up to N");

    detail::Fq4GemmArgs args{};
    args.xq        = static_cast<const std::int8_t*>(act.q.data);
    args.x_scale   = act.scale.data;
    args.group_sum = static_cast<const std::int32_t*>(act.group_sum.data);
    args.k         = k;
    args.tokens    = t;
    const auto* codes        = static_cast<const std::uint8_t*>(w.codes);
    const auto* scale_offset = static_cast<const std::uint32_t*>(w.scale_offset);
    const detail::Fq4Route route = detail::select_fq4_route(w.n, t);
    if (route == detail::Fq4Route::Prefill) {
        // The shared-memory tile has one output matrix: one launch per row range.
        args.parts = 1;
        std::size_t begin = 0;
        for (const Tensor* out : outs) {
            args.codes        = codes + begin * static_cast<std::size_t>(k / 2);
            args.scale_offset = scale_offset + begin * static_cast<std::size_t>(k / 256);
            args.out          = out->data;
            args.n            = out->ne[0];
            detail::launch_fq4_gemm(detail::select_fq4_route(args.n, t), args, stream);
            begin += static_cast<std::size_t>(out->ne[0]);
        }
        return;
    }
    args.codes        = codes;
    args.scale_offset = scale_offset;
    args.out          = outs[0]->data;
    args.n            = w.n;
    args.parts        = static_cast<std::int32_t>(outs.size());
    std::int32_t end  = outs[0]->ne[0];
    for (std::size_t p = 1; p < outs.size(); ++p) {
        args.part_end[p - 1] = end;
        args.part_out[p - 1] = outs[p]->data;
        end += outs[p]->ne[0];
    }
    detail::launch_fq4_gemm(route, args, stream);
}

std::size_t linear_fq4_workspace_capacity_bytes(std::int32_t k, std::int32_t max_tokens) {
    require(k > 0 && k % 256 == 0 && max_tokens > 0, "invalid workspace profile");
    // Three 256-byte aligned suballocations, see int8_activation_alloc().
    return int8_activation_bytes(k, max_tokens);
}

void linear_fq4(const Tensor& x, const Fq4Weight& w, Tensor& out, WorkspaceArena& workspace,
                cudaStream_t stream) {
    require(x.ne[2] == 1 && x.ne[3] == 1, "x must have shape [K,T]");
    const auto scope  = workspace.scope();
    const Int8Activation act = int8_activation_alloc(workspace, x.ne[0], x.ne[1]);
    quantize_activation_int8(x, act, stream);
    linear_fq4(act, w, out, stream);
}

} // namespace ninfer::ops
