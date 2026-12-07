#include "ops/linear/q8/q8_a8_linear.h"

#include "core/layout.h"
#include "ops/common/rowsplit_a8_quantize.h"
#include "ops/linear/q8/q8_a8_gemm_mma.cuh"

#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

// 128 token tiles keep the 128-row blocks of the Qwen4 geometries on a full wave at T = 1024.
using Wide   = Q8A8Schedule<128, 4>;
using Narrow = Q8A8Schedule<64, 4>;

template <class Output>
void launch_output(const A8G32Activation& a, const Weight& w, Output output, std::int32_t rows,
                   std::int32_t tokens, cudaStream_t stream) {
    const auto* qx     = static_cast<const std::int8_t*>(a.q.data);
    const auto* xs     = static_cast<const float*>(a.scale.data);
    const auto* codes  = static_cast<const std::uint8_t*>(w.qdata);
    const auto* scales = static_cast<const std::uint8_t*>(w.scales);
    const std::int32_t k = a.q.ne[0];
    // Wide tiles unless they leave more than a quarter of a wave idle at the tail.
    const std::int64_t wide_tiles = static_cast<std::int64_t>(rows / kQ8A8Rows) *
                                    ((tokens + Wide::BN - 1) / Wide::BN);
    if (wide_tiles >= 96 || tokens > 512) {
        launch_q8_a8_gemm<Wide, Output>(qx, xs, codes, scales, output, rows, k, tokens, stream);
    } else {
        launch_q8_a8_gemm<Narrow, Output>(qx, xs, codes, scales, output, rows, k, tokens, stream);
    }
}

void require_q8(const Weight& w, std::int32_t n, std::int32_t k) {
    if (w.qtype != QType::Q8_G32_FP16 || w.n != n || w.k != k || w.padded_shape[1] != k) {
        throw std::invalid_argument("q8 A8 route: unexpected weight");
    }
}

} // namespace

std::size_t q8_a8_workspace_bytes(std::int32_t k, std::int32_t tokens) {
    WorkspaceLayoutBuilder layout;
    (void)allocate_a8_g32_activation(layout, k, tokens);
    return layout.peak_bytes(1);
}

bool q8_linear_a8_admits(std::int32_t n, std::int32_t k, std::int32_t tokens,
                         LinearPolicy policy) noexcept {
    return allows_a8(policy) && tokens >= kQ8A8MinTokens && n == 2048 && k == 4096;
}

void q8_linear_a8_launch(const Tensor& x, const Weight& w, Tensor& out, WorkspaceArena& ws,
                         cudaStream_t stream) {
    require_q8(w, w.n, w.k);
    auto scope             = ws.scope();
    A8G32Activation quant  = allocate_a8_g32_activation(ws, w.k, x.ne[1]);
    a8_g32_quantize(x, quant, stream);
    launch_output(quant, w,
                  Q8ContiguousOutput{static_cast<__nv_bfloat16*>(out.data), out.ne[0]}, w.n,
                  x.ne[1], stream);
}

void q8_attn_input_a8_launch(const Tensor& x, const Weight& w, Tensor& q, Tensor& gate, Tensor& k,
                             Tensor& v, WorkspaceArena& ws, cudaStream_t stream) {
    require_q8(w, 9216, 2048);
    auto scope            = ws.scope();
    A8G32Activation quant = allocate_a8_g32_activation(ws, 2048, x.ne[1]);
    a8_g32_quantize(x, quant, stream);
    using Output = Q8SplitOutput4<4096, 512, 4096, 512>;
    launch_output(quant, w,
                  Output{static_cast<__nv_bfloat16*>(q.data), static_cast<__nv_bfloat16*>(k.data),
                         static_cast<__nv_bfloat16*>(gate.data),
                         static_cast<__nv_bfloat16*>(v.data)},
                  9216, x.ne[1], stream);
}

void q8_gdn_input_a8_launch(const Tensor& x, const Weight& w, Tensor& qkv, Tensor& z,
                            WorkspaceArena& ws, cudaStream_t stream) {
    require_q8(w, 12288, 2048);
    auto scope            = ws.scope();
    A8G32Activation quant = allocate_a8_g32_activation(ws, 2048, x.ne[1]);
    a8_g32_quantize(x, quant, stream);
    using Output = Q8SplitOutput2<8192, 4096>;
    launch_output(quant, w,
                  Output{static_cast<__nv_bfloat16*>(qkv.data), static_cast<__nv_bfloat16*>(z.data)},
                  12288, x.ne[1], stream);
}

} // namespace ninfer::ops::detail
