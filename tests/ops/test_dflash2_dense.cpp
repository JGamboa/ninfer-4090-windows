// Qualification of the geometry-generic DFlash2 drafter Ops (ninfer/ops/dflash2_dense.h) at the
// Muse Glimmer drafter shapes (H=6656, G=416, projection rows 1664 and 256, vocabulary 202048).
//
// Oracles (test-owned, naive host FP64 / exact sort, from the represented BF16 inputs):
//  * linear_bf16_dense: FP64 dot product; BF16 output rounding only.
//  * dynamic_conv_input / dynamic_conv_output_add: the formula of dflash.md in FP64.
//  * topk16_logits: exact stable host ranking (descending value, ascending index).

#include "ninfer/ops/dflash2_dense.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

// BF16 output rounding: relative rms 1.6e-3; the reduction adds only FP32 accumulation error.
constexpr ReductionCriterion kLinearCriterion{2.5e-3, 1.0e-3, 0.0079};
// Elementwise: one FP32 evaluation and one BF16 rounding; pointwise relative 2^-8 plus a small
// absolute floor for cancellation between the two taps.
constexpr PointwiseCriterion kConvCriterion{1.0e-3, 0.0042};

std::vector<float> random_bf16(std::size_t n, std::uint32_t seed, float lo, float hi) {
    std::vector<float> v(n);
    fill_uniform(v, seed, lo, hi);
    round_to_bf16(v);
    return v;
}

int run_linear(int n, int k, int t, std::uint32_t seed) {
    const auto x = random_bf16(static_cast<std::size_t>(k) * t, seed, -2.0f, 2.0f);
    const auto w = random_bf16(static_cast<std::size_t>(k) * n, seed + 1, -0.1f, 0.1f);
    DeviceBuffer dx = to_device_bf16(x), dw = to_device_bf16(w);
    GuardedDeviceBuffer out(static_cast<std::size_t>(n) * t * 2);
    out.fill(0xff);
    Tensor tx(dx.p, DType::BF16, {k, t}), tw(dw.p, DType::BF16, {k, n}),
        to(out.data(), DType::BF16, {n, t});
    ops::linear_bf16_dense(tx, tw, to, nullptr);
    cuda_synchronize();
    std::vector<double> ref(static_cast<std::size_t>(n) * t);
    for (int c = 0; c < t; ++c)
        for (int r = 0; r < n; ++r) {
            double acc = 0;
            for (int i = 0; i < k; ++i)
                acc += static_cast<double>(w[static_cast<std::size_t>(r) * k + i]) *
                       x[static_cast<std::size_t>(c) * k + i];
            ref[static_cast<std::size_t>(c) * n + r] = acc;
        }
    std::vector<std::uint16_t> raw(ref.size());
    out.copy_to_host(raw.data(), raw.size() * 2);
    std::vector<double> got(ref.size());
    for (std::size_t i = 0; i < got.size(); ++i) got[i] = bf16_to_f32(raw[i]);
    const std::string label = "linear_bf16_dense N=" + std::to_string(n) + " K=" +
                              std::to_string(k) + " T=" + std::to_string(t);
    return verify_reduction(label, got, ref, kLinearCriterion) + out.verify_guards(label);
}

int run_conv(int h, int w, int b, std::uint32_t seed) {
    const int g = h / 16;
    const std::size_t cols = static_cast<std::size_t>(w) * b;
    const auto x     = random_bf16(static_cast<std::size_t>(h) * cols, seed, -3.0f, 3.0f);
    const auto base  = random_bf16(static_cast<std::size_t>(h) * 4, seed + 1, -1.0f, 1.0f);
    const auto delta = random_bf16(static_cast<std::size_t>(4 * g) * cols, seed + 2, -0.5f, 0.5f);
    auto residual    = random_bf16(static_cast<std::size_t>(h) * cols, seed + 3, -3.0f, 3.0f);
    DeviceBuffer dx = to_device_bf16(x), dbase = to_device_bf16(base), ddelta = to_device_bf16(delta),
                 dres = to_device_bf16(residual);
    GuardedDeviceBuffer prepared(x.size() * 2);
    prepared.fill(0xff);
    Tensor tx(dx.p, DType::BF16, {h, w, b}), tb(dbase.p, DType::BF16, {h, 2, 2}),
        td(ddelta.p, DType::BF16, {4 * g, w, b}), tp(prepared.data(), DType::BF16, {h, w, b}),
        tr(dres.p, DType::BF16, {h, w, b});
    ops::dynamic_conv_input(tx, tb, td, tp, nullptr);
    ops::dynamic_conv_output_add(tx, tb, td, tr, nullptr); // z = x for the output side
    cuda_synchronize();

    std::vector<double> ref_in(x.size()), ref_out(x.size());
    for (std::size_t c = 0; c < cols; ++c) {
        const int i = static_cast<int>(c % w);
        for (int hh = 0; hh < h; ++hh) {
            const int gg = hh / 16;
            const std::size_t idx = c * h + hh;
            auto coeff = [&](int side, int tap) {
                return static_cast<double>(base[static_cast<std::size_t>(hh) + h * (tap + 2 * side)]) +
                       delta[c * 4 * g + (side * 2 + tap) * g + gg];
            };
            for (int side = 0; side < 2; ++side) {
                double v = coeff(side, 0) * x[idx];
                if (i > 0) v += coeff(side, 1) * x[idx - h];
                (side == 0 ? ref_in : ref_out)[idx] = side == 0 ? v : v + residual[idx];
            }
        }
    }
    std::vector<std::uint16_t> raw(x.size());
    prepared.copy_to_host(raw.data(), raw.size() * 2);
    std::vector<double> got_in(x.size());
    for (std::size_t i = 0; i < raw.size(); ++i) got_in[i] = bf16_to_f32(raw[i]);
    const auto got_out = from_device_bf16(dres, x.size());
    const std::string label = "dynamic_conv H=" + std::to_string(h) + " W=" + std::to_string(w) +
                              " B=" + std::to_string(b);
    return verify_pointwise(label + " input", got_in, ref_in, kConvCriterion) +
           verify_pointwise(label + " output_add", got_out, ref_out, kConvCriterion) +
           prepared.verify_guards(label);
}

int run_topk(int rows, int valid, int u, std::uint32_t seed, bool ties) {
    auto v = random_bf16(static_cast<std::size_t>(rows) * u, seed, -8.0f, 8.0f);
    if (ties) { // coarse grid: many exactly equal values, including among the largest
        for (auto& e : v) e = std::round(e * 2.0f) / 2.0f;
        round_to_bf16(v);
    }
    DeviceBuffer dl = to_device_bf16(v), dids(static_cast<std::size_t>(16) * u * 4),
                 dsc(static_cast<std::size_t>(16) * u * 4);
    Tensor tl(dl.p, DType::BF16, {rows, u}), ti(dids.p, DType::I32, {16, u}),
        ts(dsc.p, DType::FP32, {16, u});
    ops::topk16_logits(tl, valid, ti, ts, nullptr);
    cuda_synchronize();
    const auto ids    = from_device_i32(dids, static_cast<std::size_t>(16) * u);
    const auto scores = from_device_f32(dsc, static_cast<std::size_t>(16) * u);
    int failures      = 0;
    for (int c = 0; c < u; ++c) {
        std::vector<int> order(valid);
        std::iota(order.begin(), order.end(), 0);
        const float* col = v.data() + static_cast<std::size_t>(c) * rows;
        std::stable_sort(order.begin(), order.end(),
                         [&](int a, int b) { return col[a] > col[b]; });
        for (int r = 0; r < 16; ++r) {
            if (ids[static_cast<std::size_t>(c) * 16 + r] != order[r] ||
                scores[static_cast<std::size_t>(c) * 16 + r] != col[order[r]]) {
                std::cerr << "topk16_logits rows=" << rows << " col " << c << " rank " << r
                          << ": got id " << ids[static_cast<std::size_t>(c) * 16 + r]
                          << " expected " << order[r] << "\n";
                ++failures;
                break;
            }
        }
    }
    std::cout << "topk16_logits rows=" << rows << " valid=" << valid << " U=" << u
              << (ties ? " ties" : "") << (failures ? " FAIL" : " ok") << "\n";
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = 0;
    // Drafter projection shapes: dynamic-conv kernel_projection [1664,6656], selector hidden
    // projection [256,6656]; T covers the tile edges (K=15 block columns times B=1..8).
    for (const int t : {1, 2, 15, 16, 17, 30, 120, 128}) {
        failures += run_linear(1664, 6656, t, 100u + t);
        failures += run_linear(256, 6656, t, 200u + t);
    }
    failures += run_linear(16, 16, 1, 7u);
    failures += run_linear(48, 5120, 19, 8u); // geometry independence: not a Muse shape
    for (const auto& [w, b] : {std::pair{16, 1}, {16, 8}, {2, 3}, {1, 4}, {5, 2}})
        failures += run_conv(6656, w, b, 300u + w * 10 + b);
    failures += run_conv(5120, 16, 2, 400u); // the Qwen hidden width goes through the same Op
    failures += run_topk(202048, 202048, 120, 11u, false);
    failures += run_topk(202048, 202048, 7, 12u, true);
    failures += run_topk(202048, 200000, 15, 13u, true); // trailing rows excluded
    failures += run_topk(4096, 4096, 3, 14u, true);
    failures += run_topk(64, 16, 2, 15u, false); // valid_rows == 16
    // columns that start off a 16-byte boundary, with a partial last vector
    failures += run_topk(4099, 4093, 5, 16u, true);
    failures += run_topk(20011, 20011, 4, 17u, true);
    failures += run_topk(21, 19, 3, 18u, true); // shorter than one aligned vector plus head
    std::cout << (failures ? "FAIL" : "OK") << " dflash2_dense\n";
    return failures ? 1 : 0;
}
