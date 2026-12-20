// Qualification of the Muse Glimmer artifact-side Ops and format registration:
//  * FQ4_G256_FP16 / Fq4RowK256 geometry and native_weight row views (host only);
//  * ops::embedding on an fq4 table against an independent FP64 decode (the exact FP32 expression
//    of the checkpoint's dequantization, rounded once to BF16, is also compared bit for bit);
//  * ops::linear dispatch of an fq4 Weight (bit equal to ops::linear_fq4, row view equal to the
//    matching rows of the parent, A16Only rejected);
//  * ops::rmsnorm_noweight against a naive FP64 oracle.

#include "core/weight_view.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_fq4.h"
#include "ninfer/ops/rmsnorm_noweight.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr double kBf16Relative = 0.00394; // 2^-8 * 1.01: one BF16 rounding

// ---- test-owned binary16 helpers ----
std::uint16_t f32_to_f16_bits(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    const std::uint32_t sign = (u >> 16) & 0x8000u;
    const int exp            = static_cast<int>((u >> 23) & 0xff) - 127;
    std::uint32_t mant       = u & 0x7fffffu;
    if (exp > 15) { return static_cast<std::uint16_t>(sign | 0x7c00u); }
    if (exp >= -14) {
        std::uint32_t half      = (static_cast<std::uint32_t>(exp + 15) << 10) | (mant >> 13);
        const std::uint32_t rem = mant & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) { ++half; }
        return static_cast<std::uint16_t>(sign | half);
    }
    if (exp < -25) { return static_cast<std::uint16_t>(sign); }
    mant |= 0x800000u;
    const int shift         = -exp - 14 + 13;
    std::uint32_t half      = mant >> shift;
    const std::uint32_t rem = mant & ((1u << shift) - 1u);
    const std::uint32_t mid = 1u << (shift - 1);
    if (rem > mid || (rem == mid && (half & 1u))) { ++half; }
    return static_cast<std::uint16_t>(sign | half);
}

float f16_bits_to_float(std::uint16_t h) {
    const int sign = (h >> 15) & 1;
    const int exp  = (h >> 10) & 0x1f;
    const int mant = h & 0x3ff;
    double v;
    if (exp == 0) {
        v = std::ldexp(static_cast<double>(mant), -24);
    } else if (exp == 31) {
        v = mant ? std::nan("") : INFINITY;
    } else {
        v = std::ldexp(static_cast<double>(mant | 0x400), exp - 25);
    }
    return static_cast<float>(sign ? -v : v);
}

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::cout << "FAIL " << what << "\n";
    } else {
        std::cout << "ok   " << what << "\n";
    }
}

template <class Fn>
bool throws(Fn&& fn) {
    try {
        fn();
    } catch (const std::exception&) { return true; }
    return false;
}

// ---- an fq4 parent in its stored layout, host side ----
struct Parent {
    std::int32_t n = 0, k = 0;
    WeightGeometry geometry;
    std::vector<std::uint8_t> bytes; // the complete encoded parent object
    std::vector<std::uint8_t> codes; // [N,K/2] source of the code plane
    std::vector<std::uint32_t> words; // [N,K/256]
};

Parent make_parent(std::int32_t n, std::int32_t k, std::uint32_t seed) {
    Parent p;
    p.n = n;
    p.k = k;
    const std::array<std::uint64_t, 2> shape{static_cast<std::uint64_t>(n),
                                             static_cast<std::uint64_t>(k)};
    p.geometry = weight_geometry(QType::FQ4_G256_FP16, QuantLayout::Fq4RowK256, shape);
    std::mt19937_64 rng(seed);
    p.codes.resize(static_cast<std::size_t>(n) * (k / 2));
    for (auto& b : p.codes) { b = static_cast<std::uint8_t>(rng()); }
    p.words.resize(static_cast<std::size_t>(n) * (k / 256));
    std::uniform_real_distribution<float> u(0.0F, 1.0F);
    for (auto& w : p.words) {
        const float scale  = std::exp(std::log(1e-3F) + u(rng) * (std::log(5e-2F) - std::log(1e-3F)));
        const float offset = -9.0F + 3.0F * u(rng);
        w = static_cast<std::uint32_t>(f32_to_f16_bits(scale)) |
            (static_cast<std::uint32_t>(f32_to_f16_bits(offset)) << 16);
    }
    p.bytes.assign(p.geometry.bytes, 0);
    std::memcpy(p.bytes.data(), p.codes.data(), p.codes.size());
    std::memcpy(p.bytes.data() + p.geometry.scale_offset, p.words.data(), p.words.size() * 4);
    return p;
}

void geometry_cases() {
    const auto p = make_parent(64, 6656, 7);
    const auto& g = p.geometry;
    check(g.group_size == 256 && g.code_bytes_per_row == 3328 && g.scale_bytes_per_row == 104 &&
              g.code_bytes == 64u * 3328 && g.scale_offset == 64u * 3328 &&
              g.bytes == g.scale_offset + 64u * 104,
          "fq4 geometry: planes and sizes");
    const auto odd = weight_geometry(QType::FQ4_G256_FP16, QuantLayout::Fq4RowK256,
                                     std::array<std::uint64_t, 2>{3, 512});
    check(odd.code_bytes == 3 * 256 && odd.scale_offset == 768 && odd.bytes == 768 + 3 * 8,
          "fq4 geometry: scale plane starts on the next 256-byte boundary");
    check(throws([] {
              (void)weight_geometry(QType::FQ4_G256_FP16, QuantLayout::Fq4RowK256,
                                    std::array<std::uint64_t, 2>{16, 128});
          }),
          "fq4 geometry: K % 256 != 0 rejected");
    check(throws([] {
              (void)weight_geometry(QType::Q4_G64_FP16, QuantLayout::Fq4RowK256,
                                    std::array<std::uint64_t, 2>{16, 256});
          }),
          "fq4 geometry: foreign format rejected");
    check(weight_scale_offset(g, 5, 3) == g.scale_offset + 5 * 104 + 3 * 4,
          "fq4 scale word offset");

    // Row view [16,48) of the parent is a complete-row Weight with parent-relative planes.
    const WeightParent parent{g, reinterpret_cast<const std::byte*>(p.bytes.data())};
    const WeightView view{{32, 6656}, {{&parent, 16u * 6656, 48u * 6656}}};
    const auto w = native_weight(view);
    check(w.qtype == QType::FQ4_G256_FP16 && w.layout == QuantLayout::Fq4RowK256 && w.n == 32 &&
              w.k == 6656 && w.group == 256 &&
              w.qdata == parent.data + 16 * 3328 &&
              w.scales == parent.data + g.scale_offset + 16 * 104 && w.scale_dtype == DType::I32,
          "fq4 native_weight row view planes");
    const auto fw = ops::fq4_weight(w);
    check(fw.codes == w.qdata && fw.scale_offset == w.scales && fw.n == 32 && fw.k == 6656,
          "fq4_weight adapter");
    Weight bad = w;
    bad.qtype  = QType::Q4_G64_FP16;
    check(throws([&] { (void)ops::fq4_weight(bad); }), "fq4_weight rejects foreign qtype");
}

// ---- embedding ----
int embedding_case(std::int32_t vocab, std::int32_t d, const std::vector<std::int32_t>& ids,
                   std::uint32_t seed) {
    const auto p = make_parent(vocab, d, seed);
    DeviceBuffer payload = to_device(p.bytes);
    const WeightParent parent{p.geometry, static_cast<const std::byte*>(payload.p)};
    const WeightView view{{static_cast<std::uint64_t>(vocab), static_cast<std::uint64_t>(d)},
                          {{&parent, 0, static_cast<std::uint64_t>(vocab) * d}}};
    const Weight table = native_weight(view);
    const std::int32_t t = static_cast<std::int32_t>(ids.size());
    DeviceBuffer dids = to_device(ids);
    const std::size_t count = static_cast<std::size_t>(d) * t;
    constexpr std::size_t kGuard = 64;
    std::vector<std::uint16_t> sentinel(count + kGuard, 0xffffu);
    DeviceBuffer dout = to_device(sentinel);
    Tensor ids_t(dids.p, DType::I32, {t});
    Tensor out(dout.p, DType::BF16, {d, t});
    ops::embedding(ids_t, table, out, nullptr);
    cuda_synchronize();
    const auto got = from_device<std::uint16_t>(dout, count + kGuard);

    std::int64_t exact_bad = 0, pointwise_bad = 0, guard_bad = 0;
    double worst = 0.0;
    const int groups = d / 256;
    for (std::int32_t tok = 0; tok < t; ++tok) {
        const std::int32_t row = ids[tok];
        for (int col = 0; col < d; ++col) {
            const std::uint8_t b = p.codes[static_cast<std::size_t>(row) * (d / 2) + col / 2];
            const int q          = (col & 1) ? (b >> 4) : (b & 15);
            const std::uint32_t w = p.words[static_cast<std::size_t>(row) * groups + col / 256];
            const float scale    = f16_bits_to_float(static_cast<std::uint16_t>(w & 0xffffu));
            const float offset   = f16_bits_to_float(static_cast<std::uint16_t>(w >> 16));
            const double ref64   = (static_cast<double>(q) + static_cast<double>(offset)) *
                                   static_cast<double>(scale);
            const std::uint16_t expected_bits = f32_to_bf16((static_cast<float>(q) + offset) * scale);
            const std::uint16_t g = got[static_cast<std::size_t>(tok) * d + col];
            if (g != expected_bits) { ++exact_bad; }
            const double err = std::abs(static_cast<double>(bf16_to_f32(g)) - ref64);
            const double lim = kBf16Relative * std::abs(ref64) + 1e-30;
            worst = std::max(worst, err / lim);
            if (err > lim) { ++pointwise_bad; }
        }
    }
    for (std::size_t i = count; i < count + kGuard; ++i) { guard_bad += got[i] != 0xffffu; }
    const bool ok = exact_bad == 0 && pointwise_bad == 0 && guard_bad == 0;
    check(ok, "embedding fq4 vocab=" + std::to_string(vocab) + " D=" + std::to_string(d) +
                  " T=" + std::to_string(t) + " exact_mismatch=" + std::to_string(exact_bad) +
                  " fp64_over_cap=" + std::to_string(pointwise_bad) +
                  " worst_ratio=" + std::to_string(worst));
    return ok ? 0 : 1;
}

// ---- ops::linear dispatch ----
void linear_dispatch_case() {
    const std::int32_t n = 64, k = 512, t = 5;
    const auto p = make_parent(n, k, 31);
    DeviceBuffer payload = to_device(p.bytes);
    const WeightParent parent{p.geometry, static_cast<const std::byte*>(payload.p)};
    const WeightView full{{static_cast<std::uint64_t>(n), static_cast<std::uint64_t>(k)},
                          {{&parent, 0, static_cast<std::uint64_t>(n) * k}}};
    const WeightView rows{{32, static_cast<std::uint64_t>(k)},
                          {{&parent, 16u * k, 48u * k}}};
    const Weight wf = native_weight(full);
    const Weight wr = native_weight(rows);

    std::vector<float> x(static_cast<std::size_t>(k) * t);
    fill_uniform(x, 99, -2.0F, 2.0F);
    round_to_bf16(x);
    DeviceBuffer dx = to_device_bf16(x);
    Tensor xt(dx.p, DType::BF16, {k, t});

    DeviceBuffer ws(ops::linear_fq4_workspace_capacity_bytes(k, t));
    DeviceArena arena(DeviceSpan{ws.p, ws.bytes});
    DeviceBuffer d_direct(static_cast<std::size_t>(n) * t * 2), d_linear(static_cast<std::size_t>(n) * t * 2),
        d_rows(static_cast<std::size_t>(32) * t * 2);
    Tensor direct(d_direct.p, DType::BF16, {n, t});
    Tensor via(d_linear.p, DType::BF16, {n, t});
    Tensor sub(d_rows.p, DType::BF16, {32, t});
    ops::linear_fq4(xt, ops::fq4_weight(wf), direct, arena, nullptr);
    ops::linear(xt, wf, via, ops::LinearPolicy::AllowA8, arena, nullptr);
    ops::linear(xt, wr, sub, ops::LinearPolicy::AllowA8, arena, nullptr);
    cuda_synchronize();
    const auto a = from_device<std::uint16_t>(d_direct, static_cast<std::size_t>(n) * t);
    const auto b = from_device<std::uint16_t>(d_linear, static_cast<std::size_t>(n) * t);
    const auto c = from_device<std::uint16_t>(d_rows, static_cast<std::size_t>(32) * t);
    check(a == b, "ops::linear(fq4, AllowA8) is bit equal to linear_fq4");
    bool rows_equal = true;
    for (int tok = 0; tok < t; ++tok) {
        for (int r = 0; r < 32; ++r) {
            rows_equal &= c[static_cast<std::size_t>(tok) * 32 + r] ==
                          a[static_cast<std::size_t>(tok) * n + 16 + r];
        }
    }
    check(rows_equal, "ops::linear on a row view equals the parent's rows");
    check(throws([&] { ops::linear(xt, wf, via, ops::LinearPolicy::A16Only, arena, nullptr); }),
          "ops::linear rejects fq4 under A16Only");
    check(ops::linear_workspace_capacity_bytes(QType::FQ4_G256_FP16, n, k,
                                               ops::LinearPolicy::AllowA8, 1, t) ==
              ops::linear_fq4_workspace_capacity_bytes(k, t),
          "ops::linear workspace capacity for fq4");
}

// ---- rmsnorm_noweight ----
int norm_case(std::int32_t d, std::int32_t rows, float eps, std::uint32_t seed) {
    std::vector<float> x(static_cast<std::size_t>(d) * rows);
    fill_uniform(x, seed, -3.0F, 3.0F);
    for (std::size_t i = 0; i < x.size(); i += 97) { x[i] *= 40.0F; } // outlier channels
    for (std::int32_t d0 = 0; d0 < d && rows > 1; ++d0) { x[static_cast<std::size_t>(d) + d0] = 0.0F; }
    round_to_bf16(x);
    DeviceBuffer dx = to_device_bf16(x);
    DeviceBuffer dout(x.size() * 2 + 64);
    Tensor xt(dx.p, DType::BF16, {d, rows});
    Tensor out(dout.p, DType::BF16, {d, rows});
    ops::rmsnorm_noweight(xt, eps, out, nullptr);
    cuda_synchronize();
    const auto got = from_device<std::uint16_t>(dout, x.size());
    std::int64_t bad = 0;
    double worst     = 0.0;
    for (std::int32_t r = 0; r < rows; ++r) {
        double sum = 0.0;
        for (std::int32_t i = 0; i < d; ++i) {
            const double v = x[static_cast<std::size_t>(r) * d + i];
            sum += v * v;
        }
        const double inv = 1.0 / std::sqrt(sum / d + static_cast<double>(eps));
        for (std::int32_t i = 0; i < d; ++i) {
            const double ref = x[static_cast<std::size_t>(r) * d + i] * inv;
            const double g   = bf16_to_f32(got[static_cast<std::size_t>(r) * d + i]);
            const double lim = kBf16Relative * std::abs(ref) + 1e-30;
            worst            = std::max(worst, std::abs(g - ref) / lim);
            if (std::abs(g - ref) > lim) { ++bad; }
        }
    }
    check(bad == 0, "rmsnorm_noweight D=" + std::to_string(d) + " rows=" + std::to_string(rows) +
                        " eps=" + std::to_string(eps) + " over_cap=" + std::to_string(bad) +
                        " worst_ratio=" + std::to_string(worst));
    return bad ? 1 : 0;
}

} // namespace

int main() {
    geometry_cases();
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device (host geometry cases "
                  << (failures ? "FAILED" : "passed") << ")\n";
        return failures ? 1 : 77;
    }
    std::vector<std::int32_t> ids{0, 999, 5, 5, 123, 998, 1, 0, 700};
    embedding_case(1000, 6656, ids, 41);
    embedding_case(64, 256, {63, 0, 17}, 43);
    embedding_case(40, 4096, {39}, 47);
    linear_dispatch_case();
    for (const float eps : {1e-5F, 1e-8F}) {
        norm_case(128, 37, eps, 51);
        norm_case(6656, 5, eps, 53);
        norm_case(7, 3, eps, 57);
        norm_case(1, 4, eps, 59);
        norm_case(4096, 2, eps, 61);
    }
    std::cout << (failures ? "FAIL" : "OK") << " muse artifact ops\n";
    return failures ? 1 : 0;
}
