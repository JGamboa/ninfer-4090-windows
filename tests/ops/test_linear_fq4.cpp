// Qualification of the fractional-Q4 x INT8 linear (ninfer/ops/linear_fq4.h).
//
// Oracles (all test-owned, independent of the production codec):
//  * quantize_activation_int8: exact integer/bit comparison against the formula in the contract.
//  * linear_fq4(Int8Activation): FP64 dot of the independently decoded weight with the dequantized
//    activation that the quantizer produced; criterion kGemmCriterion (BF16 output rounding plus
//    FP32 group accumulation).
//  * linear_fq4(BF16 x): FP64 dot of the decoded weight with the BF16 input; criterion
//    kEndToEndCriterion covers the INT8 activation quantization of the recipe.

#include "ninfer/ops/linear_fq4.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

// A BF16 output has 8 significant bits: round-to-nearest-even error is at most 2^-8 of the value
// (rms about 1.6e-3 for random mantissas). FP32 group accumulation adds a few 1e-5 of the output
// scale. Pointwise cap plus a normwise bound.
constexpr double kGemmRelativeBf16        = 0.00394; // 2^-8 * 1.01
constexpr double kGemmAbsFractionOfMaxRef = 2.0e-4;
constexpr double kGemmRelativeL2          = 2.5e-3;

// End to end: the INT8 activation quantization error of element k is uniform in +-scale/2, so
// the error of out[n,t] has standard deviation sd = scale_t * sqrt(sum_k W[n,k]^2 / 12), plus the
// BF16 output rounding (relative rms 1.6e-3). Pointwise: |err| <= 6 sd + 2^-8 |ref|; aggregate:
// the rms error may not exceed 1.3x the rms of the expected total standard deviation.
constexpr double kE2eSigmaCap         = 6.0;
constexpr double kE2eAggregateFactor  = 1.3;
constexpr double kBf16RoundingRelRms  = 1.6e-3;

// ---- test-owned binary16 helpers ------------------------------------------------------------
std::uint16_t f32_to_f16_bits(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    const std::uint32_t sign = (u >> 16) & 0x8000u;
    const int exp            = static_cast<int>((u >> 23) & 0xff) - 127;
    std::uint32_t mant       = u & 0x7fffffu;
    if (exp > 15) { return static_cast<std::uint16_t>(sign | 0x7c00u); }
    if (exp >= -14) {
        std::uint32_t half = (static_cast<std::uint32_t>(exp + 15) << 10) | (mant >> 13);
        const std::uint32_t rem = mant & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) { ++half; }
        return static_cast<std::uint16_t>(sign | half);
    }
    if (exp < -25) { return static_cast<std::uint16_t>(sign); }
    mant |= 0x800000u;
    const int shift         = -exp - 14 + 13; // total right shift
    std::uint32_t half      = mant >> shift;
    const std::uint32_t rem = mant & ((1u << shift) - 1u);
    const std::uint32_t mid = 1u << (shift - 1);
    if (rem > mid || (rem == mid && (half & 1u))) { ++half; }
    return static_cast<std::uint16_t>(sign | half);
}

double f16_bits_to_double(std::uint16_t h) {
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
    return sign ? -v : v;
}

// ---- weight fixture ---------------------------------------------------------------------------
struct HostWeight {
    std::int32_t n = 0;
    std::int32_t k = 0;
    std::vector<std::uint8_t> codes;       // [N, K/2]
    std::vector<std::uint32_t> scale_off;  // [N, K/256]
};

HostWeight make_weight(std::int32_t n, std::int32_t k, std::uint32_t seed) {
    HostWeight w;
    w.n = n;
    w.k = k;
    const std::size_t row_bytes = static_cast<std::size_t>(k) / 2;
    const std::int32_t groups   = k / 256;
    w.codes.resize(static_cast<std::size_t>(n) * row_bytes);
    w.scale_off.resize(static_cast<std::size_t>(n) * groups);
    std::mt19937_64 rng(seed);
    for (std::size_t i = 0; i + 8 <= w.codes.size(); i += 8) {
        const std::uint64_t v = rng();
        std::memcpy(&w.codes[i], &v, 8);
    }
    for (std::size_t i = w.codes.size() & ~std::size_t(7); i < w.codes.size(); ++i) {
        w.codes[i] = static_cast<std::uint8_t>(rng());
    }
    // Extreme code rows exercise q = 0 and q = 15 everywhere.
    if (n > 2) {
        std::fill_n(w.codes.begin() + row_bytes, row_bytes, std::uint8_t{0xff});
        std::fill_n(w.codes.begin() + 2 * row_bytes, row_bytes, std::uint8_t{0x00});
    }
    std::uniform_real_distribution<float> u01(0.0F, 1.0F);
    for (std::size_t i = 0; i < w.scale_off.size(); ++i) {
        float scale  = std::exp(std::log(1.0e-3F) + u01(rng) * (std::log(5.0e-2F) - std::log(1.0e-3F)));
        float offset = -9.0F + 3.0F * u01(rng); // fractional zero point near the group minimum
        const float pick = u01(rng);
        if (pick < 0.06F) { offset = -0.5F + 12.5F * u01(rng); }       // positive offsets too
        if (pick > 0.995F) { scale = 5.9604644775390625e-08F; }          // 2^-24, the floor
        w.scale_off[i] = static_cast<std::uint32_t>(f32_to_f16_bits(scale)) |
                         (static_cast<std::uint32_t>(f32_to_f16_bits(offset)) << 16);
    }
    return w;
}

// Independent decode of one logical row to FP64 (unpacks nibbles itself).
void decode_row(const HostWeight& w, std::int32_t row, double* dst) {
    const std::int32_t groups = w.k / 256;
    const std::uint8_t* codes = &w.codes[static_cast<std::size_t>(row) * (w.k / 2)];
    for (std::int32_t g = 0; g < groups; ++g) {
        const std::uint32_t so = w.scale_off[static_cast<std::size_t>(row) * groups + g];
        const double scale     = f16_bits_to_double(static_cast<std::uint16_t>(so & 0xffffu));
        const double offset    = f16_bits_to_double(static_cast<std::uint16_t>(so >> 16));
        for (int i = 0; i < 256; i += 2) {
            const std::uint8_t b = codes[g * 128 + i / 2];
            dst[g * 256 + i]     = (static_cast<double>(b & 0x0f) + offset) * scale;
            dst[g * 256 + i + 1] = (static_cast<double>(b >> 4) + offset) * scale;
        }
    }
}

std::vector<std::int32_t> select_rows(std::int32_t n, std::uint32_t seed) {
    std::vector<std::int32_t> rows;
    if (n <= 512) {
        for (std::int32_t r = 0; r < n; ++r) rows.push_back(r);
        return rows;
    }
    for (std::int32_t r = 0; r < 16; ++r) rows.push_back(r);
    for (std::int32_t r = n - 16; r < n; ++r) rows.push_back(r);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<std::int32_t> pick(0, n - 1);
    for (int i = 0; i < 64; ++i) rows.push_back(pick(rng));
    std::sort(rows.begin(), rows.end());
    rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
    return rows;
}

// ---- activation fixture -----------------------------------------------------------------------
std::vector<float> make_activation(std::int32_t k, std::int32_t t, std::uint32_t seed) {
    std::vector<float> x(static_cast<std::size_t>(k) * t);
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    for (std::int32_t tok = 0; tok < t; ++tok) {
        const float magnitude = 0.05F * std::exp(4.0F * static_cast<float>(tok % 7) / 6.0F);
        for (std::int32_t i = 0; i < k; ++i) {
            float v = magnitude * normal(rng);
            if ((i * 2654435761u + tok * 40503u) % 997u == 0) { v *= 25.0F; } // outlier channels
            x[static_cast<std::size_t>(tok) * k + i] = v;
        }
    }
    if (t > 1) { // an all-zero token (scale floor path) and a one-hot token
        std::fill_n(x.begin() + static_cast<std::size_t>(k), k, 0.0F);
        if (t > 2) {
            std::fill_n(x.begin() + static_cast<std::size_t>(k) * 2, k, 0.0F);
            x[static_cast<std::size_t>(k) * 2 + 5] = -3.0F;
        }
    }
    round_to_bf16(x);
    return x;
}

int stored_position(int e) { return (e & 1) * 4 + (e >> 1); }

struct QuantOracle {
    std::vector<std::int8_t> q;           // logical order [t][k]
    std::vector<std::uint16_t> scale;     // fp16 bits
    std::vector<std::int32_t> group_sum;  // [t][g]
};

QuantOracle quantize_oracle(const std::vector<float>& x, std::int32_t k, std::int32_t t) {
    QuantOracle o;
    o.q.resize(x.size());
    o.scale.resize(t);
    o.group_sum.resize(static_cast<std::size_t>(k / 256) * t);
    for (std::int32_t tok = 0; tok < t; ++tok) {
        const float* xt = &x[static_cast<std::size_t>(tok) * k];
        float amax      = 0.0F;
        for (std::int32_t i = 0; i < k; ++i) amax = std::max(amax, std::fabs(xt[i]));
        const float s   = std::max(amax / 127.0F, 5.9604644775390625e-08F);
        const std::uint16_t bits = f32_to_f16_bits(s);
        o.scale[tok]    = bits;
        const float sf  = static_cast<float>(f16_bits_to_double(bits));
        for (std::int32_t g = 0; g < k / 256; ++g) {
            std::int32_t sum = 0;
            for (int i = 0; i < 256; ++i) {
                const float r = std::nearbyint(xt[g * 256 + i] / sf);
                const int v   = static_cast<int>(std::min(127.0F, std::max(-127.0F, r)));
                o.q[static_cast<std::size_t>(tok) * k + g * 256 + i] = static_cast<std::int8_t>(v);
                sum += v;
            }
            o.group_sum[static_cast<std::size_t>(tok) * (k / 256) + g] = sum;
        }
    }
    return o;
}

struct DeviceWeight {
    DeviceBuffer codes;
    DeviceBuffer scale_off;
    ops::Fq4Weight view;
};

DeviceWeight upload(const HostWeight& w) {
    DeviceWeight d{to_device(w.codes), to_device(w.scale_off), {}};
    d.view = {d.codes.p, d.scale_off.p, w.n, w.k};
    return d;
}

bool is_finite_bf16(std::uint16_t b) { return (b & 0x7f80u) != 0x7f80u; }

// ---- cases ------------------------------------------------------------------------------------
int run_quantizer_case(std::int32_t k, std::int32_t t, std::uint32_t seed) {
    const auto x = make_activation(k, t, seed);
    const auto o = quantize_oracle(x, k, t);
    DeviceBuffer dx = to_device_bf16(x);
    DeviceBuffer arena_buf(ops::int8_activation_bytes(k, t));
    DeviceArena arena(DeviceSpan{arena_buf.p, arena_buf.bytes});
    const auto act = ops::int8_activation_alloc(arena, k, t);
    Tensor xt(dx.p, DType::BF16, {k, t});
    ops::quantize_activation_int8(xt, act, nullptr);
    cuda_synchronize();

    const auto q  = from_device<std::int8_t>(act.q.data, static_cast<std::size_t>(k) * t);
    const auto sc = from_device<std::uint16_t>(act.scale.data, t);
    const auto gs = from_device<std::int32_t>(act.group_sum.data, static_cast<std::size_t>(k / 256) * t);
    std::int64_t bad = 0;
    for (std::int32_t tok = 0; tok < t; ++tok) {
        if (sc[tok] != o.scale[tok]) ++bad;
        for (std::int32_t i = 0; i < k; ++i) {
            const int unit_base = i & ~7;
            const int e         = i & 7;
            const std::int8_t got =
                q[static_cast<std::size_t>(tok) * k + unit_base + stored_position(e)];
            if (got != o.q[static_cast<std::size_t>(tok) * k + i]) ++bad;
        }
        for (std::int32_t g = 0; g < k / 256; ++g) {
            if (gs[static_cast<std::size_t>(tok) * (k / 256) + g] !=
                o.group_sum[static_cast<std::size_t>(tok) * (k / 256) + g]) {
                ++bad;
            }
        }
    }
    std::cout << (bad ? "FAIL" : "ok  ") << " quantize K=" << k << " T=" << t << " mismatches=" << bad
              << "\n";
    return bad ? 1 : 0;
}

// ---- fused producer + quantize ------------------------------------------------------------------
// The fused Ops quantize n = BF16(ideal) without materializing n. The oracle is the FP64 `ideal`
// evaluated from the represented inputs. The BF16 rounding of n is admitted as an interval
// (kGemmRelativeBf16 of |ideal|, the rmsnorm()/silu_mul() output criterion); inside it everything
// is exact:
//  * the scale bits lie between the contract scales of (1 -+ r) * max|ideal|;
//  * every INT8 value lies between the contract quantization (with the produced scale) of the
//    interval ends, and |q| reaches 127 unless the scale is at its floor;
//  * every group sum is the exact sum of the produced INT8 values;
//  * aggregate: rms(q * scale - ideal) <= 1.2x the expected rms of INT8 rounding (scale/sqrt(12))
//    plus BF16 rounding.
struct FusedActivation {
    DeviceBuffer storage;
    ops::Int8Activation act;
};

FusedActivation make_fused_activation(std::int32_t k, std::int32_t t) {
    FusedActivation f{DeviceBuffer(ops::int8_activation_bytes(k, t)), {}};
    DeviceArena arena(DeviceSpan{f.storage.p, f.storage.bytes});
    f.act = ops::int8_activation_alloc(arena, k, t);
    return f;
}

int quant_double(double v, double scale) {
    return static_cast<int>(std::min(127.0, std::max(-127.0, std::nearbyint(v / scale))));
}

int check_fused_quantize(const std::vector<double>& ideal, std::int32_t k, std::int32_t t,
                         const ops::Int8Activation& act, const std::string& label) {
    const std::int32_t groups = k / 256;
    const auto q  = from_device<std::int8_t>(act.q.data, static_cast<std::size_t>(k) * t);
    const auto sc = from_device<std::uint16_t>(act.scale.data, t);
    const auto gs = from_device<std::int32_t>(act.group_sum.data, static_cast<std::size_t>(groups) * t);
    constexpr float kFloor = 5.9604644775390625e-08F;
    std::int64_t bad_scale = 0, bad_q = 0, bad_sum = 0, bad_peak = 0;
    double worst_aggregate = 0.0;
    for (std::int32_t tok = 0; tok < t; ++tok) {
        const double* n = &ideal[static_cast<std::size_t>(tok) * k];
        double amax     = 0.0;
        for (std::int32_t i = 0; i < k; ++i) amax = std::max(amax, std::fabs(n[i]));
        const float lo = static_cast<float>(amax * (1.0 - kGemmRelativeBf16));
        const float hi = static_cast<float>(amax * (1.0 + kGemmRelativeBf16));
        const std::uint16_t scale_lo = f32_to_f16_bits(std::max(lo / 127.0F, kFloor));
        const std::uint16_t scale_hi = f32_to_f16_bits(std::max(hi / 127.0F, kFloor));
        if (sc[tok] < scale_lo || sc[tok] > scale_hi) ++bad_scale;
        const double sf = f16_bits_to_double(sc[tok]);

        double err2 = 0.0, expected2 = 0.0;
        int peak = 0;
        for (std::int32_t g = 0; g < groups; ++g) {
            std::int32_t sum = 0;
            for (int i = 0; i < 256; ++i) {
                const std::int32_t e = g * 256 + i;
                const int got = q[static_cast<std::size_t>(tok) * k + (e & ~7) + stored_position(e & 7)];
                const double tol = kGemmRelativeBf16 * std::fabs(n[e]) + 1.0e-30;
                if (got < quant_double(n[e] - tol, sf) || got > quant_double(n[e] + tol, sf)) ++bad_q;
                sum += got;
                peak = std::max(peak, std::abs(got));
                const double err = got * sf - n[e];
                err2 += err * err;
                expected2 += sf * sf / 12.0 + kBf16RoundingRelRms * kBf16RoundingRelRms * n[e] * n[e];
            }
            if (gs[static_cast<std::size_t>(tok) * groups + g] != sum) ++bad_sum;
        }
        if (peak != 127 && sf > 2.0 * kFloor) ++bad_peak;
        if (expected2 > 0.0) worst_aggregate = std::max(worst_aggregate, std::sqrt(err2 / expected2));
    }
    const bool ok = bad_scale == 0 && bad_q == 0 && bad_sum == 0 && bad_peak == 0 &&
                    worst_aggregate <= 1.2;
    std::cout << (ok ? "ok  " : "FAIL") << " " << label << " K=" << k << " T=" << t
              << " bad_scale=" << bad_scale << " bad_q=" << bad_q << " bad_sum=" << bad_sum
              << " bad_peak=" << bad_peak << " rms/expected=" << worst_aggregate << "\n";
    return ok ? 0 : 1;
}

int run_rmsnorm_quantize_case(std::int32_t k, std::int32_t t, bool unit_offset, std::uint32_t seed) {
    const auto x = make_activation(k, t, seed);
    std::vector<float> weight(k);
    std::mt19937 rng(seed * 7919u + 1u);
    std::normal_distribution<float> normal(unit_offset ? 0.0F : 1.0F, 0.35F);
    for (auto& w : weight) w = normal(rng);
    round_to_bf16(weight);
    const float eps = 1.0e-6F;

    std::vector<double> ideal(x.size());
    for (std::int32_t tok = 0; tok < t; ++tok) {
        const float* xt = &x[static_cast<std::size_t>(tok) * k];
        double sum      = 0.0;
        for (std::int32_t i = 0; i < k; ++i) sum += static_cast<double>(xt[i]) * xt[i];
        const double inv = 1.0 / std::sqrt(sum / k + static_cast<double>(eps));
        for (std::int32_t i = 0; i < k; ++i) {
            const double gain = unit_offset ? 1.0 + static_cast<double>(weight[i]) : weight[i];
            ideal[static_cast<std::size_t>(tok) * k + i] = xt[i] * inv * gain;
        }
    }

    DeviceBuffer dx = to_device_bf16(x);
    DeviceBuffer dw = to_device_bf16(weight);
    FusedActivation f = make_fused_activation(k, t);
    Tensor xt(dx.p, DType::BF16, {k, t});
    Tensor wt(dw.p, DType::BF16, {k});
    ops::rmsnorm_quantize_activation_int8(xt, {wt, eps, unit_offset}, f.act, nullptr);
    cuda_synchronize();
    return check_fused_quantize(ideal, k, t, f.act,
                                unit_offset ? "rmsnorm(1+w)+quantize" : "rmsnorm(w)+quantize");
}

// gate and up are the two row ranges of one [2K,T] tensor (the fused gate/up projection layout) or
// two separate tensors.
int run_silu_mul_quantize_case(std::int32_t k, std::int32_t t, bool joined, std::uint32_t seed) {
    std::vector<float> gate = make_activation(k, t, seed);
    std::vector<float> up   = make_activation(k, t, seed + 1000u);
    std::mt19937 rng(seed * 104729u + 3u);
    std::uniform_real_distribution<float> wide(-30.0F, 30.0F);
    for (std::size_t i = 0; i < gate.size(); i += 97) gate[i] = wide(rng); // both silu tails
    if (t > 1) { // an all-zero product token (gate == 0) keeps the scale floor path
        std::fill_n(gate.begin() + static_cast<std::size_t>(k), k, 0.0F);
    }
    round_to_bf16(gate);

    std::vector<double> ideal(gate.size());
    for (std::size_t i = 0; i < gate.size(); ++i) {
        const double gv = gate[i];
        ideal[i]        = gv / (1.0 + std::exp(-gv)) * static_cast<double>(up[i]);
    }

    FusedActivation f = make_fused_activation(k, t);
    if (joined) {
        std::vector<float> both(static_cast<std::size_t>(2) * k * t);
        for (std::int32_t tok = 0; tok < t; ++tok) {
            std::copy_n(&gate[static_cast<std::size_t>(tok) * k], k, &both[static_cast<std::size_t>(tok) * 2 * k]);
            std::copy_n(&up[static_cast<std::size_t>(tok) * k], k, &both[static_cast<std::size_t>(tok) * 2 * k + k]);
        }
        DeviceBuffer db = to_device_bf16(both);
        Tensor gu(db.p, DType::BF16, {2 * k, t});
        ops::silu_mul_quantize_activation_int8(gu.slice(0, 0, k), gu.slice(0, k, k), f.act, nullptr);
        cuda_synchronize();
    } else {
        DeviceBuffer dg = to_device_bf16(gate);
        DeviceBuffer du = to_device_bf16(up);
        Tensor gt(dg.p, DType::BF16, {k, t});
        Tensor ut(du.p, DType::BF16, {k, t});
        ops::silu_mul_quantize_activation_int8(gt, ut, f.act, nullptr);
        cuda_synchronize();
    }
    return check_fused_quantize(ideal, k, t, f.act, joined ? "silu_mul[2K]+quantize" : "silu_mul+quantize");
}

std::vector<float> make_norm_weight(std::int32_t k, bool unit_offset, std::uint32_t seed) {
    std::vector<float> weight(k);
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(unit_offset ? 0.0F : 1.0F, 0.35F);
    for (auto& w : weight) w = normal(rng);
    round_to_bf16(weight);
    return weight;
}

// FP64 rmsnorm() of BF16-representable rows.
std::vector<double> rmsnorm_oracle(const std::vector<double>& x, const std::vector<float>& weight,
                                   std::int32_t k, std::int32_t t, double eps, bool unit_offset) {
    std::vector<double> out(x.size());
    for (std::int32_t tok = 0; tok < t; ++tok) {
        const double* xt = &x[static_cast<std::size_t>(tok) * k];
        double sum       = 0.0;
        for (std::int32_t i = 0; i < k; ++i) sum += xt[i] * xt[i];
        const double inv = 1.0 / std::sqrt(sum / k + eps);
        for (std::int32_t i = 0; i < k; ++i) {
            const double gain = unit_offset ? 1.0 + static_cast<double>(weight[i]) : weight[i];
            out[static_cast<std::size_t>(tok) * k + i] = xt[i] * inv * gain;
        }
    }
    return out;
}

// rmsnorm_residual_add: FP64 x + rmsnorm(y) against the updated BF16 x (BF16 output rounding plus
// FP32 arithmetic on operands that may cancel). With `quantize`, the INT8 activation is checked
// against the FP64 rmsnorm of the BF16 x the Op stored, as the contract composes the two Ops.
int run_rmsnorm_residual_case(std::int32_t k, std::int32_t t, bool quantize, std::uint32_t seed) {
    const auto y = make_activation(k, t, seed);
    auto x       = make_activation(k, t, seed + 500u);
    if (t > 1) { // token 1: y == 0 (make_activation) and x == 0 -> zero update, scale floor
        std::fill_n(x.begin() + static_cast<std::size_t>(k), k, 0.0F);
    }
    const auto post = make_norm_weight(k, true, seed * 31u + 7u);
    const auto pre  = make_norm_weight(k, true, seed * 37u + 9u);
    const float post_eps = 1.0e-8F;
    const float pre_eps  = 1.0e-5F;

    const std::vector<double> yd(y.begin(), y.end());
    std::vector<double> ref = rmsnorm_oracle(yd, post, k, t, post_eps, true);
    double max_term = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        max_term = std::max({max_term, std::fabs(ref[i]), std::fabs(static_cast<double>(x[i]))});
        ref[i] += x[i];
    }

    DeviceBuffer dy = to_device_bf16(y);
    DeviceBuffer dx = to_device_bf16(x);
    DeviceBuffer dpost = to_device_bf16(post);
    DeviceBuffer dpre  = to_device_bf16(pre);
    Tensor yt(dy.p, DType::BF16, {k, t});
    Tensor xt(dx.p, DType::BF16, {k, t});
    Tensor post_t(dpost.p, DType::BF16, {k});
    Tensor pre_t(dpre.p, DType::BF16, {k});
    FusedActivation f = make_fused_activation(k, t);
    if (quantize) {
        ops::rmsnorm_residual_add_quantize_activation_int8(yt, {post_t, post_eps, true}, xt,
                                                           {pre_t, pre_eps, true}, f.act, nullptr);
    } else {
        ops::rmsnorm_residual_add(yt, {post_t, post_eps, true}, xt, nullptr);
    }
    cuda_synchronize();

    const std::string label = std::string(quantize ? "rmsnorm_residual_add+quantize" : "rmsnorm_residual_add") +
                              " K=" + std::to_string(k) + " T=" + std::to_string(t);
    const std::vector<double> got = from_device_bf16(dx, x.size());
    int failures = verify_pointwise(label, got, ref,
                                    PointwiseCriterion{2.0e-6 * max_term, kGemmRelativeBf16});
    const auto y_after = from_device<std::uint16_t>(dy.p, y.size());
    for (std::size_t i = 0; i < y.size(); ++i) {
        if (y_after[i] != f32_to_bf16(y[i])) { ++failures; break; }
    }
    if (quantize) {
        failures += check_fused_quantize(rmsnorm_oracle(got, pre, k, t, pre_eps, true), k, t, f.act,
                                         "rmsnorm_residual_add+quantize");
    }
    std::cout << (failures ? "FAIL " : "ok   ") << label << "\n";
    return failures ? 1 : 0;
}

struct Case {
    std::int32_t n, k;
    std::uint32_t seed;
};

int run_gemm_case(const Case& c, const std::vector<std::int32_t>& token_list) {
    int failures = 0;
    const HostWeight hw = make_weight(c.n, c.k, c.seed);
    const DeviceWeight dw = upload(hw);
    const auto rows = select_rows(c.n, c.seed + 1);
    std::vector<double> wdec(rows.size() * static_cast<std::size_t>(c.k));
    std::vector<double> wsq(rows.size(), 0.0);
    for (std::size_t r = 0; r < rows.size(); ++r) {
        decode_row(hw, rows[r], &wdec[r * c.k]);
        for (std::int32_t i = 0; i < c.k; ++i) wsq[r] += wdec[r * c.k + i] * wdec[r * c.k + i];
    }

    for (const std::int32_t t : token_list) {
        const auto x = make_activation(c.k, t, c.seed * 7u + static_cast<std::uint32_t>(t));
        DeviceBuffer dx = to_device_bf16(x);
        Tensor xt(dx.p, DType::BF16, {c.k, t});

        const std::size_t out_count = static_cast<std::size_t>(c.n) * t;
        constexpr std::size_t kGuard = 256;
        std::vector<std::uint16_t> sentinel(out_count + kGuard, 0xffffu);
        DeviceBuffer dout_a = to_device(sentinel);
        DeviceBuffer dout_b = to_device(sentinel);
        Tensor out_a(dout_a.p, DType::BF16, {c.n, t});
        Tensor out_b(dout_b.p, DType::BF16, {c.n, t});

        DeviceBuffer ws(ops::linear_fq4_workspace_capacity_bytes(c.k, t));
        DeviceArena arena(DeviceSpan{ws.p, ws.bytes});
        // Two-step route.
        DeviceBuffer act_buf(ops::int8_activation_bytes(c.k, t));
        DeviceArena act_arena(DeviceSpan{act_buf.p, act_buf.bytes});
        const auto act = ops::int8_activation_alloc(act_arena, c.k, t);
        ops::quantize_activation_int8(xt, act, nullptr);
        ops::linear_fq4(act, dw.view, out_a, nullptr);
        // Convenience route.
        ops::linear_fq4(xt, dw.view, out_b, arena, nullptr);
        cuda_synchronize();

        const auto qs = from_device<std::int8_t>(act.q.data, static_cast<std::size_t>(c.k) * t);
        const auto sc = from_device<std::uint16_t>(act.scale.data, t);
        const auto got_a = from_device<std::uint16_t>(dout_a, out_count + kGuard);
        const auto got_b = from_device<std::uint16_t>(dout_b, out_count + kGuard);

        // Guard + finiteness over the entire output (including unsampled rows).
        std::int64_t unwritten = 0, guard_bad = 0, route_diff = 0;
        for (std::size_t i = 0; i < out_count; ++i) {
            if (!is_finite_bf16(got_a[i])) ++unwritten;
            if (got_a[i] != got_b[i]) ++route_diff;
        }
        for (std::size_t i = out_count; i < out_count + kGuard; ++i) {
            if (got_a[i] != 0xffffu || got_b[i] != 0xffffu) ++guard_bad;
        }

        std::vector<double> ref_gemm(rows.size() * t), ref_ideal(rows.size() * t),
            act_gemm(rows.size() * t), act_ideal(rows.size() * t), sd(rows.size() * t);
        std::vector<double> xdq(static_cast<std::size_t>(c.k));
        std::vector<double> xin(static_cast<std::size_t>(c.k));
        for (std::int32_t tok = 0; tok < t; ++tok) {
            const double sa = f16_bits_to_double(sc[tok]);
            for (std::int32_t i = 0; i < c.k; ++i) {
                const int unit_base = i & ~7;
                const int e         = i & 7;
                const double q =
                    qs[static_cast<std::size_t>(tok) * c.k + unit_base + stored_position(e)];
                xdq[i] = q * sa;
                xin[i] = x[static_cast<std::size_t>(tok) * c.k + i];
            }
            for (std::size_t r = 0; r < rows.size(); ++r) {
                const double* wr = &wdec[r * c.k];
                double d1 = 0.0, d2 = 0.0;
                for (std::int32_t i = 0; i < c.k; ++i) {
                    d1 += wr[i] * xdq[i];
                    d2 += wr[i] * xin[i];
                }
                ref_gemm[r * t + tok]  = d1;
                ref_ideal[r * t + tok] = d2;
                sd[r * t + tok]        = sa * std::sqrt(wsq[r] / 12.0);
                act_gemm[r * t + tok]  = bf16_to_f32(got_a[static_cast<std::size_t>(tok) * c.n + rows[r]]);
                act_ideal[r * t + tok] = bf16_to_f32(got_b[static_cast<std::size_t>(tok) * c.n + rows[r]]);
            }
        }

        const auto s_gemm = compute_reduction_stats(act_gemm.data(), ref_gemm.data(), ref_gemm.size());
        const auto s_e2e  = compute_reduction_stats(act_ideal.data(), ref_ideal.data(), ref_ideal.size());
        const auto pw = compute_pointwise_stats(
            act_gemm.data(), ref_gemm.data(), static_cast<std::int64_t>(ref_gemm.size()),
            PointwiseCriterion{kGemmAbsFractionOfMaxRef * s_gemm.maximum_absolute_reference,
                               kGemmRelativeBf16});
        const bool gemm_ok = pointwise_passes(pw, static_cast<std::int64_t>(ref_gemm.size())) &&
                             s_gemm.relative_l2 <= kGemmRelativeL2;
        double sum_err2 = 0.0, sum_exp2 = 0.0, worst_sigma = 0.0;
        bool e2e_ok = s_e2e.first_non_finite < 0;
        for (std::size_t i = 0; i < ref_ideal.size(); ++i) {
            const double err = act_ideal[i] - ref_ideal[i];
            const double bf  = kBf16RoundingRelRms * std::abs(ref_ideal[i]);
            sum_err2 += err * err;
            sum_exp2 += sd[i] * sd[i] + bf * bf;
            const double limit = kE2eSigmaCap * sd[i] + 0.00394 * std::abs(ref_ideal[i]) + 1e-30;
            worst_sigma = std::max(worst_sigma, std::abs(err) / limit);
            if (std::abs(err) > limit) e2e_ok = false;
        }
        const double agg = std::sqrt(sum_err2 / std::max(sum_exp2, 1e-300));
        if (agg > kE2eAggregateFactor) e2e_ok = false;
        const bool ok = gemm_ok && e2e_ok && unwritten == 0 && guard_bad == 0 && route_diff == 0;
        failures += ok ? 0 : 1;
        std::cout << (ok ? "ok  " : "FAIL") << " fq4 N=" << c.n << " K=" << c.k << " T=" << t
                  << " gemm_l2=" << s_gemm.relative_l2 << " gemm_ratio=" << pw.maximum_criterion_ratio
                  << " e2e_l2=" << s_e2e.relative_l2 << " e2e_rms/expected=" << agg
                  << " e2e_worst_over_cap=" << worst_sigma
                  << " unwritten=" << unwritten << " guard=" << guard_bad << " route_diff=" << route_diff
                  << "\n";
    }
    return failures;
}

// linear_fq4_split: every part against the FP64 dot of the independently decoded parent rows with
// the dequantized activation (the linear_fq4(Int8Activation) criterion), plus exact part extents.
int run_split_case(std::int32_t k, const std::vector<std::int32_t>& part_rows,
                   const std::vector<std::int32_t>& token_list, std::uint32_t seed) {
    int failures = 0;
    std::int32_t n = 0;
    for (const std::int32_t r : part_rows) n += r;
    const HostWeight hw   = make_weight(n, k, seed);
    const DeviceWeight dw = upload(hw);
    auto rows             = select_rows(n, seed + 1);
    for (std::int32_t p = 0, begin = 0; p < static_cast<std::int32_t>(part_rows.size()); ++p) {
        // both sides of every part boundary
        for (const std::int32_t r : {begin, begin + 1, begin + part_rows[p] - 2, begin + part_rows[p] - 1}) {
            rows.push_back(r);
        }
        begin += part_rows[p];
    }
    std::sort(rows.begin(), rows.end());
    rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
    std::vector<double> wdec(rows.size() * static_cast<std::size_t>(k));
    for (std::size_t r = 0; r < rows.size(); ++r) { decode_row(hw, rows[r], &wdec[r * k]); }

    for (const std::int32_t t : token_list) {
        const auto x = make_activation(k, t, seed * 7u + static_cast<std::uint32_t>(t));
        DeviceBuffer dx = to_device_bf16(x);
        Tensor xt(dx.p, DType::BF16, {k, t});
        DeviceBuffer act_buf(ops::int8_activation_bytes(k, t));
        DeviceArena act_arena(DeviceSpan{act_buf.p, act_buf.bytes});
        const auto act = ops::int8_activation_alloc(act_arena, k, t);
        ops::quantize_activation_int8(xt, act, nullptr);

        constexpr std::size_t kGuard = 256;
        std::vector<DeviceBuffer> buffers;
        std::vector<Tensor> outs;
        std::vector<Tensor*> out_ptrs;
        buffers.reserve(part_rows.size());
        outs.reserve(part_rows.size());
        for (const std::int32_t r : part_rows) {
            std::vector<std::uint16_t> sentinel(static_cast<std::size_t>(r) * t + kGuard, 0xffffu);
            buffers.push_back(to_device(sentinel));
            outs.emplace_back(buffers.back().p, DType::BF16, std::initializer_list<std::int32_t>{r, t});
        }
        for (Tensor& out : outs) out_ptrs.push_back(&out);
        ops::linear_fq4_split(act, dw.view, out_ptrs, nullptr);
        cuda_synchronize();

        const auto qs = from_device<std::int8_t>(act.q.data, static_cast<std::size_t>(k) * t);
        const auto sc = from_device<std::uint16_t>(act.scale.data, t);
        std::vector<std::vector<std::uint16_t>> got;
        std::vector<std::int32_t> part_begin;
        std::int64_t unwritten = 0, guard_bad = 0;
        std::int32_t begin = 0;
        for (std::size_t p = 0; p < part_rows.size(); ++p) {
            const std::size_t count = static_cast<std::size_t>(part_rows[p]) * t;
            got.push_back(from_device<std::uint16_t>(buffers[p], count + kGuard));
            for (std::size_t i = 0; i < count; ++i) {
                if (!is_finite_bf16(got[p][i])) ++unwritten;
            }
            for (std::size_t i = count; i < count + kGuard; ++i) {
                if (got[p][i] != 0xffffu) ++guard_bad;
            }
            part_begin.push_back(begin);
            begin += part_rows[p];
        }

        std::vector<double> ref(rows.size() * t), actual(rows.size() * t);
        std::vector<double> xdq(static_cast<std::size_t>(k));
        for (std::int32_t tok = 0; tok < t; ++tok) {
            const double sa = f16_bits_to_double(sc[tok]);
            for (std::int32_t i = 0; i < k; ++i) {
                xdq[i] = sa * qs[static_cast<std::size_t>(tok) * k + (i & ~7) + stored_position(i & 7)];
            }
            for (std::size_t r = 0; r < rows.size(); ++r) {
                double dot = 0.0;
                for (std::int32_t i = 0; i < k; ++i) dot += wdec[r * k + i] * xdq[i];
                std::size_t p = part_rows.size() - 1;
                while (rows[r] < part_begin[p]) --p;
                ref[r * t + tok]    = dot;
                actual[r * t + tok] = bf16_to_f32(
                    got[p][static_cast<std::size_t>(tok) * part_rows[p] + (rows[r] - part_begin[p])]);
            }
        }
        const auto stats = compute_reduction_stats(actual.data(), ref.data(), ref.size());
        const auto pw    = compute_pointwise_stats(
            actual.data(), ref.data(), static_cast<std::int64_t>(ref.size()),
            PointwiseCriterion{kGemmAbsFractionOfMaxRef * stats.maximum_absolute_reference,
                               kGemmRelativeBf16});
        const bool ok = pointwise_passes(pw, static_cast<std::int64_t>(ref.size())) &&
                        stats.relative_l2 <= kGemmRelativeL2 && unwritten == 0 && guard_bad == 0;
        failures += ok ? 0 : 1;
        std::cout << (ok ? "ok  " : "FAIL") << " fq4 split N=" << n << " parts=" << part_rows.size()
                  << " K=" << k << " T=" << t << " gemm_l2=" << stats.relative_l2
                  << " gemm_ratio=" << pw.maximum_criterion_ratio << " unwritten=" << unwritten
                  << " guard=" << guard_bad << "\n";
    }
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = 0;
    for (const std::int32_t t : {1, 5, 200}) { failures += run_quantizer_case(6656, t, 11u + t); }
    failures += run_quantizer_case(19968, 9, 21u);
    failures += run_quantizer_case(256, 3, 31u);

    for (const std::int32_t t : {1, 5, 200}) {
        failures += run_rmsnorm_quantize_case(6656, t, true, 41u + t);
    }
    failures += run_rmsnorm_quantize_case(6656, 9, false, 43u);
    failures += run_rmsnorm_quantize_case(256, 3, true, 45u);
    failures += run_rmsnorm_quantize_case(8192, 4, true, 47u);  // last K of the 8-warp geometry
    failures += run_rmsnorm_quantize_case(19968, 9, true, 49u); // 32-warp geometry
    failures += run_rmsnorm_quantize_case(24576, 2, false, 51u);

    for (const std::int32_t t : {1, 5, 200}) {
        failures += run_silu_mul_quantize_case(19968, t, true, 61u + t);
    }
    failures += run_silu_mul_quantize_case(19968, 9, false, 63u);
    failures += run_silu_mul_quantize_case(256, 3, true, 65u);
    failures += run_silu_mul_quantize_case(8192, 4, false, 67u);
    failures += run_silu_mul_quantize_case(24576, 2, true, 69u);

    for (const bool quantize : {false, true}) {
        for (const std::int32_t t : {1, 5, 200}) {
            failures += run_rmsnorm_residual_case(6656, t, quantize, 71u + t);
        }
        failures += run_rmsnorm_residual_case(256, 3, quantize, 73u);
        failures += run_rmsnorm_residual_case(8192, 4, quantize, 75u);
        failures += run_rmsnorm_residual_case(19968, 3, quantize, 77u);
    }

    const std::vector<std::int32_t> core{1, 2, 3, 4, 8, 17, 64, 200};
    std::vector<std::int32_t> with_boundaries = core;
    for (const std::int32_t t : {9, 16, 32, 33, 65}) with_boundaries.push_back(t);
    std::sort(with_boundaries.begin(), with_boundaries.end());
    // The tiled prefill route: both tile sizes, the last register-route T, exact and partial
    // token tiles (a partial tile is shifted back inside the extent and stores only its own part).
    const std::vector<std::int32_t> prefill{255, 256, 257, 300, 1000};

    failures += run_gemm_case({4096, 6656, 101u}, with_boundaries); // q_proj / attention gate
    failures += run_gemm_case({256, 6656, 103u}, with_boundaries);  // k_proj / v_proj
    failures += run_gemm_case({6656, 4096, 107u}, core);            // o_proj
    failures += run_gemm_case({19968, 6656, 109u}, with_boundaries); // mlp gate / up
    failures += run_gemm_case({6656, 19968, 113u}, core);           // mlp down
    failures += run_gemm_case({202048, 6656, 127u}, core);          // lm_head
    failures += run_gemm_case({4096, 6656, 131u}, prefill);
    failures += run_gemm_case({256, 6656, 137u}, prefill);
    failures += run_gemm_case({6656, 4096, 139u}, prefill);
    failures += run_gemm_case({19968, 6656, 149u}, prefill);
    failures += run_gemm_case({6656, 19968, 151u}, prefill);
    // 416 and 412 large tiles on 128 SMs: the last row tiles run as a second, small-tile launch.
    failures += run_gemm_case({6656, 4096, 157u}, {1000});
    failures += run_gemm_case({6592, 4096, 163u}, {1000});
    // Whole 2048-token chunks: 128-row tiles in full waves, and the split last wave.
    failures += run_gemm_case({19968, 6656, 167u}, {2048});
    failures += run_gemm_case({6656, 19968, 173u}, {2048});
    // Few rows: one exact 64-row tile, a shifted second tile, rows below one tile (register
    // route), a partial 128-row tile on the large grid, and a single 256-weight group.
    failures += run_gemm_case({64, 6656, 179u}, {256, 300});
    failures += run_gemm_case({96, 6656, 181u}, {257});
    failures += run_gemm_case({48, 6656, 191u}, {300});
    failures += run_gemm_case({144, 512, 193u}, {300});
    failures += run_gemm_case({2000, 256, 197u}, {1100});
    failures += run_gemm_case({4096, 512, 199u}, {2048});
    // attention parent: q, k, v, gate (every register route, and the per-range prefill launches)
    failures += run_split_case(6656, {4096, 256, 256, 4096}, {1, 5, 9, 17, 33, 64, 65, 200, 256, 257, 300, 1000, 2048}, 131u);
    failures += run_split_case(512, {128, 384}, {3, 40, 70, 300, 1500}, 137u); // few rows: narrow tiles
    failures += run_split_case(6656, {128, 6400, 128}, {2048}, 141u); // parts inside the split last wave
    failures += run_split_case(256, {2048}, {2}, 139u);            // one part
    std::cout << (failures ? "FAIL" : "OK") << " linear_fq4\n";
    return failures ? 1 : 0;
}
