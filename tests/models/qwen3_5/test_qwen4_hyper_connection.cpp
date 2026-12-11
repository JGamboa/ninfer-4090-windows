// Composition of the Qwen4 gated residual and PLE layer (execution/hyper_connection.cpp) at the
// real Qwen4-35B-A3B shapes (H=2048, S=4, R=256, PLE width 2048), checked against FP64 evaluations
// of the transformers formulas from the represented BF16/FP8 inputs and weights. The Ops they
// compose have their own oracles (tests/ops); this checks the wiring: grouped norm -> low-rank
// projections -> gates -> stream mix, and the PLE stage including the convolution window carried
// across calls.
#include "models/qwen3_5/execution/hyper_connection.h"
#include "models/qwen3_5/execution/linear.h"
#include "models/qwen3_5/execution/workspace.h"
#include "ops/direct_bf16_weight.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include "ninfer/ops/hyper_connection.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/ple.h"

#include <cuda_fp8.h>

#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;
using namespace ninfer::models::qwen3_5;
using namespace ninfer::models::qwen3_5::execution;
using direct_bf16_weight::DeviceWeight;
using direct_bf16_weight::HostWeight;

namespace {

constexpr std::int32_t kHidden  = 2048;
constexpr std::int32_t kStreams = 4;
constexpr std::int32_t kRank    = 256;
constexpr std::int32_t kWidth   = kStreams * kHidden;
constexpr float kEps            = 1.0e-6F;
constexpr std::int32_t kBitwiseMaxTokens = 4; // fused == composed bit for bit up to here
constexpr std::int32_t kFusedMaxTokens = 8; // hyper_gated_residual_supported column limit

// Intermediates (normalized rows, projections, gates) round to BF16 several times in the Ops, so
// the composition is compared with the reduction criterion rather than pointwise.
constexpr ReductionCriterion composition_criterion() {
    return {/*relative_l2*/ 1.5e-2, /*gross_absolute*/ 1.0e-3,
            /*gross_relative_to_max_reference*/ 6.0e-2};
}

double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }
double silu(double x) { return x * sigmoid(x); }

std::vector<float> random_bf16(std::size_t n, std::uint32_t seed, float lo, float hi) {
    std::vector<float> v(n);
    fill_uniform(v, seed, lo, hi);
    round_to_bf16(v);
    return v;
}

GuardedDeviceBuffer upload_bf16(const std::vector<float>& values) {
    std::vector<std::uint16_t> encoded(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) { encoded[i] = f32_to_bf16(values[i]); }
    GuardedDeviceBuffer buffer(encoded.size() * sizeof(std::uint16_t));
    buffer.copy_from_host(encoded.data(), buffer.bytes());
    return buffer;
}

Tensor bf16_tensor(const GuardedDeviceBuffer& buffer, std::initializer_list<std::int32_t> shape) {
    return Tensor(const_cast<void*>(buffer.data()), DType::BF16, shape);
}

std::vector<double> bf16_values(const std::vector<float>& v) {
    return std::vector<double>(v.begin(), v.end());
}

// Grouped zero-centred RMSNorm of one column of `groups` groups of `d`.
std::vector<double> grouped_norm(const double* x, const float* weight, int groups, int d) {
    std::vector<double> out(static_cast<std::size_t>(groups) * d);
    for (int g = 0; g < groups; ++g) {
        double sum = 0.0;
        for (int i = 0; i < d; ++i) { sum += x[g * d + i] * x[g * d + i]; }
        const double inv = 1.0 / std::sqrt(sum / d + static_cast<double>(kEps));
        for (int i = 0; i < d; ++i) {
            out[static_cast<std::size_t>(g) * d + i] = x[g * d + i] * inv * (1.0 + weight[g * d + i]);
        }
    }
    return out;
}

// out[r] = sum_k W[r,k] * v[k]
std::vector<double> matvec(const HostWeight& w, const std::vector<double>& v) {
    std::vector<double> out(static_cast<std::size_t>(w.n), 0.0);
    for (int r = 0; r < w.n; ++r) {
        double sum = 0.0;
        for (int k = 0; k < w.k; ++k) {
            sum += static_cast<double>(bf16_to_f32(w.bits[static_cast<std::size_t>(r) * w.k + k])) *
                   v[static_cast<std::size_t>(k)];
        }
        out[static_cast<std::size_t>(r)] = sum;
    }
    return out;
}

TextConfig make_config() {
    TextConfig config;
    config.hidden_size      = kHidden;
    config.rms_norm_eps     = kEps;
    config.hyper_connection = HyperConnectionConfig{kStreams, kRank};
    PleConfig ple;
    ple.ngram_size      = 3;
    ple.heads_per_ngram = 8;
    ple.embed_dim       = 2048;
    ple.conv_kernel     = 4;
    config.ple          = ple;
    return config;
}

int gated_residual_case(std::int32_t t, bool with_inject, std::uint32_t seed) {
    const std::string label = std::string("gated_residual ") + (with_inject ? "mixer" : "final") +
                              " T=" + std::to_string(t);
    const TextConfig config = make_config();
    const auto x_host       = random_bf16(static_cast<std::size_t>(kWidth) * t, seed, -3.0F, 3.0F);
    const auto norm_host    = random_bf16(kWidth, seed + 1, -0.5F, 0.5F);
    DeviceWeight down(direct_bf16_weight::make_patterned(kRank, kWidth, seed + 2));
    DeviceWeight up(direct_bf16_weight::make_patterned(kWidth, kRank, seed + 3));
    DeviceWeight inject(direct_bf16_weight::make_patterned(kStreams, kWidth, seed + 4));

    auto dx    = upload_bf16(x_host);
    auto dnorm = upload_bf16(norm_host);
    GatedResidualParameters parameters;
    parameters.norm        = bf16_tensor(dnorm, {kWidth});
    parameters.down.weight = down.view();
    parameters.up.weight   = up.view();
    if (with_inject) { parameters.inject = LinearParameters{inject.view(), {}}; }

    GuardedDeviceBuffer dmixed(static_cast<std::size_t>(kHidden) * t * sizeof(std::uint16_t));
    DeviceBuffer dinject(static_cast<std::size_t>(kStreams) * t * sizeof(float));
    Tensor x     = bf16_tensor(dx, {kWidth, t});
    Tensor mixed = bf16_tensor(dmixed, {kHidden, t});
    Tensor inject_out(dinject.p, DType::FP32, {kStreams, t});
    WorkspaceArena workspace(256ULL << 20);
    gated_residual(config, parameters, x, mixed, with_inject ? &inject_out : nullptr, workspace,
                   nullptr);
    cuda_synchronize();

    std::vector<double> expected_mixed(static_cast<std::size_t>(kHidden) * t);
    std::vector<double> expected_inject(static_cast<std::size_t>(kStreams) * t);
    const auto x_double = bf16_values(x_host);
    for (int c = 0; c < t; ++c) {
        const auto n = grouped_norm(&x_double[static_cast<std::size_t>(c) * kWidth],
                                    norm_host.data(), kStreams, kHidden);
        auto d = matvec(down.host, n);
        for (auto& value : d) { value = silu(value / kStreams); }
        const auto logits = matvec(up.host, d);
        for (int h = 0; h < kHidden; ++h) {
            double sum = 0.0;
            for (int s = 0; s < kStreams; ++s) {
                sum += sigmoid(logits[static_cast<std::size_t>(s) * kHidden + h]) *
                       n[static_cast<std::size_t>(s) * kHidden + h];
            }
            expected_mixed[static_cast<std::size_t>(c) * kHidden + h] = sum / kStreams;
        }
        if (with_inject) {
            const auto b = matvec(inject.host, n);
            for (int s = 0; s < kStreams; ++s) {
                expected_inject[static_cast<std::size_t>(c) * kStreams + s] =
                    2.0 * sigmoid(b[static_cast<std::size_t>(s)] / kStreams);
            }
        }
    }
    int failures = verify_reduction(label + " mixed",
                                    from_device_bf16(dmixed.data(), expected_mixed.size()),
                                    expected_mixed, composition_criterion());
    failures += dmixed.verify_guards(label);
    if (with_inject) {
        failures += verify_reduction(label + " inject",
                                     from_device_f32(dinject, expected_inject.size()),
                                     expected_inject, composition_criterion());
    }
    return failures;
}

// The checkpoint's mixer formats: Q8 down and up, BF16 inject. Calls of up to kFusedMaxTokens
// columns take the fused two-launch route; wider ones compose the Ops. Both are checked against the
// FP64 formula over the decoded Q8 codes and scales, and the fused route is additionally required
// to be bitwise equal to the composed route it replaces.
void composed_gated_residual(const TextConfig& config, const GatedResidualParameters& p,
                             const Tensor& x, Tensor& mixed, Tensor* inject,
                             WorkspaceArena& workspace, cudaStream_t stream) {
    const auto streams = static_cast<std::int32_t>(config.hyper_connection->streams);
    auto scope         = workspace.scope();
    auto roots         = workspace::gated_residual(workspace, config, x.ne[1], inject != nullptr);
    ops::grouped_rmsnorm(x, p.norm, streams, config.rms_norm_eps, roots.normalized, stream);
    project(roots.normalized, p.down, roots.down, workspace, stream);
    if (inject != nullptr) {
        project(roots.normalized, *p.inject, roots.inject_logits, workspace, stream);
    }
    Tensor no_inject;
    ops::hyper_connection_gates(roots.down, roots.inject_logits, streams, roots.hidden,
                                inject != nullptr ? *inject : no_inject, stream);
    project(roots.hidden, p.up, roots.logits, workspace, stream);
    ops::hyper_connection_mix(roots.normalized, roots.logits, streams, mixed, stream);
}

int gated_residual_q8_case(std::int32_t t, bool with_inject, std::uint32_t seed) {
    const std::string label = std::string("gated_residual q8 ") + (with_inject ? "mixer" : "final") +
                              " T=" + std::to_string(t);
    const TextConfig config = make_config();
    const auto x_host       = random_bf16(static_cast<std::size_t>(kWidth) * t, seed, -6.0F, 6.0F);
    const auto norm_host    = random_bf16(kWidth, seed + 1, -0.5F, 0.5F);
    std::vector<float> down_source(static_cast<std::size_t>(kRank) * kWidth);
    std::vector<float> up_source(static_cast<std::size_t>(kWidth) * kRank);
    fill_uniform(down_source, seed + 2, -0.04F, 0.04F);
    fill_uniform(up_source, seed + 3, -0.25F, 0.25F);
    const auto down_packed = quantized_weight::pack_q8_g32_row_split(down_source, kRank, kWidth);
    const auto up_packed   = quantized_weight::pack_q8_g32_row_split(up_source, kWidth, kRank);
    DeviceBuffer down_device(down_packed.payload.size());
    DeviceBuffer up_device(up_packed.payload.size());
    down_device.copy_from_host(down_packed.payload.data(), down_packed.payload.size());
    up_device.copy_from_host(up_packed.payload.data(), up_packed.payload.size());
    DeviceWeight inject(direct_bf16_weight::make_patterned(kStreams, kWidth, seed + 4));

    auto dx    = upload_bf16(x_host);
    auto dnorm = upload_bf16(norm_host);
    GatedResidualParameters parameters;
    parameters.norm        = bf16_tensor(dnorm, {kWidth});
    parameters.down.weight = down_packed.device_weight(down_device.p);
    parameters.up.weight   = up_packed.device_weight(up_device.p);
    if (with_inject) { parameters.inject = LinearParameters{inject.view(), {}}; }
    const bool fused = ops::hyper_gated_residual_supported(
        parameters.down.weight, with_inject ? &parameters.inject->weight : nullptr,
        parameters.up.weight, t);

    GuardedDeviceBuffer dmixed(static_cast<std::size_t>(kHidden) * t * sizeof(std::uint16_t));
    GuardedDeviceBuffer dmixed_ref(static_cast<std::size_t>(kHidden) * t * sizeof(std::uint16_t));
    DeviceBuffer dinject(static_cast<std::size_t>(kStreams) * t * sizeof(float));
    DeviceBuffer dinject_ref(static_cast<std::size_t>(kStreams) * t * sizeof(float));
    Tensor x         = bf16_tensor(dx, {kWidth, t});
    Tensor mixed     = bf16_tensor(dmixed, {kHidden, t});
    Tensor mixed_ref = bf16_tensor(dmixed_ref, {kHidden, t});
    Tensor inject_out(dinject.p, DType::FP32, {kStreams, t});
    Tensor inject_ref(dinject_ref.p, DType::FP32, {kStreams, t});
    WorkspaceArena workspace(256ULL << 20);
    gated_residual(config, parameters, x, mixed, with_inject ? &inject_out : nullptr, workspace,
                   nullptr);
    composed_gated_residual(config, parameters, x, mixed_ref, with_inject ? &inject_ref : nullptr,
                            workspace, nullptr);
    cuda_synchronize();

    int failures = 0;
    if (fused != (t <= kFusedMaxTokens)) {
        std::cerr << label << ": fused-route selection disagrees with the column limit\n";
        ++failures;
    }
    // Up to four columns the composed route's mixers are the same SIMT GEMV schedules the fused
    // kernels reproduce, so the results are bitwise equal; from five columns the composed up-mixer
    // is a tensor-core tile with another summation order, and only the FP64 oracle below applies.
    if (fused && t <= kBitwiseMaxTokens) {
        const auto a = from_device<std::uint16_t>(dmixed.data(), static_cast<std::size_t>(kHidden) * t);
        const auto b = from_device<std::uint16_t>(dmixed_ref.data(), static_cast<std::size_t>(kHidden) * t);
        if (a != b) {
            std::cerr << label << ": fused mixed output differs from the composed route\n";
            ++failures;
        }
        if (with_inject) {
            const auto fa = from_device<float>(dinject.p, static_cast<std::size_t>(kStreams) * t);
            const auto fb = from_device<float>(dinject_ref.p, static_cast<std::size_t>(kStreams) * t);
            if (fa != fb) {
                std::cerr << label << ": fused inject weights differ from the composed route\n";
                ++failures;
            }
        }
    }

    const auto q8_matvec = [](const quantized_weight::PackedWeight& w, const std::vector<double>& v) {
        std::vector<double> out(static_cast<std::size_t>(w.weight.n), 0.0);
        for (int r = 0; r < w.weight.n; ++r) {
            double sum = 0.0;
            for (int k = 0; k < w.weight.k; ++k) {
                sum += quantized_weight::logical_weight_fp64(w, r, k) * v[static_cast<std::size_t>(k)];
            }
            out[static_cast<std::size_t>(r)] = sum;
        }
        return out;
    };
    std::vector<double> expected_mixed(static_cast<std::size_t>(kHidden) * t);
    std::vector<double> expected_inject(static_cast<std::size_t>(kStreams) * t);
    const auto x_double = bf16_values(x_host);
    for (int c = 0; c < t; ++c) {
        const auto n = grouped_norm(&x_double[static_cast<std::size_t>(c) * kWidth],
                                    norm_host.data(), kStreams, kHidden);
        auto d = q8_matvec(down_packed, n);
        for (auto& value : d) { value = silu(value / kStreams); }
        const auto logits = q8_matvec(up_packed, d);
        for (int h = 0; h < kHidden; ++h) {
            double sum = 0.0;
            for (int s = 0; s < kStreams; ++s) {
                sum += sigmoid(logits[static_cast<std::size_t>(s) * kHidden + h]) *
                       n[static_cast<std::size_t>(s) * kHidden + h];
            }
            expected_mixed[static_cast<std::size_t>(c) * kHidden + h] = sum / kStreams;
        }
        if (with_inject) {
            const auto b = matvec(inject.host, n);
            for (int s = 0; s < kStreams; ++s) {
                expected_inject[static_cast<std::size_t>(c) * kStreams + s] =
                    2.0 * sigmoid(b[static_cast<std::size_t>(s)] / kStreams);
            }
        }
    }
    failures += verify_reduction(label + " mixed",
                                 from_device_bf16(dmixed.data(), expected_mixed.size()),
                                 expected_mixed, composition_criterion());
    failures += dmixed.verify_guards(label);
    if (with_inject) {
        failures += verify_reduction(label + " inject",
                                     from_device_f32(dinject, expected_inject.size()),
                                     expected_inject, composition_criterion());
    }
    return failures;
}

// The one-column output projection that injects its rows into the streams (the attention and
// GDN output projections [2048,4096]: Q8, or Q5/Q6 in the dense Q5/Q6 mix) must leave the
// streams bit-equal to the projection followed by hyper_connection_inject, and both are checked
// against the FP64 evaluation over the independently decoded codes and scales.
int linear_inject_case(QType qtype, std::uint32_t seed) {
    const char* format = qtype == QType::Q8_G32_FP16   ? "q8"
                         : qtype == QType::Q6_G64_FP16 ? "q6"
                                                       : "q5";
    const std::string label = std::string("hyper_linear_inject ") + format + " [2048,4096]";
    constexpr std::int32_t kInput = 4096;
    const auto x_host     = random_bf16(kInput, seed, -3.0F, 3.0F);
    const auto state_host = random_bf16(kWidth, seed + 1, -8.0F, 8.0F);
    std::vector<float> source(static_cast<std::size_t>(kHidden) * kInput);
    fill_uniform(source, seed + 2, -0.05F, 0.05F);
    const auto packed = quantized_weight::pack_row_split_lowbit(source, kHidden, kInput, qtype);
    DeviceBuffer weight_device(packed.payload.size());
    weight_device.copy_from_host(packed.payload.data(), packed.payload.size());
    const Weight weight = packed.device_weight(weight_device.p);
    const std::vector<float> gains{0.0625F, 1.9375F, 1.0F, 0.731F};
    DeviceBuffer dgains(gains.size() * sizeof(float));
    dgains.copy_from_host(gains.data(), dgains.bytes);

    auto dx         = upload_bf16(x_host);
    auto dstate     = upload_bf16(state_host);
    auto dstate_ref = upload_bf16(state_host);
    GuardedDeviceBuffer dy(static_cast<std::size_t>(kHidden) * sizeof(std::uint16_t));
    Tensor x         = bf16_tensor(dx, {kInput, 1});
    Tensor state     = bf16_tensor(dstate, {kWidth, 1});
    Tensor state_ref = bf16_tensor(dstate_ref, {kWidth, 1});
    Tensor y         = bf16_tensor(dy, {kHidden, 1});
    Tensor inject(dgains.p, DType::FP32, {kStreams, 1});

    int failures = 0;
    if (!ops::hyper_linear_inject_supported(x, weight)) {
        std::cerr << label << ": the one-column projection is not supported\n";
        return 1;
    }
    Tensor two_columns = bf16_tensor(dx, {kInput / 2, 2});
    if (ops::hyper_linear_inject_supported(two_columns, weight)) {
        std::cerr << label << ": a call of two columns must keep the composed route\n";
        ++failures;
    }
    ops::linear(x, weight, y, nullptr);
    ops::hyper_connection_inject(y, inject, state_ref, nullptr);
    ops::hyper_linear_inject(x, weight, inject, state, nullptr);
    cuda_synchronize();
    const auto fused    = from_device<std::uint16_t>(dstate.data(), static_cast<std::size_t>(kWidth));
    const auto composed = from_device<std::uint16_t>(dstate_ref.data(), static_cast<std::size_t>(kWidth));
    if (fused != composed) {
        std::cerr << label << ": streams differ from the projection followed by the injection\n";
        ++failures;
    }
    std::vector<double> expected(static_cast<std::size_t>(kWidth));
    for (int h = 0; h < kHidden; ++h) {
        double sum = 0.0;
        for (int k = 0; k < kInput; ++k) {
            sum += quantized_weight::logical_weight_fp64(packed, h, k) *
                   static_cast<double>(x_host[static_cast<std::size_t>(k)]);
        }
        for (int s = 0; s < kStreams; ++s) {
            const std::size_t at = static_cast<std::size_t>(s) * kHidden + h;
            expected[at] = static_cast<double>(state_host[at]) +
                           static_cast<double>(gains[static_cast<std::size_t>(s)]) * sum;
        }
    }
    failures += verify_reduction(label, from_device_bf16(dstate.data(), expected.size()), expected,
                                 composition_criterion());
    failures += dstate.verify_guards(label) + dx.verify_guards(label);
    return failures;
}

constexpr std::int8_t kIq4NlLevels[16] ={-127, -104, -83, -65, -49, -35, -22, -10,
                                          1,    13,   25,  38,  53,  69,  89,  113};

double fp16_value(std::uint16_t h) {
    const int exp = (h >> 10) & 31;
    const int man = h & 1023;
    const double v = exp == 0 ? std::ldexp(static_cast<double>(man), -24)
                              : std::ldexp(1.0 + man / 1024.0, exp - 15);
    return (h >> 15) != 0 ? -v : v;
}

// `format` selects the stored table words of the gathered rows: raw E4M3FN bytes or IQ4_NL blocks
// (1152 bytes of the 2048-byte column slot). `emb` receives the independently decoded embedding.
void make_rows(ops::PleTable format, std::int32_t e, std::int32_t t, float table_scale,
               std::uint32_t seed, std::vector<std::uint8_t>& slots, std::vector<double>& emb) {
    slots.assign(static_cast<std::size_t>(e) * t, 0xFF);
    emb.assign(static_cast<std::size_t>(e) * t, 0.0);
    std::uint32_t state = seed;
    const auto next = [&] {
        state = state * 1664525U + 1013904223U;
        return state >> 8;
    };
    for (std::int32_t c = 0; c < t; ++c) {
        std::uint8_t* column = &slots[static_cast<std::size_t>(c) * e];
        double* out          = &emb[static_cast<std::size_t>(c) * e];
        if (format == ops::PleTable::Fp8E4M3) {
            for (std::int32_t i = 0; i < e; ++i) {
                auto b = static_cast<std::uint8_t>(next() & 0xFF);
                if ((b & 0x7F) == 0x7F) { b ^= 0x01; } // no NaN encodings
                column[i] = b;
                __nv_fp8_e4m3 fp8;
                fp8.__x = b;
                out[i]  = static_cast<double>(static_cast<float>(fp8)) * table_scale;
            }
            continue;
        }
        for (std::int32_t b = 0; b < e / 32; ++b) {
            std::uint8_t* block = column + static_cast<std::size_t>(b) * 18;
            // Finite binary16 scale of either sign, |d| in about [1e-3, 5e-2] so the decoded
            // embedding has the magnitude of the FP8 case.
            const std::uint16_t d = static_cast<std::uint16_t>(
                ((next() & 1) << 15) | ((next() % 4 + 8) << 10) | (next() & 1023));
            block[0] = static_cast<std::uint8_t>(d & 0xFF);
            block[1] = static_cast<std::uint8_t>(d >> 8);
            for (int j = 0; j < 16; ++j) { block[2 + j] = static_cast<std::uint8_t>(next() & 0xFF); }
            for (int j = 0; j < 32; ++j) {
                const std::uint8_t qs = block[2 + (j & 15)];
                out[b * 32 + j] = static_cast<double>(kIq4NlLevels[j < 16 ? (qs & 15) : (qs >> 4)]) *
                                  fp16_value(d) * table_scale;
            }
        }
    }
}

int ple_case(std::int32_t first, std::int32_t second, std::uint32_t seed, ops::PleTable format) {
    const std::int32_t t    = first + second;
    const std::string label = std::string("ple_layer ") +
                              (format == ops::PleTable::Fp8E4M3 ? "fp8 " : "iq4_nl ") +
                              std::to_string(first) + "+" + std::to_string(second);
    const TextConfig config = make_config();
    const std::int32_t e    = 2048;
    constexpr float table_scale = 1.0F / 64.0F;

    const auto x_host = random_bf16(static_cast<std::size_t>(kWidth) * t, seed, -2.0F, 2.0F);
    std::vector<std::uint8_t> codes;
    std::vector<double> embeddings;
    make_rows(format, e, t, table_scale, seed + 9, codes, embeddings);
    const auto key_norm   = random_bf16(kWidth, seed + 1, -0.5F, 0.5F);
    const auto query_norm = random_bf16(kWidth, seed + 2, -0.5F, 0.5F);
    const auto conv_norm  = random_bf16(kWidth, seed + 3, -0.5F, 0.5F);
    const auto conv_host  = random_bf16(static_cast<std::size_t>(4) * kWidth, seed + 4, -0.6F, 0.6F);
    DeviceWeight key_projection(direct_bf16_weight::make_patterned(kWidth, e, seed + 5));
    DeviceWeight value_projection(direct_bf16_weight::make_patterned(kHidden, e, seed + 6));

    auto dx     = upload_bf16(x_host);
    auto dkn    = upload_bf16(key_norm);
    auto dqn    = upload_bf16(query_norm);
    auto dcn    = upload_bf16(conv_norm);
    auto dconv  = upload_bf16(conv_host);
    auto dscale = upload_bf16({table_scale});
    GuardedDeviceBuffer dcodes(codes.size());
    dcodes.copy_from_host(codes.data(), codes.size());
    PleParameters parameters;
    parameters.key_norm              = bf16_tensor(dkn, {kWidth});
    parameters.query_norm            = bf16_tensor(dqn, {kWidth});
    parameters.conv_norm             = bf16_tensor(dcn, {kWidth});
    parameters.convolution           = bf16_tensor(dconv, {kWidth, 4});
    parameters.table_scale           = bf16_tensor(dscale, {1});
    parameters.format                = format;
    parameters.key_projection.weight   = key_projection.view();
    parameters.value_projection.weight = value_projection.view();

    // Two consecutive calls over [0,first) and [first,t): the second continues from the window
    // the first wrote.
    const std::size_t window_bytes = static_cast<std::size_t>(kWidth) * ops::kPleConvState * 2;
    DeviceBuffer zero_window(window_bytes);
    zero_window.fill(0);
    DeviceBuffer window(window_bytes);
    WorkspaceArena workspace(512ULL << 20);
    Tensor x_all = bf16_tensor(dx, {kWidth, t});
    for (int part = 0; part < 2; ++part) {
        const std::int32_t begin = part == 0 ? 0 : first;
        const std::int32_t count = part == 0 ? first : second;
        Tensor x_part = x_all.slice(1, begin, count);
        Tensor rows(static_cast<std::uint8_t*>(dcodes.data()) + static_cast<std::size_t>(begin) * e,
                    DType::U8, {e, count});
        PleSequenceState window_state{
            Tensor(part == 0 ? zero_window.p : window.p, DType::BF16, {kWidth, ops::kPleConvState}),
            Tensor(window.p, DType::BF16, {kWidth, ops::kPleConvState})};
        ple_layer(config, parameters, rows, x_part, window_state, workspace, nullptr);
        cuda_synchronize();
        workspace.reset();
    }

    // FP64 oracle over the whole sequence.
    std::vector<double> expected(x_host.size());
    std::vector<std::vector<double>> normalized_history; // gn per column
    std::vector<std::vector<double>> gated_history;
    const auto x_double = bf16_values(x_host);
    for (int c = 0; c < t; ++c) {
        const std::vector<double> emb(embeddings.begin() + static_cast<std::ptrdiff_t>(c) * e,
                                      embeddings.begin() + static_cast<std::ptrdiff_t>(c + 1) * e);
        const auto key_raw = matvec(key_projection.host, emb);
        const auto key = grouped_norm(key_raw.data(), key_norm.data(), kStreams, kHidden);
        const auto value = matvec(value_projection.host, emb);
        const auto query = grouped_norm(&x_double[static_cast<std::size_t>(c) * kWidth],
                                        query_norm.data(), kStreams, kHidden);
        std::vector<double> gated(static_cast<std::size_t>(kWidth));
        for (int s = 0; s < kStreams; ++s) {
            double dot = 0.0;
            for (int i = 0; i < kHidden; ++i) {
                dot += key[static_cast<std::size_t>(s) * kHidden + i] *
                       query[static_cast<std::size_t>(s) * kHidden + i];
            }
            double gamma = dot / std::sqrt(static_cast<double>(kHidden));
            gamma        = std::copysign(std::sqrt(std::max(std::abs(gamma), 1.0e-6)), gamma);
            for (int i = 0; i < kHidden; ++i) {
                gated[static_cast<std::size_t>(s) * kHidden + i] =
                    sigmoid(gamma) * value[static_cast<std::size_t>(i)];
            }
        }
        gated_history.push_back(gated);
        normalized_history.push_back(grouped_norm(gated.data(), conv_norm.data(), kStreams, kHidden));
    }
    for (int c = 0; c < t; ++c) {
        for (int ch = 0; ch < kWidth; ++ch) {
            double conv = 0.0;
            for (int k = 0; k < ops::kPleConvTaps; ++k) {
                const int source = c - (ops::kPleConvTaps - 1 - k) * ops::kPleConvDilation;
                if (source < 0) { continue; } // the initial window is zero
                conv += static_cast<double>(conv_host[static_cast<std::size_t>(k) * kWidth + ch]) *
                        normalized_history[static_cast<std::size_t>(source)][static_cast<std::size_t>(ch)];
            }
            expected[static_cast<std::size_t>(c) * kWidth + ch] =
                x_double[static_cast<std::size_t>(c) * kWidth + ch] +
                gated_history[static_cast<std::size_t>(c)][static_cast<std::size_t>(ch)] + silu(conv);
        }
    }
    int failures = verify_reduction(label, from_device_bf16(dx.data(), expected.size()), expected,
                                    composition_criterion());
    return failures + dx.verify_guards(label);
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = 0;
    try {
        for (const std::int32_t t : {1, 3, 130}) {
            failures += gated_residual_case(t, true, 100 + static_cast<std::uint32_t>(t));
        }
        failures += gated_residual_case(7, false, 300);
        // Q8 mixers: every compiled column capacity of the fused route (1, 2, 4, 8), padded
        // capacities (3, 5), the inject-free final residual, and the first composed widths.
        for (const std::int32_t t : {1, 2, 3, 4, 5, 8, 9, 48, 64}) {
            failures += gated_residual_q8_case(t, true, 400 + static_cast<std::uint32_t>(t));
        }
        failures += gated_residual_q8_case(1, false, 450);
        failures += gated_residual_q8_case(6, false, 451);
        failures += linear_inject_case(QType::Q8_G32_FP16, 470);
        failures += linear_inject_case(QType::Q5_G64_FP16, 480);
        failures += linear_inject_case(QType::Q6_G64_FP16, 490);
        // Splits well inside the 9-column window, exactly on it, and past it.
        for (const auto format : {ops::PleTable::Fp8E4M3, ops::PleTable::Iq4Nl}) {
            failures += ple_case(4, 6, 500, format);
            failures += ple_case(9, 14, 600, format);
            failures += ple_case(1, 1, 700, format);
        }
    } catch (const std::exception& error) {
        std::cerr << "exception: " << error.what() << "\n";
        return 1;
    }
    if (failures != 0) { return 1; }
    std::cout << "PASS: qwen4 hyper connection composition\n";
    return 0;
}
