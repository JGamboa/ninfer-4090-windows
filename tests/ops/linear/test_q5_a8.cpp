#include "core/weight.h"
#include "ops/linear/linear_test_common.h"

#include <array>
#include <exception>
#include <iostream>

namespace {

using namespace ninfer;
using namespace ninfer::test::linear;
using ninfer::ops::LinearPolicy;

// The Q5 A8 prefill route of the Qwen4 mixer output projection [2048, 4096]
// (docs/maintainer/op-development.md section 6.4): with an AllowA8 permission the activation is
// quantized per token and 64-column group from 129 columns on; the oracle applies that
// quantization to the represented activation and multiplies the independently decoded Q5 weights
// in FP64, so the A16 criterion holds. Q6 [2048, 4096] has the same profile.
int q5_a8_conformance() {
    int failures = 0;
    // Below the boundary (A16 under AllowA8: decode, verify and short prefill chunks) and the
    // A16Only policy at prefill widths.
    constexpr std::array narrow{
        Invocation{1, CallForm::Policy, LinearPolicy::AllowA8},
        Invocation{6, CallForm::Policy, LinearPolicy::AllowA8},
        Invocation{127, CallForm::Policy, LinearPolicy::AllowA8},
        Invocation{128, CallForm::Policy, LinearPolicy::AllowA8},
        Invocation{300, CallForm::Policy, LinearPolicy::A16Only},
        Invocation{1024, CallForm::Policy, LinearPolicy::A16Only},
    };
    failures += run_shape("Q5_A8 below the boundary", ActivationCompute::A16,
                          make_q5_g64_fp16_weight,
                          {2048, 4096, 701U, Comparison::Sampled, true, narrow});
    // From the boundary: one and several 128-token tiles, partial last tiles, AllowA4 (which
    // includes the A8 permission), a captured replay and the prefill chunk widths.
    constexpr std::array wide{
        Invocation{129, CallForm::Policy, LinearPolicy::AllowA8},
        Invocation{130, CallForm::Policy, LinearPolicy::AllowA8},
        Invocation{191, CallForm::Policy, LinearPolicy::AllowA8},
        Invocation{256, CallForm::Policy, LinearPolicy::AllowA8},
        Invocation{257, CallForm::Policy, LinearPolicy::AllowA4},
        Invocation{513, CallForm::Policy, LinearPolicy::AllowA8},
        Invocation{1024, CallForm::Policy, LinearPolicy::AllowA8, true},
        Invocation{4096, CallForm::Policy, LinearPolicy::AllowA8},
    };
    failures += run_shape("Q5_A8", ActivationCompute::A8G64, make_q5_g64_fp16_weight,
                          {2048, 4096, 709U, Comparison::Sampled, true, wide});
    failures += run_shape("Q5_A8 full", ActivationCompute::A8G64, make_q5_g64_fp16_weight,
                          {2048, 4096, 719U, Comparison::Full, true,
                           std::array{Invocation{200, CallForm::Policy, LinearPolicy::AllowA8}}});
    failures += verify_workspace_envelopes(QType::Q5_G64_FP16, 2048, 4096);

    // Q6 [2048, 4096] (the RCO output projections): the same profile over the six-bit codes
    // (four low bits and two high-plane bits per value).
    failures += run_shape("Q6_A8 below the boundary", ActivationCompute::A16,
                          make_q6_g64_fp16_weight,
                          {2048, 4096, 727U, Comparison::Sampled, true, narrow});
    failures += run_shape("Q6_A8", ActivationCompute::A8G64, make_q6_g64_fp16_weight,
                          {2048, 4096, 733U, Comparison::Sampled, true, wide});
    failures += run_shape("Q6_A8 full", ActivationCompute::A8G64, make_q6_g64_fp16_weight,
                          {2048, 4096, 739U, Comparison::Full, true,
                           std::array{Invocation{200, CallForm::Policy, LinearPolicy::AllowA8}}});
    failures += verify_workspace_envelopes(QType::Q6_G64_FP16, 2048, 4096);
    return failures;
}

} // namespace

int main() {
    if (!ninfer::test::linear::cuda_available()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        const int failures = q5_a8_conformance();
        std::cout << (failures == 0 ? "OK" : "FAIL") << " Q5_A8 Linear\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "Q5_A8 Linear: " << error.what() << '\n';
        return 1;
    }
}
