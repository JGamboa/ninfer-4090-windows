#include "core/weight.h"
#include "ops/linear/linear_test_common.h"

#include <array>
#include <exception>
#include <iostream>

namespace {

using namespace ninfer;
using namespace ninfer::test::linear;
using ninfer::ops::LinearPolicy;

// The Q8 A8G32 prefill route (docs/maintainer/op-development.md section 6.5): a registered Q8
// geometry with an AllowA8 permission quantizes its activation from 129 columns on.
int q8_a8_conformance() {
    int failures = 0;
    // Qwen4 out-proj [2048, 4096]. Both sides of the 129 boundary, one and several token tiles
    // (64- and 128-token tiles), partial last tiles, captured replays and the A16Only policy.
    constexpr std::array narrow{
        Invocation{1, CallForm::Policy, LinearPolicy::AllowA8},
        Invocation{128, CallForm::Policy, LinearPolicy::AllowA8},
        Invocation{300, CallForm::Policy, LinearPolicy::A16Only},
        Invocation{1024, CallForm::Policy, LinearPolicy::A16Only},
    };
    failures += run_shape("Q8_A8 below the boundary", ActivationCompute::A16,
                          make_q8_g32_fp16_weight,
                          {2048, 4096, 601U, Comparison::Sampled, true, narrow});
    constexpr std::array wide{
        Invocation{129, CallForm::Policy, LinearPolicy::AllowA8},
        Invocation{130, CallForm::Policy, LinearPolicy::AllowA8},
        Invocation{191, CallForm::Policy, LinearPolicy::AllowA8},
        Invocation{192, CallForm::Policy, LinearPolicy::AllowA8},
        Invocation{193, CallForm::Policy, LinearPolicy::AllowA8},
        Invocation{255, CallForm::Policy, LinearPolicy::AllowA4},
        Invocation{257, CallForm::Policy, LinearPolicy::AllowA8},
        Invocation{513, CallForm::Policy, LinearPolicy::AllowA8},
        Invocation{1023, CallForm::Policy, LinearPolicy::AllowA8},
        Invocation{1024, CallForm::Policy, LinearPolicy::AllowA8, true},
        Invocation{2048, CallForm::Policy, LinearPolicy::AllowA8},
        Invocation{2049, CallForm::Policy, LinearPolicy::AllowA8},
    };
    failures += run_shape("Q8_A8", ActivationCompute::A8G32, make_q8_g32_fp16_weight,
                          {2048, 4096, 607U, Comparison::Sampled, true, wide});
    failures += run_shape("Q8_A8 full", ActivationCompute::A8G32, make_q8_g32_fp16_weight,
                          {2048, 4096, 613U, Comparison::Full, true,
                           std::array{Invocation{200, CallForm::Policy, LinearPolicy::AllowA8}}});
    failures += verify_workspace_envelopes(QType::Q8_G32_FP16, 2048, 4096);
    return failures;
}

} // namespace

int main() {
    if (!ninfer::test::linear::cuda_available()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        const int failures = q8_a8_conformance();
        std::cout << (failures == 0 ? "OK" : "FAIL") << " Q8_A8 Linear\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "Q8_A8 Linear: " << error.what() << '\n';
        return 1;
    }
}
