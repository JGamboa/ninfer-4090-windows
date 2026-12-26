#include "core/weight.h"
#include "ops/linear_swiglu/linear_swiglu_test_common.h"

#include <exception>
#include <iostream>
#include <vector>

// Qwen3.5-4B gate/up [18432,2560] in Q5: the composed (projection + SiLU product) route.
int main() {
    using namespace ninfer;
    using namespace ninfer::test::linear_swiglu;

    try {
        std::vector<std::int32_t> tokens;
        for (int t = 1; t <= 40; ++t) tokens.push_back(t);
        for (int t : {64, 65, 112, 113, 129, 257, 1024}) tokens.push_back(t);
        const std::vector<std::int32_t> graphs{1, 8, 16, 65};
        int failures = run_profile(
            "LinearSwiGLU Q5_A16 4B",
            {QType::Q5_G64_FP16, 18432, 2560, 9216, 1607U, ActivationCompute::A16}, tokens, graphs);
        // AllowA8 from 129 columns on: the documented A8 quantization. Narrower widths run the A16
        // route covered above. Known limit of that composed route: gate and up are rounded to BF16
        // before the SiLU product, so on the outlier-heavy A8 fixture one element at T=64/128
        // exceeds the fused-kernel max-error bound by 1.4 % (0.3259 against 0.3213).
        failures += run_profile(
            "LinearSwiGLU Q5_A8 4B",
            {QType::Q5_G64_FP16, 18432, 2560, 9216, 1613U, ActivationCompute::A8G64},
            std::vector<std::int32_t>{129, 130, 256, 300, 1024},
            std::vector<std::int32_t>{129, 300});
        std::cout << (failures == 0 ? "OK" : "FAIL") << " LinearSwiGLU Q5_A16 correctness\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "LinearSwiGLU Q5_A16 test failed: " << error.what() << '\n';
        return 1;
    }
}
