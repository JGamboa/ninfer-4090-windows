#pragma once

#include "core/weight.h"

namespace ninfer::ops::detail {

// The routed codec profiles the SparseMoe Op implements: a Q4 gate/up bank with a Q4, Q5 or Q6
// down bank (the main profiles), and Q8 for both (the MTP profile).
[[nodiscard]] constexpr bool sparse_moe_main_profile(QType routed_gate_up,
                                                     QType routed_down) noexcept {
    return routed_gate_up == QType::Q4_G64_FP16 &&
           (routed_down == QType::Q4_G64_FP16 || routed_down == QType::Q5_G64_FP16 ||
            routed_down == QType::Q6_G64_FP16);
}

[[nodiscard]] constexpr bool sparse_moe_mtp_profile(QType routed_gate_up,
                                                    QType routed_down) noexcept {
    return routed_gate_up == QType::Q8_G32_FP16 && routed_down == QType::Q8_G32_FP16;
}

} // namespace ninfer::ops::detail
