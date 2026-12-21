#pragma once

#include "models/registry.h"

#include <cstdint>

namespace ninfer::models::qwen3_5 {

// Startup defaults a model supplies to Engine scheduling when the corresponding option is left
// automatic. They are measured choices per architecture, not derived from the artifact.
struct SchedulingProfile {
    // Prompt tokens of one full prefill unit.
    std::uint32_t prefill_chunk = 1024;
};

[[nodiscard]] constexpr SchedulingProfile scheduling_profile(Architecture architecture) noexcept {
    switch (architecture) {
    case Architecture::MuseGlimmer:
        // Measured on RTX 4090 (int4 + DFlash-2): a 2048-token unit prefills a 65K prompt about
        // 4 % faster than 1024 (13.0 s vs 13.55 s), but its workspace takes 142K tokens of shared
        // KV capacity at 4 lanes x 262144 (798K -> 656K) and no longer fits 8 lanes x 131072.
        // Context capacity is worth more than that step, so the unit stays 1024.
    case Architecture::Qwen3_5:
    case Architecture::Qwen3_5Moe:
    case Architecture::Qwen4Moe:
        break;
    }
    return SchedulingProfile{};
}

} // namespace ninfer::models::qwen3_5
