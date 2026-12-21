#pragma once

#include "models/registry.h"

#include <cstdint>

namespace ninfer::models::qwen3_5 {

// Startup defaults a model supplies to Engine scheduling when the corresponding option is left
// automatic. They are measured choices per architecture, not derived from the artifact.
struct SchedulingProfile {
    // Prompt tokens of one full prefill unit.
    std::uint32_t prefill_chunk = 1024;
    // A wider unit the Engine plans instead when its workspace comes out of memory slack, that is
    // when it costs no KV capacity (runtime/engine/kv_capacity.h, resolve_without_capacity_loss).
    // 0: the model has none.
    std::uint32_t wide_prefill_chunk = 0;
};

[[nodiscard]] constexpr SchedulingProfile scheduling_profile(Architecture architecture) noexcept {
    switch (architecture) {
    case Architecture::MuseGlimmer:
        // Measured on RTX 4090 (int4): a 2048-token unit prefills 4-6 % faster than 1024 (7310
        // against 6996 tok/s on a 3.5K prompt, 13.0 s against 13.55 s on 65K), but its workspace
        // is about 172 MiB larger. With every lane already at max_context (one or two lanes of
        // 262144) that memory is slack; at 4 lanes x 262144 it would cost 142K tokens of shared
        // KV capacity (798K -> 656K) and 8 lanes x 131072 would not start. So the wide unit is
        // offered and the Engine takes it only when it costs no capacity.
        return SchedulingProfile{.prefill_chunk = 1024, .wide_prefill_chunk = 2048};
    case Architecture::Qwen3_5:
    case Architecture::Qwen3_5Moe:
    case Architecture::Qwen4Moe:
        break;
    }
    return SchedulingProfile{};
}

} // namespace ninfer::models::qwen3_5
