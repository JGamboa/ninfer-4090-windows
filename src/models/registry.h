#pragma once

#include <string_view>

namespace ninfer::models {

// Qwen4Moe (Qwen4-35B-A3B) shares the Qwen3.5 family runtime with hyper-connection residuals,
// per-layer n-gram embeddings (PLE) and query-sparse attention; see
// docs/maintainer/qwen4-model.md.
//
// MuseGlimmer (Muse Glimmer 1.5 30B) is a dense, attention-only text model (sliding-window and
// global NoPE layers, no GDN/MoE/MTP) that lives in the same package so the Program, paged KV,
// StateImage and context machinery are shared; see docs/maintainer/muse-glimmer-model.md.
enum class Architecture { Qwen3_5, Qwen3_5Moe, Qwen4Moe, MuseGlimmer };

[[nodiscard]] Architecture resolve_architecture(std::string_view architecture,
                                                std::string_view model_type);
[[nodiscard]] std::string_view architecture_name(Architecture architecture) noexcept;

} // namespace ninfer::models
