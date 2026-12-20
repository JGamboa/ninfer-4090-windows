#include "models/registry.h"

#include <stdexcept>
#include <string>

namespace ninfer::models {

Architecture resolve_architecture(std::string_view architecture, std::string_view model_type) {
    if (architecture == "Qwen3_5ForCausalLM" && model_type == "qwen3_5_text") {
        return Architecture::Qwen3_5;
    }
    if (architecture == "Qwen3_5MoeForCausalLM" && model_type == "qwen3_5_moe_text") {
        return Architecture::Qwen3_5Moe;
    }
    if (architecture == "Qwen4MoeForCausalLM" && model_type == "qwen4_moe_text") {
        return Architecture::Qwen4Moe;
    }
    if ((architecture == "MuseGlimmerForConditionalGeneration" || architecture == "MuseGlimmerForCausalLM") &&
        (model_type == "muse_glimmer" || model_type == "muse_glimmer_text")) {
        return Architecture::MuseGlimmer;
    }
    throw std::invalid_argument("unsupported architecture/config pair " +
                                std::string(architecture) + "/" + std::string(model_type));
}

std::string_view architecture_name(Architecture architecture) noexcept {
    switch (architecture) {
    case Architecture::Qwen3_5:
        return "Qwen3_5ForCausalLM";
    case Architecture::Qwen3_5Moe:
        return "Qwen3_5MoeForCausalLM";
    case Architecture::Qwen4Moe:
        return "Qwen4MoeForCausalLM";
    case Architecture::MuseGlimmer:
        return "MuseGlimmerForConditionalGeneration";
    }
    return {};
}

} // namespace ninfer::models
