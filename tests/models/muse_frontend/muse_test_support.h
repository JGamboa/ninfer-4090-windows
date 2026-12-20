#pragma once

// Shared helpers for the Muse Glimmer frontend tests. The real tokenizer and chat template come
// from the checkpoint directory (NINFER_MUSE_MODEL_DIR); a test exits 77 (skip) without it.

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>

namespace muse_test {

inline std::string slurp(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { throw std::runtime_error("cannot open " + path.string()); }
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

inline std::filesystem::path fixture_dir() {
    return std::filesystem::path(NINFER_SOURCE_DIR) / "tests" / "fixtures" / "muse";
}

// Directory holding tokenizer.json, tokenizer_config.json, generation_config.json and the
// chat template. Empty when the checkpoint is not available.
inline std::filesystem::path model_dir() {
    std::filesystem::path dir = "E:/LLM/muse-src/int4";
    if (const char* env = std::getenv("NINFER_MUSE_MODEL_DIR")) { dir = env; }
    return std::filesystem::exists(dir / "tokenizer.json") ? dir : std::filesystem::path();
}

inline std::filesystem::path template_path(const std::filesystem::path& dir) {
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
        if (entry.path().extension() == ".jinja") { return entry.path(); }
    }
    return {};
}

} // namespace muse_test
