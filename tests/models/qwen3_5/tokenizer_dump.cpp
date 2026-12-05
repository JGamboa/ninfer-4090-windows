// Oracle driver: encodes a JSON array of strings with the NInfer Qwen tokenizer and writes the id
// sequences as a JSON array of arrays, for comparison against the HF tokenizers reference.
// Usage: tokenizer_dump <tokenizer.json> <tokenizer_config.json> <corpus.json> <out.json>
// Exits 77 (skip) when called without arguments so ctest treats it as a manual tool.
#include "models/qwen3_5/frontend/tokenizer.h"

#include <nlohmann/json.hpp>

#include <fstream>
#include <iostream>
#include <iterator>
#include <string>

namespace fi = ninfer::models::qwen3_5::frontend;

namespace {
std::string slurp(const char* path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { throw std::runtime_error(std::string("cannot open ") + path); }
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 5) { return 77; }
    try {
        const std::string tokenizer_json = slurp(argv[1]);
        const std::string config_json    = slurp(argv[2]);
        const fi::Tokenizer tokenizer({tokenizer_json, config_json, R"({"eos_token_id":0})"});
        const auto corpus = nlohmann::json::parse(slurp(argv[3]));
        nlohmann::json out = nlohmann::json::array();
        for (const auto& text : corpus) {
            out.push_back(tokenizer.encode(text.get<std::string>()));
        }
        std::ofstream(argv[4], std::ios::binary) << out.dump();
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << "\n";
        return 1;
    }
    return 0;
}
