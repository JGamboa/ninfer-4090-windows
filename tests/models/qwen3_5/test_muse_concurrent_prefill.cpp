// Concurrent staged Prefill through the public Engine (real artifact).
//
// Usage: ninfer_muse_concurrent_prefill_test [<artifact.ninfer>]
//        (or NINFER_MUSE_DFLASH2_ARTIFACT). Skips (77) without an artifact or when the GPU cannot
//        hold the engine; runs on the repository's own documentation text, no other input.
//
// Contract under test: a request's greedy tokens do not depend on the other requests whose Prefill
// steps run between its own. Three prompts of several Prefill chunks are generated one at a time and
// then submitted together on one three-lane engine. The chunk boundaries are the same in both runs,
// so the first generated tokens must be equal. A Program-wide value that is bound only at admission
// (the KV table row, for one) makes a later step of one lane address another lane's state.
#include "ninfer/engine.h"

#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

namespace {

constexpr std::uint32_t kLanes        = 3;
constexpr std::uint32_t kPrefillChunk = 256;
constexpr std::uint32_t kOutputTokens = 8;
constexpr int kRepetitions            = 3;

std::string read_text(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { throw std::runtime_error("cannot read " + path); }
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

ninfer::RequestOptions greedy() {
    ninfer::RequestOptions request;
    request.execution.requested_output_tokens = kOutputTokens;
    request.execution.sampling.temperature    = 0.0F;
    request.execution.allow_prefix_reuse      = false;
    return request;
}

} // namespace

int main(int argc, char** argv) {
    std::string artifact = argc > 1 ? argv[1] : "";
    if (artifact.empty() && std::getenv("NINFER_MUSE_DFLASH2_ARTIFACT") != nullptr) {
        artifact = std::getenv("NINFER_MUSE_DFLASH2_ARTIFACT");
    }
    if (artifact.empty()) {
        std::cout << "SKIP: pass <artifact.ninfer> or set NINFER_MUSE_DFLASH2_ARTIFACT\n";
        return 77;
    }
    try {
        const std::string doc = read_text(std::string(NINFER_SOURCE_DIR) +
                                          "/docs/maintainer/muse-glimmer-model.md");
        ninfer::EngineOptions options;
        options.artifact_path   = artifact;
        options.max_context     = 8192;
        options.kv_capacity     = ninfer::KvCapacityPolicy::explicit_capacity(3 * 8192);
        options.max_concurrency = kLanes;
        options.prefill_chunk   = kPrefillChunk;
        ninfer::Engine engine(std::move(options));

        // Each prompt is a different part of the text with its own instruction at the end, so a
        // lane that loses its tail or reads another lane's state changes its answer.
        const char* instructions[kLanes] = {
            "\n\nReply with the single word ALPHA and nothing else. Answer:",
            "\n\nCount from one to eight in French. Answer:",
            "\n\nWrite the first eight prime numbers. Answer:"};
        std::vector<std::vector<ninfer::TokenId>> prompts;
        for (std::uint32_t lane = 0; lane < kLanes; ++lane) {
            auto ids = engine.tokenize_text(doc.substr(4000 + 9000 * lane, 5000) +
                                            instructions[lane]);
            constexpr ninfer::TokenId kBos = 200000;
            ids.insert(ids.begin(), kBos);
            prompts.push_back(std::move(ids));
        }

        std::vector<std::vector<ninfer::TokenId>> alone;
        for (const auto& prompt : prompts) {
            alone.push_back(
                engine.generate(engine.prepare_tokens(prompt, false), greedy()).generated_token_ids);
        }
        int failures = 0;
        for (int repetition = 0; repetition < kRepetitions; ++repetition) {
            std::vector<ninfer::GenerationHandle> handles;
            for (const auto& prompt : prompts) {
                handles.push_back(engine.submit(engine.prepare_tokens(prompt, false), greedy()));
            }
            for (std::uint32_t lane = 0; lane < kLanes; ++lane) {
                const auto together = handles[lane].wait().generated_token_ids;
                if (together != alone[lane]) {
                    std::cerr << "repetition " << repetition << " prompt " << lane << " ("
                              << prompts[lane].size()
                              << " tokens): concurrent output differs from the solo output\n";
                    ++failures;
                }
            }
        }
        if (failures != 0) { return 1; }
        std::cout << "PASS\n";
        return 0;
    } catch (const std::exception& e) {
        const std::string message = e.what();
        if (message.find("available for runtime") != std::string::npos ||
            message.find("out of memory") != std::string::npos) {
            std::cout << "SKIP: GPU memory insufficient: " << message << '\n';
            return 77;
        }
        std::cerr << "error: " << message << '\n';
        return 2;
    }
}
