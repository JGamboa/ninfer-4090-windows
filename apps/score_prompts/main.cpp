// Scores the token prompts of a reference run through the public Engine and writes the
// "ninfer-score-v1" JSON that tools/qwen4_ref/compare.py reads.
//
// Input: prompts.json {"prompts": [{"id": "...", "tokens": [..]}, ..]}.
// For every prompt the Engine scores tokens + [extra], so the first n-1 rows are the logprobs of
// the prompt's own tokens and the last argmax is the prediction after the final token.

#include "ninfer/engine.h"

#include <nlohmann/json.hpp>

#include <charconv>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using json = nlohmann::json;

constexpr const char* kUsage =
    "usage: ninfer-score-prompts <artifact.ninfer> --prompts <prompts.json> --output <out.json>\n"
    "       [--max-context N] [--kv-dtype bf16|int8|rk4v4-e8] [--device N] [--only id[,id...]]\n"
    "       [--extra-token T]\n";

struct Options {
    std::filesystem::path artifact;
    std::filesystem::path prompts;
    std::filesystem::path output;
    std::uint32_t max_context = 8192;
    ninfer::KvCacheStorage kv = ninfer::KvCacheStorage::BFloat16;
    int device                = 0;
    ninfer::TokenId extra     = 0;
    std::uint32_t generate    = 0; // greedy decode steps to check against the scoring argmax
    std::vector<std::string> only;
};

template <class T> T parse_integer(std::string_view text, const char* name) {
    T value{};
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size()) {
        throw std::invalid_argument(std::string("invalid ") + name + ": " + std::string(text));
    }
    return value;
}

Options parse(int argc, char** argv) {
    if (argc < 2) { throw std::invalid_argument(kUsage); }
    Options out;
    out.artifact = argv[1];
    for (int i = 2; i < argc; ++i) {
        const std::string_view option = argv[i];
        if (i + 1 >= argc) { throw std::invalid_argument(std::string(option) + " needs a value"); }
        const std::string_view value = argv[++i];
        if (option == "--prompts") {
            out.prompts = std::string(value);
        } else if (option == "--output") {
            out.output = std::string(value);
        } else if (option == "--max-context") {
            out.max_context = parse_integer<std::uint32_t>(value, "max context");
        } else if (option == "--device") {
            out.device = parse_integer<int>(value, "device");
        } else if (option == "--generate") {
            out.generate = parse_integer<std::uint32_t>(value, "generate");
        } else if (option == "--extra-token") {
            out.extra = parse_integer<ninfer::TokenId>(value, "extra token");
        } else if (option == "--only") {
            std::string rest(value);
            for (std::size_t at = 0; at <= rest.size();) {
                const auto comma = rest.find(',', at);
                out.only.push_back(rest.substr(at, comma == std::string::npos ? comma : comma - at));
                if (comma == std::string::npos) { break; }
                at = comma + 1;
            }
        } else if (option == "--kv-dtype") {
            if (value == "bf16") {
                out.kv = ninfer::KvCacheStorage::BFloat16;
            } else if (value == "int8") {
                out.kv = ninfer::KvCacheStorage::Int8Group64;
            } else if (value == "rk4v4-e8") {
                out.kv = ninfer::KvCacheStorage::RK4V4E8;
            } else {
                throw std::invalid_argument("unsupported --kv-dtype " + std::string(value));
            }
        } else {
            throw std::invalid_argument("unknown option " + std::string(option) + "\n" + kUsage);
        }
    }
    if (out.prompts.empty() || out.output.empty()) { throw std::invalid_argument(kUsage); }
    return out;
}

int run(const Options& options) {
    std::ifstream input(options.prompts);
    if (!input) { throw std::runtime_error("cannot open " + options.prompts.string()); }
    const json prompts = json::parse(input);

    const auto selected = [&](const std::string& id) {
        if (options.only.empty()) { return true; }
        for (const auto& name : options.only) {
            if (name == id) { return true; }
        }
        return false;
    };

    // Greedy continuation through the generation Engine (decode path, batched KV append).
    std::map<std::string, std::vector<ninfer::TokenId>> generated;
    if (options.generate > 0) {
        ninfer::EngineOptions gen;
        gen.artifact_path = options.artifact;
        gen.device        = options.device;
        gen.max_context   = options.max_context;
        gen.kv_capacity   = ninfer::KvCapacityPolicy::explicit_capacity(options.max_context);
        gen.kv_cache      = options.kv;
        ninfer::Engine engine(std::move(gen));
        for (const auto& prompt : prompts.at("prompts")) {
            const std::string id = prompt.at("id").get<std::string>();
            if (!selected(id)) { continue; }
            auto prepared = engine.prepare_tokens(prompt.at("tokens").get<std::vector<ninfer::TokenId>>(),
                                                  false);
            ninfer::RequestOptions request;
            request.execution.sampling.temperature = 0.0F;
            request.execution.allow_prefix_reuse   = false;
            request.execution.requested_output_tokens = options.generate;
            request.stop.include_model_defaults       = false;
            request.output.raw                        = true;
            const auto result = engine.generate(std::move(prepared), request);
            generated[id]     = result.generated_token_ids;
            std::fprintf(stderr, "generated %s: %zu tokens\n", id.c_str(),
                         result.generated_token_ids.size());
        }
    }

    ninfer::EngineOptions engine_options;
    engine_options.artifact_path = options.artifact;
    engine_options.purpose       = ninfer::EnginePurpose::CausalScoring;
    engine_options.device        = options.device;
    engine_options.max_context   = options.max_context;
    engine_options.kv_cache      = options.kv;
    ninfer::Engine engine(std::move(engine_options));

    std::fprintf(stderr, "engine ready\n");
    json out_prompts = json::array();
    for (const auto& prompt : prompts.at("prompts")) {
        const std::string id = prompt.at("id").get<std::string>();
        if (!options.only.empty()) {
            bool selected = false;
            for (const auto& name : options.only) { selected = selected || name == id; }
            if (!selected) { continue; }
        }
        auto tokens = prompt.at("tokens").get<std::vector<ninfer::TokenId>>();
        const std::size_t n = tokens.size();
        tokens.push_back(options.extra);
        const ninfer::CausalScore score = engine.score_tokens(tokens, 1, {.argmax = true});
        // Row j is the prediction after tokens[0..j]; the prompt has n-1 targets of its own.
        json logprobs = json::array();
        for (std::size_t j = 0; j + 1 < n && j < score.logprobs.size(); ++j) {
            logprobs.push_back(score.logprobs[j]);
        }
        json argmax = json::array();
        for (std::size_t j = 0; j < n && j < score.argmax.size(); ++j) {
            argmax.push_back(score.argmax[j]);
        }
        json entry{{"id", id}, {"logprobs", logprobs}, {"argmax", argmax}};
        if (const auto found = generated.find(id); found != generated.end()) {
            // Score prompt + generated tokens: argmax[n-1+i] must equal generated[i].
            auto full = prompt.at("tokens").get<std::vector<ninfer::TokenId>>();
            full.insert(full.end(), found->second.begin(), found->second.end());
            full.push_back(options.extra);
            const auto check = engine.score_tokens(full, 1, {.argmax = true});
            std::size_t matches = 0;
            std::vector<ninfer::TokenId> expected;
            for (std::size_t i = 0; i < found->second.size(); ++i) {
                const auto want = check.argmax.at(n - 1 + i);
                expected.push_back(want);
                matches += want == found->second[i] ? 1U : 0U;
            }
            entry["decode"] = {{"generated", found->second},
                               {"scoring_argmax", expected},
                               {"matches", matches},
                               {"steps", found->second.size()}};
            std::fprintf(stderr, "decode %s: %zu/%zu match scoring argmax\n", id.c_str(), matches,
                         found->second.size());
        }
        out_prompts.push_back(std::move(entry));
        std::fprintf(stderr, "scored %s (%zu tokens)\n", id.c_str(), n);
    }
    std::ofstream file(options.output, std::ios::trunc);
    if (!file) { throw std::runtime_error("cannot create " + options.output.string()); }
    file << json{{"format", "ninfer-score-v1"}, {"prompts", out_prompts}}.dump() << '\n';
    return 0;
}



} // namespace

int main(int argc, char** argv) {
    try {
        return run(parse(argc, argv));
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
