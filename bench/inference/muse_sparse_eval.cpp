// Quality/speed harness for the Muse Glimmer block-sparse global attention
// (docs/maintainer/muse-attention.md, "Block-sparse global attention"). Public Engine only.
//
//   tokenize  raw text -> I32 token ids
//   score     CausalScoring over a token file: per-target logprob and argmax (prefill route)
//   generate  raw-token continuation (decode route; sampling or greedy), prompt + new ids out
//   chat      one user message through the chat template (needle / retrieval prompts)
//
// Every command prints one JSON line with the measured facts on stdout.
#include "ninfer/engine.h"
#include "product/global_attention_options.h"
#include "product/speculative_options.h"

#include <nlohmann/json.hpp>

#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using json  = nlohmann::json;
using Clock = std::chrono::steady_clock;

constexpr const char* kUsage =
    "usage: ninfer_muse_sparse_eval <model.ninfer> <command> [options]\n"
    "  tokenize --text FILE --out IDS [--tokens N]\n"
    "  score    --ids IDS --out SCORE [--tokens N] [--first-target N]\n"
    "  generate --ids IDS --out IDS2 [--tokens N] [--max-new N] [--temperature F] [--seed N]\n"
    "  chat     --prompt-file FILE [--max-new N] [--no-thinking]\n"
    "common: [--max-context N] [--prefill-chunk N] [--kv-dtype int4|bf16]\n"
    "        [--global-attention exact|sparse] [--sparse-attention SPEC]\n"
    "        [--spec dflash2 --draft-tokens K] [--no-cuda-graph]\n"
    "IDS is raw little-endian I32. SCORE is I32 n, then n F32 logprobs, n I32 argmax and\n"
    "n I32 target ids.\n";

struct Options {
    std::filesystem::path artifact;
    std::string command;
    std::filesystem::path text, ids, out, prompt_file;
    std::uint32_t tokens        = 0; // 0: whole file
    std::uint32_t first_target  = 1;
    std::uint32_t max_new       = 64;
    float temperature           = 0.0F;
    std::uint64_t seed          = 1;
    bool no_thinking            = false;
    std::uint32_t max_context   = 0; // 0: fit the input
    std::uint32_t prefill_chunk = 1024;
    ninfer::KvCacheStorage kv   = ninfer::KvCacheStorage::Int4Group32;
    ninfer::GlobalAttentionOptions global_attention;
    ninfer::SpeculativeOptions speculative;
    bool use_cuda_graph = true;
};

template <class T> T parse_number(std::string_view text, const char* name) {
    T value{};
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size()) {
        throw std::invalid_argument(std::string("invalid ") + name + ": " + std::string(text));
    }
    return value;
}

Options parse(int argc, char** argv) {
    if (argc < 3) { throw std::invalid_argument(kUsage); }
    Options o;
    o.artifact = argv[1];
    o.command  = argv[2];
    for (int i = 3; i < argc; ++i) {
        const std::string_view a = argv[i];
        const auto value = [&]() -> std::string_view {
            if (i + 1 >= argc) { throw std::invalid_argument("missing value for " + std::string(a)); }
            return argv[++i];
        };
        if (a == "--text") {
            o.text = value();
        } else if (a == "--ids") {
            o.ids = value();
        } else if (a == "--out") {
            o.out = value();
        } else if (a == "--prompt-file") {
            o.prompt_file = value();
        } else if (a == "--tokens") {
            o.tokens = parse_number<std::uint32_t>(value(), "tokens");
        } else if (a == "--first-target") {
            o.first_target = parse_number<std::uint32_t>(value(), "first-target");
        } else if (a == "--max-new") {
            o.max_new = parse_number<std::uint32_t>(value(), "max-new");
        } else if (a == "--temperature") {
            o.temperature = std::stof(std::string(value()));
        } else if (a == "--seed") {
            o.seed = parse_number<std::uint64_t>(value(), "seed");
        } else if (a == "--no-thinking") {
            o.no_thinking = true;
        } else if (a == "--max-context") {
            o.max_context = parse_number<std::uint32_t>(value(), "max-context");
        } else if (a == "--prefill-chunk") {
            o.prefill_chunk = parse_number<std::uint32_t>(value(), "prefill-chunk");
        } else if (a == "--kv-dtype") {
            const std::string_view v = value();
            if (v == "int4") {
                o.kv = ninfer::KvCacheStorage::Int4Group32;
            } else if (v == "bf16") {
                o.kv = ninfer::KvCacheStorage::BFloat16;
            } else {
                throw std::invalid_argument("--kv-dtype must be int4 or bf16");
            }
        } else if (a == "--global-attention") {
            o.global_attention.mode = ninfer::product::parse_global_attention_mode(value());
        } else if (a == "--sparse-attention") {
            ninfer::product::parse_sparse_attention_spec(value(), o.global_attention);
        } else if (a == "--spec") {
            o.speculative.backend = ninfer::product::parse_speculative_backend(value());
        } else if (a == "--draft-tokens") {
            o.speculative.draft_tokens = parse_number<std::uint32_t>(value(), "draft-tokens");
        } else if (a == "--no-cuda-graph") {
            o.use_cuda_graph = false;
        } else {
            throw std::invalid_argument("unknown option " + std::string(a) + "\n" + kUsage);
        }
    }
    return o;
}

std::vector<ninfer::TokenId> read_ids(const std::filesystem::path& path, std::uint32_t limit) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) { throw std::runtime_error("cannot open " + path.string()); }
    const std::streamsize bytes = file.tellg();
    file.seekg(0);
    std::vector<ninfer::TokenId> ids(static_cast<std::size_t>(bytes) / sizeof(ninfer::TokenId));
    file.read(reinterpret_cast<char*>(ids.data()),
              static_cast<std::streamsize>(ids.size() * sizeof(ninfer::TokenId)));
    if (limit != 0) {
        if (ids.size() < limit) {
            throw std::invalid_argument(path.string() + " holds fewer than --tokens ids");
        }
        ids.resize(limit);
    }
    return ids;
}

void write_ids(const std::filesystem::path& path, const std::vector<ninfer::TokenId>& ids) {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (!file) { throw std::runtime_error("cannot create " + path.string()); }
    file.write(reinterpret_cast<const char*>(ids.data()),
               static_cast<std::streamsize>(ids.size() * sizeof(ninfer::TokenId)));
}

std::string read_text(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) { throw std::runtime_error("cannot open " + path.string()); }
    std::ostringstream text;
    text << file.rdbuf();
    return text.str();
}

ninfer::EngineOptions engine_options(const Options& o, ninfer::EnginePurpose purpose,
                                     std::uint32_t need_context) {
    ninfer::EngineOptions e;
    e.artifact_path         = o.artifact;
    e.purpose               = purpose;
    e.max_context           = o.max_context != 0 ? o.max_context : (need_context + 63U) / 64U * 64U;
    e.kv_capacity           = ninfer::KvCapacityPolicy::explicit_capacity(e.max_context);
    e.prefill_chunk         = o.prefill_chunk;
    e.kv_cache              = o.kv;
    e.global_attention      = o.global_attention;
    e.use_cuda_graph        = o.use_cuda_graph;
    e.context_cache.enabled = false;
    if (purpose == ninfer::EnginePurpose::Generation) { e.speculative = o.speculative; }
    return e;
}

json base_report(const Options& o, const ninfer::Engine& engine) {
    return json{{"command", o.command},
                {"global_attention", ninfer::product::global_attention_description(o.global_attention)},
                {"max_context", engine.options().max_context},
                {"prefill_chunk", engine.options().prefill_chunk},
                {"kv_payload_bytes", engine.memory_summary().kv_payload_bytes}};
}

void add_generation(json& report, const ninfer::GenerationResult& r) {
    report["prompt_tokens"]    = r.prompt.prompt_tokens;
    report["generated_tokens"] = r.generated_token_ids.size();
    report["prefill_seconds"]  = r.timings.prefill_seconds;
    report["decode_seconds"]   = r.timings.decode_seconds;
    report["prefill_tok_s"] =
        r.timings.prefill_seconds > 0 ? r.prompt.prompt_tokens / r.timings.prefill_seconds : 0.0;
    report["decode_tok_s"] = r.timings.decode_seconds > 0
                                 ? r.generated_token_ids.size() / r.timings.decode_seconds
                                 : 0.0;
    report["decode_rounds"] = r.engine_timing.decode_rounds;
    report["decode_ms_per_round"] =
        r.engine_timing.decode_rounds > 0
            ? 1000.0 * r.timings.decode_seconds / static_cast<double>(r.engine_timing.decode_rounds)
            : 0.0;
    if (r.speculative.enabled) {
        report["spec_rounds"]   = r.speculative.rounds;
        report["spec_drafted"]  = r.speculative.drafted_tokens;
        report["spec_accepted"] = r.speculative.accepted_tokens;
        report["spec_accept_rate"] =
            r.speculative.drafted_tokens > 0
                ? static_cast<double>(r.speculative.accepted_tokens) / r.speculative.drafted_tokens
                : 0.0;
        report["spec_tokens_per_round"] =
            r.speculative.rounds > 0
                ? static_cast<double>(r.generated_token_ids.size()) / r.speculative.rounds
                : 0.0;
    }
}

int run(const Options& o) {
    if (o.command == "tokenize") {
        ninfer::Engine engine(engine_options(o, ninfer::EnginePurpose::CausalScoring, 2048));
        std::vector<ninfer::TokenId> ids = engine.tokenize_text(read_text(o.text));
        if (o.tokens != 0) {
            if (ids.size() < o.tokens) { throw std::invalid_argument("text is shorter than --tokens"); }
            ids.resize(o.tokens);
        }
        write_ids(o.out, ids);
        std::cout << json{{"command", "tokenize"}, {"tokens", ids.size()}}.dump() << '\n';
        return 0;
    }
    if (o.command == "score") {
        std::vector<ninfer::TokenId> ids = read_ids(o.ids, o.tokens);
        ninfer::Engine engine(
            engine_options(o, ninfer::EnginePurpose::CausalScoring, static_cast<std::uint32_t>(ids.size())));
        const auto started = Clock::now();
        const ninfer::CausalScore score = engine.score_tokens(ids, o.first_target, {.argmax = true});
        const double seconds = std::chrono::duration<double>(Clock::now() - started).count();
        const auto n         = static_cast<std::int32_t>(score.logprobs.size());
        std::ofstream file(o.out, std::ios::binary | std::ios::trunc);
        if (!file) { throw std::runtime_error("cannot create " + o.out.string()); }
        file.write(reinterpret_cast<const char*>(&n), sizeof(n));
        file.write(reinterpret_cast<const char*>(score.logprobs.data()), n * sizeof(float));
        file.write(reinterpret_cast<const char*>(score.argmax.data()), n * sizeof(ninfer::TokenId));
        file.write(reinterpret_cast<const char*>(ids.data() + o.first_target), n * sizeof(ninfer::TokenId));
        double nll = 0;
        for (float lp : score.logprobs) { nll -= lp; }
        json report        = base_report(o, engine);
        report["tokens"]   = ids.size();
        report["targets"]  = n;
        report["seconds"]  = seconds;
        report["tok_s"]    = ids.size() / seconds;
        report["mean_nll"] = n > 0 ? nll / n : 0.0;
        std::cout << report.dump() << '\n';
        return 0;
    }
    if (o.command == "generate") {
        std::vector<ninfer::TokenId> ids = read_ids(o.ids, o.tokens);
        ninfer::Engine engine(engine_options(o, ninfer::EnginePurpose::Generation,
                                             static_cast<std::uint32_t>(ids.size()) + o.max_new + 64U));
        auto prepared = engine.prepare_tokens(ids, false);
        ninfer::RequestOptions request;
        request.execution.sampling.temperature    = o.temperature;
        request.execution.sampling.seed           = o.seed;
        request.execution.allow_prefix_reuse      = false;
        request.execution.requested_output_tokens = o.max_new;
        request.stop.include_model_defaults       = false;
        request.output.raw                        = true;
        if (o.temperature > 0.0F) {
            request.execution.sampling.top_k = 0;
            request.execution.sampling.top_p = 1.0F;
            request.execution.sampling.min_p = 0.0F;
            request.execution.sampling.presence_penalty  = 0.0F;
            request.execution.sampling.frequency_penalty = 0.0F;
        }
        const ninfer::GenerationResult result = engine.generate(std::move(prepared), request);
        std::vector<ninfer::TokenId> all = ids;
        all.insert(all.end(), result.generated_token_ids.begin(), result.generated_token_ids.end());
        if (!o.out.empty()) { write_ids(o.out, all); }
        json report = base_report(o, engine);
        add_generation(report, result);
        report["generated_ids"] = result.generated_token_ids;
        std::cout << report.dump() << '\n';
        return 0;
    }
    if (o.command == "chat") {
        const std::string text = read_text(o.prompt_file);
        // Token count is not known before an Engine exists; size the context from the bytes
        // (the corpora here are >= 2.5 bytes per token) unless --max-context is given.
        const auto guess = static_cast<std::uint32_t>(text.size() / 2U + 4096U);
        ninfer::Engine engine(engine_options(o, ninfer::EnginePurpose::Generation, guess));
        ninfer::PromptInput input;
        ninfer::ChatMessage message;
        message.role = ninfer::ChatRole::User;
        message.parts.push_back(ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = text});
        input.messages.push_back(std::move(message));
        if (o.no_thinking) { input.options.enable_thinking = false; }
        auto prepared = engine.prepare(std::move(input));
        ninfer::RequestOptions request;
        request.execution.sampling.temperature    = 0.0F;
        request.execution.allow_prefix_reuse      = false;
        request.execution.requested_output_tokens = o.max_new;
        const ninfer::GenerationResult result = engine.generate(std::move(prepared), request);
        json report = base_report(o, engine);
        add_generation(report, result);
        report["content"]   = result.content;
        report["reasoning"] = result.reasoning;
        std::cout << report.dump(-1, ' ', false, json::error_handler_t::replace) << '\n';
        return 0;
    }
    throw std::invalid_argument(kUsage);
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
