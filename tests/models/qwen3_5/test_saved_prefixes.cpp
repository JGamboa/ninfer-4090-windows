// Shared prefixes that survive an Engine restart (EngineOptions::prefix_save_path), through the
// public Engine on a real artifact.
//
// Usage: ninfer_saved_prefix_test [<artifact.ninfer> <none|mtp|dflash2> [sparse]]
//        (or NINFER_MUSE_DFLASH2_ARTIFACT, which selects dflash2 and sparse). Skips (77) without
//        an artifact or when the GPU cannot hold the Engine.
//
// Contract: a second conversation on the same system prompt gives the same greedy output whether
// it reuses that prefix from the process that computed it or, as the first request of a new
// process, from disk. A damaged file, a file of another configuration and one whose content does
// not belong to its name are not used: the request prefills instead and still completes. Every
// restart is a new Engine in this process.
#include "ninfer/engine.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
using ninfer::PrefixReusePath;
using ninfer::PrefixSaveEventKind;

int failures = 0;

void expect(bool condition, const std::string& what) {
    if (condition) { return; }
    std::printf("   FAIL: %s\n", what.c_str());
    ++failures;
}

struct Events {
    std::mutex mutex;
    std::vector<ninfer::PrefixSaveEvent> list;

    std::size_t count(PrefixSaveEventKind kind) {
        std::lock_guard lock(mutex);
        std::size_t total = 0;
        for (const auto& event : list) { total += event.kind == kind ? 1U : 0U; }
        return total;
    }
    void clear() {
        std::lock_guard lock(mutex);
        list.clear();
    }
};
Events events;

struct Config {
    std::string artifact;
    ninfer::SpeculativeBackend backend = ninfer::SpeculativeBackend::None;
    bool sparse                        = false;
    bool other                         = false; // another configuration of the same model
    fs::path directory;                         // empty: no persistence
};

ninfer::EngineOptions engine_options(const Config& config) {
    ninfer::EngineOptions options;
    options.artifact_path        = config.artifact;
    options.max_context          = 16384;
    options.kv_capacity          = ninfer::KvCapacityPolicy::explicit_capacity(32768);
    options.max_concurrency      = 2;
    options.max_pending_requests = 4;
    options.prefill_chunk        = 1024;
    if (config.sparse) {
        // Small enough that the prompt below is attended through selections.
        options.kv_cache         = ninfer::KvCacheStorage::Int4Group32;
        options.global_attention = ninfer::GlobalAttentionOptions{
            .mode         = ninfer::GlobalAttentionMode::Sparse,
            .top_blocks   = config.other ? 24U : 16U,
            .sink_blocks  = 1,
            .local_blocks = 4};
    } else if (config.other) {
        options.prefill_chunk = 512;
    }
    options.speculative.backend = config.backend;
    if (config.backend != ninfer::SpeculativeBackend::None) {
        options.speculative.draft_tokens =
            config.backend == ninfer::SpeculativeBackend::Mtp ? 3 : 7;
    }
    options.context_cache.host_kv_capacity_bytes = 256ULL << 20;
    options.context_cache.host_state_slots       = 2;
    options.prefix_save_path                     = config.directory;
    options.prefix_save_listener                 = [](const ninfer::PrefixSaveEvent& event) {
        static constexpr const char* kNames[] = {"saved", "restored", "evicted", "rejected",
                                                 "failed"};
        std::printf("   event: %s, %u tokens, %.1f MiB, file %.3f s, device %.3f s %s\n",
                    kNames[static_cast<int>(event.kind)], event.tokens,
                    static_cast<double>(event.bytes) / (1 << 20), event.file_seconds,
                    event.device_seconds, event.reason.c_str());
        std::lock_guard lock(events.mutex);
        events.list.push_back(event);
    };
    return options;
}

std::string read_text(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { throw std::runtime_error("cannot read " + path); }
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

ninfer::PromptInput chat(const std::string& document, const std::string& question) {
    const auto message = [](ninfer::ChatRole role, const std::string& text) {
        ninfer::ChatMessage result;
        result.role = role;
        result.parts.push_back(ninfer::MessagePart{
            .kind = ninfer::MessagePartKind::Text, .text = text, .media = {}});
        return result;
    };
    ninfer::PromptInput input;
    input.messages.push_back(message(ninfer::ChatRole::System, document));
    input.messages.push_back(message(ninfer::ChatRole::User, question));
    input.options.enable_thinking = false;
    return input;
}

ninfer::RequestOptions greedy() {
    ninfer::RequestOptions request;
    request.execution.requested_output_tokens = 48;
    request.execution.sampling.temperature    = 0.0F;
    request.stop.include_model_defaults       = false;
    return request;
}

ninfer::GenerationResult run(ninfer::Engine& engine, const std::string& document,
                             const std::string& question) {
    ninfer::GenerationResult result =
        engine.generate(engine.prepare(chat(document, question)), greedy());
    std::printf("   %u of %u prompt tokens reused (path %d), %zu generated\n",
                result.reused_prompt_tokens, result.prompt.prompt_tokens,
                static_cast<int>(result.prefix_reuse_path), result.generated_token_ids.size());
    return result;
}

std::vector<fs::path> files(const fs::path& directory) {
    std::vector<fs::path> result;
    for (const auto& file : fs::directory_iterator(directory)) { result.push_back(file.path()); }
    return result;
}

const std::string kFirst  = "Summarize this document in three sentences.";
const std::string kSecond = "Which numeric formats does this document mention?";
const std::string kThird  = "What does the document say about memory?";

void scenario(Config config, const std::string& document, const fs::path& directory) {
    std::printf("== without persistence\n");
    ninfer::GenerationResult first;
    ninfer::GenerationResult second;
    ninfer::GenerationResult third;
    {
        ninfer::Engine engine(engine_options(config));
        first  = run(engine, document, kFirst);
        second = run(engine, document, kSecond);
        third  = run(engine, document, kThird);
    }
    expect(second.prefix_reuse_path == PrefixReusePath::SharedStablePrefix &&
               second.reused_prompt_tokens >= 4096,
           "the reference request reuses the resident shared prefix");
    expect(files(directory).empty(), "an Engine without the option wrote a file");

    std::printf("== first start with persistence\n");
    config.directory = directory;
    {
        ninfer::Engine engine(engine_options(config));
        const auto result = run(engine, document, kFirst);
        expect(result.generated_token_ids == first.generated_token_ids,
               "saving a prefix leaves the request that computed it unchanged");
    }
    expect(events.count(PrefixSaveEventKind::Saved) == 1 && files(directory).size() == 1,
           "the structural prefix was written once");

    std::printf("== restart\n");
    events.clear();
    {
        ninfer::Engine engine(engine_options(config));
        const auto restored = run(engine, document, kSecond);
        const auto resident = run(engine, document, kThird);
        expect(restored.prefix_reuse_path == PrefixReusePath::SharedStablePrefix &&
                   restored.reused_prompt_tokens == second.reused_prompt_tokens &&
                   resident.reused_prompt_tokens == third.reused_prompt_tokens,
               "the first requests after a restart reuse the saved prefix");
        expect(restored.generated_token_ids == second.generated_token_ids &&
                   resident.generated_token_ids == third.generated_token_ids,
               "a prefix restored from disk gives the output of the resident one");
    }
    expect(events.count(PrefixSaveEventKind::Restored) == 1 &&
               events.count(PrefixSaveEventKind::Saved) == 0,
           "the prefix was read once and not written again");

    std::printf("== restart with two requests at once\n");
    events.clear();
    {
        ninfer::Engine engine(engine_options(config));
        auto a             = engine.submit(engine.prepare(chat(document, kSecond)), greedy());
        auto b             = engine.submit(engine.prepare(chat(document, kThird)), greedy());
        const auto after_a = a.wait();
        const auto after_b = b.wait();
        // Their tokens are not compared: lanes decoded in one batch may differ from a lane decoded
        // alone, with or without saved prefixes.
        expect(after_a.reused_prompt_tokens == second.reused_prompt_tokens &&
                   after_b.reused_prompt_tokens == third.reused_prompt_tokens,
               "both requests wait for the prefix and reuse it");
    }
    expect(events.count(PrefixSaveEventKind::Restored) == 1 &&
               events.count(PrefixSaveEventKind::Saved) == 0,
           "two waiting requests share one read");

    std::printf("== another configuration\n");
    events.clear();
    Config other = config;
    other.other  = true;
    const std::vector<fs::path> original = files(directory);
    {
        ninfer::Engine engine(engine_options(other));
        const auto result = run(engine, document, kSecond);
        expect(result.reused_prompt_tokens == 0 && !result.generated_token_ids.empty(),
               "another configuration prefills instead of using the file");
    }
    expect(events.count(PrefixSaveEventKind::Restored) == 0 && files(directory).size() == 2,
           "each configuration keeps its own file");

    std::printf("== a file whose content is not what its name says\n");
    events.clear();
    for (const fs::path& file : files(directory)) {
        if (file != original.front()) {
            fs::copy_file(original.front(), file, fs::copy_options::overwrite_existing);
        }
    }
    {
        ninfer::Engine engine(engine_options(other));
        const auto result = run(engine, document, kSecond);
        expect(result.reused_prompt_tokens == 0 && !result.generated_token_ids.empty(),
               "a snapshot of another configuration is rejected and the request prefills");
    }
    expect(events.count(PrefixSaveEventKind::Rejected) == 1 &&
               events.count(PrefixSaveEventKind::Saved) == 1,
           "the rejected file was replaced by a valid one");

    std::printf("== damaged file\n");
    events.clear();
    {
        std::fstream stream(original.front(), std::ios::binary | std::ios::in | std::ios::out);
        const auto position = static_cast<std::streamoff>(fs::file_size(original.front()) / 2);
        stream.seekg(position);
        const char value = static_cast<char>(stream.get());
        stream.seekp(position);
        stream.put(static_cast<char>(value ^ 1));
    }
    {
        ninfer::Engine engine(engine_options(config));
        const auto prefilled = run(engine, document, kFirst);
        expect(prefilled.reused_prompt_tokens == 0 &&
                   prefilled.generated_token_ids == first.generated_token_ids,
               "a damaged file falls back to an ordinary prefill");
    }
    expect(events.count(PrefixSaveEventKind::Rejected) == 1 &&
               events.count(PrefixSaveEventKind::Saved) == 1,
           "the damaged file was replaced by a valid one");
}

} // namespace

int main(int argc, char** argv) {
    Config config;
    std::string backend = argc > 2 ? argv[2] : "dflash2";
    if (argc > 1) {
        config.artifact = argv[1];
        config.sparse   = argc > 3 && std::string(argv[3]) == "sparse";
    } else if (const char* artifact = std::getenv("NINFER_MUSE_DFLASH2_ARTIFACT")) {
        config.artifact = artifact;
        config.sparse   = true;
    }
    if (config.artifact.empty()) {
        std::cout << "SKIP: pass <artifact.ninfer> <none|mtp|dflash2> [sparse] or set "
                     "NINFER_MUSE_DFLASH2_ARTIFACT\n";
        return 77;
    }
    if (backend == "mtp") {
        config.backend = ninfer::SpeculativeBackend::Mtp;
    } else if (backend == "dflash2") {
        config.backend = ninfer::SpeculativeBackend::DFlash2;
    } else if (backend != "none") {
        std::cerr << "unknown draft backend " << backend << '\n';
        return 2;
    }

    const fs::path directory = fs::temp_directory_path() / "ninfer_saved_prefix_test";
    std::error_code ignored;
    fs::remove_all(directory, ignored);
    int status = 0;
    try {
        fs::create_directories(directory);
        const std::string document =
            read_text(std::string(NINFER_SOURCE_DIR) + "/docs/maintainer/muse-attention.md")
                .substr(0, 24000);
        scenario(config, document, directory);
        std::printf("%s\n", failures == 0 ? "PASS" : "FAILED");
        status = failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        const std::string message = error.what();
        const bool memory         = message.find("available for runtime") != std::string::npos ||
                            message.find("out of memory") != std::string::npos;
        std::cerr << (memory ? "SKIP: GPU memory insufficient: " : "error: ") << message << '\n';
        status = memory ? 77 : 2;
    }
    fs::remove_all(directory, ignored);
    return status;
}
