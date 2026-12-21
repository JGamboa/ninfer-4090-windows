// Muse Glimmer block-sparse global attention across the context cache (real artifact).
//
// Usage: ninfer_muse_sparse_reuse_test [<text artifact.ninfer> [<dflash2 artifact.ninfer>]]
//        (or NINFER_MUSE_ARTIFACT / NINFER_MUSE_DFLASH2_ARTIFACT). Skips (77) without the text
//        artifact or when the GPU cannot hold the engine. Runs on the repository's own
//        documentation text.
//
// Contract under test: in sparse mode a selection reads the mean-key summaries of 64-token KV
// pages, and those pages reach a request by several routes: its own prefill, a reused prefix
// (shared pages and a copied partial tail), a Host spill and restore under KV pressure, a session
// file (save_slot / restore_slot), a speculative verify block whose suffix is rejected. Whatever
// the route, every summary a later selection can read must be the mean of the keys stored in that
// page. The test observes each global layer of every step through the Muse probe and compares
// the stored FP16 summaries of the row's whole context with a test-owned FP64 mean of the
// test-decoded keys (INT4 codes with their stored scales, or BF16): an independent oracle of the
// invariant, not a comparison with another kernel.
//
// It also asserts that a session file of one global-attention configuration is rejected by an
// engine of another (exact <-> sparse, other summary width, other KV type), and reports (loosely
// bounded) how far the first-token logits of a prefix-reused request are from the same request
// prefilled cold. Those two are NOT equal in sparse mode: a selection is shared by a tile of 8
// query columns counted from the start of each prefill step, so a prefill that resumes at a
// reused frontier tiles the suffix differently from a cold prefill and may select other blocks.
// Probes need synchronous stream access, so CUDA Graphs are disabled in this test.
#include "ninfer/engine.h"
#include "models/qwen3_5/execution/muse_probe.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace ex = ninfer::models::qwen3_5::execution;

double half_to_double(std::uint16_t bits) {
    const int sign = bits >> 15;
    const int exp  = (bits >> 10) & 31;
    const int man  = bits & 1023;
    double v;
    if (exp == 0) {
        v = std::ldexp(static_cast<double>(man), -24);
    } else if (exp == 31) {
        v = man ? std::nan("") : INFINITY;
    } else {
        v = std::ldexp(1024.0 + man, exp - 25);
    }
    return sign ? -v : v;
}

double bf16_to_double(std::uint16_t bits) {
    const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

template <class T>
std::vector<T> download(const ninfer::Tensor& tensor) {
    std::vector<T> host(tensor.bytes() / sizeof(T));
    if (cudaMemcpy(host.data(), tensor.data, tensor.bytes(), cudaMemcpyDeviceToHost) != cudaSuccess) {
        throw std::runtime_error("summary audit: device read failed");
    }
    return host;
}

// Checks, for every row of a step, that each key-summary sub-block at or below the row's last
// written position equals the FP64 mean of the keys stored for its positions.
struct SummaryAudit {
    std::uint64_t calls = 0, audited_calls = 0, values = 0, failures = 0, narrow_calls = 0;
    double worst = 0.0; // largest |got - ref| / tolerance
    std::string first_failure;

    void begin_request() { narrow_calls = 0; }

    static void observe(void* user, int layer, const ninfer::Tensor& positions,
                        const ninfer::Tensor& rows, const ninfer::Tensor* valid_columns,
                        const ninfer::ops::MuseKvCacheView& cache, const ninfer::Tensor& summary,
                        cudaStream_t stream) {
        static_cast<SummaryAudit*>(user)->check(layer, positions, rows, valid_columns, cache,
                                                summary, stream);
    }

    void check(int layer, const ninfer::Tensor& positions, const ninfer::Tensor& rows,
               const ninfer::Tensor* valid_columns, const ninfer::ops::MuseKvCacheView& cache,
               const ninfer::Tensor& summary, cudaStream_t stream) {
        ++calls;
        const int T = static_cast<int>(positions.ne[0]);
        const int B = static_cast<int>(positions.ne[1]);
        // Decode and verify steps are many: audit the first ones of a request and then every
        // eighth; every prefill chunk is audited. (13 global layers call per step.)
        if (T <= 16) {
            const std::uint64_t step = narrow_calls++ / 13U;
            if (step >= 3 && step % 8 != 0) { return; }
        }
        ++audited_calls;
        cudaStreamSynchronize(stream);
        const bool int4 = cache.storage == ninfer::ops::MuseKvStorage::PagedInt4G32;
        const auto pos  = download<std::int32_t>(positions);
        const auto row  = download<std::int32_t>(rows);
        std::vector<std::int32_t> valid(static_cast<std::size_t>(B), T);
        if (valid_columns != nullptr) { valid = download<std::int32_t>(*valid_columns); }
        const auto table  = download<std::int32_t>(cache.block_tables);
        const auto sum    = download<std::uint16_t>(summary);
        const auto kbytes = download<std::uint8_t>(cache.k);
        std::vector<std::uint16_t> meta;
        if (int4) { meta = download<std::uint16_t>(cache.k_meta); }
        const std::int64_t stride = cache.block_tables.ne[0];
        const std::int64_t pages  = cache.k.ne[2];
        const int R               = static_cast<int>(summary.ne[1]);
        const int G               = 64 / R;
        if (summary.ne[0] != 128 || summary.ne[2] != pages || summary.ne[3] != 2) {
            fail(layer, "summary plane shape differs from the K plane");
            return;
        }
        std::vector<double> mean(128);
        for (int b = 0; b < B; ++b) {
            const int live = std::clamp(valid[static_cast<std::size_t>(b)], 1, T);
            const int last = pos[static_cast<std::size_t>(live - 1) + static_cast<std::size_t>(T) * b];
            for (int h = 0; h < 2; ++h) {
                for (int start = 0; start <= last; start += G) {
                    const int end   = std::min(start + G, last + 1);
                    const int block = start / 64;
                    const std::int64_t page = table[static_cast<std::size_t>(block + stride * row[b])];
                    if (page < 0 || page >= pages) {
                        fail(layer, "block table maps a live block outside the pool");
                        return;
                    }
                    std::fill(mean.begin(), mean.end(), 0.0);
                    for (int p = start; p < end; ++p) {
                        const std::int64_t vec = (p & 63) + 64LL * (page + pages * h);
                        if (int4) {
                            const std::uint8_t* codes = kbytes.data() + vec * 64;
                            const std::uint16_t* m    = meta.data() + vec * 8;
                            for (int d = 0; d < 128; ++d) {
                                const std::uint8_t byte = codes[d / 2];
                                const int c             = (d & 1) ? (byte >> 4) : (byte & 15);
                                const int g             = d / 32;
                                mean[d] += (c + half_to_double(m[2 * g + 1])) * half_to_double(m[2 * g]);
                            }
                        } else {
                            const auto* k = reinterpret_cast<const std::uint16_t*>(kbytes.data()) + vec * 128;
                            for (int d = 0; d < 128; ++d) { mean[d] += bf16_to_double(k[d]); }
                        }
                    }
                    const int s = (start & 63) / G;
                    const std::uint16_t* got = sum.data() + 128LL * (s + R * (page + pages * h));
                    for (int d = 0; d < 128; ++d) {
                        const double ref = mean[d] / (end - start);
                        const double g   = half_to_double(got[d]);
                        const double tol = 1.1e-3 * std::fabs(ref) + 1.0e-5;
                        const double err = std::fabs(g - ref);
                        ++values;
                        if (!(err <= tol)) {
                            if (failures == 0) {
                                first_failure = "layer " + std::to_string(layer) + " row " + std::to_string(b) +
                                                " kv head " + std::to_string(h) + " positions [" +
                                                std::to_string(start) + "," + std::to_string(end) + ") of " +
                                                std::to_string(last + 1) + " dim " + std::to_string(d) +
                                                ": stored " + std::to_string(g) + " mean of keys " +
                                                std::to_string(ref) + " (T=" + std::to_string(T) + ")";
                            }
                            ++failures;
                        } else {
                            worst = std::max(worst, err / tol);
                        }
                    }
                }
            }
        }
    }

    void fail(int layer, const std::string& what) {
        if (failures == 0) { first_failure = "layer " + std::to_string(layer) + ": " + what; }
        ++failures;
    }
};

// First-token logits of a request (the prefill's last column).
struct LogitCapture {
    std::vector<std::uint16_t> row;
    static void observe(void* user, const char* name, int, std::int64_t, const ninfer::Tensor& value,
                        cudaStream_t stream) {
        if (std::string(name) != "logits") { return; }
        cudaStreamSynchronize(stream);
        auto& self = *static_cast<LogitCapture*>(user);
        self.row.resize(static_cast<std::size_t>(value.ne[0]));
        cudaMemcpy(self.row.data(), value.data, self.row.size() * 2, cudaMemcpyDeviceToHost);
    }
};

// Relative error of the 32 best candidates of `x` (as test_muse_spec_equivalence.cpp).
double candidate_error(const std::vector<std::uint16_t>& x, const std::vector<std::uint16_t>& y) {
    if (x.empty() || x.size() != y.size()) { return std::nan(""); }
    std::vector<int> order(x.size());
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + 32, order.end(),
                      [&](int l, int r) { return bf16_to_double(x[l]) > bf16_to_double(x[r]); });
    double sq = 0, ref = 0;
    for (int c = 0; c < 32; ++c) {
        const double xv = bf16_to_double(x[order[c]]);
        const double d  = xv - bf16_to_double(y[order[c]]);
        sq += d * d;
        ref += xv * xv;
    }
    return std::sqrt(sq / std::max(ref, 1e-30));
}

struct Harness {
    SummaryAudit audit;
    LogitCapture logits;
    int failures = 0;

    void arm() {
        ex::MuseProbe probe;
        probe.observe         = &LogitCapture::observe;
        probe.user            = &logits;
        probe.observe_summary = &SummaryAudit::observe;
        probe.summary_user    = &audit;
        ex::set_muse_probe(probe);
    }

    ninfer::GenerationResult run(ninfer::Engine& engine, ninfer::PromptInput input,
                                 std::uint32_t outputs, bool reuse) {
        audit.begin_request();
        logits.row.clear();
        ninfer::RequestOptions request;
        request.execution.requested_output_tokens = outputs;
        request.execution.sampling.temperature    = 0.0F;
        request.execution.allow_prefix_reuse      = reuse;
        request.stop.include_model_defaults       = false;
        return engine.generate(engine.prepare(std::move(input)), request);
    }

    // Reports the audit since the previous call and counts a failure when a summary disagreed or
    // nothing was audited.
    void settle(const char* what) {
        std::printf("   %-46s audited %llu of %llu layer calls, %llu values, worst %.2f of tolerance: %s\n",
                    what, static_cast<unsigned long long>(audit.audited_calls),
                    static_cast<unsigned long long>(audit.calls),
                    static_cast<unsigned long long>(audit.values), audit.worst,
                    audit.failures == 0 && audit.audited_calls != 0 ? "ok" : "FAIL");
        if (audit.failures != 0) {
            std::printf("     %llu summary values differ from the stored keys; first: %s\n",
                        static_cast<unsigned long long>(audit.failures), audit.first_failure.c_str());
            ++failures;
        } else if (audit.audited_calls == 0) {
            std::printf("     no sparse layer call was observed\n");
            ++failures;
        }
        audit = SummaryAudit{};
    }

    void expect(bool condition, const std::string& what) {
        if (!condition) {
            std::printf("   FAIL: %s\n", what.c_str());
            ++failures;
        }
    }
};

std::string read_text(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { throw std::runtime_error("cannot read " + path); }
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

ninfer::MessagePart text_part(std::string text) {
    return ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = std::move(text), .media = {}};
}

ninfer::PromptInput chat(const std::string& document, const std::string& question,
                         const std::string& session) {
    ninfer::PromptInput input;
    ninfer::ChatMessage system;
    system.role = ninfer::ChatRole::System;
    system.parts.push_back(text_part(document));
    input.messages.push_back(std::move(system));
    ninfer::ChatMessage user;
    user.role = ninfer::ChatRole::User;
    user.parts.push_back(text_part(question));
    input.messages.push_back(std::move(user));
    input.options.enable_thinking = false;
    if (!session.empty()) {
        input.context_cache.session_key = session;
        input.context_cache.retention   = ninfer::CacheRetentionHint::LiveSession;
    }
    return input;
}

ninfer::PromptInput follow_up(ninfer::PromptInput input, const ninfer::GenerationResult& answer,
                              const std::string& question) {
    ninfer::ChatMessage assistant;
    assistant.role              = ninfer::ChatRole::Assistant;
    assistant.reasoning_content = answer.reasoning;
    assistant.parts.push_back(text_part(answer.content));
    input.messages.push_back(std::move(assistant));
    ninfer::ChatMessage user;
    user.role = ninfer::ChatRole::User;
    user.parts.push_back(text_part(question));
    input.messages.push_back(std::move(user));
    return input;
}

// The longest head of `text` whose chat prompt has at most `tokens` tokens.
std::string document_of(const ninfer::Engine& engine, const std::string& text, std::uint32_t tokens) {
    std::size_t low = 0, high = text.size();
    while (low < high) {
        const std::size_t middle = low + (high - low + 1) / 2;
        if (engine.count_tokens(chat(text.substr(0, middle), "?", "")) <= tokens) {
            low = middle;
        } else {
            high = middle - 1;
        }
    }
    return text.substr(0, low);
}

struct Config {
    std::string artifact;
    ninfer::KvCacheStorage kv       = ninfer::KvCacheStorage::Int4Group32;
    bool sparse                     = true;
    std::uint32_t summary_tokens    = 16;
    std::uint32_t max_context       = 8192;
    std::uint32_t kv_capacity       = 16384;
    std::uint32_t lanes             = 1;
    std::uint32_t draft_tokens      = 0; // > 0: DFlash2
    std::size_t host_kv_bytes       = 256ULL << 20;
    std::uint32_t host_state_slots  = 2;
    std::optional<std::uint32_t> device_state_slots;
    std::optional<std::uint32_t> private_continuations;
};

ninfer::EngineOptions engine_options(const Config& c) {
    ninfer::EngineOptions options;
    options.artifact_path   = c.artifact;
    options.max_context     = c.max_context;
    options.kv_capacity     = ninfer::KvCapacityPolicy::explicit_capacity(
        std::min(c.kv_capacity, c.max_context * c.lanes));
    options.kv_cache        = c.kv;
    options.prefill_chunk   = 1024;
    options.use_cuda_graph  = false;
    options.max_concurrency = c.lanes;
    options.max_pending_requests = std::max<std::uint32_t>(c.lanes, 2);
    if (c.sparse) {
        // A small budget, so that prompts of a few thousand tokens select: sink 1, top 8, local 4
        // blocks = exact attention only below 832 tokens.
        options.global_attention = ninfer::GlobalAttentionOptions{
            .mode           = ninfer::GlobalAttentionMode::Sparse,
            .top_blocks     = 8,
            .sink_blocks    = 1,
            .local_blocks   = 4,
            .tile_columns   = 8,
            .summary_tokens = c.summary_tokens};
    }
    if (c.draft_tokens != 0) {
        options.speculative.backend      = ninfer::SpeculativeBackend::DFlash2;
        options.speculative.draft_tokens = c.draft_tokens;
    }
    options.context_cache.host_state_slots       = c.host_state_slots;
    options.context_cache.host_kv_capacity_bytes = c.host_kv_bytes;
    options.context_cache.device_state_slots     = c.device_state_slots;
    options.context_cache.max_private_continuations = c.private_continuations;
    return options;
}

const char* kQuestions[] = {
    "Summarize the layer structure this document describes in three sentences.",
    "Now list the quantization formats it mentions.",
    "Which attention layers are global and which use a sliding window?",
    "Describe the output head.",
};

std::optional<std::uint32_t> retained_slot(const ninfer::Engine& engine) {
    const auto slots = engine.slot_states();
    for (std::uint32_t i = 0; i < slots.size(); ++i) {
        if (slots[i].retained && !slots[i].processing) { return i; }
    }
    return std::nullopt;
}

bool rejects(ninfer::Engine& engine, const std::string& path) {
    try {
        (void)engine.restore_slot(0, path);
    } catch (const std::invalid_argument& error) {
        std::printf("   rejected: %s\n", error.what());
        return true;
    }
    return false;
}

// Turn continuation, a branch on the shared system prompt and the cold reference of the same
// request; then the session file round trip. Returns the saved session file in `saved`.
void reuse_and_slot(Harness& h, const Config& config, const std::string& doc_text,
                    const std::string& slot_file, const char* label) {
    std::printf("== %s\n", label);
    ninfer::Engine engine(engine_options(config));
    const std::string document = document_of(engine, doc_text, 3600);
    h.arm();

    const ninfer::PromptInput first = chat(document, kQuestions[0], "reuse-a");
    const auto r1 = h.run(engine, first, 24, true);
    std::printf("   first request: %u prompt tokens, %zu generated\n", r1.prompt.prompt_tokens,
                r1.generated_token_ids.size());
    h.expect(r1.prompt.prompt_tokens > 2500 && !r1.generated_token_ids.empty(), "source request ran");
    h.settle("cold prefill and decode");

    const ninfer::PromptInput second = follow_up(first, r1, kQuestions[1]);
    const auto r2 = h.run(engine, second, 24, true);
    const auto warm_logits = h.logits.row;
    std::printf("   follow-up: reused %u of %u prompt tokens (path %d)\n", r2.reused_prompt_tokens,
                r2.prompt.prompt_tokens, static_cast<int>(r2.prefix_reuse_path));
    h.expect(r2.reused_prompt_tokens >= r1.prompt.prompt_tokens / 2, "follow-up reuses the retained turn");
    h.settle("turn continuation on a reused prefix");

    // The same follow-up prefilled cold: bounded difference only (see the header).
    const auto r2_cold = h.run(engine, second, 24, false);
    const double error = candidate_error(h.logits.row, warm_logits);
    std::size_t agree  = 0;
    for (std::size_t i = 0; i < std::min(r2.generated_token_ids.size(), r2_cold.generated_token_ids.size()); ++i) {
        if (r2.generated_token_ids[i] != r2_cold.generated_token_ids[i]) { break; }
        ++agree;
    }
    std::printf("   reused vs cold prefill of the same prompt: first-token candidate error %.4f, %zu of %zu "
                "leading tokens equal\n", error, agree, r2_cold.generated_token_ids.size());
    h.expect(r2_cold.reused_prompt_tokens == 0, "cold reference did not reuse");
    h.expect(error <= 0.5, "reused prefill stays within the noise band of the cold prefill");
    h.settle("cold reference");

    // A branch: same system prompt, another question, another session.
    const auto r3 = h.run(engine, chat(document, kQuestions[2], "reuse-b"), 16, true);
    std::printf("   branch on the system prompt: reused %u of %u prompt tokens (path %d)\n",
                r3.reused_prompt_tokens, r3.prompt.prompt_tokens, static_cast<int>(r3.prefix_reuse_path));
    h.settle("branch on a shared prefix");

    // Session file round trip on the lane that retains the last session.
    const auto r4 = h.run(engine, chat(document, kQuestions[3], "reuse-slot"), 16, true);
    h.settle("slot source request");
    const std::optional<std::uint32_t> slot = retained_slot(engine);
    h.expect(slot.has_value(), "a slot retains a session");
    if (!slot) { ex::set_muse_probe({}); return; }
    try {
        const ninfer::SlotSaveResult saved = engine.save_slot(*slot, slot_file);
        const std::uint32_t erased         = engine.erase_slot(*slot);
        const ninfer::SlotRestoreResult restored = engine.restore_slot(*slot, slot_file);
        std::printf("   slot %u: saved %u tokens (%llu bytes), erased %u, restored %u\n", *slot, saved.tokens,
                    static_cast<unsigned long long>(saved.bytes), erased, restored.tokens);
        h.expect(saved.tokens != 0 && restored.tokens == saved.tokens &&
                     restored.session_digest == saved.session_digest,
                 "session file round trip keeps the session");
        const ninfer::PromptInput after =
            follow_up(chat(document, kQuestions[3], "reuse-slot"), r4, kQuestions[1]);
        const auto r5 = h.run(engine, after, 24, true);
        std::printf("   follow-up on the restored session: reused %u of %u prompt tokens (path %d)\n",
                    r5.reused_prompt_tokens, r5.prompt.prompt_tokens, static_cast<int>(r5.prefix_reuse_path));
        h.expect(r5.reused_prompt_tokens >= restored.tokens / 2, "follow-up reuses the restored session");
        h.settle("turn continuation on a restored session file");
    } catch (const std::exception& error) {
        h.expect(false, std::string("session file round trip raised: ") + error.what());
    }
    ex::set_muse_probe({});
}

// KV pressure: a long session is spilled to the Host by two short ones and resumed.
void host_spill(Harness& h, const Config& base, const std::string& doc_text) {
    std::printf("== Host spill and restore under KV pressure\n");
    Config config               = base;
    config.kv_capacity          = 8192;
    config.lanes                = 2;
    config.device_state_slots   = 2;
    config.host_state_slots     = 2;
    config.host_kv_bytes        = 512ULL << 20;
    config.private_continuations = 4;
    ninfer::Engine engine(engine_options(config));
    const std::string document = document_of(engine, doc_text, 7600);
    const std::string other_a  = document_of(engine, doc_text.substr(doc_text.size() / 2), 3000);
    const std::string other_b  = document_of(engine, doc_text.substr(doc_text.size() / 3), 3000);
    h.arm();

    const ninfer::PromptInput long_turn = chat(document, kQuestions[0], "spill-long");
    const auto r1 = h.run(engine, long_turn, 24, true);
    std::printf("   long session: %u prompt tokens\n", r1.prompt.prompt_tokens);
    h.settle("long session prefill");
    const ninfer::RuntimeStats before = engine.runtime_stats();
    (void)h.run(engine, chat(other_a, kQuestions[1], "spill-a"), 4, true);
    (void)h.run(engine, chat(other_b, kQuestions[2], "spill-b"), 4, true);
    const ninfer::RuntimeStats pressed = engine.runtime_stats();
    std::printf("   pressure: %llu main KV pages to Host, %llu spill pages, %llu checkpoints dropped, "
                "%llu owners degraded, %llu evicted\n",
                static_cast<unsigned long long>(pressed.main_kv_d2h_pages - before.main_kv_d2h_pages),
                static_cast<unsigned long long>(pressed.pressure_spill_pages - before.pressure_spill_pages),
                static_cast<unsigned long long>(pressed.pressure_checkpoints_dropped -
                                                before.pressure_checkpoints_dropped),
                static_cast<unsigned long long>(pressed.pressure_private_owners_degraded -
                                                before.pressure_private_owners_degraded),
                static_cast<unsigned long long>(pressed.pressure_private_owners_evicted -
                                                before.pressure_private_owners_evicted));
    h.expect(pressed.main_kv_d2h_pages > before.main_kv_d2h_pages, "pressure moved KV pages to the Host");
    h.settle("short sessions under pressure");

    const auto r2 = h.run(engine, follow_up(long_turn, r1, kQuestions[3]), 24, true);
    const ninfer::RuntimeStats resumed = engine.runtime_stats();
    std::printf("   resume: reused %u of %u prompt tokens (path %d), %llu main KV pages from Host\n",
                r2.reused_prompt_tokens, r2.prompt.prompt_tokens, static_cast<int>(r2.prefix_reuse_path),
                static_cast<unsigned long long>(resumed.main_kv_h2d_pages - pressed.main_kv_h2d_pages));
    h.expect(r2.reused_prompt_tokens > 0, "the spilled session is reused");
    h.expect(resumed.main_kv_h2d_pages > pressed.main_kv_h2d_pages, "its pages came back from the Host");
    h.settle("resume from Host-resident pages");
    ex::set_muse_probe({});
}

// DFlash2 verify blocks (rejected suffixes, masked tails) on two lanes that share a prefix.
void speculative_lanes(Harness& h, const Config& base, const std::string& doc_text) {
    std::printf("== DFlash2 K=7 verify blocks, two lanes on one prefix\n");
    Config config       = base;
    config.lanes        = 2;
    config.draft_tokens = 7;
    ninfer::Engine engine(engine_options(config));
    const std::string document = document_of(engine, doc_text, 3600);
    h.arm();
    h.audit.begin_request();
    ninfer::RequestOptions request;
    request.execution.requested_output_tokens = 64;
    request.execution.sampling.temperature    = 0.0F;
    request.stop.include_model_defaults       = false;
    const ninfer::PromptInput first = chat(document, kQuestions[0], "spec-a");
    auto a = engine.submit(engine.prepare(first), request);
    auto b = engine.submit(engine.prepare(chat(document, kQuestions[2], "spec-b")), request);
    const ninfer::GenerationResult ra = a.wait();
    const ninfer::GenerationResult rb = b.wait();
    std::printf("   lane a: %zu tokens in %llu rounds (%llu accepted drafts); lane b: %zu tokens, reused %u "
                "of %u prompt tokens\n", ra.generated_token_ids.size(),
                static_cast<unsigned long long>(ra.speculative.rounds),
                static_cast<unsigned long long>(ra.speculative.accepted_tokens),
                rb.generated_token_ids.size(), rb.reused_prompt_tokens, rb.prompt.prompt_tokens);
    h.expect(ra.speculative.rounds != 0 && rb.speculative.rounds != 0, "speculative rounds ran on both lanes");
    h.settle("two speculative lanes");
    const auto rc = h.run(engine, follow_up(first, ra, kQuestions[1]), 64, true);
    std::printf("   follow-up: reused %u of %u prompt tokens (path %d), %llu rounds\n", rc.reused_prompt_tokens,
                rc.prompt.prompt_tokens, static_cast<int>(rc.prefix_reuse_path),
                static_cast<unsigned long long>(rc.speculative.rounds));
    h.expect(rc.reused_prompt_tokens > 0, "speculative follow-up reuses the retained turn");
    h.settle("speculative turn continuation");
    ex::set_muse_probe({});
}

} // namespace

int main(int argc, char** argv) {
    std::string artifact = argc > 1 ? argv[1] : "";
    if (artifact.empty() && std::getenv("NINFER_MUSE_ARTIFACT") != nullptr) {
        artifact = std::getenv("NINFER_MUSE_ARTIFACT");
    }
    std::string dflash2 = argc > 2 ? argv[2] : "";
    if (dflash2.empty() && std::getenv("NINFER_MUSE_DFLASH2_ARTIFACT") != nullptr) {
        dflash2 = std::getenv("NINFER_MUSE_DFLASH2_ARTIFACT");
    }
    if (artifact.empty()) {
        std::cout << "SKIP: pass <text artifact.ninfer> or set NINFER_MUSE_ARTIFACT\n";
        return 77;
    }
    Harness h;
    const std::filesystem::path directory =
        std::filesystem::temp_directory_path() / "ninfer_muse_sparse_reuse_test";
    try {
        std::filesystem::create_directories(directory);
        const std::string sparse16 = (directory / "sparse16.session").string();
        const std::string sparse64 = (directory / "sparse64.session").string();
        const std::string exact    = (directory / "exact.session").string();
        const std::string bf16     = (directory / "bf16.session").string();
        std::string doc = read_text(std::string(NINFER_SOURCE_DIR) + "/docs/maintainer/muse-glimmer-model.md");
        doc += read_text(std::string(NINFER_SOURCE_DIR) + "/docs/maintainer/muse-attention.md");

        Config base;
        base.artifact = artifact;
        reuse_and_slot(h, base, doc, sparse16, "INT4 global KV, 16-token summaries");
        {
            Config c         = base;
            c.summary_tokens = 64;
            reuse_and_slot(h, c, doc, sparse64, "INT4 global KV, 64-token summaries");
        }
        {
            Config c = base;
            c.kv     = ninfer::KvCacheStorage::BFloat16;
            reuse_and_slot(h, c, doc, bf16, "BF16 global KV, 16-token summaries");
        }
        host_spill(h, base, doc);

        std::printf("== session files across global-attention configurations\n");
        {
            // An exact engine writes its own file and rejects every sparse one.
            Config c = base;
            c.sparse = false;
            ninfer::Engine engine(engine_options(c));
            const std::string document = document_of(engine, doc, 3600);
            ninfer::RequestOptions request;
            request.execution.requested_output_tokens = 8;
            request.execution.sampling.temperature    = 0.0F;
            request.stop.include_model_defaults       = false;
            (void)engine.generate(engine.prepare(chat(document, kQuestions[0], "exact")), request);
            const auto slot = retained_slot(engine);
            h.expect(slot.has_value(), "the exact engine retains a session");
            if (slot) { (void)engine.save_slot(*slot, exact); }
            h.expect(rejects(engine, sparse16), "exact engine rejects a sparse (16-token summary) session");
            h.expect(rejects(engine, sparse64), "exact engine rejects a sparse (64-token summary) session");
        }
        {
            Config c         = base;
            c.summary_tokens = 64;
            ninfer::Engine engine(engine_options(c));
            h.expect(rejects(engine, exact), "sparse engine rejects an exact session");
            h.expect(rejects(engine, sparse16), "sparse engine rejects a session of another summary width");
            h.expect(rejects(engine, bf16), "INT4 engine rejects a BF16 session");
            // The matching file still restores here.
            try {
                const ninfer::SlotRestoreResult restored = engine.restore_slot(0, sparse64);
                h.expect(restored.tokens != 0, "matching sparse session restores in a new engine");
            } catch (const std::exception& error) {
                h.expect(false, std::string("matching sparse session was rejected: ") + error.what());
            }
        }
        if (!dflash2.empty()) {
            Config c   = base;
            c.artifact = dflash2;
            speculative_lanes(h, c, doc);
        } else {
            std::printf("== DFlash2 scenario skipped: no dflash2 artifact\n");
        }
    } catch (const std::exception& e) {
        ex::set_muse_probe({});
        const std::string message = e.what();
        if (message.find("available for runtime") != std::string::npos ||
            message.find("out of memory") != std::string::npos) {
            std::cout << "SKIP: GPU memory insufficient: " << message << '\n';
            return 77;
        }
        std::cerr << "error: " << message << '\n';
        return 2;
    }
    std::error_code ignored;
    std::filesystem::remove_all(directory, ignored);
    std::printf("%s\n", h.failures == 0 ? "PASS" : "FAILED");
    return h.failures == 0 ? 0 : 1;
}
