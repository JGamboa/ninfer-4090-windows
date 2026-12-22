// Muse Glimmer speculative-decoding equivalence through the public Engine (real artifact).
//
// Usage: ninfer_muse_spec_equivalence_test [<dflash2 artifact.ninfer>]
//        (or NINFER_MUSE_DFLASH2_ARTIFACT). Skips (77) without an artifact or when the GPU cannot
//        hold the engine; runs on the repository's own documentation text, no other input.
//
// Contract under test: greedy decoding with DFlash2 verification (K+1 = 16 columns per round,
// sliding rings and INT4 paged KV) yields the same tokens as ordinary 1-column greedy decoding,
// except where the logits of the two kernel shapes cannot separate the candidates. A bitwise
// comparison is impossible: INT8 activation quantization amplifies accumulation-order rounding flips
// through 52 layers, so any two correct kernel shapes differ by a relative error of 5-10 % on the
// leading logits (up to 35 % on copy-heavy text; measured against the PyTorch oracle, see
// docs/maintainer/muse-glimmer-model.md "Speculative equivalence").
//
// Method: a reference run decodes N tokens one column at a time. The speculative engine then
// re-prefills prompt + reference[0..s) and decodes on, once with K=15 fixed and once with rounds of
// 7 or 15 drafts (min_draft_tokens = 7), where every change of width moves the exact-shape frame
// views, the ragged context append and the Graph family; at its first token that differs from
// the reference (position d) the comparison is recorded and the next segment restarts from the
// REFERENCE token at d, so every compared position has the identical token context in both runs and
// the whole reference stream is covered however often near ties split the decoders. Over every
// compared position (verify columns, ring wraps, a 6500-token prefix) it asserts:
//   1. At every divergence both rows agree that the two tokens are within the noise band:
//      reference gap (top-1 minus the speculative token) and speculative gap (its token minus the
//      reference token) are at most kNearTieRelative x |top-1 logit|.
//   2. Divergences are rare: at most kMaxDivergenceRate of the positions (observed 2 %-7 % on prose,
//      0.4 % on copy-heavy text; the oracle's own top-1 disagrees with NInfer's decode on 1-8 %).
//   3. The relative error of the 32 best reference candidates (verify vs decode) stays below the
//      noise floor: mean <= its per-text limit (kMeanRelProse / kMeanRelCopy) and worst position <= kWorstRelNoise. A wrong ring slot,
//      mask, RoPE position or KV address produces O(1) errors on most positions at once.
//   4. The run with two widths used both of them.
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
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace ex = ninfer::models::qwen3_5::execution;

// Thresholds derived from the measurements recorded in docs/maintainer/muse-glimmer-model.md
// ("Speculative equivalence"): see the report printed by this test.
constexpr double kNearTieRelative   = 0.35; // x |top-1 logit|; observed worst 0.28
constexpr double kMeanRelProse      = 0.15; // mean relative candidate error, prose; observed 0.05-0.08
constexpr double kMeanRelCopy       = 0.50; // copy-heavy text is noisier (decode vs oracle 0.37); observed 0.26
constexpr double kWorstRelNoise     = 2.00; // one position; observed worst 1.49 (decode vs oracle: 1.9)
constexpr double kMaxDivergenceRate = 0.12; // observed 0.004-0.065

float bf16_to_float(std::uint16_t bits) {
    const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct Capture {
    std::int64_t min_position = 0;
    std::map<std::int64_t, std::vector<std::uint16_t>> rows; // absolute position -> BF16 logits
    std::map<std::int64_t, int> column;                      // verify column that produced it
    int current_column = 0;

    void keep(std::int64_t position, const std::uint16_t* row, std::size_t count) {
        if (position < min_position) { return; }
        rows[position].assign(row, row + count);
        column[position] = current_column;
    }

    static void observe(void* user, const char* name, int, std::int64_t first_position,
                        const ninfer::Tensor& value, cudaStream_t stream) {
        if (std::string(name) != "logits") { return; }
        auto& self = *static_cast<Capture*>(user);
        cudaStreamSynchronize(stream);
        std::vector<std::uint16_t> raw(static_cast<std::size_t>(value.numel()));
        cudaMemcpy(raw.data(), value.data, value.bytes(), cudaMemcpyDeviceToHost);
        self.keep(first_position, raw.data(), static_cast<std::size_t>(value.ne[0]));
    }

    static void step(void* user, const char*, int width, const ninfer::Tensor& positions,
                     const ninfer::Tensor& logits, cudaStream_t stream) {
        auto& self = *static_cast<Capture*>(user);
        cudaStreamSynchronize(stream);
        const std::int64_t rows_count = logits.ne[0];
        const std::int64_t columns    = logits.ne[1];
        std::vector<std::int32_t> pos(static_cast<std::size_t>(columns));
        cudaMemcpy(pos.data(), positions.data, pos.size() * sizeof(std::int32_t),
                   cudaMemcpyDeviceToHost);
        std::vector<std::uint16_t> raw(static_cast<std::size_t>(rows_count * columns));
        cudaMemcpy(raw.data(), logits.data, raw.size() * sizeof(std::uint16_t),
                   cudaMemcpyDeviceToHost);
        for (std::int64_t c = 0; c < columns; ++c) {
            const std::int64_t lane_column = c % width;
            self.current_column = static_cast<int>(lane_column);
            // The dead tail of a verify row repeats the last live position: not a real column.
            if (lane_column > 0 && pos[static_cast<std::size_t>(c)] <= pos[static_cast<std::size_t>(c - 1)]) {
                continue;
            }
            self.keep(pos[static_cast<std::size_t>(c)], raw.data() + c * rows_count,
                      static_cast<std::size_t>(rows_count));
        }
    }
};

struct Run {
    std::vector<ninfer::TokenId> tokens;
    Capture capture;
    std::uint64_t rounds = 0, accepted = 0, wide_rounds = 0;
};

Run generate(ninfer::Engine& engine, const std::vector<ninfer::TokenId>& prompt, std::uint32_t count,
             bool capture) {
    Run run;
    run.capture.min_position = static_cast<std::int64_t>(prompt.size()) - 1;
    if (capture) {
        ex::MuseProbe probe;
        probe.observe   = &Capture::observe;
        probe.user      = &run.capture;
        probe.observe_step = &Capture::step;
        probe.step_user = &run.capture;
        ex::set_muse_probe(probe);
    }
    ninfer::RequestOptions request;
    request.execution.requested_output_tokens = count;
    request.execution.sampling.temperature    = 0.0F;
    request.execution.allow_prefix_reuse      = false;
    auto result = engine.generate(engine.prepare_tokens(prompt, false), request);
    ex::set_muse_probe({});
    run.tokens   = result.generated_token_ids;
    run.rounds   = result.speculative.rounds;
    run.accepted = result.speculative.accepted_tokens;
    run.wide_rounds = result.speculative.wide_rounds;
    return run;
}

struct Prompt {
    std::string name;
    std::vector<ninfer::TokenId> ids;
    std::uint32_t count;
    double mean_rel_limit; // mean relative candidate error bound of this text type
};

std::string read_text(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { throw std::runtime_error("cannot read " + path); }
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

std::vector<Prompt> build_prompts(const ninfer::Engine& engine, const std::string& doc) {
    constexpr ninfer::TokenId kBos = 200000;
    const auto tokens              = [&](std::size_t begin, std::size_t end) {
        auto ids = engine.tokenize_text(doc.substr(begin, end - begin));
        ids.insert(ids.begin(), kBos);
        return ids;
    };
    std::vector<Prompt> out;
    // Long prefix (several ring wraps in prefill) then a continuation.
    auto longp = tokens(0, std::min<std::size_t>(doc.size(), 30000));
    if (longp.size() > 6500) { longp.resize(6500); }
    out.push_back({"long-prefix", std::move(longp), 160, kMeanRelProse});
    // Prefill just below the 3072-slot ring capacity so the verify rounds cross the wrap.
    auto wrap = tokens(8000, std::min<std::size_t>(doc.size(), 20000));
    if (wrap.size() > 2950) { wrap.resize(2950); }
    out.push_back({"ring-wrap-in-verify", std::move(wrap), 260, kMeanRelProse});
    // Copy-heavy: the text followed by a verbatim repeat of its head, so most drafts are accepted
    // and verify rounds commit long runs of columns.
    auto copy = tokens(0, std::min<std::size_t>(doc.size(), 6000));
    const auto head = engine.tokenize_text("\n\n----- the same text, verbatim -----\n\n" + doc.substr(0, 3500));
    copy.insert(copy.end(), head.begin(), head.end());
    if (copy.size() > 3000) { copy.resize(3000); }
    out.push_back({"copy-heavy", std::move(copy), 260, kMeanRelCopy});
    return out;
}

struct Drafting {
    std::uint32_t draft_tokens     = 0; // 0: no speculation
    std::uint32_t min_draft_tokens = 0;
};

ninfer::EngineOptions make_options(const std::string& artifact, Drafting drafting, bool graphs) {
    ninfer::EngineOptions options;
    options.artifact_path = artifact;
    options.max_context   = 8192;
    options.kv_capacity   = ninfer::KvCapacityPolicy::explicit_capacity(8192);
    options.kv_cache      = ninfer::KvCacheStorage::Int4Group32;
    // Pinned: the automatic unit may be the wide one (2048), whose 4096-slot ring would move the
    // wrap away from the "ring-wrap-in-verify" prompt.
    options.prefill_chunk  = 1024;
    options.use_cuda_graph = graphs;
    if (drafting.draft_tokens != 0) {
        options.speculative.backend          = ninfer::SpeculativeBackend::DFlash2;
        options.speculative.draft_tokens     = drafting.draft_tokens;
        options.speculative.min_draft_tokens = drafting.min_draft_tokens;
    }
    return options;
}

// One comparison of a speculative-run logits row with the reference row of the same context.
struct Point {
    std::size_t prompt = 0, index = 0; // generated index in the reference stream
    int column         = -1;           // verify column (-1: the prefill's last column)
    double rms = 0, rel = 0, max_diff = 0, top_gap = 0, top_value = 0;
};

struct Divergence {
    std::size_t prompt = 0, index = 0;
    double ref_gap_to_spec_token = 0, spec_gap_to_ref_token = 0, top_value = 0, rms = 0;
};

struct Trial {
    std::vector<Point> points;
    std::vector<Divergence> divergences;
    std::uint64_t rounds = 0, accepted = 0, wide_rounds = 0, segments = 0;
};

Point compare_rows(const std::vector<std::uint16_t>& x, const std::vector<std::uint16_t>& y) {
    std::vector<int> order(x.size());
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + 32, order.end(),
                      [&](int l, int r) { return bf16_to_float(x[l]) > bf16_to_float(x[r]); });
    double sq = 0, ref_sq = 0, mx = 0;
    for (int c = 0; c < 32; ++c) {
        const double xv = bf16_to_float(x[order[c]]);
        const double d  = xv - double(bf16_to_float(y[order[c]]));
        sq += d * d;
        ref_sq += xv * xv;
        mx = std::max(mx, std::abs(d));
    }
    Point p;
    p.rms       = std::sqrt(sq / 32.0);
    p.rel       = std::sqrt(sq / std::max(ref_sq, 1e-30));
    p.max_diff  = mx;
    p.top_gap   = double(bf16_to_float(x[order[0]])) - double(bf16_to_float(x[order[1]]));
    p.top_value = bf16_to_float(x[order[0]]);
    return p;
}

// Re-prefills prompt + reference[0..s) in segments: after a divergence at index d the next segment
// restarts from the REFERENCE token at d, so every compared position has the identical token
// context in both runs and the whole reference stream is covered no matter how often near ties
// split the two decoders.
Trial run_segments(ninfer::Engine& engine, std::size_t prompt_index, const Prompt& prompt,
                   const Run& reference, std::FILE* dump) {
    Trial trial;
    const std::size_t total = reference.tokens.size();
    std::size_t start       = 0;
    while (start < total) {
        std::vector<ninfer::TokenId> context = prompt.ids;
        context.insert(context.end(), reference.tokens.begin(),
                       reference.tokens.begin() + static_cast<std::ptrdiff_t>(start));
        const Run run = generate(engine, context, static_cast<std::uint32_t>(total - start), true);
        ++trial.segments;
        trial.rounds += run.rounds;
        trial.accepted += run.accepted;
        trial.wide_rounds += run.wide_rounds;
        const std::size_t n = std::min(run.tokens.size(), total - start);
        std::size_t d = n;
        for (std::size_t k = 0; k < n; ++k) {
            if (run.tokens[k] != reference.tokens[start + k]) { d = k; break; }
        }
        const bool diverged = d < n;
        const std::int64_t base_ref  = static_cast<std::int64_t>(prompt.ids.size()) - 1;
        const std::int64_t base_spec = static_cast<std::int64_t>(context.size()) - 1;
        const std::size_t last       = diverged ? d : (n == 0 ? 0 : n - 1);
        for (std::size_t k = 0; n > 0 && k <= last; ++k) {
            const auto ra = reference.capture.rows.find(base_ref + static_cast<std::int64_t>(start + k));
            const auto rb = run.capture.rows.find(base_spec + static_cast<std::int64_t>(k));
            if (ra == reference.capture.rows.end() || rb == run.capture.rows.end()) {
                throw std::runtime_error("missing logits for index " + std::to_string(start + k));
            }
            if (dump != nullptr) {
                const std::int32_t header[2] = {static_cast<std::int32_t>(start + k),
                                                k == 0 ? -1 : run.capture.column.at(base_spec + static_cast<std::int64_t>(k))};
                std::fwrite(header, sizeof(header), 1, dump);
                std::fwrite(rb->second.data(), 2, rb->second.size(), dump);
            }
            Point p    = compare_rows(ra->second, rb->second);
            p.prompt   = prompt_index;
            p.index    = start + k;
            p.column   = k == 0 ? -1 : run.capture.column.at(base_spec + static_cast<std::int64_t>(k));
            trial.points.push_back(p);
            if (diverged && k == d) {
                Divergence v;
                v.prompt = prompt_index;
                v.index  = start + k;
                v.top_value = p.top_value;
                v.rms = p.rms;
                const auto spec_token = static_cast<std::size_t>(run.tokens[k]);
                const auto ref_token  = static_cast<std::size_t>(reference.tokens[start + k]);
                v.ref_gap_to_spec_token = double(p.top_value) - bf16_to_float(ra->second[spec_token]);
                v.spec_gap_to_ref_token = double(bf16_to_float(rb->second[spec_token])) -
                                          double(bf16_to_float(rb->second[ref_token]));
                trial.divergences.push_back(v);
            }
        }
        if (!diverged) { break; }
        start += d + 1;
    }
    return trial;
}

} // namespace

int main(int argc, char** argv) {
    std::string artifact = argc > 1 ? argv[1] : "";
    if (artifact.empty() && std::getenv("NINFER_MUSE_DFLASH2_ARTIFACT") != nullptr) {
        artifact = std::getenv("NINFER_MUSE_DFLASH2_ARTIFACT");
    }
    if (artifact.empty()) {
        std::cout << "SKIP: pass <dflash2 artifact.ninfer> or set NINFER_MUSE_DFLASH2_ARTIFACT\n";
        return 77;
    }
    std::vector<Prompt> prompts;
    std::vector<Run> reference;
    // The fixed width last: its rows are the ones NINFER_SPEC_TEST_DUMP keeps.
    constexpr Drafting kDraftings[] = {{15, 7}, {15, 0}};
    std::vector<std::vector<Trial>> trials;
    int graph_allowance_failures = 0;
    try {
        const std::string doc = read_text(std::string(NINFER_SOURCE_DIR) +
                                          "/docs/maintainer/muse-glimmer-model.md");
        {
            ninfer::Engine engine(make_options(artifact, {}, false));
            prompts = build_prompts(engine, doc);
            for (const auto& p : prompts) {
                std::printf("prompt %-22s %zu tokens, %u new\n", p.name.c_str(), p.ids.size(), p.count);
                reference.push_back(generate(engine, p.ids, p.count, true));
            }
        }
        for (const Drafting drafting : kDraftings) {
            trials.emplace_back();
            ninfer::Engine engine(make_options(artifact, drafting, false));
            for (std::size_t k = 0; k < prompts.size(); ++k) {
                std::FILE* dump = nullptr;
                if (const char* dir = std::getenv("NINFER_SPEC_TEST_DUMP")) {
                    const std::string base = std::string(dir) + "/p" + std::to_string(k);
                    if (std::FILE* f = std::fopen((base + "_ids.bin").c_str(), "wb")) {
                        std::vector<std::int32_t> all(prompts[k].ids.begin(), prompts[k].ids.end());
                        all.insert(all.end(), reference[k].tokens.begin(), reference[k].tokens.end());
                        const std::int32_t header[2] = {static_cast<std::int32_t>(prompts[k].ids.size()),
                                                        static_cast<std::int32_t>(reference[k].tokens.size())};
                        std::fwrite(header, sizeof(header), 1, f);
                        std::fwrite(all.data(), 4, all.size(), f);
                        std::fclose(f);
                    }
                    if (std::FILE* f = std::fopen((base + "_ref.bin").c_str(), "wb")) {
                        const std::int64_t first = static_cast<std::int64_t>(prompts[k].ids.size()) - 1;
                        for (std::size_t i = 0; i < reference[k].tokens.size(); ++i) {
                            const auto& row = reference[k].capture.rows.at(first + static_cast<std::int64_t>(i));
                            std::fwrite(row.data(), 2, row.size(), f);
                        }
                        std::fclose(f);
                    }
                    dump = std::fopen((base + "_spec.bin").c_str(), "wb");
                }
                trials.back().push_back(run_segments(engine, k, prompts[k], reference[k], dump));
                if (dump != nullptr) { std::fclose(dump); }
            }
        }
        // The CUDA Graph allowance is a planning constant that sizes the KV pool before the
        // graphs exist. A serving-shaped plan (four lanes, every topology class of a long
        // context) must stay within it, or a later capture would fail for lack of memory.
        // The automatic prefill unit (0) is the wide one where it costs no KV capacity (one lane);
        // its graphs take the same memory as those of the 1024 unit (39.8 MB each at startup of a
        // fresh ninfer-serve). The measurement reads free Device memory around graph preparation,
        // and memory a destroyed Engine of this process released is partly reused by the next
        // one, so the shapes run in increasing graph size: a second one-lane Engine after the
        // first would measure nothing.
        // The second shape has one Graph family per round width.
        struct Shape { std::uint32_t lanes, prefill_chunk; Drafting drafting; };
        for (const Shape shape : {Shape{1U, 0U, {7, 0}}, Shape{4U, 1024U, {15, 7}}}) {
            const std::uint32_t lanes = shape.lanes;
            ninfer::MemorySummary memory;
            {
                ninfer::EngineOptions options = make_options(artifact, shape.drafting, true);
                options.prefill_chunk         = shape.prefill_chunk;
                options.max_context           = 131072;
                options.kv_capacity           = ninfer::KvCapacityPolicy::explicit_capacity(131072);
                options.max_concurrency       = lanes;
                ninfer::Engine engine(std::move(options));
                memory = engine.memory_summary();
            }
            std::printf("graph allowance lanes=%u K=%u min=%u prefill_chunk=%u (resolved %u) "
                        "reserved=%zu measured=%zu\n",
                        lanes, shape.drafting.draft_tokens, shape.drafting.min_draft_tokens,
                        shape.prefill_chunk, memory.prefill_chunk,
                        memory.cuda_graph_allowance_bytes, memory.cuda_graph_measured_bytes);
            if (memory.cuda_graph_measured_bytes == 0 ||
                memory.cuda_graph_measured_bytes > memory.cuda_graph_allowance_bytes) {
                std::cerr << "CUDA Graph allowance does not cover the measured graph memory\n";
                graph_allowance_failures += 1;
            }
            if (shape.prefill_chunk == 0 && memory.prefill_chunk != 2048) {
                std::cerr << "the automatic prefill unit is not the wide one at one lane\n";
                graph_allowance_failures += 1;
            }
        }
    } catch (const std::exception& e) {
        const std::string message = e.what();
        if (message.find("available for runtime") != std::string::npos ||
            message.find("out of memory") != std::string::npos) {
            std::cout << "SKIP: GPU memory insufficient: " << message << '\n';
            return 77;
        }
        std::cerr << "error: " << message << '\n';
        ex::set_muse_probe({});
        return 2;
    }

    int failures = graph_allowance_failures;
    const bool verbose = std::getenv("NINFER_SPEC_TEST_VERBOSE") != nullptr;
    // Per-column relative error statistics across all prompts.
    struct Bucket { double sum = 0, worst = 0; std::size_t n = 0; };
    std::map<int, Bucket> by_column;
    for (std::size_t config = 0; config < trials.size(); ++config) {
        const Drafting drafting = kDraftings[config];
        std::printf("#### K=%u min=%u\n", drafting.draft_tokens, drafting.min_draft_tokens);
        std::uint64_t rounds = 0, wide_rounds = 0;
        for (const Trial& t : trials[config]) {
            rounds += t.rounds;
            wide_rounds += t.wide_rounds;
        }
        if (drafting.min_draft_tokens != 0) {
            std::printf("%llu of %llu rounds were wide\n",
                        static_cast<unsigned long long>(wide_rounds),
                        static_cast<unsigned long long>(rounds));
            if (wide_rounds == 0 || wide_rounds == rounds) {
                std::printf("  FAIL: the run did not use both round widths\n");
                ++failures;
            }
        }
        for (std::size_t k = 0; k < prompts.size(); ++k) {
            const Trial& t = trials[config][k];
            double rel_sum = 0, rel_worst = 0, diff_worst = 0;
            for (const Point& p : t.points) {
                rel_sum += p.rel;
                rel_worst = std::max(rel_worst, p.rel);
                diff_worst = std::max(diff_worst, p.max_diff);
                auto& b = by_column[p.column];
                b.sum += p.rel; b.worst = std::max(b.worst, p.rel); ++b.n;
                if (verbose) {
                    std::printf("     %s i=%3zu col=%2d rel %.3f rms %.3f max %.3f top1-2 %.3f "
                                "top %.2f\n",
                                prompts[k].name.c_str(), p.index, p.column, p.rel, p.rms, p.max_diff,
                                p.top_gap, p.top_value);
                }
            }
            std::printf("== %s: %zu reference tokens, %llu segments (speculative restarts), "
                        "%.2f tokens per round\n",
                        prompts[k].name.c_str(), reference[k].tokens.size(),
                        static_cast<unsigned long long>(t.segments),
                        t.rounds ? 1.0 + double(t.accepted) / double(t.rounds) : 0.0);
            std::printf("   %zu compared positions: mean relative candidate error %.4f, "
                        "worst %.4f, largest single logit difference %.3f, %zu divergences\n",
                        t.points.size(),
                        t.points.empty() ? 0.0 : rel_sum / double(t.points.size()), rel_worst,
                        diff_worst, t.divergences.size());
            for (const Divergence& v : t.divergences) {
                // A divergence must be explained by the noise of the two paths: the logit distance
                // between the competing tokens is bounded by a multiple of the relative noise times
                // the logit scale.
                const double band = kNearTieRelative * std::max(1.0, std::abs(v.top_value));
                const bool ok =
                    v.ref_gap_to_spec_token <= band && v.spec_gap_to_ref_token <= band;
                std::printf("   divergence at index %zu: reference prefers its token by %.3f, "
                            "speculative row prefers its own by %.3f (band %.3f, top logit %.2f) "
                            "%s\n",
                            v.index, v.ref_gap_to_spec_token, v.spec_gap_to_ref_token, band,
                            v.top_value, ok ? "ok" : "NOT A NEAR TIE");
                if (!ok) { ++failures; }
            }
            if (!t.points.empty() &&
                double(t.divergences.size()) / double(t.points.size()) > kMaxDivergenceRate) {
                std::printf("  FAIL %s: %zu divergences in %zu positions exceed the rate %.2f\n",
                            prompts[k].name.c_str(), t.divergences.size(), t.points.size(),
                            kMaxDivergenceRate);
                ++failures;
            }
            if (reference[k].tokens.size() < prompts[k].count / 2 || t.rounds == 0) {
                std::printf("  FAIL %s: stream too short or speculation did not run\n",
                            prompts[k].name.c_str());
                ++failures;
            }
            if (rel_sum / double(std::max<std::size_t>(1, t.points.size())) >
                    prompts[k].mean_rel_limit ||
                rel_worst > kWorstRelNoise) {
                std::printf("  FAIL %s: verify-vs-decode logits exceed the noise floor "
                            "(mean %.3f, worst %.3f)\n",
                            prompts[k].name.c_str(), prompts[k].mean_rel_limit, kWorstRelNoise);
                ++failures;
            }
        }
    }
    std::printf("relative candidate error by verify column (-1: prefill column):\n");
    for (const auto& [column, b] : by_column) {
        std::printf("   col %2d: n=%3zu mean %.4f worst %.4f\n", column, b.n, b.sum / double(b.n), b.worst);
    }
    std::printf("%s\n", failures == 0 ? "PASS" : "FAILED");
    return failures == 0 ? 0 : 1;
}
