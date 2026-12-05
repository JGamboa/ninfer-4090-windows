// Lossless check of Qwen4 MTP self-speculative decoding (hyper-connection draft layer, PLE and GDN
// replay records, QSA) on a real text+mtp artifact.
//
// Greedy verification is exact, but a round's width changes the floating-point summation order, and
// on this top-8 MoE model BF16-level noise flips the argmax even at positions with a logprob gap
// of up to ~3 nats (see kMaxChoiceGapNats). Bit-identical text across routes is therefore not
// required. Instead each speculative configuration's output is teacher-forced through the scoring
// route, an independent evaluation of the same prefixes, and at every position:
//   * a token that is not the scoring argmax must be within kMaxChoiceGapNats of it, and
//   * the share of such positions must stay at or below kMaxMismatchFraction.
// Differences within kTieNats are ties and are reported as such. The same statistics for the
// non-speculative T=1 route are printed as the baseline. With quantized KV nothing is blocking
// on these thresholds. Further:
//   * the same configuration in two fresh Engines produces identical token ids (blocking);
//   * MTP must have drafted and accepted tokens, so the speculative path ran (blocking);
//   * the n-gram extension (wide rounds, V > K) is run as a second configuration.
//
// Environment: NINFER_TEST_ARTIFACT (required; a Qwen4 text+mtp artifact), NINFER_QWEN4_MTP_DRAFTS
// (MTP depth K, default 3), NINFER_QWEN4_MTP_KV_DTYPE (bf16|fp8, default bf16),
// NINFER_QWEN4_MTP_MAX_NEW (default 192), NINFER_QWEN4_MTP_CONTEXT (default 4096).

#include "ninfer/engine.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

// One BF16 step is 1/16 nat for |logit| in [8,16); a tie is at most one step apart.
constexpr double kTieNats = 0.0625;

// Qwen4-35B-A3B routes each token through top-8 experts, so BF16-level differences between two
// valid routes are amplified into argmax flips at positions with a real logprob gap. Measured on
// the real model: two valid scoring runs of the same 37 tokens (different chunking) disagree on
// the argmax at 3 of 37 positions (about 8%) with max |dlogprob| 1.12 nats; injecting 0.45% rms
// noise into the residual stream gives the same behaviour. A correct speculative route therefore
// (a) picks tokens at most kMaxChoiceGapNats below the scoring argmax (the measured noise tail,
// with margin) and (b) disagrees with the scoring argmax at no more than kMaxMismatchFraction of
// positions (the 8% route-vs-route baseline plus margin). A decode defect shifts logits by far
// more and fails both bounds. Full run (4 prompts x 192 tokens, K=3, BF16 KV): T=1 29/768
// mismatches (3.8%, worst gap 2.41 nats), MTP 21/768 (2.7%, worst 3.91), MTP+ngram 20/768 (2.6%,
// worst 3.91); the gap compares two scoring calls with different chunking, so it carries that
// noise too (some gaps come out negative by >1 nat), hence a bound above the worst measured 3.91.
constexpr double kMaxChoiceGapNats    = 4.5;
constexpr double kMaxMismatchFraction = 0.15;

std::uint32_t env_u32(const char* name, std::uint32_t fallback) {
    const char* value = std::getenv(name);
    if (value == nullptr || *value == '\0') { return fallback; }
    return static_cast<std::uint32_t>(std::stoul(value));
}

ninfer::KvCacheStorage kv_under_test() {
    const char* value           = std::getenv("NINFER_QWEN4_MTP_KV_DTYPE");
    const std::string_view text = value == nullptr || *value == '\0' ? "bf16" : value;
    if (text == "bf16") { return ninfer::KvCacheStorage::BFloat16; }
    if (text == "fp8") { return ninfer::KvCacheStorage::Fp8E4M3Row256; }
    throw std::invalid_argument("NINFER_QWEN4_MTP_KV_DTYPE: unsupported KV-cache storage");
}

// Raw continuation prompts: every route sees identical token ids without a chat template.
std::vector<std::string> prompts() {
    std::string code = "import math\n\n\n";
    for (const char* name : {"area", "perimeter", "diagonal", "scale"}) {
        code += "def rectangle_" + std::string(name) +
                "(width: float, height: float) -> float:\n"
                "    \"\"\"Return the " +
                name +
                " of a rectangle.\"\"\"\n"
                "    if width < 0 or height < 0:\n"
                "        raise ValueError(\"negative size\")\n"
                "    return math.hypot(width, height)\n\n\n";
    }
    code += "def rectangle_";
    return {code,
            "Write a short story about a lighthouse keeper.\n\nStory:",
            "Explain how a transformer language model generates text, step by step.\n\n1.",
            "The capital of France is"};
}

ninfer::EngineOptions generation_options(const char* artifact, bool speculative, bool ngram) {
    ninfer::EngineOptions options;
    options.artifact_path   = artifact;
    options.max_context     = env_u32("NINFER_QWEN4_MTP_CONTEXT", 4096);
    options.kv_capacity     = ninfer::KvCapacityPolicy::explicit_capacity(options.max_context);
    options.max_concurrency = 1;
    options.kv_cache        = kv_under_test();
    if (speculative) {
        options.speculative.backend       = ninfer::SpeculativeBackend::Mtp;
        options.speculative.draft_tokens  = env_u32("NINFER_QWEN4_MTP_DRAFTS", 3);
        options.speculative.proposal_head = ninfer::ProposalHead::Full;
        if (ngram) {
            options.speculative.ngram.mode       = ninfer::NgramDraftMode::Chain;
            options.speculative.ngram.max_drafts = 15;
        }
    }
    return options;
}

struct Run {
    std::vector<std::vector<ninfer::TokenId>> outputs;
    std::uint64_t drafted  = 0;
    std::uint64_t accepted = 0;
    std::uint64_t rounds   = 0;
    std::uint64_t wide     = 0;
};

Run generate_all(ninfer::Engine& engine,
                 const std::vector<std::vector<ninfer::TokenId>>& prompt_ids) {
    Run run;
    ninfer::RequestOptions request;
    request.execution.requested_output_tokens = env_u32("NINFER_QWEN4_MTP_MAX_NEW", 192);
    request.execution.sampling.temperature    = 0.0F;
    request.execution.allow_prefix_reuse      = false;
    request.stop.include_model_defaults       = false;
    for (const auto& ids : prompt_ids) {
        const ninfer::GenerationResult result =
            engine.generate(engine.prepare_tokens(ids, false), request);
        run.outputs.push_back(result.generated_token_ids);
        run.drafted += result.speculative.drafted_tokens;
        run.accepted += result.speculative.accepted_tokens;
        run.rounds += result.speculative.rounds;
        run.wide += result.speculative.wide_rounds;
    }
    return run;
}

std::optional<std::size_t> first_divergence(const std::vector<ninfer::TokenId>& a,
                                            const std::vector<ninfer::TokenId>& b) {
    const std::size_t common = std::min(a.size(), b.size());
    for (std::size_t i = 0; i < common; ++i) {
        if (a[i] != b[i]) { return i; }
    }
    if (a.size() != b.size()) { return common; }
    return std::nullopt;
}

} // namespace

int main() {
    const char* artifact = std::getenv("NINFER_TEST_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::cout << "SKIP: NINFER_TEST_ARTIFACT is not set\n";
        return 77;
    }

    std::vector<std::vector<ninfer::TokenId>> prompt_ids;
    Run mtp_first, mtp_second, ngram, reference;
    {
        ninfer::Engine engine(generation_options(artifact, true, false));
        for (const std::string& text : prompts()) { prompt_ids.push_back(engine.tokenize_text(text)); }
        mtp_first = generate_all(engine, prompt_ids);
    }
    {
        ninfer::Engine engine(generation_options(artifact, true, false));
        mtp_second = generate_all(engine, prompt_ids);
    }
    {
        ninfer::Engine engine(generation_options(artifact, true, true));
        ngram = generate_all(engine, prompt_ids);
    }
    {
        ninfer::Engine engine(generation_options(artifact, false, false));
        reference = generate_all(engine, prompt_ids);
    }

    int failures = 0;
    if (mtp_first.outputs != mtp_second.outputs) {
        std::cerr << "FAIL: MTP is not deterministic across two fresh Engines\n";
        ++failures;
    }
    if (mtp_first.drafted == 0 || mtp_first.accepted == 0) {
        std::cerr << "FAIL: MTP drafted " << mtp_first.drafted << " and accepted "
                  << mtp_first.accepted << " tokens; the speculative path was not exercised\n";
        ++failures;
    }
    std::cout << "mtp: drafted " << mtp_first.drafted << ", accepted " << mtp_first.accepted << " in "
              << mtp_first.rounds << " rounds\n";
    std::cout << "mtp+ngram: drafted " << ngram.drafted << ", accepted " << ngram.accepted << " in "
              << ngram.rounds << " rounds (" << ngram.wide << " wide)\n";

    ninfer::EngineOptions scoring_options;
    scoring_options.artifact_path = artifact;
    scoring_options.purpose       = ninfer::EnginePurpose::CausalScoring;
    scoring_options.max_context   = env_u32("NINFER_QWEN4_MTP_CONTEXT", 4096);
    scoring_options.kv_cache      = kv_under_test();
    ninfer::Engine scorer(scoring_options);

    // Teacher-forced check of every generated position against the scoring route, an independent
    // evaluation of the same prefix (see the header comment for the thresholds).
    const bool blocking = kv_under_test() == ninfer::KvCacheStorage::BFloat16;
    const struct {
        const char* label;
        const Run* run;
        bool gated;
    } configurations[] = {{"reference (T=1)", &reference, false},
                          {"mtp", &mtp_first, true},
                          {"mtp+ngram", &ngram, true}};
    for (const auto& [label, run, gated] : configurations) {
        std::size_t positions = 0, mismatches = 0, ties = 0;
        double worst_gap = 0.0;
        for (std::size_t p = 0; p < prompt_ids.size(); ++p) {
            const auto& output = run->outputs[p];
            if (gated && output.size() != reference.outputs[p].size()) {
                std::cerr << "FAIL: " << label << " prompt " << p << " output length differs\n";
                failures += blocking ? 1 : 0;
            }
            if (output.empty()) { continue; }
            std::vector<ninfer::TokenId> tokens = prompt_ids[p];
            const auto first_target             = static_cast<std::uint32_t>(tokens.size());
            tokens.insert(tokens.end(), output.begin(), output.end());
            const ninfer::CausalScore score =
                scorer.score_tokens(tokens, first_target, {false, true});
            for (std::size_t i = 0; i < output.size(); ++i) {
                ++positions;
                if (score.argmax[i] == output[i]) { continue; }
                ++mismatches;
                // Logprob of the scoring argmax at this position, for the gap to the chosen token.
                std::vector<ninfer::TokenId> context(tokens.begin(),
                                                     tokens.begin() + first_target + i);
                context.push_back(score.argmax[i]);
                const double argmax_logprob =
                    scorer.score_tokens(context, static_cast<std::uint32_t>(context.size() - 1))
                        .logprobs.back();
                const double gap = argmax_logprob - static_cast<double>(score.logprobs[i]);
                worst_gap        = std::max(worst_gap, gap);
                ties += gap <= kTieNats ? 1 : 0;
                std::cout << "  " << label << " prompt " << p << " token " << i << ": chose "
                          << output[i] << " (" << std::setprecision(6) << score.logprobs[i]
                          << "), scoring argmax " << score.argmax[i] << " (" << argmax_logprob
                          << "), gap " << gap << " nats" << (gap <= kTieNats ? " (tie)" : "")
                          << '\n';
                if (gated && gap > kMaxChoiceGapNats) {
                    std::cerr << "FAIL: " << label << " prompt " << p << " token " << i
                              << " is " << gap << " nats below the scoring argmax (bound "
                              << kMaxChoiceGapNats << ")\n";
                    failures += blocking ? 1 : 0;
                }
            }
        }
        const double fraction =
            positions == 0 ? 0.0 : static_cast<double>(mismatches) / static_cast<double>(positions);
        std::cout << label << ": " << mismatches << " of " << positions
                  << " positions differ from the scoring argmax (" << ties << " ties, worst gap "
                  << worst_gap << " nats, fraction " << fraction << ")\n";
        if (gated && fraction > kMaxMismatchFraction) {
            std::cerr << "FAIL: " << label << " mismatch fraction " << fraction << " exceeds "
                      << kMaxMismatchFraction << '\n';
            failures += blocking ? 1 : 0;
        }
    }
    for (const auto& [label, run] : {std::pair{"mtp", &mtp_first}, std::pair{"mtp+ngram", &ngram}}) {
        std::size_t divergent = 0;
        for (std::size_t p = 0; p < prompt_ids.size(); ++p) {
            divergent += first_divergence(reference.outputs[p], run->outputs[p]) ? 1 : 0;
        }
        std::cout << label << ": " << divergent << " of " << prompt_ids.size()
                  << " prompts diverge from the T=1 route (informational)\n";
    }

    if (failures != 0) {
        std::cerr << failures << " Qwen4 MTP lossless check(s) failed\n";
        return 1;
    }
    std::cout << "qwen4 mtp lossless: PASS\n";
    return 0;
}
