#include "models/qwen3_5/frontend/output_session.h"
#include "models/qwen3_5/frontend/output_session_backend.h"
#include "models/qwen3_5/frontend/output_session_common.h"
#include "models/qwen3_5/frontend/chat_template.h"
#include "models/qwen3_5/frontend/tokenizer.h"
#include "models/qwen3_5/frontend/tool_call_parser.h"
#include "text/unicode.h"
#include <algorithm>
#include <array>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::models::qwen3_5 {
namespace {
namespace fi                                = frontend;
constexpr std::string_view kThinkClose      = "</think>";
using output_detail::append_delta;
using output_detail::ChannelStopState;
using output_detail::close_channel;
using output_detail::consume_generated_utf8;
using output_detail::feed_channel;
using output_detail::kUtf8Replacement;
using output_detail::longest_suffix_prefix;
using output_detail::StopMatch;
using output_detail::stop_match_precedes;

template <std::size_t Size>
consteval std::array<std::size_t, Size> make_prefix_failure_table(std::string_view pattern) {
    std::array<std::size_t, Size> failure{};
    for (std::size_t index = 1; index < Size; ++index) {
        std::size_t matched = failure[index - 1U];
        while (matched != 0 && pattern[index] != pattern[matched]) {
            matched = failure[matched - 1U];
        }
        if (pattern[index] == pattern[matched]) { ++matched; }
        failure[index] = matched;
    }
    return failure;
}

struct PrefixExecutionTracker {
    static constexpr std::string_view kBoundary = fi::kCanonicalReasoningCloseSerialization;
    static constexpr auto kFailure = make_prefix_failure_table<kBoundary.size()>(kBoundary);

    // Returns the byte offset immediately after the first completed boundary in this token.
    [[nodiscard]] std::optional<std::size_t> feed(std::string_view bytes) noexcept {
        if (!tracking) { return std::nullopt; }
        for (std::size_t offset = 0; offset < bytes.size(); ++offset) {
            const char byte = bytes[offset];
            while (matched != 0 && byte != kBoundary[matched]) { matched = kFailure[matched - 1U]; }
            if (byte == kBoundary[matched]) { ++matched; }
            if (matched != kBoundary.size()) { continue; }
            tracking = false;
            matched  = 0;
            return offset + 1U;
        }
        return std::nullopt;
    }

    std::size_t matched = 0;
    bool tracking       = false;
};

struct DecoderState : ChannelStopState {
    std::string utf8_pending;
    std::string think_marker_pending;
    bool in_reasoning              = false;
    bool strip_content_leading     = false;
    bool terminal                  = false;
    std::uint32_t reasoning_tokens = 0;
    std::optional<std::uint32_t> matched_stop_order;
};

struct SemanticThinkingState {
    std::optional<std::uint32_t> budget;
    std::string close_pending;
    std::uint32_t model_thinking_tokens = 0;
    std::uint32_t injected_tokens       = 0;
    bool in_reasoning                   = false;
    bool control_pending                = false;
    bool applied                        = false;
};

void feed_semantic_thinking(SemanticThinkingState& state, std::string_view bytes) {
    if (!state.in_reasoning || bytes.empty()) { return; }
    state.close_pending.append(bytes);
    if (state.close_pending.find(kThinkClose) != std::string::npos) {
        state.close_pending.clear();
        state.in_reasoning    = false;
        state.control_pending = false;
        return;
    }
    const std::size_t hold = longest_suffix_prefix(state.close_pending, kThinkClose, true);
    state.close_pending.erase(0, state.close_pending.size() - hold);
}

void feed_content(DecoderState& state, std::string text, const StopPolicy& policy,
                  PublishedOutput& emitted, std::uint32_t committed_tokens, StopMatch* best_match) {
    if (state.strip_content_leading) {
        std::size_t begin = 0;
        while (begin < text.size() && std::isspace(static_cast<unsigned char>(text[begin])) != 0) {
            ++begin;
        }
        text.erase(0, begin);
        if (!text.empty()) { state.strip_content_leading = false; }
    }
    feed_channel(state, OutputChannel::Content, text, policy, emitted, committed_tokens,
                 best_match);
}

void feed_decoded_text(DecoderState& state, std::string_view text, const StopPolicy& policy,
                       PublishedOutput& emitted, std::uint32_t committed_tokens,
                       StopMatch* best_match) {
    if (!state.in_reasoning) {
        feed_content(state, std::string(text), policy, emitted, committed_tokens, best_match);
        return;
    }

    state.think_marker_pending.append(text);
    const std::size_t marker = state.think_marker_pending.find(kThinkClose);
    if (marker != std::string::npos) {
        feed_channel(state, OutputChannel::Reasoning,
                     std::string_view(state.think_marker_pending).substr(0, marker), policy,
                     emitted, committed_tokens, best_match);
        close_channel(state, OutputChannel::Reasoning, emitted);
        std::string content = state.think_marker_pending.substr(marker + kThinkClose.size());
        state.think_marker_pending.clear();
        state.in_reasoning          = false;
        state.strip_content_leading = true;
        feed_content(state, std::move(content), policy, emitted, committed_tokens, best_match);
        return;
    }

    const std::size_t hold = longest_suffix_prefix(state.think_marker_pending, kThinkClose, true);
    const std::size_t safe = state.think_marker_pending.size() - hold;
    feed_channel(state, OutputChannel::Reasoning,
                 std::string_view(state.think_marker_pending).substr(0, safe), policy, emitted,
                 committed_tokens, best_match);
    state.think_marker_pending.erase(0, safe);
}

void feed_token_bytes(DecoderState& state, std::string_view bytes, const StopPolicy& policy,
                      PublishedOutput& emitted, std::uint32_t committed_tokens,
                      StopMatch* best_match) {
    state.utf8_pending.append(bytes);
    const std::string text = consume_generated_utf8(state.utf8_pending);
    feed_decoded_text(state, text, policy, emitted, committed_tokens, best_match);
}

void terminalize(DecoderState& state, const StopPolicy& policy, PublishedOutput& emitted,
                 std::uint32_t committed_tokens) {
    if (!state.utf8_pending.empty()) {
        // A token budget can end between byte-level tokens of one code point.
        // Publish the standard replacement character rather than an invalid
        // UTF-8 suffix; the logical token prefix remains exact.
        state.utf8_pending.clear();
        feed_decoded_text(state, kUtf8Replacement, policy, emitted, committed_tokens, nullptr);
    }
    if (state.in_reasoning) {
        feed_channel(state, OutputChannel::Reasoning, state.think_marker_pending, policy, emitted,
                     committed_tokens, nullptr);
        state.think_marker_pending.clear();
        close_channel(state, OutputChannel::Reasoning, emitted);
    } else {
        close_channel(state, OutputChannel::Content, emitted);
    }
    state.stop_pending = {};
    state.terminal     = true;
}

DecoderState terminal_state(DecoderState state) {
    state.utf8_pending.clear();
    state.think_marker_pending.clear();
    state.stop_pending = {};
    state.terminal     = true;
    return state;
}

} // namespace

class QwenOutputBackend final : public detail::OutputBackend {
public:
    QwenOutputBackend(std::shared_ptr<const fi::Tokenizer> tokenizer_, StopPolicy policy_,
                      OutputOptions output,
                      bool starts_in_reasoning, ThinkingControlOptions thinking,
                      std::shared_ptr<const std::vector<TokenId>> thinking_control_tokens_,
                      std::shared_ptr<const fi::ToolCallOutputContract> tool_call_output_)
        : tokenizer(std::move(tokenizer_)), policy(std::move(policy_)),
          thinking_control_tokens(std::move(thinking_control_tokens_)),
          preserve_special(output.raw || output.preserve_special_tokens),
          split_reasoning(starts_in_reasoning && !output.raw),
          tool_call_output(output.raw ? nullptr : std::move(tool_call_output_),
                           output.tool_name_max_length) {
        if (thinking.budget && *thinking.budget == 0) {
            throw std::invalid_argument("thinking budget must be positive");
        }
        think_close_token         = tokenizer->added_token_id(kThinkClose);
        state.in_reasoning        = split_reasoning;
        prefix_execution.tracking = starts_in_reasoning;
        semantic.budget           = thinking.budget;
        // The presentation decoder already tracks normal reasoning output. Keep the independent
        // semantic tracker dormant unless a cap needs it, so the default unlimited path does not
        // decode every model token twice.
        semantic.in_reasoning = starts_in_reasoning && thinking.budget.has_value();
    }

    // Bytes the presentation decoder sees for one generated token. Special tokens are hidden
    // unless the caller preserves them, except the reasoning close marker while the reasoning
    // phase is open: the channel split is defined by that marker whether or not the tokenizer
    // flags it special (the stock Qwen4 tokenizer does, Qwen3.5 does not).
    std::string_view presentation_bytes(TokenId token, const fi::DecodedTokenView& decoded) const {
        if (preserve_special || !decoded.special) { return decoded.bytes; }
        if (think_close_token && token == *think_close_token && preview_state.in_reasoning) {
            return decoded.bytes;
        }
        return {};
    }

    runtime::OutputDecision preview_model(std::span<const TokenId> tokens,
                                          std::uint32_t total_budget_remaining,
                                          FinishReason limit_reason) override;
    std::uint32_t
    model_token_budget_remaining(std::uint32_t total_budget_remaining) const noexcept override;
    std::span<const TokenId> pending_control_tokens() const noexcept override;
    runtime::OutputDecision preview_control(std::span<const TokenId> tokens,
                                            std::uint32_t total_budget_remaining) override;
    void validate_generation_capacity(std::uint32_t effective_output_tokens) const override;
    runtime::OutputDecision preview_terminal(FinishReason reason) override;
    PublishedOutput commit_preview() override;
    std::vector<GeneratedToolCall> take_tool_calls() noexcept override;
    ToolCallParseDiagnostics tool_call_parse_diagnostics() const noexcept override;
    std::uint32_t reasoning_tokens() const noexcept override;
    ThinkingBudgetStats thinking_stats() const noexcept override;
    std::optional<std::string> matched_stop_string() const override;

    std::shared_ptr<const fi::Tokenizer> tokenizer;
    StopPolicy policy;
    std::shared_ptr<const std::vector<TokenId>> thinking_control_tokens;
    std::optional<TokenId> think_close_token;
    bool preserve_special = false;
    bool split_reasoning  = false;
    DecoderState state;
    DecoderState preview_state;
    SemanticThinkingState semantic;
    SemanticThinkingState preview_semantic;
    PrefixExecutionTracker prefix_execution;
    PrefixExecutionTracker preview_prefix_execution;
    std::optional<std::uint32_t> preview_execution_split_after;
    PublishedOutput preview_output;
    fi::ToolCallOutputDecoder tool_call_output;
    std::vector<GeneratedToolCall> tool_calls;
    ToolCallParseDiagnostics tool_call_parse;
    bool preview_ready = false;
};

runtime::OutputDecision QwenOutputBackend::preview_model(std::span<const TokenId> tokens,
                                                     std::uint32_t total_budget_remaining,
                                                     FinishReason limit_reason) {
    if (state.terminal) { throw std::logic_error("output session is already terminal"); }
    if (preview_ready) { throw std::logic_error("output session already has a preview"); }
    if (semantic.control_pending) {
        throw std::logic_error("model output cannot advance while thinking control is pending");
    }
    if (tokens.empty()) {
        throw std::invalid_argument("cannot preview an empty generated-token round");
    }
    if (tokens.size() > total_budget_remaining) {
        throw std::invalid_argument("generated-token round exceeds the remaining budget");
    }
    if (limit_reason != FinishReason::OutputLimit &&
        limit_reason != FinishReason::ContextCapacity) {
        throw std::invalid_argument("generated-token budget has an invalid limit reason");
    }

    preview_state            = state;
    preview_semantic         = semantic;
    preview_prefix_execution = prefix_execution;
    preview_execution_split_after.reset();
    preview_output.clear();

    const auto complete = [&](std::uint32_t count, FinishReason reason,
                              runtime::ContinuationAction continuation =
                                  runtime::ContinuationAction::Decode) {
        if (reason != FinishReason::None) { preview_semantic.control_pending = false; }
        if (preview_execution_split_after && *preview_execution_split_after > count) {
            throw std::logic_error("prefix execution split exceeds the accepted token prefix");
        }
        preview_ready = true;
        return runtime::OutputDecision{
            .accepted_tokens              = count,
            .finish_reason                = reason,
            .continuation                 = continuation,
            .prefix_execution_split_after = preview_execution_split_after,
        };
    };

    for (std::size_t index = 0; index < tokens.size(); ++index) {
        const std::uint32_t count          = static_cast<std::uint32_t>(index + 1);
        const TokenId token                = tokens[index];
        const fi::DecodedTokenView decoded = tokenizer->decoded_token(token);

        if (const auto boundary = preview_prefix_execution.feed(decoded.bytes);
            boundary && *boundary == decoded.bytes.size()) {
            preview_execution_split_after = count;
        }

        if (preview_state.in_reasoning) { ++preview_state.reasoning_tokens; }
        if (preview_semantic.in_reasoning) {
            ++preview_semantic.model_thinking_tokens;
            if (preview_semantic.budget &&
                preview_semantic.model_thinking_tokens > *preview_semantic.budget) {
                throw std::logic_error("model output exceeded the licensed thinking budget");
            }
            feed_semantic_thinking(preview_semantic, decoded.bytes);
        }

        const bool stop_token =
            std::find(policy.token_ids.begin(), policy.token_ids.end(), token) !=
            policy.token_ids.end();
        DecoderState before_state;
        PublishedOutput before_output;
        if (stop_token && !policy.publish_stop_token) {
            before_state  = preview_state;
            before_output = preview_output;
        }

        StopMatch match;
        const std::string_view bytes = presentation_bytes(token, decoded);
        feed_token_bytes(preview_state, bytes, policy, preview_output, count,
                         &match);

        if (match.found) {
            preview_state = terminal_state(std::move(preview_state));
            preview_state.matched_stop_order = match.declaration_order;
            preview_output                   = std::move(match.output);
            return complete(match.committed_tokens, FinishReason::StopString);
        }

        if (stop_token) {
            if (!policy.publish_stop_token) {
                preview_state  = std::move(before_state);
                preview_output = std::move(before_output);
            }
            terminalize(preview_state, policy, preview_output, count);
            return complete(count, FinishReason::StopToken);
        }
    }

    const auto count = static_cast<std::uint32_t>(tokens.size());
    if (tokens.size() == total_budget_remaining) {
        terminalize(preview_state, policy, preview_output, count);
        return complete(count, limit_reason);
    }
    if (preview_semantic.in_reasoning && preview_semantic.budget &&
        preview_semantic.model_thinking_tokens == *preview_semantic.budget) {
        preview_semantic.control_pending = true;
        return complete(count, FinishReason::None, runtime::ContinuationAction::ApplyTargetControl);
    }
    return complete(count, FinishReason::None);
}

std::uint32_t
QwenOutputBackend::model_token_budget_remaining(std::uint32_t total_budget_remaining) const noexcept {
    if (!semantic.budget || !semantic.in_reasoning || semantic.applied) {
        return total_budget_remaining;
    }
    if (semantic.control_pending ||
        semantic.model_thinking_tokens >= *semantic.budget) {
        return 0;
    }
    return std::min(total_budget_remaining,
                    *semantic.budget - semantic.model_thinking_tokens);
}

std::span<const TokenId> QwenOutputBackend::pending_control_tokens() const noexcept {
    if (!semantic.control_pending || !thinking_control_tokens) {
        return {};
    }
    return *thinking_control_tokens;
}

runtime::OutputDecision QwenOutputBackend::preview_control(std::span<const TokenId> tokens,
                                                       std::uint32_t total_budget_remaining) {
    if (state.terminal) { throw std::logic_error("output session is already terminal"); }
    if (preview_ready) { throw std::logic_error("output session already has a preview"); }
    const std::span<const TokenId> expected = pending_control_tokens();
    if (expected.empty() || tokens.size() != expected.size() ||
        !std::equal(tokens.begin(), tokens.end(), expected.begin())) {
        throw std::invalid_argument("thinking control preview requires the exact pending span");
    }
    if (tokens.size() > total_budget_remaining) {
        throw std::invalid_argument("thinking control span exceeds the remaining output budget");
    }

    preview_state            = state;
    preview_semantic         = semantic;
    preview_prefix_execution = prefix_execution;
    preview_execution_split_after.reset();
    preview_output.clear();
    for (std::size_t index = 0; index < tokens.size(); ++index) {
        const TokenId token                = tokens[index];
        const fi::DecodedTokenView decoded = tokenizer->decoded_token(token);
        if (const auto boundary = preview_prefix_execution.feed(decoded.bytes);
            boundary && *boundary == decoded.bytes.size()) {
            preview_execution_split_after = static_cast<std::uint32_t>(index + 1U);
        }
        if (preview_state.in_reasoning) { ++preview_state.reasoning_tokens; }
        feed_semantic_thinking(preview_semantic, decoded.bytes);
        const std::string_view token_bytes = presentation_bytes(token, decoded);
        feed_token_bytes(preview_state, token_bytes, policy,
                         preview_output, static_cast<std::uint32_t>(index + 1), nullptr);
    }
    if (preview_semantic.in_reasoning) {
        throw std::logic_error("canonical thinking control did not close the thinking phase");
    }
    if (split_reasoning && preview_state.in_reasoning) {
        throw std::logic_error("canonical thinking control did not close the reasoning channel");
    }
    preview_semantic.control_pending = false;
    preview_semantic.applied         = true;
    preview_semantic.injected_tokens = static_cast<std::uint32_t>(tokens.size());
    preview_ready                    = true;
    return runtime::OutputDecision{
        .accepted_tokens              = static_cast<std::uint32_t>(tokens.size()),
        .prefix_execution_split_after = preview_execution_split_after,
    };
}

void QwenOutputBackend::validate_generation_capacity(std::uint32_t effective_output_tokens) const {
    if (!semantic.budget || !semantic.in_reasoning ||
        effective_output_tokens <= *semantic.budget) {
        return;
    }
    const std::uint64_t remaining =
        static_cast<std::uint64_t>(effective_output_tokens) - *semantic.budget;
    const std::uint64_t required =
        static_cast<std::uint64_t>(thinking_control_tokens->size()) + 1U;
    if (remaining < required) {
        throw std::invalid_argument(
            "effective output capacity after the thinking budget must fit the complete control "
            "suffix and one post-close model token");
    }
}

runtime::OutputDecision QwenOutputBackend::preview_terminal(FinishReason reason) {
    if (state.terminal) { throw std::logic_error("output session is already terminal"); }
    if (preview_ready) { throw std::logic_error("output session already has a preview"); }
    if (reason == FinishReason::None || reason == FinishReason::StopString ||
        reason == FinishReason::StopToken) {
        throw std::invalid_argument("invalid between-round terminal decoder reason");
    }
    preview_state            = state;
    preview_semantic         = semantic;
    preview_prefix_execution = prefix_execution;
    preview_execution_split_after.reset();
    preview_semantic.control_pending = false;
    preview_output.clear();
    terminalize(preview_state, policy, preview_output, 0);
    preview_ready = true;
    return runtime::OutputDecision{.accepted_tokens = 0, .finish_reason = reason};
}

PublishedOutput QwenOutputBackend::commit_preview() {
    if (!preview_ready) { std::terminate(); }
    using std::swap;
    swap(state, preview_state);
    swap(semantic, preview_semantic);
    swap(prefix_execution, preview_prefix_execution);
    PublishedOutput output = std::move(preview_output);
    preview_output.clear();
    preview_ready = false;

    for (OutputDelta& delta : output) {
        if (delta.channel == OutputChannel::Content) {
            delta.text = tool_call_output.feed(delta.text);
        }
    }
    if (state.terminal) {
        fi::ToolCallOutputDecoder::Terminal terminal = tool_call_output.finish();
        tool_calls                            = std::move(terminal.tool_calls);
        tool_call_parse                       = terminal.diagnostics;
        if (!terminal.content.empty()) {
            OutputDelta* content = nullptr;
            for (OutputDelta& delta : output) {
                if (delta.channel == OutputChannel::Content) { content = &delta; }
            }
            if (content != nullptr) {
                content->text += terminal.content;
            } else {
                output.push_back(OutputDelta{.channel = OutputChannel::Content,
                                             .text    = std::move(terminal.content)});
            }
        }
    }
    return output;
}

std::vector<GeneratedToolCall> QwenOutputBackend::take_tool_calls() noexcept {
    return std::move(tool_calls);
}

ToolCallParseDiagnostics QwenOutputBackend::tool_call_parse_diagnostics() const noexcept {
    return tool_call_parse;
}

std::uint32_t QwenOutputBackend::reasoning_tokens() const noexcept {
    return state.reasoning_tokens;
}

ThinkingBudgetStats QwenOutputBackend::thinking_stats() const noexcept {
    return ThinkingBudgetStats{
        .configured_budget     = semantic.budget,
        .model_thinking_tokens = semantic.model_thinking_tokens,
        .injected_tokens       = semantic.injected_tokens,
        .applied               = semantic.applied,
    };
}

std::optional<std::string> QwenOutputBackend::matched_stop_string() const {
    if (!state.matched_stop_order) { return std::nullopt; }
    const std::size_t index = *state.matched_stop_order;
    if (index >= policy.strings.size()) {
        throw std::logic_error("matched stop declaration is outside the stop policy");
    }
    return policy.strings[index].text;
}

std::unique_ptr<detail::OutputBackend> make_qwen_output_backend(
    std::shared_ptr<const frontend::Tokenizer> tokenizer, StopPolicy policy, OutputOptions output,
    bool starts_in_reasoning, ThinkingControlOptions thinking,
    std::shared_ptr<const std::vector<TokenId>> thinking_control_tokens,
    std::shared_ptr<const frontend::ToolCallOutputContract> tool_call_output) {
    return std::make_unique<QwenOutputBackend>(
        std::move(tokenizer), std::move(policy), output, starts_in_reasoning, thinking,
        std::move(thinking_control_tokens), std::move(tool_call_output));
}

PublishedOutput::PublishedOutput(PublishedOutput&& other) noexcept
    : values_(std::move(other.values_)), size_(std::exchange(other.size_, 0)) {}

PublishedOutput& PublishedOutput::operator=(PublishedOutput&& other) noexcept {
    if (this != &other) {
        values_ = std::move(other.values_);
        size_   = std::exchange(other.size_, 0);
    }
    return *this;
}

void PublishedOutput::clear() noexcept {
    for (std::size_t index = 0; index < size_; ++index) { values_[index] = {}; }
    size_ = 0;
}

void PublishedOutput::push_back(OutputDelta value) {
    if (size_ == values_.size()) {
        throw std::logic_error("output decoder produced more channel transitions than one commit can publish");
    }
    values_[size_++] = std::move(value);
}

OutputSession::OutputSession() noexcept                           = default;
OutputSession::~OutputSession()                                   = default;
OutputSession::OutputSession(OutputSession&&) noexcept            = default;
OutputSession& OutputSession::operator=(OutputSession&&) noexcept = default;

OutputSession::OutputSession(std::unique_ptr<detail::OutputBackend> backend) noexcept
    : impl_(std::move(backend)) {}

detail::OutputBackend& OutputSession::backend() const {
    if (impl_ == nullptr) { throw std::logic_error("output session is empty"); }
    return *impl_;
}

runtime::OutputDecision OutputSession::preview_model(std::span<const TokenId> tokens,
                                                     std::uint32_t total_budget_remaining,
                                                     FinishReason limit_reason) {
    return backend().preview_model(tokens, total_budget_remaining, limit_reason);
}

std::uint32_t
OutputSession::model_token_budget_remaining(std::uint32_t total_budget_remaining) const noexcept {
    return impl_ != nullptr ? impl_->model_token_budget_remaining(total_budget_remaining)
                            : total_budget_remaining;
}

std::span<const TokenId> OutputSession::pending_control_tokens() const noexcept {
    return impl_ != nullptr ? impl_->pending_control_tokens() : std::span<const TokenId>{};
}

runtime::OutputDecision OutputSession::preview_control(std::span<const TokenId> tokens,
                                                       std::uint32_t total_budget_remaining) {
    return backend().preview_control(tokens, total_budget_remaining);
}

void OutputSession::validate_generation_capacity(std::uint32_t effective_output_tokens) const {
    backend().validate_generation_capacity(effective_output_tokens);
}

runtime::OutputDecision OutputSession::preview_terminal(FinishReason reason) {
    return backend().preview_terminal(reason);
}

PublishedOutput OutputSession::commit_preview() {
    if (impl_ == nullptr) { std::terminate(); }
    return impl_->commit_preview();
}

std::vector<GeneratedToolCall> OutputSession::take_tool_calls() noexcept {
    return impl_ != nullptr ? impl_->take_tool_calls() : std::vector<GeneratedToolCall>{};
}

ToolCallParseDiagnostics OutputSession::tool_call_parse_diagnostics() const noexcept {
    return impl_ != nullptr ? impl_->tool_call_parse_diagnostics() : ToolCallParseDiagnostics{};
}

std::uint32_t OutputSession::reasoning_tokens() const noexcept {
    return impl_ != nullptr ? impl_->reasoning_tokens() : 0;
}

ThinkingBudgetStats OutputSession::thinking_stats() const noexcept {
    return impl_ != nullptr ? impl_->thinking_stats() : ThinkingBudgetStats{};
}

std::optional<std::string> OutputSession::matched_stop_string() const {
    return impl_ != nullptr ? impl_->matched_stop_string() : std::nullopt;
}

} // namespace ninfer::models::qwen3_5
