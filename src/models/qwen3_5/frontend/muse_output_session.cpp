// Output session of the Muse Glimmer family. Provenance: written from the checkpoint's own
// chat_template.jinja and tokenizer_config.json response_template; see
// docs/maintainer/muse-glimmer-model.md, section Frontend.
//
// The model writes recipient-addressed messages:
//   <|start|>assistant to=RECIPIENT<|message|>BODY<|eom|>   (turn continues)
//   <|start|>assistant to=user<|message|>BODY<|eot|>        (turn ends)
// The first `<|start|>assistant` is part of the prompt, so generation begins inside the header.
// Structure is read from special tokens, never by scanning text:
//   to=self                  -> Reasoning channel
//   to=user, to=commentary   -> Content channel
//   any other recipient      -> a tool call; the body is held until the message ends, then
//                               parsed. A body that does not parse is published as Content.
#include "models/qwen3_5/frontend/output_session.h"
#include "models/qwen3_5/frontend/output_session_backend.h"
#include "models/qwen3_5/frontend/output_session_common.h"
#include "models/qwen3_5/frontend/tokenizer.h"
#include "models/qwen3_5/frontend/tool_call_parser.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace ninfer::models::qwen3_5 {
namespace {

namespace fi = frontend;
using output_detail::append_delta;
using output_detail::ChannelStopState;
using output_detail::close_channel;
using output_detail::consume_generated_utf8;
using output_detail::feed_channel;
using output_detail::kUtf8Replacement;
using output_detail::StopMatch;

constexpr std::string_view kSeparator = "\n\n";
// Tokens the model may spend finishing the header of a message when the thinking budget runs
// out inside it, before the body (and with it the forced close) can be reached.
constexpr std::uint32_t kHeaderAllowance = 8;

enum class Phase : std::uint8_t { Header, Body, AwaitStart };
enum class BodyKind : std::uint8_t { Reasoning, Content, Tool };

struct MuseState : ChannelStopState {
    Phase phase       = Phase::Header;
    BodyKind kind     = BodyKind::Content;
    std::string header = "assistant";
    std::string tool_name;
    std::string tool_body;
    std::string utf8_pending;
    bool terminal = false;
    // Per channel (reasoning, content): something was already published / a new message starts.
    std::array<bool, 2> published{};
    std::array<bool, 2> separator_pending{};
    std::uint32_t reasoning_tokens = 0;
    std::optional<std::uint32_t> matched_stop_order;
    std::vector<GeneratedToolCall> calls;
    ToolCallParseDiagnostics diagnostics;
    // Thinking budget: open from the first generated token until the first message that is not
    // reasoning begins or the reasoning message ends.
    bool thinking_open                  = false;
    std::uint32_t model_thinking_tokens = 0;
    std::uint32_t injected_tokens       = 0;
    bool control_pending                = false;
    bool applied                        = false;
};

struct Structural {
    TokenId start;
    TokenId message;
    TokenId eom;
    TokenId eot;
};

OutputChannel channel_of(BodyKind kind) {
    return kind == BodyKind::Reasoning ? OutputChannel::Reasoning : OutputChannel::Content;
}

std::string trim_spaces(std::string_view text) {
    std::size_t begin = 0;
    std::size_t end   = text.size();
    while (begin < end && (text[begin] == ' ' || text[begin] == '\t')) { ++begin; }
    while (end > begin && (text[end - 1] == ' ' || text[end - 1] == '\t')) { --end; }
    return std::string(text.substr(begin, end - begin));
}

} // namespace

class MuseOutputBackend final : public detail::OutputBackend {
public:
    MuseOutputBackend(std::shared_ptr<const fi::Tokenizer> tokenizer_, StopPolicy policy_,
                      OutputOptions output, ThinkingControlOptions thinking,
                      std::shared_ptr<const std::vector<TokenId>> control_tokens,
                      std::shared_ptr<const fi::ToolCallOutputContract> contract_)
        : tokenizer(std::move(tokenizer_)), policy(std::move(policy_)),
          thinking_control_tokens(std::move(control_tokens)),
          contract(output.raw ? nullptr : std::move(contract_)),
          max_tool_name(output.tool_name_max_length), raw(output.raw),
          preserve_special(output.raw || output.preserve_special_tokens) {
        const auto find = [&](std::string_view name) {
            const auto id = tokenizer->added_token_id(name);
            if (!id) {
                throw std::invalid_argument("Muse tokenizer has no " + std::string(name) +
                                            " token");
            }
            return static_cast<TokenId>(*id);
        };
        structural = {find("<|start|>"), find("<|message|>"), find("<|eom|>"), find("<|eot|>")};
        if (thinking.budget && *thinking.budget == 0) {
            throw std::invalid_argument("thinking budget must be positive");
        }
        budget = raw ? std::nullopt : thinking.budget;
        if (budget && (thinking_control_tokens == nullptr || thinking_control_tokens->empty())) {
            throw std::invalid_argument("thinking budget requires thinking control tokens");
        }
        state.thinking_open = budget.has_value();
    }

    runtime::OutputDecision preview_model(std::span<const TokenId> tokens,
                                          std::uint32_t total_budget_remaining,
                                          FinishReason limit_reason) override {
        require_idle();
        if (state.control_pending) {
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
        begin_preview();
        for (std::size_t index = 0; index < tokens.size(); ++index) {
            const auto count = static_cast<std::uint32_t>(index + 1);
            const TokenId token = tokens[index];
            if (preview_state.thinking_open) { ++preview_state.model_thinking_tokens; }

            const bool stop_token = std::find(policy.token_ids.begin(), policy.token_ids.end(),
                                              token) != policy.token_ids.end();
            MuseState before_state;
            PublishedOutput before_output;
            if (stop_token && !policy.publish_stop_token) {
                before_state  = preview_state;
                before_output = preview_output;
            }
            StopMatch match;
            feed_token(preview_state, token, count, &match, preview_output);
            if (match.found) {
                preview_state                    = terminal_state(std::move(preview_state));
                preview_state.matched_stop_order = match.declaration_order;
                preview_output                   = std::move(match.output);
                return complete(match.committed_tokens, FinishReason::StopString);
            }
            if (stop_token) {
                if (!policy.publish_stop_token) {
                    preview_state  = std::move(before_state);
                    preview_output = std::move(before_output);
                }
                terminalize(preview_state, count, preview_output);
                return complete(count, FinishReason::StopToken);
            }
        }
        const auto count = static_cast<std::uint32_t>(tokens.size());
        if (tokens.size() == total_budget_remaining) {
            terminalize(preview_state, count, preview_output);
            return complete(count, limit_reason);
        }
        if (preview_state.thinking_open && budget &&
            preview_state.model_thinking_tokens >= *budget &&
            preview_state.phase == Phase::Body && preview_state.kind == BodyKind::Reasoning) {
            preview_state.control_pending = true;
            return complete(count, FinishReason::None,
                            runtime::ContinuationAction::ApplyTargetControl);
        }
        return complete(count, FinishReason::None);
    }

    std::uint32_t
    model_token_budget_remaining(std::uint32_t total_budget_remaining) const noexcept override {
        if (!budget || !state.thinking_open || state.applied) { return total_budget_remaining; }
        if (state.control_pending) { return 0; }
        if (state.model_thinking_tokens >= *budget) {
            // Still inside a header: advance one token at a time until the body is reached.
            return std::min<std::uint32_t>(total_budget_remaining, 1);
        }
        return std::min(total_budget_remaining, *budget - state.model_thinking_tokens);
    }

    std::span<const TokenId> pending_control_tokens() const noexcept override {
        if (!state.control_pending || !thinking_control_tokens) { return {}; }
        return *thinking_control_tokens;
    }

    runtime::OutputDecision preview_control(std::span<const TokenId> tokens,
                                            std::uint32_t total_budget_remaining) override {
        require_idle();
        const std::span<const TokenId> expected = pending_control_tokens();
        if (expected.empty() || tokens.size() != expected.size() ||
            !std::equal(tokens.begin(), tokens.end(), expected.begin())) {
            throw std::invalid_argument("thinking control preview requires the exact pending span");
        }
        if (tokens.size() > total_budget_remaining) {
            throw std::invalid_argument("thinking control span exceeds the remaining output budget");
        }
        begin_preview();
        for (std::size_t index = 0; index < tokens.size(); ++index) {
            feed_token(preview_state, tokens[index], static_cast<std::uint32_t>(index + 1), nullptr,
                       preview_output);
        }
        if (preview_state.thinking_open || preview_state.phase != Phase::Body ||
            preview_state.kind != BodyKind::Content) {
            throw std::logic_error("canonical thinking control did not open the answer message");
        }
        preview_state.control_pending = false;
        preview_state.applied         = true;
        preview_state.injected_tokens = static_cast<std::uint32_t>(tokens.size());
        preview_ready                 = true;
        return runtime::OutputDecision{.accepted_tokens = static_cast<std::uint32_t>(tokens.size())};
    }

    void validate_generation_capacity(std::uint32_t effective_output_tokens) const override {
        if (!budget || !state.thinking_open || effective_output_tokens <= *budget) { return; }
        const std::uint64_t remaining = static_cast<std::uint64_t>(effective_output_tokens) - *budget;
        const std::uint64_t required =
            thinking_control_tokens->size() + 1U + kHeaderAllowance;
        if (remaining < required) {
            throw std::invalid_argument(
                "effective output capacity after the thinking budget must fit the control suffix, "
                "a message header and one post-close model token");
        }
    }

    runtime::OutputDecision preview_terminal(FinishReason reason) override {
        require_idle();
        if (reason == FinishReason::None || reason == FinishReason::StopString ||
            reason == FinishReason::StopToken) {
            throw std::invalid_argument("invalid between-round terminal decoder reason");
        }
        begin_preview();
        preview_state.control_pending = false;
        terminalize(preview_state, 0, preview_output);
        preview_ready = true;
        return runtime::OutputDecision{.accepted_tokens = 0, .finish_reason = reason};
    }

    PublishedOutput commit_preview() override {
        if (!preview_ready) { std::terminate(); }
        std::swap(state, preview_state);
        PublishedOutput output = std::move(preview_output);
        preview_output.clear();
        preview_ready = false;
        if (state.terminal) {
            tool_calls      = std::move(state.calls);
            tool_call_parse = state.diagnostics;
            tool_call_parse.structured_call_count = static_cast<std::uint32_t>(tool_calls.size());
        }
        return output;
    }

    std::vector<GeneratedToolCall> take_tool_calls() noexcept override {
        return std::move(tool_calls);
    }

    ToolCallParseDiagnostics tool_call_parse_diagnostics() const noexcept override {
        return tool_call_parse;
    }

    std::uint32_t reasoning_tokens() const noexcept override { return state.reasoning_tokens; }

    ThinkingBudgetStats thinking_stats() const noexcept override {
        return ThinkingBudgetStats{.configured_budget     = budget,
                                   .model_thinking_tokens = state.model_thinking_tokens,
                                   .injected_tokens       = state.injected_tokens,
                                   .applied               = state.applied};
    }

    std::optional<std::string> matched_stop_string() const override {
        if (!state.matched_stop_order) { return std::nullopt; }
        const std::size_t index = *state.matched_stop_order;
        if (index >= policy.strings.size()) {
            throw std::logic_error("matched stop declaration is outside the stop policy");
        }
        return policy.strings[index].text;
    }

private:
    void require_idle() const {
        if (state.terminal) { throw std::logic_error("output session is already terminal"); }
        if (preview_ready) { throw std::logic_error("output session already has a preview"); }
    }

    void begin_preview() {
        preview_state = state;
        preview_output.clear();
    }

    runtime::OutputDecision complete(std::uint32_t count, FinishReason reason,
                                     runtime::ContinuationAction continuation =
                                         runtime::ContinuationAction::Decode) {
        if (reason != FinishReason::None) { preview_state.control_pending = false; }
        preview_ready = true;
        return runtime::OutputDecision{
            .accepted_tokens = count, .finish_reason = reason, .continuation = continuation};
    }

    static MuseState terminal_state(MuseState value) {
        value.utf8_pending.clear();
        value.tool_body.clear();
        value.stop_pending = {};
        value.terminal     = true;
        return value;
    }

    // --- publishing ------------------------------------------------------------------------

    void publish(MuseState& s, OutputChannel channel, std::string_view text, PublishedOutput& out,
                 std::uint32_t committed, StopMatch* match) const {
        if (text.empty()) { return; }
        const std::size_t index = output_detail::channel_index(channel);
        std::string joined;
        if (s.separator_pending[index]) {
            joined.assign(kSeparator);
            s.separator_pending[index] = false;
        }
        joined.append(text);
        s.published[index] = true;
        feed_channel(s, channel, joined, policy, out, committed, match);
    }

    void begin_body(MuseState& s, BodyKind kind) const {
        s.phase = Phase::Body;
        s.kind  = kind;
        s.tool_body.clear();
        if (kind != BodyKind::Tool) {
            const std::size_t index = output_detail::channel_index(channel_of(kind));
            s.separator_pending[index] = s.published[index];
        }
        if (kind != BodyKind::Reasoning) { s.thinking_open = false; }
    }

    void classify_header(MuseState& s) const {
        const std::size_t at = s.header.find("to=");
        std::string recipient;
        if (at != std::string::npos) { recipient = trim_spaces(std::string_view(s.header).substr(at + 3)); }
        if (recipient == "self") {
            begin_body(s, BodyKind::Reasoning);
        } else if (recipient.empty() || recipient == "user" || recipient == "commentary" ||
                   contract == nullptr) {
            begin_body(s, BodyKind::Content);
        } else {
            s.tool_name = recipient;
            begin_body(s, BodyKind::Tool);
        }
    }

    void end_message(MuseState& s, PublishedOutput& out, std::uint32_t committed,
                     StopMatch* match) const {
        if (s.phase != Phase::Body) {
            s.phase = Phase::AwaitStart;
            return;
        }
        if (s.kind == BodyKind::Tool) {
            fi::ParsedToolCallOutput parsed =
                fi::parse_muse_tool_call_body(s.tool_body, max_tool_name, *contract);
            ToolCallParseDiagnostics& total = s.diagnostics;
            total.marker_seen |= parsed.diagnostics.marker_seen;
            total.empty_arguments_omitted += parsed.diagnostics.empty_arguments_omitted;
            total.schema_mismatch_arguments += parsed.diagnostics.schema_mismatch_arguments;
            if (parsed.is_tool_call_response) {
                for (auto& call : parsed.tool_calls) { s.calls.push_back(std::move(call)); }
            } else {
                if (total.fallback_reason == ToolCallParseFallbackReason::None) {
                    total.fallback_reason = parsed.diagnostics.fallback_reason;
                }
                const std::size_t content = output_detail::channel_index(OutputChannel::Content);
                s.separator_pending[content] = s.published[content];
                publish(s, OutputChannel::Content, parsed.content, out, committed, match);
            }
            s.tool_body.clear();
        } else {
            close_channel(s, channel_of(s.kind), out);
        }
        if (s.kind == BodyKind::Reasoning) { s.thinking_open = false; }
        s.phase = Phase::AwaitStart;
    }

    void feed_body_text(MuseState& s, std::string_view text, PublishedOutput& out,
                        std::uint32_t committed, StopMatch* match) const {
        switch (s.phase) {
        case Phase::Header:
            s.header.append(text);
            break;
        case Phase::Body:
            if (s.kind == BodyKind::Tool) {
                s.tool_body.append(text);
            } else {
                publish(s, channel_of(s.kind), text, out, committed, match);
            }
            break;
        case Phase::AwaitStart:
            break; // text between messages carries no meaning
        }
    }

    void feed_token(MuseState& s, TokenId token, std::uint32_t committed, StopMatch* match,
                    PublishedOutput& out) const {
        const fi::DecodedTokenView decoded = tokenizer->decoded_token(token);
        if (raw) {
            s.utf8_pending.append(decoded.bytes);
            const std::string text = consume_generated_utf8(s.utf8_pending);
            feed_channel(s, OutputChannel::Content, text, policy, out, committed, match);
            return;
        }
        if (s.phase == Phase::Body && s.kind == BodyKind::Reasoning) { ++s.reasoning_tokens; }
        if (token == structural.start) {
            flush_utf8(s, out, committed, match);
            if (s.phase == Phase::Body) { end_message(s, out, committed, match); }
            s.phase  = Phase::Header;
            s.header = "";
            return;
        }
        if (token == structural.message) {
            flush_utf8(s, out, committed, match);
            if (s.phase == Phase::Header) { classify_header(s); }
            return;
        }
        if (token == structural.eom || token == structural.eot) {
            flush_utf8(s, out, committed, match);
            if (s.phase == Phase::Body) {
                end_message(s, out, committed, match);
            } else {
                s.phase = Phase::AwaitStart;
            }
            return;
        }
        if (decoded.special && !preserve_special) { return; }
        s.utf8_pending.append(decoded.bytes);
        const std::string text = consume_generated_utf8(s.utf8_pending);
        feed_body_text(s, text, out, committed, match);
    }

    void flush_utf8(MuseState& s, PublishedOutput& out, std::uint32_t committed,
                    StopMatch* match) const {
        if (s.utf8_pending.empty()) { return; }
        s.utf8_pending.clear();
        feed_body_text(s, kUtf8Replacement, out, committed, match);
    }

    void terminalize(MuseState& s, std::uint32_t committed, PublishedOutput& out) const {
        if (raw) {
            if (!s.utf8_pending.empty()) {
                s.utf8_pending.clear();
                feed_channel(s, OutputChannel::Content, kUtf8Replacement, policy, out, committed,
                             nullptr);
            }
            close_channel(s, OutputChannel::Content, out);
        } else {
            flush_utf8(s, out, committed, nullptr);
            if (s.phase == Phase::Body) { end_message(s, out, committed, nullptr); }
            close_channel(s, OutputChannel::Reasoning, out);
            close_channel(s, OutputChannel::Content, out);
        }
        s.stop_pending  = {};
        s.thinking_open = false;
        s.terminal      = true;
    }

    std::shared_ptr<const fi::Tokenizer> tokenizer;
    StopPolicy policy;
    std::shared_ptr<const std::vector<TokenId>> thinking_control_tokens;
    std::shared_ptr<const fi::ToolCallOutputContract> contract;
    std::uint32_t max_tool_name = 128;
    bool raw                    = false;
    bool preserve_special       = false;
    std::optional<std::uint32_t> budget;
    Structural structural{};
    MuseState state;
    MuseState preview_state;
    PublishedOutput preview_output;
    std::vector<GeneratedToolCall> tool_calls;
    ToolCallParseDiagnostics tool_call_parse;
    bool preview_ready = false;
};

std::unique_ptr<detail::OutputBackend> make_muse_output_backend(
    std::shared_ptr<const frontend::Tokenizer> tokenizer, StopPolicy policy, OutputOptions output,
    ThinkingControlOptions thinking, std::shared_ptr<const std::vector<TokenId>> control_tokens,
    std::shared_ptr<const frontend::ToolCallOutputContract> tool_call_output) {
    return std::make_unique<MuseOutputBackend>(std::move(tokenizer), std::move(policy), output,
                                               thinking, std::move(control_tokens),
                                               std::move(tool_call_output));
}

} // namespace ninfer::models::qwen3_5
