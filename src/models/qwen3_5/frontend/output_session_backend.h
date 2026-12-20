#pragma once

// Family-specific output state machines implement this interface; OutputSession forwards to it.

#include "models/qwen3_5/frontend/output_session.h"

#include <memory>

namespace ninfer::models::qwen3_5 {

namespace detail {

class OutputBackend {
public:
    virtual ~OutputBackend() = default;

    virtual runtime::OutputDecision preview_model(std::span<const TokenId> tokens,
                                                  std::uint32_t total_budget_remaining,
                                                  FinishReason limit_reason) = 0;
    virtual std::uint32_t
    model_token_budget_remaining(std::uint32_t total_budget_remaining) const noexcept = 0;
    virtual std::span<const TokenId> pending_control_tokens() const noexcept        = 0;
    virtual runtime::OutputDecision preview_control(std::span<const TokenId> tokens,
                                                    std::uint32_t total_budget_remaining) = 0;
    virtual void validate_generation_capacity(std::uint32_t effective_output_tokens) const = 0;
    virtual runtime::OutputDecision preview_terminal(FinishReason reason)                  = 0;
    virtual PublishedOutput commit_preview()                                               = 0;
    virtual std::vector<GeneratedToolCall> take_tool_calls() noexcept                      = 0;
    virtual ToolCallParseDiagnostics tool_call_parse_diagnostics() const noexcept          = 0;
    virtual std::uint32_t reasoning_tokens() const noexcept                                = 0;
    virtual ThinkingBudgetStats thinking_stats() const noexcept                            = 0;
    virtual std::optional<std::string> matched_stop_string() const                         = 0;
};

} // namespace detail

std::unique_ptr<detail::OutputBackend> make_qwen_output_backend(
    std::shared_ptr<const frontend::Tokenizer> tokenizer, StopPolicy policy, OutputOptions output,
    bool starts_in_reasoning, ThinkingControlOptions thinking,
    std::shared_ptr<const std::vector<TokenId>> thinking_control_tokens,
    std::shared_ptr<const frontend::ToolCallOutputContract> tool_call_output);

std::unique_ptr<detail::OutputBackend> make_muse_output_backend(
    std::shared_ptr<const frontend::Tokenizer> tokenizer, StopPolicy policy, OutputOptions output,
    ThinkingControlOptions thinking, std::shared_ptr<const std::vector<TokenId>> control_tokens,
    std::shared_ptr<const frontend::ToolCallOutputContract> tool_call_output);

} // namespace ninfer::models::qwen3_5
