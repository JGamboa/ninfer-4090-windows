#pragma once

// Text-side machinery shared by every family's output session: UTF-8 safe flushing of generated
// bytes, per-channel stop-string matching with hold-back, and published-delta assembly.

#include "models/qwen3_5/frontend/output_session.h"

#include <array>
#include <cstdint>
#include <string>
#include <string_view>

namespace ninfer::models::qwen3_5::output_detail {

inline constexpr std::string_view kUtf8Replacement = "\xef\xbf\xbd";

std::size_t channel_index(OutputChannel channel) noexcept;
void append_delta(PublishedOutput& output, OutputChannel channel, std::string text);
// Consumes the complete UTF-8 prefix of `pending`, replacing each maximal malformed subpart with
// U+FFFD, and leaves an incomplete trailing sequence for the next call.
std::string consume_generated_utf8(std::string& pending);
// Length of the longest proper (or, with allow_complete, complete) prefix of `marker` that ends
// `text`: the bytes that must be held back because a marker may still complete.
std::size_t longest_suffix_prefix(std::string_view text, std::string_view marker,
                                  bool allow_complete = false);

// Stop-string bookkeeping per output channel.
struct ChannelStopState {
    std::array<std::string, 2> stop_pending;
    std::uint64_t decoded_bytes = 0;
};

struct StopMatch {
    bool found                      = false;
    std::uint32_t committed_tokens  = 0;
    std::uint64_t byte_cut          = 0;
    std::uint32_t declaration_order = 0;
    PublishedOutput output;
};

bool stop_match_precedes(std::uint32_t committed_tokens, std::uint64_t byte_cut,
                         std::uint32_t declaration_order, const StopMatch& current) noexcept;
std::size_t stop_hold_size(std::string_view text, OutputChannel channel, const StopPolicy& policy);
void feed_channel(ChannelStopState& state, OutputChannel channel, std::string_view text,
                  const StopPolicy& policy, PublishedOutput& emitted,
                  std::uint32_t committed_tokens, StopMatch* best_match);
void close_channel(ChannelStopState& state, OutputChannel channel, PublishedOutput& emitted);

} // namespace ninfer::models::qwen3_5::output_detail
