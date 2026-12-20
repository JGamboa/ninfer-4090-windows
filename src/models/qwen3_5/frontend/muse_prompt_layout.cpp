// Prompt layout of the Muse Glimmer chat format. Provenance: written from the checkpoint's own
// chat_template.jinja; see docs/maintainer/muse-glimmer-model.md, section Frontend.
#include "models/qwen3_5/frontend/prompt_layout.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::models::qwen3_5::frontend {
namespace {

constexpr std::string_view kStart   = "<|start|>";
constexpr std::string_view kMessage = "<|message|>";
constexpr std::string_view kEom     = "<|eom|>";
constexpr std::string_view kEot     = "<|eot|>";
constexpr std::string_view kPatch   = "<|patch|>";
constexpr std::string_view kVideo   = "<|video|>";

struct Block {
    ChatRole role     = ChatRole::User;
    std::size_t begin = 0;
    std::size_t content_begin = 0;
    std::size_t content_end   = 0;
    std::size_t end           = 0;
    bool closed               = false;
    bool ends_turn            = false;
};

// Role named by a header such as `user`, `assistant to=self` or `tool get_weather`.
bool parse_header_role(std::string_view header, ChatRole& role) {
    const auto space = header.find(' ');
    const auto name  = header.substr(0, space);
    if (name == "assistant")
        role = ChatRole::Assistant;
    else if (name == "user")
        role = ChatRole::User;
    else if (name == "system")
        role = ChatRole::System;
    else if (name == "developer")
        role = ChatRole::Developer;
    else if (name == "tool")
        role = ChatRole::Tool;
    else
        return false;
    return true;
}

} // namespace

PromptLayout inspect_muse_prompt_layout(const text::TemplateOutput& output,
                                        std::span<const Modality> media) {
    PromptLayout result;
    const std::string_view source = output.text;

    std::vector<Block> blocks;
    for (auto start = find_template_marker(output, kStart, 0); start;) {
        const std::size_t header_begin = *start + kStart.size();
        const auto next                = find_template_marker(output, kStart, header_begin);
        const auto message             = find_template_marker(output, kMessage, header_begin);
        const std::size_t limit        = next.value_or(source.size());
        ChatRole role;
        if (!message || *message >= limit) {
            // A header without <|message|> is the open generation prompt at the end of the text.
            if (!next && parse_header_role(source.substr(header_begin), role)) {
                blocks.push_back({role, *start, source.size(), source.size(), source.size(), false,
                                  false});
            }
            start = next;
            continue;
        }
        if (!parse_header_role(source.substr(header_begin, *message - header_begin), role)) {
            start = next;
            continue;
        }
        const std::size_t content_begin = *message + kMessage.size();
        const auto eot                  = find_template_marker(output, kEot, content_begin);
        const auto eom                  = find_template_marker(output, kEom, content_begin);
        std::optional<std::size_t> close;
        bool ends_turn = false;
        if (eot && *eot < limit && (!eom || *eot < *eom)) {
            close     = eot;
            ends_turn = true;
        } else if (eom && *eom < limit) {
            close = eom;
        }
        const std::size_t content_end = close.value_or(limit);
        const std::size_t end         = close ? *close + (ends_turn ? kEot : kEom).size() : limit;
        blocks.push_back({role, *start, content_begin, content_end, end, close.has_value(), ends_turn});
        start = next;
    }

    // One input assistant message renders as several blocks joined by <|eom|>; the block that
    // ends the turn (<|eot|>) closes the group. Adjacent assistant messages are indistinguishable
    // from one message by structure, so they share a layout entry and no independent boundary.
    for (const Block& block : blocks) {
        if (block.role == ChatRole::Assistant && !result.messages.empty() &&
            result.messages.back().role == ChatRole::Assistant && !result.messages.back().closed &&
            result.messages.back().end == block.begin) {
            auto& merged       = result.messages.back();
            merged.content_end = block.content_end;
            merged.end         = block.end;
            merged.closed      = block.closed && block.ends_turn;
            continue;
        }
        result.messages.push_back({block.role, block.begin, block.content_begin, block.content_end,
                                   block.end, block.closed && block.ends_turn});
    }

    // Each media input contributes one template-emitted placeholder token, in input order.
    for (std::size_t pos = 0; pos < source.size();) {
        const auto image = find_template_marker(output, kPatch, pos);
        const auto video = find_template_marker(output, kVideo, pos);
        if (!image && !video) break;
        const bool is_image = image && (!video || *image < *video);
        const auto at       = is_image ? *image : *video;
        const auto token    = is_image ? kPatch : kVideo;
        const auto modality = is_image ? Modality::Image : Modality::Video;
        const auto index    = result.media_placeholders.size();
        if (index >= media.size() || media[index] != modality) {
            throw std::invalid_argument(
                "chat template media placeholders must match input count, type and order");
        }
        result.media_placeholders.push_back({{at, at + token.size()}, modality, index});
        pos = at + token.size();
    }
    if (result.media_placeholders.size() != media.size()) {
        throw std::invalid_argument("chat template omitted an input media placeholder");
    }
    return result;
}

} // namespace ninfer::models::qwen3_5::frontend
