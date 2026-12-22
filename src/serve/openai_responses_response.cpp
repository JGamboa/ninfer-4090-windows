#include "serve/openai_responses.h"

#include "serve/generation_service.h"
#include "serve/openai_common.h"

#include <algorithm>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::serve {
namespace {

using Json = nlohmann::json;

std::string response_status(ninfer::FinishReason reason) {
    switch (reason) {
    case ninfer::FinishReason::OutputLimit:
    case ninfer::FinishReason::ContextCapacity:
        return "incomplete";
    case ninfer::FinishReason::Cancelled:
        return "cancelled";
    case ninfer::FinishReason::None:
    case ninfer::FinishReason::StopToken:
    case ninfer::FinishReason::StopString:
        return "completed";
    }
    return "failed";
}

// One run of output on one channel: a `reasoning` or `message` Item. A model may return to a channel
// it already left, so a response holds any number of them in generation order.
struct TextItem {
    ninfer::OutputChannel channel = ninfer::OutputChannel::Content;
    std::string id;
    std::string text;
    std::string status = "in_progress";
};

struct CallItem {
    std::string id;
    std::string call_id;
};

struct OutputItems {
    std::vector<TextItem> text;
    std::vector<CallItem> calls;
};

bool is_reasoning(const TextItem& item) { return item.channel == ninfer::OutputChannel::Reasoning; }

TextItem new_text_item(ninfer::OutputChannel channel, std::string text = {}) {
    return TextItem{.channel = channel,
                    .id      = new_openai_response_item_id(
                        channel == ninfer::OutputChannel::Reasoning ? "rs" : "msg"),
                    .text    = std::move(text)};
}

std::vector<CallItem> new_call_items(std::size_t count) {
    std::vector<CallItem> items;
    items.reserve(count);
    for (std::size_t index = 0; index < count; ++index) {
        items.push_back(CallItem{.id      = new_openai_response_item_id("fc"),
                                 .call_id = new_openai_response_item_id("call")});
    }
    return items;
}

Json content_part(const TextItem& item, const std::string& text) {
    if (is_reasoning(item)) { return Json{{"type", "reasoning_text"}, {"text", text}}; }
    return Json{{"type", "output_text"}, {"annotations", Json::array()}, {"text", text}};
}

Json text_item_json(const TextItem& item) {
    Json content = item.status == "in_progress" ? Json::array()
                                                : Json::array({content_part(item, item.text)});
    Json value   = {{"id", item.id}, {"status", item.status}, {"content", std::move(content)}};
    if (is_reasoning(item)) {
        value["type"]    = "reasoning";
        value["summary"] = Json::array();
    } else {
        value["type"] = "message";
        value["role"] = "assistant";
    }
    return value;
}

void add_wire_function_identity(Json& object, const OpenAIResponsesCreateRequest& request,
                                std::string_view engine_name) {
    const auto position = request.tool_identities.find(std::string(engine_name));
    if (position == request.tool_identities.end()) {
        object["name"] = engine_name;
        return;
    }
    object["name"] = position->second.name;
    if (position->second.wire_namespace) { object["namespace"] = *position->second.wire_namespace; }
}

Json response_common(const std::string& id, std::int64_t created_at,
                     const OpenAIResponsesCreateRequest& request,
                     const OpenAIResponsesRuntimeValues& runtime) {
    const Json reasoning = {{"effort", request.prompt.generation.reasoning_effort
                                           ? Json(requested_reasoning_effort_name(
                                                 *request.prompt.generation.reasoning_effort))
                                           : Json(nullptr)},
                            {"summary", nullptr}};
    return Json{
        {"id", id},
        {"object", "response"},
        {"created_at", created_at},
        {"background", false},
        {"instructions",
         request.prompt.instructions ? Json(*request.prompt.instructions) : Json(nullptr)},
        {"max_output_tokens", request.requested_max_output_tokens
                                  ? Json(*request.requested_max_output_tokens)
                                  : Json(nullptr)},
        {"max_tool_calls", request.max_tool_calls ? Json(*request.max_tool_calls) : Json(nullptr)},
        {"metadata", request.metadata},
        {"model", request.prompt.model},
        {"parallel_tool_calls", request.parallel_tool_calls},
        {"previous_response_id", request.prompt.previous_response_id
                                     ? Json(*request.prompt.previous_response_id)
                                     : Json(nullptr)},
        {"reasoning", reasoning},
        {"service_tier", "default"},
        {"store", request.store},
        {"temperature", runtime.temperature},
        {"text", Json{{"format", Json{{"type", "text"}}}}},
        {"tool_choice", request.tool_choice},
        {"tools", request.tools},
        {"top_logprobs", 0},
        {"top_p", runtime.top_p},
        {"truncation", "disabled"}};
}

bool needs_message_item(const GenerationOutcome& outcome, const std::string& status) {
    if (!outcome.text.empty()) { return true; }
    if (!outcome.tool_calls.empty() || !outcome.reasoning.empty()) { return false; }
    return status == "completed";
}

// Status of the last text Item, the only one the end of generation can cut. Calls after reasoning
// prove that the reasoning was complete.
std::string last_text_item_status(const TextItem& last, const GenerationOutcome& outcome) {
    return response_status(outcome.finish_reason) == "completed" ||
                   (is_reasoning(last) && !outcome.tool_calls.empty())
               ? "completed"
               : "incomplete";
}

// An aggregate outcome carries one text per channel, without the order in which they alternated.
OutputItems aggregate_items(const GenerationOutcome& outcome) {
    OutputItems items;
    if (!outcome.reasoning.empty()) {
        items.text.push_back(new_text_item(ninfer::OutputChannel::Reasoning, outcome.reasoning));
    }
    if (needs_message_item(outcome, response_status(outcome.finish_reason))) {
        items.text.push_back(new_text_item(ninfer::OutputChannel::Content, outcome.text));
    }
    for (TextItem& item : items.text) { item.status = "completed"; }
    if (!items.text.empty()) {
        items.text.back().status = last_text_item_status(items.text.back(), outcome);
    }
    items.calls = new_call_items(outcome.tool_calls.size());
    return items;
}

BuiltOpenAIResponse build_response(const std::string& id, std::int64_t created_at,
                                   const OpenAIResponsesCreateRequest& request,
                                   const OpenAIResponsesRuntimeValues& runtime,
                                   const GenerationOutcome& outcome, const OutputItems& items) {
    BuiltOpenAIResponse built;
    const std::string status = response_status(outcome.finish_reason);
    for (const TextItem& item : items.text) { built.output_items.push_back(text_item_json(item)); }
    for (std::size_t index = 0; index < outcome.tool_calls.size(); ++index) {
        const ninfer::GeneratedToolCall& call = outcome.tool_calls[index];
        Json item                             = {{"id", items.calls[index].id},
                                                 {"type", "function_call"},
                                                 {"status", "completed"},
                                                 {"call_id", items.calls[index].call_id},
                                                 {"arguments", call.arguments_json}};
        add_wire_function_identity(item, request, call.name);
        built.output_items.push_back(std::move(item));
    }

    if (!outcome.reasoning.empty() || !outcome.text.empty() || !outcome.tool_calls.empty() ||
        status == "completed") {
        ChatTurn history;
        history.role              = ChatRole::Assistant;
        history.reasoning_content = outcome.reasoning;
        history.tool_calls.reserve(outcome.tool_calls.size());
        for (std::size_t index = 0; index < outcome.tool_calls.size(); ++index) {
            const ninfer::GeneratedToolCall& call = outcome.tool_calls[index];
            history.tool_calls.push_back(ToolCall{.id             = items.calls[index].call_id,
                                                  .name           = call.name,
                                                  .arguments_json = call.arguments_json});
        }
        for (const TextItem& item : items.text) {
            if (is_reasoning(item) || item.text.empty()) { continue; }
            ContentPart part;
            part.kind     = ContentKind::Text;
            part.type_raw = "output_text";
            part.text     = item.text;
            history.content.push_back(std::move(part));
        }
        built.output_history.push_back(std::move(history));
    }

    Json response            = response_common(id, created_at, request, runtime);
    response["status"]       = status;
    response["completed_at"] = status == "completed" ? Json(unix_time_now()) : Json(nullptr);
    response["error"]        = nullptr;
    response["output"]       = built.output_items;
    response["incomplete_details"] =
        status == "incomplete" ? Json{{"reason", "max_output_tokens"}} : Json(nullptr);
    const int observed_cached = std::max(runtime.cached_input_tokens,
                                         static_cast<int>(outcome.metrics.prefix_cache_hit_tokens));
    const int cached_tokens   = std::clamp(observed_cached, 0, outcome.prompt_tokens);
    response["usage"] =
        Json{{"input_tokens", outcome.prompt_tokens},
             {"input_tokens_details", Json{{"cached_tokens", cached_tokens}}},
             {"output_tokens", outcome.completion_tokens},
             {"output_tokens_details", Json{{"reasoning_tokens", outcome.reasoning_tokens}}},
             {"total_tokens", outcome.prompt_tokens + outcome.completion_tokens}};
    built.body = std::move(response);
    return built;
}

std::string sse(const Json& event) {
    return "event: " + event.at("type").get<std::string>() + "\n" + "data: " + event.dump() +
           "\n\n";
}

Json in_progress_response(const std::string& id, std::int64_t created_at,
                          const OpenAIResponsesCreateRequest& request,
                          const OpenAIResponsesRuntimeValues& runtime) {
    Json response                  = response_common(id, created_at, request, runtime);
    response["status"]             = "in_progress";
    response["completed_at"]       = nullptr;
    response["error"]              = nullptr;
    response["incomplete_details"] = nullptr;
    response["output"]             = Json::array();
    response["usage"]              = nullptr;
    return response;
}

} // namespace

BuiltOpenAIResponse make_openai_response_object(const std::string& id, std::int64_t created_at,
                                                const OpenAIResponsesCreateRequest& request,
                                                const OpenAIResponsesRuntimeValues& runtime,
                                                const GenerationOutcome& outcome) {
    return build_response(id, created_at, request, runtime, outcome, aggregate_items(outcome));
}

std::string make_openai_response_input_tokens_body(int input_tokens) {
    return Json{{"object", "response.input_tokens"}, {"input_tokens", input_tokens}}.dump();
}

class OpenAIResponsesEventStream::Impl {
public:
    Impl(std::string response_id, std::int64_t created_at_, OpenAIResponsesCreateRequest request_,
         OpenAIResponsesRuntimeValues runtime_)
        : id(std::move(response_id)), created_at(created_at_), request(std::move(request_)),
          runtime(runtime_) {}

    Json event(std::string type, Json fields = Json::object()) {
        fields["type"]            = std::move(type);
        fields["sequence_number"] = sequence++;
        return fields;
    }

    // Text Items precede calls, so an Item's position is its output index.
    std::vector<std::string> open_text(ninfer::OutputChannel channel) {
        items.text.push_back(new_text_item(channel));
        text_open                  = true;
        const TextItem& item       = items.text.back();
        const std::size_t position = items.text.size() - 1;
        return {sse(event("response.output_item.added",
                          Json{{"output_index", position}, {"item", text_item_json(item)}})),
                sse(event("response.content_part.added", Json{{"item_id", item.id},
                                                              {"output_index", position},
                                                              {"content_index", 0},
                                                              {"part", content_part(item, "")}}))};
    }

    std::vector<std::string> close_text(const std::string& status) {
        if (!text_open) { return {}; }
        text_open                  = false;
        TextItem& item             = items.text.back();
        item.status                = status;
        const std::size_t position = items.text.size() - 1;
        Json text_done             = {{"item_id", item.id},
                                      {"output_index", position},
                                      {"content_index", 0},
                                      {"text", item.text}};
        if (!is_reasoning(item)) { text_done["logprobs"] = Json::array(); }
        return {sse(event(is_reasoning(item) ? "response.reasoning_text.done"
                                             : "response.output_text.done",
                          std::move(text_done))),
                sse(event("response.content_part.done",
                          Json{{"item_id", item.id},
                               {"output_index", position},
                               {"content_index", 0},
                               {"part", content_part(item, item.text)}})),
                sse(event("response.output_item.done",
                          Json{{"output_index", position}, {"item", text_item_json(item)}}))};
    }

    // A change of channel completes the open Item and starts the next one.
    std::vector<std::string> text_delta(ninfer::OutputChannel channel, const std::string& text) {
        if (text.empty()) { return {}; }
        std::vector<std::string> events;
        if (!text_open || items.text.back().channel != channel) {
            events                         = close_text("completed");
            std::vector<std::string> added = open_text(channel);
            events.insert(events.end(), std::make_move_iterator(added.begin()),
                          std::make_move_iterator(added.end()));
        }
        TextItem& item = items.text.back();
        item.text += text;
        Json fields = {{"item_id", item.id},
                       {"output_index", items.text.size() - 1},
                       {"content_index", 0},
                       {"delta", text}};
        if (!is_reasoning(item)) { fields["logprobs"] = Json::array(); }
        events.push_back(sse(event(is_reasoning(item) ? "response.reasoning_text.delta"
                                                      : "response.output_text.delta",
                                   std::move(fields))));
        return events;
    }

    // The part of a channel's terminal text that has not been streamed yet.
    std::string unstreamed(ninfer::OutputChannel channel, const std::string& complete) const {
        std::size_t streamed = 0;
        for (const TextItem& item : items.text) {
            if (item.channel != channel) { continue; }
            if (complete.compare(streamed, item.text.size(), item.text) != 0) {
                throw std::logic_error("streamed output does not match terminal output");
            }
            streamed += item.text.size();
        }
        return complete.substr(streamed);
    }

    std::string id;
    std::int64_t created_at = 0;
    OpenAIResponsesCreateRequest request;
    OpenAIResponsesRuntimeValues runtime;
    std::uint64_t sequence = 0;
    bool started           = false;
    bool text_open         = false;
    bool finish_built      = false;
    bool terminal_emitted  = false;
    OutputItems items;
};

OpenAIResponsesEventStream::OpenAIResponsesEventStream(std::string response_id,
                                                       std::int64_t created_at,
                                                       OpenAIResponsesCreateRequest request,
                                                       OpenAIResponsesRuntimeValues runtime)
    : impl_(std::make_unique<Impl>(std::move(response_id), created_at, std::move(request),
                                   runtime)) {}

OpenAIResponsesEventStream::~OpenAIResponsesEventStream() = default;
OpenAIResponsesEventStream::OpenAIResponsesEventStream(OpenAIResponsesEventStream&&) noexcept =
    default;
OpenAIResponsesEventStream&
OpenAIResponsesEventStream::operator=(OpenAIResponsesEventStream&&) noexcept = default;

std::vector<std::string> OpenAIResponsesEventStream::start() {
    if (impl_->started) { throw std::logic_error("Responses event stream already started"); }
    impl_->started = true;
    const Json response =
        in_progress_response(impl_->id, impl_->created_at, impl_->request, impl_->runtime);
    return {sse(impl_->event("response.created", Json{{"response", response}})),
            sse(impl_->event("response.in_progress", Json{{"response", response}}))};
}

std::vector<std::string> OpenAIResponsesEventStream::reasoning_delta(const std::string& text) {
    if (!impl_->started || impl_->finish_built) {
        throw std::logic_error("invalid reasoning delta event state");
    }
    return impl_->text_delta(ninfer::OutputChannel::Reasoning, text);
}

std::vector<std::string> OpenAIResponsesEventStream::content_delta(const std::string& text) {
    if (!impl_->started || impl_->finish_built) {
        throw std::logic_error("invalid content delta event state");
    }
    return impl_->text_delta(ninfer::OutputChannel::Content, text);
}

OpenAIResponsesStreamFinish OpenAIResponsesEventStream::finish(const GenerationOutcome& outcome) {
    if (!impl_->started || impl_->finish_built) {
        throw std::logic_error("invalid Responses stream finish state");
    }
    impl_->finish_built = true;
    OpenAIResponsesStreamFinish finished;

    auto append = [&](std::vector<std::string> events) {
        finished.events_before_terminal.insert(finished.events_before_terminal.end(),
                                               std::make_move_iterator(events.begin()),
                                               std::make_move_iterator(events.end()));
    };
    append(impl_->text_delta(
        ninfer::OutputChannel::Reasoning,
        impl_->unstreamed(ninfer::OutputChannel::Reasoning, outcome.reasoning)));
    append(impl_->text_delta(ninfer::OutputChannel::Content,
                             impl_->unstreamed(ninfer::OutputChannel::Content, outcome.text)));
    if (impl_->items.text.empty() &&
        needs_message_item(outcome, response_status(outcome.finish_reason))) {
        append(impl_->open_text(ninfer::OutputChannel::Content));
    }
    if (impl_->text_open) {
        append(impl_->close_text(last_text_item_status(impl_->items.text.back(), outcome)));
    }

    impl_->items.calls = new_call_items(outcome.tool_calls.size());
    for (std::size_t index = 0; index < outcome.tool_calls.size(); ++index) {
        const ninfer::GeneratedToolCall& call = outcome.tool_calls[index];
        const auto& [item_id, call_id]        = impl_->items.calls[index];
        const std::size_t output_index        = impl_->items.text.size() + index;
        Json added_item                       = {{"id", item_id},
                                                 {"type", "function_call"},
                                                 {"status", "in_progress"},
                                                 {"call_id", call_id},
                                                 {"arguments", ""}};
        add_wire_function_identity(added_item, impl_->request, call.name);
        finished.events_before_terminal.push_back(
            sse(impl_->event("response.output_item.added",
                             Json{{"output_index", output_index}, {"item", added_item}})));
        if (!call.arguments_json.empty()) {
            finished.events_before_terminal.push_back(sse(impl_->event(
                "response.function_call_arguments.delta", Json{{"item_id", item_id},
                                                               {"output_index", output_index},
                                                               {"delta", call.arguments_json}})));
        }
        Json arguments_done = {{"item_id", item_id},
                               {"output_index", output_index},
                               {"arguments", call.arguments_json}};
        add_wire_function_identity(arguments_done, impl_->request, call.name);
        finished.events_before_terminal.push_back(
            sse(impl_->event("response.function_call_arguments.done", std::move(arguments_done))));
        Json done_item = {{"id", item_id},
                          {"type", "function_call"},
                          {"status", "completed"},
                          {"call_id", call_id},
                          {"arguments", call.arguments_json}};
        add_wire_function_identity(done_item, impl_->request, call.name);
        finished.events_before_terminal.push_back(
            sse(impl_->event("response.output_item.done",
                             Json{{"output_index", output_index}, {"item", done_item}})));
    }

    finished.response = build_response(impl_->id, impl_->created_at, impl_->request, impl_->runtime,
                                       outcome, impl_->items);
    return finished;
}

std::string OpenAIResponsesEventStream::terminal(const BuiltOpenAIResponse& response) {
    if (!impl_->finish_built || impl_->terminal_emitted) {
        throw std::logic_error("invalid Responses terminal event state");
    }
    impl_->terminal_emitted  = true;
    const std::string status = response.body.at("status").get<std::string>();
    const std::string type   = status == "completed"    ? "response.completed"
                               : status == "incomplete" ? "response.incomplete"
                                                        : "response.failed";
    return sse(impl_->event(type, Json{{"response", response.body}}));
}

std::string OpenAIResponsesEventStream::failed(const ApiError& error) {
    if (!impl_->started || impl_->terminal_emitted) {
        throw std::logic_error("invalid Responses failed event state");
    }
    impl_->terminal_emitted = true;
    Json response =
        in_progress_response(impl_->id, impl_->created_at, impl_->request, impl_->runtime);
    response["status"]       = "failed";
    response["completed_at"] = nullptr;
    response["error"]        = Json{{"code", error.code.empty() ? Json(nullptr) : Json(error.code)},
                                    {"message", error.message}};
    return sse(impl_->event("response.failed", Json{{"response", response}}));
}

} // namespace ninfer::serve
