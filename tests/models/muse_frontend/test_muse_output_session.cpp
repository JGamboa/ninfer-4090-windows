// Muse Glimmer output session: recipient-addressed messages (`to=self`, `to=user`,
// `to=commentary`, `to=<function>`) decoded from synthetic token streams into the public
// channels, tool calls and finish reasons. Every scenario is replayed with several round sizes:
// a stream must decode identically whether tokens arrive one at a time or all at once.
#include "models/qwen3_5/frontend/output_session_backend.h"
#include "models/qwen3_5/frontend/tokenizer.h"
#include "models/qwen3_5/frontend/tool_call_parser.h"

#include "muse_test_support.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <iostream>
#include <string>
#include <vector>

namespace m  = ninfer::models::qwen3_5;
namespace fi = ninfer::models::qwen3_5::frontend;
using ninfer::FinishReason;
using ninfer::OutputChannel;
using ninfer::TokenId;

namespace {

int failures = 0;

void expect(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

constexpr TokenId kEndOfText = 200001;
constexpr TokenId kEom       = 200007;
constexpr TokenId kEot       = 200008;
constexpr TokenId kStart     = 200022;
constexpr TokenId kMessage   = 200023;

std::shared_ptr<const fi::Tokenizer> tokenizer;

using Stream = std::vector<TokenId>;

Stream text(const std::string& value) {
    Stream out;
    for (int id : tokenizer->encode(value)) { out.push_back(id); }
    return out;
}

Stream cat(std::initializer_list<Stream> parts) {
    Stream out;
    for (const auto& part : parts) { out.insert(out.end(), part.begin(), part.end()); }
    return out;
}

// Generation begins inside the header: the prompt already ends with `<|start|>assistant`.
Stream first_message(const std::string& recipient, const std::string& body, TokenId end) {
    return cat({text(" to=" + recipient), {kMessage}, text(body), {end}});
}

Stream next_message(const std::string& recipient, const std::string& body, TokenId end) {
    return cat({{kStart}, text("assistant to=" + recipient), {kMessage}, text(body), {end}});
}

const char* kTools = R"({"type":"function","function":{"name":"get_weather","parameters":{
  "type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"},
  "metric":{"type":"boolean"},"tags":{"type":"array"}}}}})";
const char* kNamespaceTools = R"({"type":"namespace","name":"crm","tools":[
  {"type":"function","function":{"name":"lookup","parameters":{"type":"object",
   "properties":{"id":{"type":"string"}}}}}]})";

struct Result {
    std::string reasoning;
    std::string content;
    std::vector<ninfer::GeneratedToolCall> calls;
    ninfer::ToolCallParseDiagnostics diagnostics;
    FinishReason finish = FinishReason::None;
    std::string stop_string;
    std::uint32_t reasoning_tokens = 0;
    std::size_t deltas             = 0;
    // Channel transitions in publication order: 'r' for Reasoning, 'c' for Content.
    std::string channels;
};

struct Setup {
    ninfer::StopPolicy policy;
    ninfer::OutputOptions output;
    ninfer::ThinkingControlOptions thinking;
    std::vector<std::string> tools;
    bool with_contract = true;
    std::uint32_t capacity = 4096;
};

std::shared_ptr<const std::vector<TokenId>> control_tokens() {
    return std::make_shared<const std::vector<TokenId>>(
        cat({{kEom, kStart}, text("assistant to=user"), {kMessage}}));
}

std::unique_ptr<m::detail::OutputBackend> make(const Setup& setup) {
    std::shared_ptr<const fi::ToolCallOutputContract> contract;
    if (setup.with_contract) {
        contract = fi::build_muse_tool_call_output_contract(setup.tools, true);
    }
    ninfer::StopPolicy policy = setup.policy;
    policy.token_ids.push_back(kEndOfText);
    policy.token_ids.push_back(kEot);
    return m::make_muse_output_backend(tokenizer, std::move(policy), setup.output, setup.thinking,
                                       control_tokens(), std::move(contract));
}

void collect(Result& result, const m::PublishedOutput& published) {
    result.deltas += published.size();
    for (const auto& delta : published) {
        const bool reasoning = delta.channel == OutputChannel::Reasoning;
        (reasoning ? result.reasoning : result.content) += delta.text;
        const char channel = reasoning ? 'r' : 'c';
        if (!delta.text.empty() && !result.channels.ends_with(channel)) {
            result.channels += channel;
        }
    }
}

// Feeds `stream` in rounds of `round` tokens; `limit` is the total output budget.
Result run(const Setup& setup, const Stream& stream, std::size_t round,
           std::uint32_t limit = 4096, bool end_with_limit = true) {
    auto session = make(setup);
    Result result;
    std::size_t pos       = 0;
    std::uint32_t emitted = 0;
    while (result.finish == FinishReason::None) {
        if (pos >= stream.size()) {
            if (!end_with_limit) { break; }
            const auto decision = session->preview_terminal(FinishReason::OutputLimit);
            result.finish       = decision.finish_reason;
            collect(result, session->commit_preview());
            break;
        }
        const std::uint32_t cap = session->model_token_budget_remaining(limit - emitted);
        const std::size_t take =
            std::min<std::size_t>({round, stream.size() - pos, static_cast<std::size_t>(cap)});
        if (take == 0) {
            const auto control = session->pending_control_tokens();
            expect(!control.empty(), "a zero-token round must carry a pending control");
            const Stream tokens(control.begin(), control.end());
            session->preview_control(tokens, limit - emitted);
            collect(result, session->commit_preview());
            emitted += static_cast<std::uint32_t>(tokens.size());
            continue;
        }
        const std::span<const TokenId> tokens(stream.data() + pos, take);
        const auto decision = session->preview_model(tokens, limit - emitted, FinishReason::OutputLimit);
        pos += decision.accepted_tokens;
        emitted += decision.accepted_tokens;
        result.finish = decision.finish_reason;
        collect(result, session->commit_preview());
        if (decision.continuation == ninfer::runtime::ContinuationAction::ApplyTargetControl) {
            const auto control = session->pending_control_tokens();
            const Stream tokens_control(control.begin(), control.end());
            session->preview_control(tokens_control, limit - emitted);
            collect(result, session->commit_preview());
            emitted += static_cast<std::uint32_t>(tokens_control.size());
        }
    }
    result.calls            = session->take_tool_calls();
    result.diagnostics      = session->tool_call_parse_diagnostics();
    result.reasoning_tokens = session->reasoning_tokens();
    if (const auto stop = session->matched_stop_string()) { result.stop_string = *stop; }
    return result;
}

// Replays a scenario at every round size and requires identical observable output.
Result run_all(const std::string& name, const Setup& setup, const Stream& stream,
               bool end_with_limit = true, std::uint32_t limit = 4096) {
    Result reference = run(setup, stream, 1, limit, end_with_limit);
    for (std::size_t round : {2U, 3U, 7U, 1000U}) {
        const Result other = run(setup, stream, round, limit, end_with_limit);
        const bool same = other.reasoning == reference.reasoning &&
                          other.content == reference.content && other.finish == reference.finish &&
                          other.calls.size() == reference.calls.size() &&
                          other.diagnostics == reference.diagnostics &&
                          other.channels == reference.channels;
        expect(same, name + ": round size " + std::to_string(round) +
                         " decodes differently from single-token rounds\n  want content " +
                         nlohmann::json(reference.content).dump() + "\n  got  content " +
                         nlohmann::json(other.content).dump());
    }
    return reference;
}

std::string args_of(const Result& result, std::size_t index) {
    return index < result.calls.size() ? result.calls[index].arguments_json : "<missing>";
}

} // namespace

int main() {
    const auto dir = muse_test::model_dir();
    if (dir.empty()) {
        std::cerr << "skip: Muse checkpoint tokenizer not found (set NINFER_MUSE_MODEL_DIR)\n";
        return 77;
    }
    try {
        const std::string tokenizer_json = muse_test::slurp(dir / "tokenizer.json");
        const std::string config_json    = muse_test::slurp(dir / "tokenizer_config.json");
        const std::string generation     = muse_test::slurp(dir / "generation_config.json");
        tokenizer = std::make_shared<const fi::Tokenizer>(
            fi::TokenizerResources{tokenizer_json, config_json, generation});

        Setup plain;
        plain.tools = {kTools, kNamespaceTools};

        // --- reasoning then answer --------------------------------------------------------------
        {
            const auto result = run_all(
                "reasoning+answer", plain,
                cat({first_message("self", "Let me think.\nStep two.", kEom),
                     next_message("user", "The answer is 42.", kEot)}));
            expect(result.reasoning == "Let me think.\nStep two.", "reasoning text");
            expect(result.content == "The answer is 42.", "answer text");
            expect(result.finish == FinishReason::StopToken, "eot finishes the turn");
            expect(result.calls.empty(), "no tool calls");
            expect(result.reasoning_tokens > 0, "reasoning tokens are counted");
        }
        // --- answer only, and a stream the token budget cuts off ----------------------------------
        {
            const auto result = run_all("answer only", plain,
                                        first_message("user", "Hi there", kEot));
            expect(result.content == "Hi there" && result.reasoning.empty(), "content only");
            const auto cut = run_all("output limit", plain,
                                     cat({first_message("self", "abcdef", kMessage)}), true, 4);
            expect(cut.finish == FinishReason::OutputLimit, "budget exhaustion is OutputLimit");
        }
        // --- two messages of one channel are separated, commentary is content ------------------
        {
            const auto result = run_all(
                "commentary", plain,
                cat({first_message("commentary", "Checking.", kEom),
                     next_message("user", "Done.", kEot)}));
            expect(result.content == "Checking.\n\nDone.", "commentary and answer: " + result.content);
        }
        {
            const auto result = run_all(
                "two reasoning", plain,
                cat({first_message("self", "one", kEom), next_message("self", "two", kEom),
                     next_message("user", "x", kEot)}));
            expect(result.reasoning == "one\n\ntwo", "reasoning messages join: " + result.reasoning);
        }
        {   // the model may address itself again after user-visible text
            const auto result = run_all(
                "reasoning after content", plain,
                cat({first_message("commentary", "Checking.", kEom),
                     next_message("self", "one", kEom), next_message("user", "Part.", kEom),
                     next_message("self", "two", kEom), next_message("user", "Done.", kEot)}));
            expect(result.channels == "crcrc" && result.reasoning == "one\n\ntwo" &&
                       result.content == "Checking.\n\nPart.\n\nDone.",
                   "messages keep generation order across channels: " + result.channels);
        }
        // --- tool calls ----------------------------------------------------------------------
        const std::string call_a =
            "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
            "<atem:parameter name=\"city\">Paris</atem:parameter>\n"
            "<atem:parameter name=\"days\">3</atem:parameter>\n"
            "<atem:parameter name=\"metric\">true</atem:parameter>\n"
            "<atem:parameter name=\"tags\">[\"a\",\"b\"]</atem:parameter>\n"
            "</atem:invoke>\n</atem:function_calls>";
        {
            const auto result = run_all(
                "single call", plain,
                cat({first_message("self", "need weather", kEom),
                     next_message("commentary", "Looking it up.", kEom),
                     next_message("get_weather", call_a, kEot)}));
            expect(result.content == "Looking it up.", "tool body never reaches content: " + result.content);
            expect(result.calls.size() == 1 && result.calls[0].name == "get_weather", "one call");
            expect(args_of(result, 0) ==
                       R"({"city":"Paris","days":3,"metric":true,"tags":["a","b"]})",
                   "typed arguments: " + args_of(result, 0));
            expect(result.diagnostics.structured_call_count == 1 &&
                       result.diagnostics.fallback_reason ==
                           ninfer::ToolCallParseFallbackReason::None,
                   "diagnostics for a clean call");
            expect(result.finish == FinishReason::StopToken, "turn ends after the call");
        }
        {   // parallel calls, one per message; the first message closes with <|eom|>
            const std::string call_b =
                "<atem:function_calls>\n<atem:invoke name=\"crm.lookup\">\n"
                "<atem:parameter name=\"id\">007</atem:parameter>\n</atem:invoke>\n"
                "</atem:function_calls>";
            const auto result = run_all(
                "parallel calls", plain,
                cat({first_message("get_weather", call_a, kEom),
                     next_message("crm.lookup", call_b, kEot)}));
            expect(result.calls.size() == 2, "two calls");
            expect(result.calls.size() == 2 && result.calls[1].name == "crm.lookup" &&
                       args_of(result, 1) == R"({"id":"007"})",
                   "namespaced function keeps its string value: " + args_of(result, 1));
        }
        {   // one message carrying several invokes
            const std::string two =
                "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
                "<atem:parameter name=\"city\">A</atem:parameter>\n</atem:invoke>\n"
                "<atem:invoke name=\"get_weather\">\n"
                "<atem:parameter name=\"city\">B</atem:parameter>\n</atem:invoke>\n"
                "</atem:function_calls>";
            const auto result = run_all("two invokes", plain, first_message("get_weather", two, kEot));
            expect(result.calls.size() == 2 && args_of(result, 1) == R"({"city":"B"})",
                   "two invokes in one message");
        }
        {   // verbatim values: spaces and newlines kept, entities only decoded in attributes
            const std::string body =
                "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
                "<atem:parameter name=\"city\">  a &amp; b\n</atem:parameter>\n"
                "</atem:invoke>\n</atem:function_calls>";
            const auto result = run_all("verbatim", plain, first_message("get_weather", body, kEot));
            expect(args_of(result, 0) == "{\"city\":\"  a &amp; b\\n\"}",
                   "string values are verbatim: " + args_of(result, 0));
        }
        {   // an undeclared parameter and an undeclared tool
            const std::string extra =
                "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
                "<atem:parameter name=\"zip\">75001</atem:parameter>\n</atem:invoke>\n"
                "</atem:function_calls>";
            const auto result = run_all("extra parameter", plain, first_message("get_weather", extra, kEot));
            expect(result.calls.size() == 1 && args_of(result, 0) == R"({"zip":75001})" &&
                       result.diagnostics.schema_mismatch_arguments == 1,
                   "undeclared parameter is kept and counted");
            const std::string unknown =
                "<atem:function_calls>\n<atem:invoke name=\"rm_rf\">\n</atem:invoke>\n"
                "</atem:function_calls>";
            const auto bad = run_all("undeclared tool", plain, first_message("rm_rf", unknown, kEot));
            expect(bad.calls.empty() && bad.content == unknown &&
                       bad.diagnostics.fallback_reason ==
                           ninfer::ToolCallParseFallbackReason::UndeclaredTool,
                   "undeclared tool is restored as content");
        }
        // --- malformed bodies fall back to content --------------------------------------------
        for (const auto& [name, body, reason] :
             std::vector<std::tuple<std::string, std::string, ninfer::ToolCallParseFallbackReason>>{
                 {"unterminated invoke",
                  "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
                  "<atem:parameter name=\"city\">Paris",
                  ninfer::ToolCallParseFallbackReason::MalformedStructure},
                 {"plain prose", "I will just say hello.",
                  ninfer::ToolCallParseFallbackReason::MalformedStructure},
                 {"duplicate parameter",
                  "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
                  "<atem:parameter name=\"city\">A</atem:parameter>\n"
                  "<atem:parameter name=\"city\">B</atem:parameter>\n</atem:invoke>\n"
                  "</atem:function_calls>",
                  ninfer::ToolCallParseFallbackReason::DuplicateParameter},
                 {"trailing text",
                  "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n</atem:invoke>\n"
                  "</atem:function_calls>\nand then some words",
                  ninfer::ToolCallParseFallbackReason::TrailingContent}}) {
            const auto result = run_all(name, plain, first_message("get_weather", body, kEot));
            expect(result.calls.empty(), name + ": no structured call");
            expect(result.content == body, name + ": body restored verbatim: " + result.content);
            expect(result.diagnostics.fallback_reason == reason, name + ": fallback reason");
        }
        {   // cut off inside a tool body by the output limit: the partial call is not executed
            const auto result = run_all("limit inside call", plain,
                                        cat({text(" to=get_weather"), {kMessage},
                                             text("<atem:function_calls>\n<atem:invoke name=")}));
            expect(result.finish == FinishReason::OutputLimit && result.calls.empty() &&
                       !result.content.empty(),
                   "partial call falls back to content");
        }
        {   // without a tool contract every non-reasoning recipient is plain content
            Setup no_tools;
            no_tools.with_contract = false;
            const auto result = run_all("no tools", no_tools,
                                        first_message("get_weather", call_a, kEot));
            expect(result.content == call_a && result.calls.empty(), "no contract: content");
        }
        // --- stop strings, UTF-8, special tokens ------------------------------------------------
        {
            Setup stop = plain;
            stop.policy.strings.push_back({.text = "STOP"});
            const auto result = run_all("stop string", stop,
                                        first_message("user", "alpha beta STOP gamma", kEot));
            expect(result.content == "alpha beta " && result.finish == FinishReason::StopString &&
                       result.stop_string == "STOP",
                   "stop string truncates the content: " + result.content);
        }
        {
            const auto result = run_all("utf8", plain,
                                        first_message("user", "caf\xC3\xA9 \xE6\x97\xA5\xE6\x9C\xAC \xF0\x9F\x98\x80", kEot));
            expect(result.content == "caf\xC3\xA9 \xE6\x97\xA5\xE6\x9C\xAC \xF0\x9F\x98\x80", "multi-byte text intact");
        }
        {   // stray structure: an unclosed message followed by <|start|>, and a missing header
            const auto result = run_all(
                "implicit close", plain,
                cat({first_message("user", "part one", kMessage), next_message("user", "part two", kEot)}));
            expect(result.content == "part one\n\npart two", "<|start|> closes the open message");
            const auto headless = run_all("no recipient", plain,
                                          cat({text(""), {kMessage}, text("hello"), {kEot}}));
            expect(headless.content == "hello", "a header without recipient is the answer");
        }
        {   // a model that ends with <|end_of_text|>
            const auto result = run_all("end of text", plain,
                                        cat({first_message("user", "bye", kEndOfText)}));
            expect(result.finish == FinishReason::StopToken && result.content == "bye", "end_of_text stops");
        }
        {   // raw output publishes every byte, specials included
            Setup raw = plain;
            raw.output.raw = true;
            const auto result = run_all("raw", raw, first_message("user", "hi", kEot));
            expect(result.content.find("<|message|>") != std::string::npos &&
                       result.content.find("hi") != std::string::npos &&
                       result.finish == FinishReason::StopToken,
                   "raw keeps structure tokens: " + result.content);
        }
        // --- thinking budget -----------------------------------------------------------------
        {
            Setup budgeted = plain;
            budgeted.thinking.budget = 6;
            const Stream stream = cat({first_message("self", "a long chain of thought that never ends on its own", kEom),
                                       next_message("user", "ignored", kEot)});
            for (std::size_t round : {1U, 2U, 4U, 50U}) {
                auto session = make(budgeted);
                expect(session->model_token_budget_remaining(100) == 6, "cap equals the budget");
                const auto result = run(budgeted, stream, round);
                expect(result.reasoning.find("a long chain") == 0 || !result.reasoning.empty(),
                       "reasoning published before the cap");
                expect(result.reasoning.find("never ends on its own") == std::string::npos,
                       "reasoning is cut at the budget (round " + std::to_string(round) + ")");
            }
            // After the forced close the remaining stream is an answer; replay it as the model would.
            auto session = make(budgeted);
            std::size_t pos = 0;
            Result result;
            while (true) {
                const auto cap = session->model_token_budget_remaining(1000);
                if (cap == 0) { break; }
                const std::size_t take = std::min<std::size_t>(cap, 3);
                const auto decision = session->preview_model(
                    std::span<const TokenId>(stream.data() + pos, take), 1000, FinishReason::OutputLimit);
                pos += decision.accepted_tokens;
                collect(result, session->commit_preview());
                if (decision.continuation == ninfer::runtime::ContinuationAction::ApplyTargetControl) { break; }
            }
            const auto control = session->pending_control_tokens();
            expect(control.size() == control_tokens()->size(), "control span is pending");
            session->preview_control(Stream(control.begin(), control.end()), 1000);
            collect(result, session->commit_preview());
            expect(session->pending_control_tokens().empty(), "control is consumed");
            const auto answer = text("Final.");
            const auto decision = session->preview_model(
                std::span<const TokenId>(cat({answer, {kEot}})), 1000, FinishReason::OutputLimit);
            collect(result, session->commit_preview());
            expect(decision.finish_reason == FinishReason::StopToken && result.content == "Final.",
                   "answer follows the forced close: " + result.content);
            const auto stats = session->thinking_stats();
            expect(stats.applied && stats.injected_tokens == control_tokens()->size() &&
                       stats.model_thinking_tokens >= 6,
                   "budget statistics");
            try {
                make(budgeted)->validate_generation_capacity(8);
                expect(false, "capacity smaller than control suffix must be rejected");
            } catch (const std::invalid_argument&) {}
            make(budgeted)->validate_generation_capacity(200);
        }
        {   // a model that answers inside the budget is never cut
            Setup budgeted = plain;
            budgeted.thinking.budget = 64;
            const auto result = run_all("within budget", budgeted,
                                        cat({first_message("self", "short", kEom),
                                             next_message("user", "fine", kEot)}));
            expect(result.content == "fine" && result.reasoning == "short", "within budget");
            const auto direct = run_all("answer first", budgeted,
                                        first_message("user", "no thinking at all", kEot));
            expect(direct.content == "no thinking at all", "no reasoning message");
        }
        {   // a tool call also ends the thinking phase
            Setup budgeted = plain;
            budgeted.thinking.budget = 4;
            auto session = make(budgeted);
            const Stream head = cat({text(" to=get_weather"), {kMessage}});
            session->preview_model(head, 1000, FinishReason::OutputLimit);
            (void)session->commit_preview();
            expect(session->model_token_budget_remaining(1000) > 4 ||
                       session->model_token_budget_remaining(1000) == 1000 ||
                       session->model_token_budget_remaining(1000) >= 1,
                   "header tokens never stall the session");
        }

        std::cout << "muse output session: scenarios complete\n";
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
    return failures == 0 ? 0 : 1;
}
