// Muse Glimmer through the public Frontend: prompt preparation (template, BOS handling,
// reasoning-effort policy, media rejection), sampling defaults, thinking-control tokens and the
// output session it hands back.
#include "models/qwen3_5/frontend/frontend.h"
#include "models/qwen3_5/frontend/output_session.h"
#include "models/qwen3_5/frontend/resources.h"
#include "models/qwen3_5/frontend/test_access.h"

#include "muse_test_support.h"

#include <nlohmann/json.hpp>

#include <iostream>
#include <string>
#include <vector>

namespace m = ninfer::models::qwen3_5;
using Json  = nlohmann::json;

namespace {

int failures = 0;

void expect(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

ninfer::ChatMessage message(ninfer::ChatRole role, const std::string& text) {
    ninfer::ChatMessage out;
    out.role = role;
    out.parts.push_back(ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = text, .media = {}});
    return out;
}

ninfer::ChatRole role_of(const std::string& name) {
    if (name == "system") return ninfer::ChatRole::System;
    if (name == "developer") return ninfer::ChatRole::Developer;
    if (name == "assistant") return ninfer::ChatRole::Assistant;
    return ninfer::ChatRole::User;
}

} // namespace

int main() {
    const auto dir = muse_test::model_dir();
    if (dir.empty() || muse_test::template_path(dir).empty()) {
        std::cerr << "skip: Muse checkpoint not found (set NINFER_MUSE_MODEL_DIR)\n";
        return 77;
    }
    try {
        const std::string tokenizer_json = muse_test::slurp(dir / "tokenizer.json");
        const std::string config_json    = muse_test::slurp(dir / "tokenizer_config.json");
        const std::string generation     = muse_test::slurp(dir / "generation_config.json");
        const std::string chat_template  = muse_test::slurp(muse_test::template_path(dir));
        auto tokenizer = std::make_shared<const m::frontend::Tokenizer>(
            m::frontend::TokenizerResources{tokenizer_json, config_json, generation});

        m::FrontendResources resources;
        resources.tokenizer_json         = tokenizer_json;
        resources.tokenizer_config_json  = config_json;
        resources.chat_template_jinja    = chat_template;
        resources.generation_config_json = generation;
        resources.tokenizer              = tokenizer;
        resources.public_token_count     = static_cast<std::uint32_t>(tokenizer->vocab_size());
        m::FrontendOptions options;
        options.architecture   = ninfer::models::Architecture::MuseGlimmer;
        options.max_context    = 1U << 16U;
        const m::Frontend frontend = m::make_frontend(resources, options);

        // --- sampling defaults come from generation_config.json ------------------------------
        const auto& sampling = frontend.sampling_defaults();
        expect(sampling.thinking.top_k == 20 && sampling.non_thinking.top_k == 20 &&
                   sampling.thinking.temperature == 1.0F && sampling.thinking.top_p == 0.95F,
               "Muse sampling defaults");
        expect(frontend.default_stop_policy().token_ids == std::vector<ninfer::TokenId>({200001, 200008}),
               "default stop tokens");

        // --- prompts equal the encoded reference render ------------------------------------------
        const Json golden = Json::parse(muse_test::slurp(muse_test::fixture_dir() / "template_goldens.json"));
        const std::string bos = golden.at("bos_token");
        std::size_t checked = 0;
        for (const auto& item : golden.at("cases")) {
            if (!item.value("engine", false) || item.contains("error")) { continue; }
            const Json& context = item.at("context");
            if (context.contains("tools") && !context.at("tools").is_null()) { continue; }
            if (context.contains("reasoning_effort") ||
                context.contains("response_format")) {
                continue;
            }
            bool simple = true;
            ninfer::PromptInput input;
            for (const auto& item_message : context.at("messages")) {
                if (!item_message.at("content").is_string() || item_message.contains("tool_calls") ||
                    item_message.at("role") == "tool") {
                    simple = false;
                    break;
                }
                auto chat = message(role_of(item_message.at("role")), item_message.at("content"));
                if (item_message.contains("reasoning_content")) {
                    chat.reasoning_content = item_message.at("reasoning_content");
                }
                input.messages.push_back(std::move(chat));
            }
            if (!simple || context.value("add_generation_prompt", true) == false) { continue; }
            // The goldens fix current_date; the frontend renders today's date unless told.
            Json kwargs{{"current_date", "2026-12-19"}};
            if (context.contains("cutoff_date")) { kwargs["cutoff_date"] = context.at("cutoff_date"); }
            input.options.chat_template_kwargs_json = kwargs.dump();
            auto prompt = frontend.prepare(std::move(input));
            const auto& data = m::FrontendTestAccess::inspect(prompt);
            const auto want  = tokenizer->encode(item.at("output").get<std::string>());
            expect(std::vector<ninfer::TokenId>(want.begin(), want.end()) == data.token_ids,
                   std::string(item.at("name")) + ": prompt tokens differ from the encoded reference");
            expect(std::count(data.token_ids.begin(), data.token_ids.end(), 200000) == 1 &&
                       data.token_ids.front() == 200000,
                   "exactly one leading <|begin_of_text|>");
            expect(!data.starts_in_reasoning, "Muse prompts never start inside reasoning");
            ++checked;
        }
        expect(checked >= 8, "enough prompt cases compared (" + std::to_string(checked) + ")");

        // --- reasoning-effort policy ----------------------------------------------------------
        const auto render_with = [&](auto configure) {
            ninfer::PromptInput input;
            input.messages.push_back(message(ninfer::ChatRole::User, "hi"));
            configure(input.options);
            auto prompt      = frontend.prepare(std::move(input));
            const auto& data = m::FrontendTestAccess::inspect(prompt);
            return tokenizer->decode(std::vector<int>(data.token_ids.begin(), data.token_ids.end()), {});
        };
        const auto strength = [&](auto configure) {
            const std::string text = render_with(configure);
            const auto at          = text.find("Reasoning strength: ");
            return at == std::string::npos ? std::string("<none>") : text.substr(at + 20, text.find('.', at) - at - 20);
        };
        expect(strength([](auto&) {}) == "512", "default effort is xhigh");
        expect(strength([](auto& o) { o.reasoning_effort = ninfer::ReasoningEffort::Low; }) == "8", "low");
        expect(strength([](auto& o) { o.reasoning_effort = ninfer::ReasoningEffort::Medium; }) == "32", "medium");
        expect(strength([](auto& o) { o.reasoning_effort = ninfer::ReasoningEffort::High; }) == "256", "high");
        expect(strength([](auto& o) { o.reasoning_effort = ninfer::ReasoningEffort::XHigh; }) == "512", "xhigh");
        expect(strength([](auto& o) { o.reasoning_effort = ninfer::ReasoningEffort::Minimal; }) == "8", "minimal -> low");
        expect(strength([](auto& o) { o.reasoning_effort = ninfer::ReasoningEffort::Max; }) == "512", "max -> xhigh");
        expect(strength([](auto& o) { o.reasoning_effort = ninfer::ReasoningEffort::None; }) == "8", "none -> low");
        expect(strength([](auto& o) { o.enable_thinking = false; }) == "8", "enable_thinking=false -> low");
        expect(strength([](auto& o) { o.enable_thinking = true; }) == "512", "enable_thinking=true keeps the default");

        // --- media is refused until placeholder expansion exists ------------------------------
        {
            ninfer::PromptInput input;
            ninfer::ChatMessage with_image = message(ninfer::ChatRole::User, "look");
            with_image.parts.push_back(ninfer::MessagePart{.kind  = ninfer::MessagePartKind::Media,
                                                           .text  = {},
                                                           .media = {}});
            input.messages.push_back(std::move(with_image));
            bool refused = false;
            try { (void)frontend.prepare(std::move(input)); } catch (const std::invalid_argument&) { refused = true; }
            expect(refused, "media input is rejected");
        }

        // --- output session: tool call and thinking budget -------------------------------------
        {
            ninfer::PromptInput input;
            input.messages.push_back(message(ninfer::ChatRole::User, "weather?"));
            input.options.tool_jsons = {R"({"type":"function","function":{"name":"get_weather",
                "parameters":{"type":"object","properties":{"city":{"type":"string"}}}}})"};
            auto prompt = frontend.prepare(std::move(input));
            auto session = frontend.make_output_session(prompt, {}, {}, {});
            std::vector<ninfer::TokenId> generated{};
            const auto push = [&](const std::string& text) {
                for (int id : tokenizer->encode(text)) { generated.push_back(id); }
            };
            push(" to=self");
            generated.push_back(200023);
            push("Need the weather.");
            generated.push_back(200007);
            generated.push_back(200022);
            push("assistant to=get_weather");
            generated.push_back(200023);
            push("<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n"
                 "<atem:parameter name=\"city\">Lyon</atem:parameter>\n</atem:invoke>\n</atem:function_calls>");
            generated.push_back(200008);
            const auto decision = session.preview_model(generated, 4096, ninfer::FinishReason::OutputLimit);
            const m::PublishedOutput published = session.commit_preview();
            std::string reasoning;
            for (const auto& delta : published) {
                if (delta.channel == ninfer::OutputChannel::Reasoning) { reasoning += delta.text; }
            }
            const auto calls = session.take_tool_calls();
            expect(decision.finish_reason == ninfer::FinishReason::StopToken && reasoning == "Need the weather.",
                   "reasoning then tool call");
            expect(calls.size() == 1 && calls[0].name == "get_weather" &&
                       calls[0].arguments_json == R"({"city":"Lyon"})",
                   "tool call from the frontend session");
        }
        {
            ninfer::PromptInput input;
            input.messages.push_back(message(ninfer::ChatRole::User, "think"));
            auto prompt = frontend.prepare(std::move(input));
            ninfer::ThinkingControlOptions thinking;
            thinking.budget = 3;
            auto session = frontend.make_output_session(prompt, {}, {}, thinking);
            std::vector<ninfer::TokenId> generated{};
            for (int id : tokenizer->encode(" to=self")) { generated.push_back(id); }
            generated.push_back(200023);
            for (int id : tokenizer->encode("endless thinking endless thinking")) { generated.push_back(id); }
            const auto license = session.model_token_budget_remaining(1000);
            expect(license == 3, "budget caps the first round");
            // The three counted tokens are header tokens; the cap extends one token at a time
            // until the body is reached, then the control is pending.
            std::size_t cursor = 0;
            bool control = false;
            for (int guard = 0; guard < 64 && !control; ++guard) {
                const auto allowed = session.model_token_budget_remaining(1000);
                expect(allowed > 0, "never stalls before the control");
                const auto decision = session.preview_model(
                    std::span<const ninfer::TokenId>(generated).subspan(cursor, allowed), 1000,
                    ninfer::FinishReason::OutputLimit);
                cursor += decision.accepted_tokens;
                (void)session.commit_preview();
                control = decision.continuation == ninfer::runtime::ContinuationAction::ApplyTargetControl;
            }
            expect(control, "budget forces the reasoning close");
            const auto span = session.pending_control_tokens();
            const std::string text = tokenizer->decode(std::vector<int>(span.begin(), span.end()),
                                                       {.skip_special_tokens = false});
            expect(text == "<|eom|><|start|>assistant to=user<|message|>", "control text: " + text);
            session.validate_generation_capacity(1000);
        }
        std::cout << "muse frontend: " << checked << " prompts compared\n";
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
    return failures == 0 ? 0 : 1;
}
