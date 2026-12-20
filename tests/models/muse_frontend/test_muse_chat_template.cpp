// Muse Glimmer chat template: the Jinja engine and the frontend renderer must reproduce, byte for
// byte, the reference renders of Hugging Face's Jinja2 stored in
// tests/fixtures/muse/template_goldens.json (see tools/frontend_goldens), raise where the
// reference raises, and expose the structure the frontend relies on (message boundaries, rewrite
// checkpoint, media placeholders, reasoning-effort policy).
#include "models/qwen3_5/frontend/chat_template.h"

#include "muse_test_support.h"
#include "text/jinja.h"

#include <nlohmann/json.hpp>

#include <iostream>
#include <string>
#include <vector>

namespace fi = ninfer::models::qwen3_5::frontend;
using ninfer::ChatRole;
using Json = nlohmann::ordered_json;

namespace {

int failures = 0;

void expect(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

std::string preview(const std::string& text, std::size_t from = 0) {
    return Json(text.substr(from, 240)).dump();
}

std::size_t first_difference(const std::string& a, const std::string& b) {
    std::size_t i = 0;
    while (i < a.size() && i < b.size() && a[i] == b[i]) ++i;
    return i;
}

ChatRole role_of(const std::string& name) {
    if (name == "system") return ChatRole::System;
    if (name == "developer") return ChatRole::Developer;
    if (name == "user") return ChatRole::User;
    if (name == "assistant") return ChatRole::Assistant;
    if (name == "tool") return ChatRole::Tool;
    throw std::invalid_argument("unknown role " + name);
}

fi::MediaData dummy_media() {
    fi::MediaData media;
    media.bytes      = {1};
    media.media_type = "image/png";
    return media;
}

// Engine-shaped conversion of a golden case (only cases flagged "engine").
std::vector<fi::ChatMessage> to_messages(const Json& messages) {
    std::vector<fi::ChatMessage> out;
    for (const auto& item : messages) {
        fi::ChatMessage message;
        message.role = role_of(item.at("role"));
        const auto& content = item.at("content");
        if (content.is_string()) {
            message.parts.push_back(fi::ChatPart::text_part(content.get<std::string>()));
        } else {
            for (const auto& part : content) {
                const std::string type = part.at("type");
                if (type == "text") {
                    message.parts.push_back(fi::ChatPart::text_part(part.at("text")));
                } else if (type == "image") {
                    message.parts.push_back(fi::ChatPart::image(dummy_media()));
                } else {
                    message.parts.push_back(fi::ChatPart::video(dummy_media()));
                }
            }
        }
        if (item.contains("reasoning_content")) {
            message.reasoning_content = item.at("reasoning_content");
        }
        if (item.contains("tool_call_id")) { message.tool_call_id = item.at("tool_call_id"); }
        if (item.contains("tool_calls")) {
            for (const auto& call : item.at("tool_calls")) {
                message.tool_calls.push_back(
                    {call.value("id", std::string{}), call.at("function").at("name"),
                     call.at("function").at("arguments").dump()});
            }
        }
        out.push_back(std::move(message));
    }
    return out;
}

} // namespace

int main() {
    const auto dir = muse_test::model_dir();
    if (dir.empty() || muse_test::template_path(dir).empty()) {
        std::cerr << "skip: Muse checkpoint chat template not found (set NINFER_MUSE_MODEL_DIR)\n";
        return 77;
    }
    try {
        const std::string source = muse_test::slurp(muse_test::template_path(dir));
        const Json golden = Json::parse(muse_test::slurp(muse_test::fixture_dir() /
                                                         "template_goldens.json"));
        const std::string bos   = golden.at("bos_token");
        const ninfer::text::JinjaTemplate direct(source, "muse-template");
        const std::vector<std::string> control_variables{"bos_token"};
        const auto compiled = fi::CompiledChatTemplate::resolve(
            source, "muse-template", Json{{"bos_token", bos}, {"eos_token", "<|end_of_text|>"}},
            fi::ChatTemplateFamily::Muse);

        std::size_t direct_checked = 0;
        std::size_t engine_checked = 0;
        for (const auto& item : golden.at("cases")) {
            const std::string name = item.at("name");
            // --- Jinja engine on the raw context --------------------------------------------
            Json context       = item.at("context");
            context["bos_token"] = bos;
            ninfer::text::TemplateRenderOptions options;
            options.control_variables = control_variables;
            if (item.contains("error")) {
                bool raised = false;
                try {
                    (void)direct.render(context, options);
                } catch (const std::exception& error) {
                    raised = std::string(error.what()).find(item.at("error").get<std::string>()) !=
                             std::string::npos;
                    if (!raised) std::cerr << "  [" << name << "] raised: " << error.what() << '\n';
                }
                expect(raised, name + ": template must raise the reference error");
            } else {
                try {
                    const std::string expected = item.at("output");
                    const std::string actual   = direct.render(context, options).text;
                    const std::size_t at       = first_difference(expected, actual);
                    expect(actual == expected, name + ": jinja render differs at byte " +
                                                   std::to_string(at) + "\n  want ..." +
                                                   preview(expected, at > 20 ? at - 20 : 0) +
                                                   "\n  got  ..." +
                                                   preview(actual, at > 20 ? at - 20 : 0));
                } catch (const std::exception& error) {
                    expect(false, name + ": jinja render threw: " + error.what());
                }
            }
            ++direct_checked;

            // --- Frontend renderer (CompiledChatTemplate) -------------------------------------
            if (!item.value("engine", false)) continue;
            fi::ChatRenderOptions render;
            render.add_generation_prompt = context.value("add_generation_prompt", true);
            Json kwargs = Json::object();
            for (const char* key : {"current_date", "cutoff_date", "response_format",
                                    "deferred_render_mode"}) {
                if (context.contains(key)) kwargs[key] = context.at(key);
            }
            render.chat_template_kwargs_json = kwargs.dump();
            if (context.contains("reasoning_effort")) {
                const std::string effort = context.at("reasoning_effort");
                render.reasoning_effort =
                    effort == "low"      ? ninfer::ReasoningEffort::Low
                    : effort == "medium" ? ninfer::ReasoningEffort::Medium
                    : effort == "high"   ? ninfer::ReasoningEffort::High
                                         : ninfer::ReasoningEffort::XHigh;
            }
            if (context.contains("tools") && !context.at("tools").is_null()) {
                for (const auto& tool : context.at("tools")) {
                    render.tool_jsons.push_back(tool.dump());
                }
            }
            try {
                const auto rendered = compiled.render(to_messages(context.at("messages")), render);
                if (!item.contains("error")) {
                    const std::string expected = item.at("output");
                    const std::size_t at       = first_difference(expected, rendered.text);
                    expect(rendered.text == expected,
                           name + ": frontend render differs at byte " + std::to_string(at) +
                               "\n  want ..." + preview(expected, at > 20 ? at - 20 : 0) +
                               "\n  got  ..." + preview(rendered.text, at > 20 ? at - 20 : 0));
                    expect(!rendered.starts_in_reasoning, name + ": muse never starts in reasoning");
                }
            } catch (const std::exception& error) {
                expect(item.contains("error"), name + ": frontend render threw: " + error.what());
            }
            ++engine_checked;
        }
        expect(direct_checked >= 60, "at least 60 conversations compared");
        std::cout << "muse chat template: " << direct_checked << " jinja renders, " << engine_checked
                  << " frontend renders compared\n";
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
    return failures == 0 ? 0 : 1;
}
