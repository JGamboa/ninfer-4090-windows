// Muse Glimmer tokenizer: byte-for-byte agreement with the Hugging Face `tokenizers` library on
// tests/fixtures/muse/tokenizer_goldens.json (see tools/frontend_goldens).
#include "models/qwen3_5/frontend/tokenizer.h"

#include "muse_test_support.h"

#include <nlohmann/json.hpp>

#include <iostream>
#include <string>
#include <vector>

namespace fi = ninfer::models::qwen3_5::frontend;

namespace {

int failures = 0;

void expect(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

std::string describe(const std::vector<int>& ids) {
    std::string out = "[";
    for (std::size_t i = 0; i < ids.size() && i < 40; ++i) {
        out += (i != 0 ? "," : "") + std::to_string(ids[i]);
    }
    return out + (ids.size() > 40 ? ",...]" : "]");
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
        const fi::Tokenizer tokenizer({tokenizer_json, config_json, generation});

        expect(tokenizer.split_kind() == fi::SplitKind::O200k, "split kind is o200k");
        expect(tokenizer.vocab_size() == 202048, "vocab size is 202048");
        expect(tokenizer.has_exact_token_domain(202048), "token domain is dense 0..202047");
        expect(tokenizer.post_processor_tokens().prefix == std::vector<int>{200000} &&
                   tokenizer.post_processor_tokens().suffix.empty(),
               "TemplateProcessing prepends <|begin_of_text|>");
        expect(tokenizer.default_stop_token_ids() == std::vector<int>({200001, 200008}),
               "generation_config stop ids");
        for (const auto& [content, id] : std::vector<std::pair<const char*, int>>{
                 {"<|begin_of_text|>", 200000}, {"<|end_of_text|>", 200001},
                 {"<|eom|>", 200007},           {"<|eot|>", 200008},
                 {"<|finetune_right_pad|>", 200018}, {"<|start|>", 200022},
                 {"<|message|>", 200023},       {"<|image_start|>", 200080},
                 {"<|image_end|>", 200081},     {"<|vid_start|>", 200082},
                 {"<|vid_end|>", 200083},       {"<|vid_frame_separator|>", 200087},
                 {"<|image|>", 200090},         {"<|video|>", 200091},
                 {"<|patch|>", 200092}}) {
            expect(tokenizer.added_token_id(content) == id, std::string("added token ") + content);
            expect(tokenizer.is_special_token(id), std::string("special flag ") + content);
        }

        const auto fixture = nlohmann::json::parse(muse_test::slurp(muse_test::fixture_dir() /
                                                                    "tokenizer_goldens.json"));
        std::size_t checked = 0;
        for (const auto& item : fixture.at("cases")) {
            const std::string text = item.at("text").get<std::string>();
            const auto want        = item.at("ids").get<std::vector<int>>();
            const auto got         = tokenizer.encode(text);
            expect(got == want, "ids differ for " + nlohmann::json(text).dump().substr(0, 120) +
                                    "\n  want " + describe(want) + "\n  got  " + describe(got));
            if (item.contains("ids_post_processed")) {
                const auto post_want = item.at("ids_post_processed").get<std::vector<int>>();
                const auto post_got  = tokenizer.encode(text, {.add_special_tokens = true});
                expect(post_got == post_want, "post-processed ids differ for " +
                                                  nlohmann::json(text).dump().substr(0, 120));
            }
            // Round trip: decoding the ids reproduces the text, special tokens included.
            expect(tokenizer.decode(got) == text, "decode round trip for " +
                                                      nlohmann::json(text).dump().substr(0, 120));
            ++checked;
        }
        expect(checked >= 200, "golden corpus has at least 200 cases");
        std::cout << "muse tokenizer: " << checked << " golden cases compared\n";
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
    return failures == 0 ? 0 : 1;
}
