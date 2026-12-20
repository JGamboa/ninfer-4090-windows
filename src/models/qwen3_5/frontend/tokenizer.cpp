#include "models/qwen3_5/frontend/tokenizer.h"

#include "text/unicode.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <charconv>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace ninfer::models::qwen3_5::frontend {
namespace {

using Json    = nlohmann::json;
namespace uni = ninfer::text::unicode_internal;

constexpr std::int64_t kMaxTokenId = 1'000'000;

constexpr std::string_view kQwenSplitPattern =
    R"qwen((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)qwen";

// GPT-4o style (o200k) split used by the Muse Glimmer tokenizer: letters split by case class,
// digit groups of up to three, and a punctuation run that absorbs trailing newlines and slashes.
constexpr std::string_view kO200kSplitPattern =
    R"o200k([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)o200k";

int parse_token_id(const Json& value, const char* field, std::string_view label);

struct PipelineInfo {
    // True when the tokenizer declares the NFC normalizer. Omitted or null normalizers mean the
    // text reaches the pre-tokenizer unchanged (HF semantics), so no normalization may be applied.
    bool declares_nfc = false;
    SplitKind split   = SplitKind::Qwen;
    PostProcessorTokens post_processor;
};

// Reads a TemplateProcessing "single" template. Only one sequence slot (A) surrounded by named
// special tokens is representable.
PostProcessorTokens read_template_processing(const Json& post) {
    const auto require = [](bool valid, const char* field) {
        if (!valid) {
            throw std::invalid_argument(std::string("tokenizer.json post_processor.") + field +
                                        " is not supported by the tokenizer");
        }
    };
    require(post.contains("single") && post["single"].is_array(), "single");
    require(post.contains("special_tokens") && post["special_tokens"].is_object(),
            "special_tokens");
    PostProcessorTokens result;
    bool sequence_seen = false;
    for (const Json& item : post["single"]) {
        require(item.is_object() && item.size() == 1, "single item");
        if (item.contains("Sequence")) {
            const Json& sequence = item["Sequence"];
            require(!sequence_seen && sequence.is_object() &&
                        sequence.value("id", std::string{}) == "A" &&
                        sequence.value("type_id", -1) == 0,
                    "single sequence");
            sequence_seen = true;
        } else if (item.contains("SpecialToken")) {
            const Json& special = item["SpecialToken"];
            require(special.is_object() && special.contains("id") && special["id"].is_string(),
                    "single special token");
            const std::string name = special["id"].get<std::string>();
            require(post["special_tokens"].contains(name), "special token declaration");
            const Json& declared = post["special_tokens"][name];
            require(declared.is_object() && declared.contains("ids") && declared["ids"].is_array(),
                    "special token ids");
            for (const Json& id : declared["ids"]) {
                (sequence_seen ? result.suffix : result.prefix)
                    .push_back(parse_token_id(id, "post_processor.special_tokens.ids",
                                              "tokenizer.json"));
            }
        } else {
            require(false, "single item kind");
        }
    }
    require(sequence_seen, "single sequence");
    return result;
}

PipelineInfo validate_pipeline(const Json& root, const Json& model) {
    const auto require = [](bool valid, const char* field) {
        if (!valid) {
            throw std::invalid_argument(std::string("tokenizer.json ") + field +
                                        " is not supported by the tokenizer");
        }
    };
    const auto type = [](const Json& value, const char* name) {
        return value.is_object() && value.contains("type") && value["type"] == name;
    };
    // Omitted pipeline descriptions use the architecture's fixed tokenizer semantics.
    // An explicit description must agree with the implemented transformations.
    // The only supported normalizer is NFC. Qwen3.5 declares it; the Qwen4 tokenizer declares none
    // (null), and its text is then tokenized without normalization, as Hugging Face does.
    PipelineInfo info;
    const bool declares_nfc = root.contains("normalizer") && !root["normalizer"].is_null();
    info.declares_nfc       = declares_nfc;
    if (declares_nfc) { require(type(root["normalizer"], "NFC"), "normalizer"); }
    if (root.contains("pre_tokenizer")) {
        const auto& pre = root["pre_tokenizer"];
        require(type(pre, "Sequence") && pre.contains("pretokenizers") &&
                    pre["pretokenizers"].is_array() && pre["pretokenizers"].size() == 2,
                "pre_tokenizer");
        const auto& split = pre["pretokenizers"][0];
        const auto& bytes = pre["pretokenizers"][1];
        const std::string regex = split.contains("pattern") && split["pattern"].is_object()
                                      ? split["pattern"].value("Regex", std::string{})
                                      : std::string{};
        if (regex == kO200kSplitPattern) { info.split = SplitKind::O200k; }
        require(type(split, "Split") && split.contains("pattern") && split["pattern"].is_object() &&
                    (regex == kQwenSplitPattern || regex == kO200kSplitPattern) &&
                    split.value("behavior", std::string{}) == "Isolated" &&
                    split.value("invert", Json(false)) == false,
                "pre_tokenizer.Split");
        require(type(bytes, "ByteLevel") && bytes.value("add_prefix_space", Json(true)) == false &&
                    bytes.value("use_regex", Json(true)) == false,
                "pre_tokenizer.ByteLevel");
    }
    if (root.contains("decoder")) { require(type(root["decoder"], "ByteLevel"), "decoder"); }
    if (root.contains("post_processor") && !root["post_processor"].is_null()) {
        const Json& post = root["post_processor"];
        if (type(post, "TemplateProcessing")) {
            info.post_processor = read_template_processing(post);
        } else {
            require(type(post, "ByteLevel"), "post_processor");
        }
    }
    if (model.contains("dropout") && !model["dropout"].is_null()) {
        require(model["dropout"].is_number() && model["dropout"] == 0, "model.dropout");
    }
    for (const char* field : {"continuing_subword_prefix", "end_of_word_suffix"}) {
        require(!model.contains(field) || model[field].is_null() || model[field] == "", field);
    }
    // ignore_merges is implemented by the encoder (Tokenizer reads it); it must be boolean or null.
    if (model.contains("ignore_merges")) {
        require(model["ignore_merges"].is_boolean() || model["ignore_merges"].is_null(),
                "model.ignore_merges");
    }
    return info;
}

bool read_ignore_merges(const Json& model) {
    return model.contains("ignore_merges") && model["ignore_merges"].is_boolean() &&
           model["ignore_merges"].get<bool>();
}

struct VocabMetadata {
    std::vector<std::string> id_to_token;
    std::unordered_map<std::string, int> token_to_id;
    std::unordered_set<int> occupied_ids;
};

Json read_json_asset(std::string_view contents, std::string_view label) {
    try {
        return Json::parse(contents);
    } catch (const nlohmann::json::exception& ex) {
        throw std::invalid_argument("malformed " + std::string(label) + ": " + ex.what());
    }
}

const Json& require_object_field(const Json& object, const char* field, std::string_view label) {
    if (!object.is_object() || !object.contains(field)) {
        throw std::invalid_argument("missing field " + std::string(field) + " in " +
                                    std::string(label));
    }
    const Json& value = object.at(field);
    if (!value.is_object()) {
        throw std::invalid_argument("field " + std::string(field) + " must be object in " +
                                    std::string(label));
    }
    return value;
}

const Json& require_array_field(const Json& object, const char* field, std::string_view label) {
    if (!object.is_object() || !object.contains(field)) {
        throw std::invalid_argument("missing field " + std::string(field) + " in " +
                                    std::string(label));
    }
    const Json& value = object.at(field);
    if (!value.is_array()) {
        throw std::invalid_argument("field " + std::string(field) + " must be array in " +
                                    std::string(label));
    }
    return value;
}

int parse_token_id(const Json& value, const char* field, std::string_view label) {
    if (!value.is_number_integer()) {
        throw std::invalid_argument("field " + std::string(field) + " must be integer in " +
                                    std::string(label));
    }
    if (value.is_number_unsigned()) {
        const std::uint64_t id = value.get<std::uint64_t>();
        if (id > static_cast<std::uint64_t>(kMaxTokenId)) {
            throw std::invalid_argument("field " + std::string(field) + " id is out of range in " +
                                        std::string(label));
        }
        return static_cast<int>(id);
    }

    const std::int64_t id = value.get<std::int64_t>();
    if (id < 0) {
        throw std::invalid_argument("field " + std::string(field) + " has negative id in " +
                                    std::string(label));
    }
    if (id > kMaxTokenId) {
        throw std::invalid_argument("field " + std::string(field) + " id is out of range in " +
                                    std::string(label));
    }
    return static_cast<int>(id);
}

std::string require_string_field(const Json& object, const char* field, std::string_view label) {
    if (!object.is_object() || !object.contains(field) || !object.at(field).is_string()) {
        throw std::invalid_argument("field " + std::string(field) + " must be string in " +
                                    std::string(label));
    }
    return object.at(field).get<std::string>();
}

bool require_bool_field(const Json& object, const char* field, std::string_view label) {
    if (!object.is_object() || !object.contains(field) || !object.at(field).is_boolean()) {
        throw std::invalid_argument("field " + std::string(field) + " must be boolean in " +
                                    std::string(label));
    }
    return object.at(field).get<bool>();
}

VocabMetadata load_vocab(const Json& model, std::string_view label) {
    if (!model.contains("type") || !model.at("type").is_string() ||
        model.at("type").get<std::string>() != "BPE") {
        throw std::invalid_argument("field model.type must be BPE in " + std::string(label));
    }
    const Json& vocab = require_object_field(model, "vocab", label);
    if (vocab.empty()) {
        throw std::invalid_argument("field model.vocab must not be empty in " + std::string(label));
    }

    int max_id = -1;
    VocabMetadata metadata;
    for (const auto& item : vocab.items()) {
        const int id = parse_token_id(item.value(), "model.vocab", label);
        if (!metadata.occupied_ids.insert(id).second) {
            throw std::invalid_argument("field model.vocab has duplicate id in " +
                                        std::string(label));
        }
        max_id = std::max(max_id, id);
    }

    metadata.id_to_token.resize(static_cast<std::size_t>(max_id + 1));
    for (const auto& item : vocab.items()) {
        const int id = parse_token_id(item.value(), "model.vocab", label);
        metadata.id_to_token.at(static_cast<std::size_t>(id)) = item.key();
        metadata.token_to_id.emplace(item.key(), id);
    }
    return metadata;
}

AddedToken parse_added_token(const Json& item, std::string_view label) {
    if (!item.is_object()) {
        throw std::invalid_argument("field added_tokens item must be object in " +
                                    std::string(label));
    }
    AddedToken token;
    if (!item.contains("id")) {
        throw std::invalid_argument("missing field added_tokens.id in " + std::string(label));
    }
    token.id          = parse_token_id(item.at("id"), "added_tokens.id", label);
    token.content     = require_string_field(item, "content", label);
    token.single_word = require_bool_field(item, "single_word", label);
    token.lstrip      = require_bool_field(item, "lstrip", label);
    token.rstrip      = require_bool_field(item, "rstrip", label);
    token.normalized  = require_bool_field(item, "normalized", label);
    token.special     = require_bool_field(item, "special", label);
    return token;
}

AddedToken parse_added_token_decoder_entry(int id, const Json& item, std::string_view label) {
    if (!item.is_object()) {
        throw std::invalid_argument("field added_tokens_decoder item must be object in " +
                                    std::string(label));
    }
    AddedToken token;
    token.id          = id;
    token.content     = require_string_field(item, "content", label);
    token.single_word = require_bool_field(item, "single_word", label);
    token.lstrip      = require_bool_field(item, "lstrip", label);
    token.rstrip      = require_bool_field(item, "rstrip", label);
    token.normalized  = require_bool_field(item, "normalized", label);
    token.special     = require_bool_field(item, "special", label);
    return token;
}

void validate_supported_added_token(const AddedToken& token, std::string_view label) {
    if (token.content.empty()) {
        throw std::invalid_argument("added token content must not be empty in " +
                                    std::string(label));
    }
    if (token.single_word || token.lstrip || token.rstrip || token.normalized) {
        throw std::invalid_argument("Tokenizer only supports added tokens with single_word=false, "
                                    "lstrip=false, rstrip=false, and normalized=false in " +
                                    std::string(label));
    }
}

bool same_added_token(const AddedToken& lhs, const AddedToken& rhs) noexcept {
    return lhs.id == rhs.id && lhs.content == rhs.content && lhs.single_word == rhs.single_word &&
           lhs.lstrip == rhs.lstrip && lhs.rstrip == rhs.rstrip &&
           lhs.normalized == rhs.normalized && lhs.special == rhs.special;
}

int parse_added_token_decoder_id(std::string_view key, std::string_view label) {
    std::int64_t parsed     = -1;
    const auto [end, error] = std::from_chars(key.data(), key.data() + key.size(), parsed);
    if (error != std::errc{} || end != key.data() + key.size() || parsed < 0 ||
        parsed > kMaxTokenId || std::to_string(parsed) != key) {
        throw std::invalid_argument("added_tokens_decoder key must be a nonnegative token id in " +
                                    std::string(label));
    }
    return static_cast<int>(parsed);
}

std::vector<AddedToken>
load_added_tokens(const Json& root, std::string_view label, std::vector<std::string>& id_to_token,
                  const std::unordered_set<int>& occupied_vocab_ids,
                  const std::unordered_map<std::string, int>& occupied_vocab_tokens) {
    const Json& added = require_array_field(root, "added_tokens", label);
    std::vector<AddedToken> tokens;
    tokens.reserve(added.size());
    std::unordered_set<int> seen_added_ids;
    std::unordered_map<std::string, int> seen_added_contents;
    for (const Json& item : added) {
        AddedToken token = parse_added_token(item, label);
        validate_supported_added_token(token, label);
        const auto index = static_cast<std::size_t>(token.id);
        if (occupied_vocab_ids.contains(token.id)) {
            throw std::invalid_argument("field added_tokens overlaps existing id in " +
                                        std::string(label));
        }
        if (!seen_added_ids.insert(token.id).second) {
            throw std::invalid_argument("field added_tokens has duplicate id in " +
                                        std::string(label));
        }
        if (occupied_vocab_tokens.contains(token.content) ||
            !seen_added_contents.emplace(token.content, token.id).second) {
            throw std::invalid_argument("field added_tokens has duplicate content mapping in " +
                                        std::string(label));
        }
        if (index >= id_to_token.size()) { id_to_token.resize(index + 1); }
        id_to_token.at(static_cast<std::size_t>(token.id)) = token.content;
        tokens.push_back(std::move(token));
    }
    return tokens;
}

void merge_added_tokens_decoder(const Json& root, std::string_view label,
                                std::vector<std::string>& id_to_token,
                                const std::unordered_set<int>& occupied_vocab_ids,
                                const std::unordered_map<std::string, int>& occupied_vocab_tokens,
                                std::vector<AddedToken>& tokens) {
    // Checkpoints written by newer Hugging Face tokenizers omit added_tokens_decoder from
    // tokenizer_config.json: tokenizer.json then holds the whole added-token table.
    if (!root.is_object() || !root.contains("added_tokens_decoder")) { return; }
    const Json& decoder = require_object_field(root, "added_tokens_decoder", label);
    std::unordered_map<int, std::size_t> token_by_id;
    std::unordered_map<std::string, int> token_by_content;
    std::unordered_set<int> decoder_ids;
    token_by_id.reserve(tokens.size() + decoder.size());
    token_by_content.reserve(tokens.size() + decoder.size());
    for (std::size_t index = 0; index < tokens.size(); ++index) {
        token_by_id.emplace(tokens[index].id, index);
        token_by_content.emplace(tokens[index].content, tokens[index].id);
    }

    for (const auto& item : decoder.items()) {
        const int id = parse_added_token_decoder_id(item.key(), label);
        if (!decoder_ids.insert(id).second) {
            throw std::invalid_argument("added_tokens_decoder has duplicate id mapping in " +
                                        std::string(label));
        }
        AddedToken token = parse_added_token_decoder_entry(id, item.value(), label);
        validate_supported_added_token(token, label);

        const auto existing_id = token_by_id.find(id);
        if (existing_id != token_by_id.end()) {
            if (!same_added_token(tokens.at(existing_id->second), token)) {
                throw std::invalid_argument("conflicting added-token definition for id " +
                                            std::to_string(id) +
                                            " between tokenizer.json and tokenizer_config.json");
            }
            continue;
        }
        if (occupied_vocab_ids.contains(id)) {
            throw std::invalid_argument("added_tokens_decoder overlaps vocabulary id " +
                                        std::to_string(id));
        }
        if (token_by_content.contains(token.content) ||
            occupied_vocab_tokens.contains(token.content)) {
            throw std::invalid_argument("conflicting added-token content mapping for " +
                                        token.content);
        }

        const auto index = static_cast<std::size_t>(id);
        if (index >= id_to_token.size()) { id_to_token.resize(index + 1); }
        if (!id_to_token[index].empty()) {
            throw std::invalid_argument("duplicate tokenizer mapping for id " + std::to_string(id));
        }
        id_to_token[index] = token.content;
        token_by_id.emplace(id, tokens.size());
        token_by_content.emplace(token.content, id);
        tokens.push_back(std::move(token));
    }
    std::sort(tokens.begin(), tokens.end(),
              [](const AddedToken& lhs, const AddedToken& rhs) { return lhs.id < rhs.id; });
}

std::vector<int> load_default_stop_token_ids(std::string_view contents) {
    constexpr std::string_view label = "generation_config.json";
    const Json root                  = read_json_asset(contents, label);
    if (!root.is_object() || !root.contains("eos_token_id")) {
        throw std::invalid_argument("missing field eos_token_id in generation_config.json");
    }

    const Json& eos = root.at("eos_token_id");
    if (eos.is_number_integer()) { return {parse_token_id(eos, "eos_token_id", label)}; }
    if (eos.is_array()) {
        if (eos.empty()) {
            throw std::invalid_argument(
                "field eos_token_id must not be empty in generation_config.json");
        }
        std::vector<int> ids;
        ids.reserve(eos.size());
        for (const Json& item : eos) { ids.push_back(parse_token_id(item, "eos_token_id", label)); }
        return ids;
    }
    throw std::invalid_argument(
        "field eos_token_id must be integer or array in generation_config.json");
}

std::uint64_t merge_pair_key(int left, int right) noexcept {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(left)) << 32U) |
           static_cast<std::uint32_t>(right);
}

BpeMergeTable load_bpe_merge_rules(const Json& model, std::string_view label,
                                   const std::unordered_map<std::string, int>& token_to_id) {
    const Json& merges = require_array_field(model, "merges", label);
    BpeMergeTable rules;
    rules.reset(merges.size());
    // Rank order matters here and is not incidental: linear probing lets the first claimant keep
    // a slot, and a low rank is a merge the encoder performs often, so walking model.merges in
    // order hands the frequent rules their home slot. Filling the table out of an unordered
    // container instead is measurably slower.
    int rank = 0;
    for (const Json& item : merges) {
        std::string left;
        std::string right;
        if (item.is_array() && item.size() == 2 && item[0].is_string() && item[1].is_string()) {
            left  = item[0].get<std::string>();
            right = item[1].get<std::string>();
        } else if (item.is_string()) {
            const std::string pair  = item.get<std::string>();
            const std::size_t space = pair.find(' ');
            if (space == std::string::npos || space == 0 || space + 1 >= pair.size() ||
                pair.find(' ', space + 1) != std::string::npos) {
                throw std::invalid_argument("malformed model.merges entry in " +
                                            std::string(label));
            }
            left  = pair.substr(0, space);
            right = pair.substr(space + 1);
        } else {
            throw std::invalid_argument("field model.merges must contain symbol pairs in " +
                                        std::string(label));
        }
        const auto left_id   = token_to_id.find(left);
        const auto right_id  = token_to_id.find(right);
        const auto result_id = token_to_id.find(left + right);
        if (left_id == token_to_id.end() || right_id == token_to_id.end() ||
            result_id == token_to_id.end()) {
            throw std::invalid_argument("model.merges references a symbol outside model.vocab in " +
                                        std::string(label));
        }
        const bool inserted =
            rules.insert(merge_pair_key(left_id->second, right_id->second),
                         BpeMergeRule{.rank = rank++, .result = result_id->second});
        if (!inserted) { throw std::invalid_argument("duplicate merge pair in model.merges"); }
    }
    return rules;
}

std::unordered_map<std::uint32_t, char> build_byte_level_decoder() {
    std::unordered_map<std::uint32_t, char> decoder;
    std::uint32_t next = 256;
    for (int byte = 0; byte <= std::numeric_limits<unsigned char>::max(); ++byte) {
        const bool visible = (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) ||
                             (byte >= 174 && byte <= 255);
        const std::uint32_t codepoint = visible ? static_cast<std::uint32_t>(byte) : next++;
        decoder.emplace(codepoint, static_cast<char>(static_cast<unsigned char>(byte)));
    }
    return decoder;
}

std::string decode_byte_level_token(std::string_view token, int id) {
    static const std::unordered_map<std::uint32_t, char> byte_decoder = build_byte_level_decoder();
    std::string bytes;
    const std::vector<uni::CodepointSpan> codepoints =
        uni::utf8_codepoints(token, "Tokenizer::decode token id " + std::to_string(id));
    bytes.reserve(codepoints.size());
    for (const uni::CodepointSpan& codepoint : codepoints) {
        const auto byte = byte_decoder.find(static_cast<std::uint32_t>(codepoint.value));
        if (byte == byte_decoder.end()) {
            throw std::invalid_argument("Tokenizer::decode token id " + std::to_string(id) +
                                        " contains a character outside the byte-level alphabet");
        }
        bytes.push_back(byte->second);
    }
    return bytes;
}

std::array<std::string, 256> build_byte_level_encoder() {
    std::array<std::string, 256> encoder;
    std::uint32_t next = 256;
    for (int byte = 0; byte <= std::numeric_limits<unsigned char>::max(); ++byte) {
        const bool visible = (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) ||
                             (byte >= 174 && byte <= 255);
        const std::uint32_t codepoint = visible ? static_cast<std::uint32_t>(byte) : next++;
        encoder[static_cast<unsigned char>(byte)] =
            uni::codepoint_to_utf8(static_cast<std::int32_t>(codepoint));
    }
    return encoder;
}

bool is_newline(std::int32_t codepoint) noexcept { return codepoint == '\r' || codepoint == '\n'; }

bool is_letter_or_mark(std::int32_t codepoint) noexcept {
    return uni::is_letter(codepoint) || uni::is_mark(codepoint);
}

bool is_non_newline_non_letter_non_number(std::int32_t codepoint) noexcept {
    return !is_newline(codepoint) && !uni::is_letter(codepoint) && !uni::is_number(codepoint);
}

bool is_non_space_non_letter_mark_number(std::int32_t codepoint) noexcept {
    return !uni::is_whitespace(codepoint) && !uni::is_letter(codepoint) &&
           !uni::is_mark(codepoint) && !uni::is_number(codepoint);
}

bool ascii_ci_matches(std::string_view text, std::size_t offset, std::string_view suffix) {
    if (offset + suffix.size() > text.size()) { return false; }
    for (std::size_t i = 0; i < suffix.size(); ++i) {
        const unsigned char lhs = static_cast<unsigned char>(text[offset + i]);
        const unsigned char rhs = static_cast<unsigned char>(suffix[i]);
        if (std::tolower(lhs) != std::tolower(rhs)) { return false; }
    }
    return true;
}

uni::CodepointSpan qwen_codepoint_at(std::string_view text, std::size_t offset) {
    return uni::utf8_codepoint_at(text, offset, "Tokenizer::encode input");
}

std::size_t qwen_word_end(std::string_view text, std::size_t begin) {
    const uni::CodepointSpan first = qwen_codepoint_at(text, begin);
    const std::size_t after_first  = begin + first.length;
    const std::int32_t cp          = first.value;

    if (cp == '\'') {
        constexpr std::string_view suffixes[] = {"s", "t", "re", "ve", "m", "ll", "d"};
        for (std::string_view suffix : suffixes) {
            if (ascii_ci_matches(text, after_first, suffix)) { return after_first + suffix.size(); }
        }
    }

    const bool has_next     = after_first < text.size();
    const std::int32_t next = has_next ? qwen_codepoint_at(text, after_first).value : 0;
    if (is_letter_or_mark(cp) ||
        (is_non_newline_non_letter_non_number(cp) && has_next && is_letter_or_mark(next))) {
        std::size_t end = is_letter_or_mark(cp) ? begin : after_first;
        while (end < text.size()) {
            const uni::CodepointSpan value = qwen_codepoint_at(text, end);
            if (!is_letter_or_mark(value.value)) { break; }
            end += value.length;
        }
        return end;
    }

    if (uni::is_number(cp)) { return after_first; }

    if ((cp == ' ' && has_next && is_non_space_non_letter_mark_number(next)) ||
        is_non_space_non_letter_mark_number(cp)) {
        std::size_t end = cp == ' ' ? after_first : begin;
        while (end < text.size()) {
            const uni::CodepointSpan value = qwen_codepoint_at(text, end);
            if (!is_non_space_non_letter_mark_number(value.value)) { break; }
            end += value.length;
        }
        while (end < text.size()) {
            const uni::CodepointSpan value = qwen_codepoint_at(text, end);
            if (!is_newline(value.value)) { break; }
            end += value.length;
        }
        return end;
    }

    if (uni::is_whitespace(cp)) {
        std::size_t end              = begin;
        std::size_t last_begin       = begin;
        std::size_t last_newline_end = std::string_view::npos;
        std::size_t count            = 0;
        while (end < text.size()) {
            const uni::CodepointSpan value = qwen_codepoint_at(text, end);
            if (!uni::is_whitespace(value.value)) { break; }
            last_begin = end;
            end += value.length;
            ++count;
            if (is_newline(value.value)) { last_newline_end = end; }
        }
        if (last_newline_end != std::string_view::npos) { return last_newline_end; }
        if (end == text.size()) { return end; }
        return count >= 2 ? last_begin : end;
    }

    return after_first;
}


// ---- o200k split ---------------------------------------------------------------------------
//
// Hand-written equivalent of kO200kSplitPattern. The regex engine tries alternatives in order and
// backtracks inside an alternative, so each alternative below reproduces the match the engine
// would settle on rather than a loose approximation.

// Unicode White_Space, which is what \s means in the reference regex engine. The shared
// uni::is_whitespace follows utf8proc categories and misses U+0085, a control character.
bool is_regex_space(std::int32_t cp) noexcept {
    return (cp >= 0x09 && cp <= 0x0d) || cp == 0x20 || cp == 0x85 || cp == 0xa0 || cp == 0x1680 ||
           (cp >= 0x2000 && cp <= 0x200a) || cp == 0x2028 || cp == 0x2029 || cp == 0x202f ||
           cp == 0x205f || cp == 0x3000;
}

// [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]
bool in_upper_class(uni::GeneralCategory category) noexcept {
    using C = uni::GeneralCategory;
    return category == C::Lu || category == C::Lt || category == C::Lm || category == C::Lo ||
           category == C::M;
}

// [\p{Ll}\p{Lm}\p{Lo}\p{M}]
bool in_lower_class(uni::GeneralCategory category) noexcept {
    using C = uni::GeneralCategory;
    return category == C::Ll || category == C::Lm || category == C::Lo || category == C::M;
}

bool is_any_letter(uni::GeneralCategory category) noexcept {
    using C = uni::GeneralCategory;
    return category == C::Lu || category == C::Ll || category == C::Lt || category == C::Lm ||
           category == C::Lo;
}

// [^\r\n\p{L}\p{N}]
bool is_word_prefix(std::int32_t cp, uni::GeneralCategory category) noexcept {
    return !is_newline(cp) && !is_any_letter(category) && category != uni::GeneralCategory::N;
}

// Case-insensitive contraction suffix after an apostrophe: 's|'t|'re|'ve|'m|'ll|'d. Returns the
// offset after the first alternative that matches, or `offset` when none does. The reference
// engine folds U+017F (long s) onto s.
std::size_t match_contraction(std::string_view text, std::size_t offset) {
    if (offset >= text.size() || text[offset] != '\'') { return offset; }
    const std::size_t after = offset + 1;
    if (after >= text.size()) { return offset; }
    const auto letter_at = [&](std::size_t at) -> std::int32_t {
        if (at >= text.size()) { return 0; }
        const auto byte = static_cast<unsigned char>(text[at]);
        if (byte < 0x80U) { return std::tolower(byte); }
        return 0;
    };
    const auto fold = [&](std::size_t at, std::size_t& length) -> std::int32_t {
        length = 1;
        if (at >= text.size()) { return 0; }
        if (static_cast<unsigned char>(text[at]) >= 0x80U) {
            const uni::CodepointSpan cp = qwen_codepoint_at(text, at);
            length                      = cp.length;
            return cp.value == 0x17f ? 's' : 0;
        }
        return letter_at(at);
    };
    constexpr std::string_view suffixes[] = {"s", "t", "re", "ve", "m", "ll", "d"};
    for (const std::string_view suffix : suffixes) {
        std::size_t cursor = after;
        bool matched       = true;
        for (const char expected : suffix) {
            std::size_t length = 1;
            if (fold(cursor, length) != expected) {
                matched = false;
                break;
            }
            cursor += length;
        }
        if (matched) { return cursor; }
    }
    return offset;
}

struct O200kCodepoint {
    std::int32_t value = 0;
    std::size_t length = 0;
    uni::GeneralCategory category = uni::GeneralCategory::Other;
};

// Code points assigned after the Unicode tables of the Hugging Face `tokenizers` reference
// implementation (0.22.2) that produced the Muse training and golden token ids. That engine
// classifies them as unassigned, so its split puts them in the symbol class; utf8proc is newer and
// would call them letters, marks or digits. Derived by comparing every code point of planes 0-3
// and the tag block in six contexts against the reference (tools/frontend_goldens); each range
// below is a block of such code points.
constexpr std::pair<std::int32_t, std::int32_t> kReferenceUnassigned[] = {
    {0x88f, 0x88f},     {0xc5c, 0xc5c},     {0xcdc, 0xcdc},     {0x1acf, 0x1add},
    {0x1ae0, 0x1aeb},   {0xa7ce, 0xa7cf},   {0xa7d2, 0xa7d2},   {0xa7d4, 0xa7d4},
    {0xa7f1, 0xa7f1},   {0x10940, 0x10959}, {0x10ec5, 0x10ec7}, {0x10efa, 0x10efb},
    {0x11b60, 0x11b67}, {0x11db0, 0x11ddb}, {0x11de0, 0x11de9}, {0x16ea0, 0x16eb8},
    {0x16ebb, 0x16ed3}, {0x16ff2, 0x16ff6}, {0x187f8, 0x187ff}, {0x18d09, 0x18d1e},
    {0x18d80, 0x18df2}, {0x1e6c0, 0x1e6de}, {0x1e6e0, 0x1e6f5}, {0x1e6fe, 0x1e6ff},
    {0x2b73a, 0x2b73f}, {0x2cea2, 0x2cead}, {0x323b0, 0x33479},
};

uni::GeneralCategory reference_category(std::int32_t cp) noexcept {
    if (cp >= 0x88f) {
        const auto* end   = std::end(kReferenceUnassigned);
        const auto* found = std::upper_bound(
            std::begin(kReferenceUnassigned), end, cp,
            [](std::int32_t value, const std::pair<std::int32_t, std::int32_t>& range) {
                return value < range.first;
            });
        if (found != std::begin(kReferenceUnassigned) && cp <= (found - 1)->second) {
            return uni::GeneralCategory::Other;
        }
    }
    return uni::general_category(cp);
}

O200kCodepoint o200k_at(std::string_view text, std::size_t offset) {
    const uni::CodepointSpan span = qwen_codepoint_at(text, offset);
    return {span.value, span.length, reference_category(span.value)};
}

// [U]*[L]+ with regex backtracking, starting at `begin`; returns npos when it cannot match.
// The upper run is taken greedily and given back one character at a time until a lower-class
// character follows.
std::size_t match_upper_star_lower_plus(std::string_view text, std::size_t begin) {
    std::size_t cursor          = begin;
    std::size_t last_lower_in_run = std::string_view::npos;
    std::size_t last_lower_end    = 0;
    while (cursor < text.size()) {
        const O200kCodepoint cp = o200k_at(text, cursor);
        if (!in_upper_class(cp.category)) { break; }
        if (in_lower_class(cp.category)) {
            last_lower_in_run = cursor;
            last_lower_end    = cursor + cp.length;
        }
        cursor += cp.length;
    }
    // The run ended at `cursor`. If a lower-class character follows, [L]+ starts there.
    std::size_t lower_begin = std::string_view::npos;
    if (cursor < text.size() && in_lower_class(o200k_at(text, cursor).category)) {
        lower_begin = cursor;
    } else if (last_lower_in_run != std::string_view::npos) {
        // Backtracked: the last character of the run that is also lower-class starts [L]+. The
        // characters after it in the run are upper-only, so the lower run is that one character.
        return last_lower_end;
    }
    if (lower_begin == std::string_view::npos) { return std::string_view::npos; }
    std::size_t end = lower_begin;
    while (end < text.size()) {
        const O200kCodepoint cp = o200k_at(text, end);
        if (!in_lower_class(cp.category)) { break; }
        end += cp.length;
    }
    return end;
}

// [U]+[L]* from `begin`; npos when no upper-class character starts there.
std::size_t match_upper_plus_lower_star(std::string_view text, std::size_t begin) {
    std::size_t cursor = begin;
    while (cursor < text.size()) {
        const O200kCodepoint cp = o200k_at(text, cursor);
        if (!in_upper_class(cp.category)) { break; }
        cursor += cp.length;
    }
    if (cursor == begin) { return std::string_view::npos; }
    while (cursor < text.size()) {
        const O200kCodepoint cp = o200k_at(text, cursor);
        if (!in_lower_class(cp.category)) { break; }
        cursor += cp.length;
    }
    return cursor;
}

// One of the two word alternatives: P? core (?i:contraction)?, with the optional prefix tried
// first and dropped when the core cannot match after it.
template <typename Core>
std::size_t match_word(std::string_view text, std::size_t begin, const O200kCodepoint& first,
                       Core core) {
    std::size_t end = std::string_view::npos;
    if (is_word_prefix(first.value, first.category) && begin + first.length < text.size()) {
        end = core(text, begin + first.length);
    }
    if (end == std::string_view::npos) { end = core(text, begin); }
    if (end == std::string_view::npos) { return end; }
    return match_contraction(text, end);
}

std::size_t o200k_word_end(std::string_view text, std::size_t begin) {
    using C                       = uni::GeneralCategory;
    const O200kCodepoint first    = o200k_at(text, begin);
    const std::size_t after_first = begin + first.length;

    if (std::size_t end = match_word(text, begin, first, match_upper_star_lower_plus);
        end != std::string_view::npos) {
        return end;
    }
    if (std::size_t end = match_word(text, begin, first, match_upper_plus_lower_star);
        end != std::string_view::npos) {
        return end;
    }

    // \p{N}{1,3}
    if (first.category == C::N) {
        std::size_t end   = after_first;
        std::size_t count = 1;
        while (count < 3 && end < text.size()) {
            const O200kCodepoint cp = o200k_at(text, end);
            if (cp.category != C::N) { break; }
            end += cp.length;
            ++count;
        }
        return end;
    }

    // ` ?[^\s\p{L}\p{N}]+[\r\n/]*`
    const auto is_symbol = [](const O200kCodepoint& cp) {
        return !is_regex_space(cp.value) && !is_any_letter(cp.category) && cp.category != C::N;
    };
    std::size_t run_begin = std::string_view::npos;
    if (first.value == ' ' && after_first < text.size() &&
        is_symbol(o200k_at(text, after_first))) {
        run_begin = after_first;
    } else if (is_symbol(first)) {
        run_begin = begin;
    }
    if (run_begin != std::string_view::npos) {
        std::size_t end = run_begin;
        while (end < text.size()) {
            const O200kCodepoint cp = o200k_at(text, end);
            if (!is_symbol(cp)) { break; }
            end += cp.length;
        }
        while (end < text.size()) {
            const std::int32_t next = qwen_codepoint_at(text, end).value;
            if (!(is_newline(next) || next == '/')) { break; }
            end += 1;
        }
        return end;
    }

    // Whitespace: \s*[\r\n]+ | \s+(?!\S) | \s+
    std::size_t end              = begin;
    std::size_t last_begin       = begin;
    std::size_t last_newline_end = std::string_view::npos;
    std::size_t count            = 0;
    while (end < text.size()) {
        const uni::CodepointSpan value = qwen_codepoint_at(text, end);
        if (!is_regex_space(value.value)) { break; }
        last_begin = end;
        end += value.length;
        ++count;
        if (is_newline(value.value)) { last_newline_end = end; }
    }
    if (count == 0) { return after_first; }
    if (last_newline_end != std::string_view::npos) { return last_newline_end; }
    if (end == text.size()) { return end; }
    return count >= 2 ? last_begin : end;
}

std::size_t split_word_end(SplitKind kind, std::string_view text, std::size_t begin) {
    return kind == SplitKind::O200k ? o200k_word_end(text, begin) : qwen_word_end(text, begin);
}

bool is_stop_token_id(std::span<const int> stop_token_ids, int id) {
    return std::find(stop_token_ids.begin(), stop_token_ids.end(), id) != stop_token_ids.end();
}

struct BpeNode {
    int symbol               = -1;
    int previous             = -1;
    int next                 = -1;
    std::size_t end          = 0;
    std::uint32_t generation = 0;
    bool live                = true;
};

struct BpeCandidate {
    int rank                       = 0;
    int left                       = -1;
    int right                      = -1;
    int result                     = -1;
    std::uint32_t left_generation  = 0;
    std::uint32_t right_generation = 0;
};

struct BpeWordEnd {
    std::size_t normalized_offset = 0;
    std::size_t token_frontier    = 0;
};

struct LaterBpeCandidate {
    bool operator()(const BpeCandidate& lhs, const BpeCandidate& rhs) const noexcept {
        if (lhs.rank != rhs.rank) { return lhs.rank > rhs.rank; }
        return lhs.left > rhs.left;
    }
};

std::array<int, 256> load_byte_token_ids(const std::unordered_map<std::string, int>& token_to_id) {
    static const std::array<std::string, 256> byte_encoder = build_byte_level_encoder();
    std::array<int, 256> ids;
    ids.fill(-1);
    for (std::size_t byte = 0; byte < ids.size(); ++byte) {
        const auto token = token_to_id.find(byte_encoder[byte]);
        if (token != token_to_id.end()) { ids[byte] = token->second; }
    }
    return ids;
}

// `whole_word_vocab` is non-null exactly when model.ignore_merges is true: a pre-token whose
// byte-level form is itself a vocabulary entry is then emitted as that single token without merging.
bool append_normalized_bpe_ids(std::vector<int>& ids, std::string_view normalized,
                               SplitKind split, const BpeMergeTable& merge_rules,
                               const std::array<int, 256>& byte_token_ids,
                               const std::unordered_map<std::string, int>* whole_word_vocab,
                               std::size_t max_tokens,
                               std::vector<std::size_t>* token_ends = nullptr,
                               std::vector<BpeWordEnd>* word_ends   = nullptr) {
    if (normalized.empty()) { return true; }
    if (ids.size() == max_tokens) { return false; }

    static const std::array<std::string, 256> byte_encoder = build_byte_level_encoder();
    std::string mapped;
    for (std::size_t begin = 0; begin < normalized.size();) {
        const std::size_t end = split_word_end(split, normalized, begin);
        const std::string_view word(normalized.data() + begin, end - begin);
        if (whole_word_vocab != nullptr) {
            mapped.clear();
            for (const char byte : word) { mapped += byte_encoder[static_cast<unsigned char>(byte)]; }
            const auto whole = whole_word_vocab->find(mapped);
            if (whole != whole_word_vocab->end()) {
                ids.push_back(whole->second);
                if (token_ends != nullptr) { token_ends->push_back(end); }
                if (ids.size() == max_tokens) { return false; }
                if (word_ends != nullptr) {
                    word_ends->push_back(
                        BpeWordEnd{.normalized_offset = end, .token_frontier = ids.size()});
                }
                begin = end;
                continue;
            }
        }
        std::vector<BpeNode> nodes(word.size());
        for (std::size_t index = 0; index < word.size(); ++index) {
            const unsigned char byte = static_cast<unsigned char>(word[index]);
            const int symbol         = byte_token_ids[byte];
            if (symbol < 0) {
                throw std::invalid_argument(
                    "Tokenizer::encode produced byte symbol outside vocabulary");
            }
            nodes[index] =
                BpeNode{.symbol   = symbol,
                        .previous = index == 0 ? -1 : static_cast<int>(index - 1),
                        .next     = index + 1 == word.size() ? -1 : static_cast<int>(index + 1),
                        .end      = index + 1};
        }

        std::priority_queue<BpeCandidate, std::vector<BpeCandidate>, LaterBpeCandidate> queue;
        const auto push_candidate = [&](int left) {
            if (left < 0 || !nodes[static_cast<std::size_t>(left)].live) { return; }
            const int right = nodes[static_cast<std::size_t>(left)].next;
            if (right < 0) { return; }
            const BpeMergeEntry* rule =
                merge_rules.find(merge_pair_key(nodes[static_cast<std::size_t>(left)].symbol,
                                                nodes[static_cast<std::size_t>(right)].symbol));
            if (rule == nullptr) { return; }
            queue.push(BpeCandidate{
                .rank             = rule->rank,
                .left             = left,
                .right            = right,
                .result           = rule->result,
                .left_generation  = nodes[static_cast<std::size_t>(left)].generation,
                .right_generation = nodes[static_cast<std::size_t>(right)].generation,
            });
        };
        for (std::size_t index = 0; index + 1 < nodes.size(); ++index) {
            push_candidate(static_cast<int>(index));
        }
        while (!queue.empty()) {
            const BpeCandidate candidate = queue.top();
            queue.pop();
            BpeNode& left  = nodes[static_cast<std::size_t>(candidate.left)];
            BpeNode& right = nodes[static_cast<std::size_t>(candidate.right)];
            if (!left.live || !right.live || left.next != candidate.right ||
                left.generation != candidate.left_generation ||
                right.generation != candidate.right_generation) {
                continue;
            }
            left.symbol = candidate.result;
            left.end    = right.end;
            ++left.generation;
            left.next  = right.next;
            right.live = false;
            ++right.generation;
            if (left.next >= 0) {
                nodes[static_cast<std::size_t>(left.next)].previous = candidate.left;
            }
            push_candidate(left.previous);
            push_candidate(candidate.left);
        }
        for (int node = nodes.empty() ? -1 : 0; node >= 0;
             node     = nodes[static_cast<std::size_t>(node)].next) {
            ids.push_back(nodes[static_cast<std::size_t>(node)].symbol);
            if (token_ends != nullptr) {
                token_ends->push_back(begin + nodes[static_cast<std::size_t>(node)].end);
            }
            if (ids.size() == max_tokens) { return false; }
        }
        if (word_ends != nullptr) {
            word_ends->push_back(
                BpeWordEnd{.normalized_offset = end, .token_frontier = ids.size()});
        }
        begin = end;
    }
    return true;
}

struct IndexedByteBoundary {
    std::size_t offset = 0;
    std::size_t index  = 0;
};

bool append_ordinary_text(BoundaryEncodedText& encoded, std::string_view text,
                          std::size_t text_offset, std::span<const IndexedByteBoundary> boundaries,
                          SplitKind split, const BpeMergeTable& merge_rules,
                          const std::array<int, 256>& byte_token_ids,
                          const std::unordered_map<std::string, int>* whole_word_vocab,
                          std::size_t max_tokens, bool nfc) {
    const std::size_t token_base = encoded.input_ids.size();
    if (text.empty()) {
        for (const IndexedByteBoundary boundary : boundaries) {
            encoded.boundaries[boundary.index] =
                TokenBoundaryResult{.exact_frontier = token_base, .stable_frontier = token_base};
        }
        return true;
    }

    // Without a declared normalizer the bytes pass through unchanged. They are still checked to be
    // valid UTF-8 so that malformed input fails identically whether or not NFC is declared.
    const auto normalize = [nfc](std::string_view piece) {
        if (nfc) { return uni::normalize_nfc(piece); }
        (void)uni::utf8_codepoints(piece, "Tokenizer::encode input");
        return std::string(piece);
    };
    const std::string normalized = normalize(text);
    const bool has_internal_boundary =
        std::any_of(boundaries.begin(), boundaries.end(), [&](IndexedByteBoundary boundary) {
            const std::size_t local = boundary.offset - text_offset;
            return local != 0 && local != text.size();
        });
    std::vector<std::size_t> token_ends;
    std::vector<BpeWordEnd> word_ends;
    if (has_internal_boundary) { token_ends.reserve(normalized.size()); }
    if (!append_normalized_bpe_ids(encoded.input_ids, normalized, split, merge_rules, byte_token_ids,
                                   whole_word_vocab, max_tokens, has_internal_boundary ? &token_ends : nullptr,
                                   has_internal_boundary ? &word_ends : nullptr)) {
        return false;
    }
    const std::size_t token_end = encoded.input_ids.size();
    if (!has_internal_boundary) {
        for (const IndexedByteBoundary boundary : boundaries) {
            const std::size_t frontier = boundary.offset == text_offset ? token_base : token_end;
            encoded.boundaries[boundary.index] =
                TokenBoundaryResult{.exact_frontier = frontier, .stable_frontier = frontier};
        }
        return true;
    }

    std::vector<std::size_t> normalized_boundaries(boundaries.size());
    std::string independently_normalized;
    independently_normalized.reserve(normalized.size());
    std::size_t raw_begin = 0;
    for (std::size_t request = 0; request < boundaries.size(); ++request) {
        const std::size_t raw_end = boundaries[request].offset - text_offset;
        if (raw_end != raw_begin) {
            independently_normalized += normalize(text.substr(raw_begin, raw_end - raw_begin));
            raw_begin = raw_end;
        }
        normalized_boundaries[request] = independently_normalized.size();
    }
    if (raw_begin != text.size()) {
        independently_normalized += normalize(text.substr(raw_begin));
    }

    if (independently_normalized != normalized) {
        // A requested marker splits a canonical-composition sequence. The full token stream stays
        // authoritative; conservatively retain only the preceding added-token/ordinary boundary.
        for (const IndexedByteBoundary boundary : boundaries) {
            const std::size_t local = boundary.offset - text_offset;
            if (local == 0 || local == text.size()) {
                const std::size_t frontier = local == 0 ? token_base : token_end;
                encoded.boundaries[boundary.index] =
                    TokenBoundaryResult{.exact_frontier = frontier, .stable_frontier = frontier};
            } else {
                encoded.boundaries[boundary.index] = TokenBoundaryResult{
                    .exact_frontier = std::nullopt, .stable_frontier = token_base};
            }
        }
        return true;
    }

    std::size_t token_cursor    = 0;
    std::size_t word_cursor     = 0;
    std::size_t stable_frontier = token_base;
    for (std::size_t request = 0; request < boundaries.size(); ++request) {
        const std::size_t normalized_boundary = normalized_boundaries[request];
        while (token_cursor < token_ends.size() &&
               token_ends[token_cursor] <= normalized_boundary) {
            ++token_cursor;
        }
        while (word_cursor < word_ends.size() &&
               word_ends[word_cursor].normalized_offset <= normalized_boundary) {
            stable_frontier = word_ends[word_cursor].token_frontier;
            ++word_cursor;
        }
        const bool exact =
            normalized_boundary == 0 ||
            (token_cursor != 0 && token_ends[token_cursor - 1] == normalized_boundary);
        const std::size_t frontier                    = token_base + token_cursor;
        encoded.boundaries[boundaries[request].index] = TokenBoundaryResult{
            .exact_frontier  = exact ? std::optional<std::size_t>(frontier) : std::nullopt,
            .stable_frontier = stable_frontier};
    }
    return true;
}

} // namespace

Tokenizer::Tokenizer(TokenizerResources resources) {
    if (resources.tokenizer_json.empty() || resources.tokenizer_config_json.empty() ||
        resources.generation_config_json.empty()) {
        throw std::invalid_argument("embedded tokenizer resources are empty");
    }
    constexpr std::string_view tokenizer_label        = "tokenizer.json";
    constexpr std::string_view tokenizer_config_label = "tokenizer_config.json";
    const Json root = read_json_asset(resources.tokenizer_json, tokenizer_label);
    const Json tokenizer_config =
        read_json_asset(resources.tokenizer_config_json, tokenizer_config_label);
    const Json& model = require_object_field(root, "model", tokenizer_label);
    const PipelineInfo pipeline = validate_pipeline(root, model);
    normalize_nfc_              = pipeline.declares_nfc;
    split_kind_                 = pipeline.split;
    post_processor_tokens_      = pipeline.post_processor;
    ignore_merges_ = read_ignore_merges(model);

    VocabMetadata vocab_metadata = load_vocab(model, tokenizer_label);
    decoded_token_bytes_         = std::move(vocab_metadata.id_to_token);
    vocab_token_to_id_           = std::move(vocab_metadata.token_to_id);
    valid_token_ids_.resize(decoded_token_bytes_.size());
    for (const int id : vocab_metadata.occupied_ids) {
        valid_token_ids_.at(static_cast<std::size_t>(id)) = true;
    }
    added_tokens_ = load_added_tokens(root, tokenizer_label, decoded_token_bytes_,
                                      vocab_metadata.occupied_ids, vocab_token_to_id_);
    merge_added_tokens_decoder(tokenizer_config, tokenizer_config_label, decoded_token_bytes_,
                               vocab_metadata.occupied_ids, vocab_token_to_id_, added_tokens_);
    for (std::size_t index = 0; index < added_tokens_.size(); ++index) {
        const std::string& content = added_tokens_[index].content;
        if (!content.empty()) {
            added_token_candidates_[static_cast<unsigned char>(content.front())].push_back(index);
        }
    }
    if (valid_token_ids_.size() < decoded_token_bytes_.size()) {
        valid_token_ids_.resize(decoded_token_bytes_.size());
    }
    std::vector<bool> added_token_ids(decoded_token_bytes_.size());
    special_token_ids_.resize(decoded_token_bytes_.size());
    for (const AddedToken& token : added_tokens_) {
        const auto index             = static_cast<std::size_t>(token.id);
        valid_token_ids_.at(index)   = true;
        added_token_ids.at(index)    = true;
        special_token_ids_.at(index) = token.special;
    }
    for (std::size_t index = 0; index < decoded_token_bytes_.size(); ++index) {
        if (valid_token_ids_[index] && !added_token_ids[index]) {
            decoded_token_bytes_[index] =
                decode_byte_level_token(decoded_token_bytes_[index], static_cast<int>(index));
        }
    }
    bpe_merge_rules_        = load_bpe_merge_rules(model, tokenizer_label, vocab_token_to_id_);
    byte_token_ids_         = load_byte_token_ids(vocab_token_to_id_);
    default_stop_token_ids_ = load_default_stop_token_ids(resources.generation_config_json);
}

std::vector<int> Tokenizer::encode(std::string_view text, EncodeOptions options) const {
    const bool add_special_tokens = std::exchange(options.add_special_tokens, false);
    BoundaryEncodedText encoded   = encode_with_boundaries(text, {}, options);
    if (!add_special_tokens || (post_processor_tokens_.prefix.empty() &&
                                post_processor_tokens_.suffix.empty())) {
        return std::move(encoded.input_ids);
    }
    std::vector<int> ids;
    ids.reserve(encoded.input_ids.size() + post_processor_tokens_.prefix.size() +
                post_processor_tokens_.suffix.size());
    ids.insert(ids.end(), post_processor_tokens_.prefix.begin(), post_processor_tokens_.prefix.end());
    ids.insert(ids.end(), encoded.input_ids.begin(), encoded.input_ids.end());
    ids.insert(ids.end(), post_processor_tokens_.suffix.begin(), post_processor_tokens_.suffix.end());
    return ids;
}

BoundaryEncodedText Tokenizer::encode_with_boundaries(
    std::string_view text, std::span<const std::size_t> byte_boundaries, EncodeOptions options,
    std::span<const text::ByteSpan> literal_spans) const {
    if (options.add_special_tokens) {
        throw std::invalid_argument(
            "Tokenizer::encode_with_boundaries does not apply the post-processor");
    }
    std::size_t previous_end = 0;
    for (const auto span : literal_spans) {
        if (span.begin < previous_end || span.begin >= span.end || span.end > text.size())
            throw std::invalid_argument(
                "Tokenizer literal spans must be ordered disjoint input ranges");
        previous_end = span.end;
    }
    BoundaryEncodedText encoded;
    encoded.boundaries.resize(byte_boundaries.size());
    std::vector<IndexedByteBoundary> boundaries;
    boundaries.reserve(byte_boundaries.size());
    for (std::size_t index = 0; index < byte_boundaries.size(); ++index) {
        if (byte_boundaries[index] > text.size()) {
            throw std::out_of_range("Tokenizer byte boundary exceeds input text");
        }
        boundaries.push_back(IndexedByteBoundary{.offset = byte_boundaries[index], .index = index});
    }
    std::stable_sort(
        boundaries.begin(), boundaries.end(),
        [](IndexedByteBoundary lhs, IndexedByteBoundary rhs) { return lhs.offset < rhs.offset; });
    if (options.max_tokens == 0) { return encoded; }

    std::size_t boundary_cursor     = 0;
    const auto boundary_end_through = [&](std::size_t offset) {
        std::size_t end = boundary_cursor;
        while (end < boundaries.size() && boundaries[end].offset <= offset) { ++end; }
        return end;
    };
    const auto append_ordinary = [&](std::size_t begin, std::size_t end) {
        const std::size_t request_end = boundary_end_through(end);
        const bool complete =
            append_ordinary_text(encoded, text.substr(begin, end - begin), begin,
                                 std::span<const IndexedByteBoundary>(boundaries)
                                     .subspan(boundary_cursor, request_end - boundary_cursor),
                                 split_kind_, bpe_merge_rules_, byte_token_ids_,
                                 ignore_merges_ ? &vocab_token_to_id_ : nullptr, options.max_tokens,
                                 normalize_nfc_);
        boundary_cursor = request_end;
        return complete;
    };

    if (!options.parse_added_tokens) {
        (void)append_ordinary(0, text.size());
        return encoded;
    }

    std::size_t ordinary_begin = 0;
    std::size_t pos            = 0;
    while (pos < text.size()) {
        const AddedToken* match_token = nullptr;
        const auto& candidates = added_token_candidates_[static_cast<unsigned char>(text[pos])];
        for (const std::size_t index : candidates) {
            const AddedToken& token = added_tokens_[index];
            if (token.content.size() <= text.size() - pos &&
                text.compare(pos, token.content.size(), token.content) == 0 &&
                !text::overlaps(literal_spans, pos, pos + token.content.size())) {
                match_token = &token;
                break;
            }
        }

        if (match_token == nullptr) {
            ++pos;
            continue;
        }

        if (!append_ordinary(ordinary_begin, pos)) { return encoded; }

        const std::size_t token_end       = pos + match_token->content.size();
        const std::size_t stable_frontier = encoded.input_ids.size();
        while (boundary_cursor < boundaries.size() &&
               boundaries[boundary_cursor].offset < token_end) {
            encoded.boundaries[boundaries[boundary_cursor].index] = TokenBoundaryResult{
                .exact_frontier = std::nullopt, .stable_frontier = stable_frontier};
            ++boundary_cursor;
        }
        encoded.input_ids.push_back(match_token->id);
        if (encoded.input_ids.size() == options.max_tokens) { return encoded; }
        while (boundary_cursor < boundaries.size() &&
               boundaries[boundary_cursor].offset == token_end) {
            encoded.boundaries[boundaries[boundary_cursor].index] =
                TokenBoundaryResult{.exact_frontier  = encoded.input_ids.size(),
                                    .stable_frontier = encoded.input_ids.size()};
            ++boundary_cursor;
        }
        pos            = token_end;
        ordinary_begin = pos;
    }
    (void)append_ordinary(ordinary_begin, text.size());
    return encoded;
}

std::string Tokenizer::decode(std::span<const int> ids, DecodeOptions options) const {
    std::string text;
    const std::size_t terminal_stop_index =
        (!ids.empty() && is_stop_token_id(options.stop_token_ids, ids.back())) ? ids.size() - 1
                                                                               : ids.size();

    for (std::size_t i = 0; i < ids.size(); ++i) {
        const int id = ids[i];
        if (i == terminal_stop_index) { continue; }
        text += decode_token_bytes(id, options.skip_special_tokens);
    }
    (void)uni::utf8_codepoints(text, "Tokenizer::decode reconstructed output");
    return text;
}

DecodedTokenView Tokenizer::decoded_token(int id) const {
    if (id < 0) {
        throw std::invalid_argument("Tokenizer::decode received negative token id " +
                                    std::to_string(id));
    }
    const auto index = static_cast<std::size_t>(id);
    if (index >= decoded_token_bytes_.size() || index >= valid_token_ids_.size() ||
        !valid_token_ids_.at(index)) {
        throw std::out_of_range("Tokenizer::decode token id " + std::to_string(id) +
                                " is outside loaded vocabulary");
    }
    return DecodedTokenView{.bytes   = decoded_token_bytes_[index],
                            .special = special_token_ids_[index]};
}

std::string_view Tokenizer::decode_token_bytes(int id, bool skip_special_tokens) const {
    const DecodedTokenView token = decoded_token(id);
    return skip_special_tokens && token.special ? std::string_view{} : token.bytes;
}

std::optional<int> Tokenizer::added_token_id(std::string_view content) const noexcept {
    if (content.empty()) { return std::nullopt; }
    const auto& candidates = added_token_candidates_[static_cast<unsigned char>(content.front())];
    for (const std::size_t index : candidates) {
        if (added_tokens_[index].content == content) { return added_tokens_[index].id; }
    }
    return std::nullopt;
}

bool Tokenizer::is_special_token(int id) const noexcept {
    return id >= 0 && static_cast<std::size_t>(id) < special_token_ids_.size() &&
           special_token_ids_[static_cast<std::size_t>(id)];
}

bool Tokenizer::is_valid_token(int id) const noexcept {
    return id >= 0 && static_cast<std::size_t>(id) < valid_token_ids_.size() &&
           valid_token_ids_[static_cast<std::size_t>(id)];
}

bool Tokenizer::has_exact_token_domain(std::size_t size) const noexcept {
    return valid_token_ids_.size() == size &&
           std::find(valid_token_ids_.begin(), valid_token_ids_.end(), false) ==
               valid_token_ids_.end();
}

} // namespace ninfer::models::qwen3_5::frontend
