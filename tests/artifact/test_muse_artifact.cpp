// Artifact-contract test of a converted Muse Glimmer INT4 artifact against its source shards.
//
//   ninfer_muse_artifact_test <artifact.ninfer> <checkpoint-dir> [tokenizer-vocab-check]
//
// For every bound logical parameter this opens the artifact through Reader/Binder, resolves its
// WeightView from the Binding, and compares the stored bytes with an independent decode of the
// source safetensors shards (own header parser, own FP16/BF16 word handling): names, shapes,
// stored formats, code planes, group words, zero padding between planes, BF16 norm words,
// row-sub-range native Weights and the Use permissions. Without arguments (or with the
// NINFER_MUSE_ARTIFACT / NINFER_MUSE_SOURCE environment variables unset) it skips (exit 77).

#include "artifact/binder.h"
#include "artifact/formats.h"
#include "artifact/reader.h"
#include "core/weight_view.h"
#include "models/muse_glimmer/binding.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace ninfer;
using Json = nlohmann::json;

namespace {

int failures = 0;

void require(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::cout << "FAIL " << what << "\n";
    }
}

// ---- independent safetensors reader ----
struct SourceTensor {
    fs::path file;
    std::string dtype;
    std::vector<std::uint64_t> shape;
    std::uint64_t offset = 0; // absolute file offset
    std::uint64_t bytes  = 0;
};

class Source {
public:
    explicit Source(const fs::path& root, const std::string& prefix) : root_(root) {
        std::ifstream index(root / (prefix + "model.safetensors.index.json"));
        if (!index) { throw std::runtime_error("missing source index"); }
        const auto map = Json::parse(index).at("weight_map");
        for (auto it = map.begin(); it != map.end(); ++it) { file_[it.key()] = it.value(); }
    }

    SourceTensor describe(const std::string& name) {
        const auto file = file_.at(name);
        auto found      = headers_.find(file);
        if (found == headers_.end()) {
            std::ifstream in(root_ / file, std::ios::binary);
            std::uint8_t len[8];
            in.read(reinterpret_cast<char*>(len), 8);
            std::uint64_t n = 0;
            for (int i = 7; i >= 0; --i) { n = n << 8 | len[i]; }
            std::string text(n, '\0');
            in.read(text.data(), static_cast<std::streamsize>(n));
            found = headers_.emplace(file, std::make_pair(Json::parse(text), 8 + n)).first;
        }
        const auto& [header, base] = found->second;
        const auto& entry          = header.at(name);
        SourceTensor t;
        t.file  = root_ / file;
        t.dtype = entry.at("dtype");
        for (const auto& d : entry.at("shape")) { t.shape.push_back(d); }
        t.offset = base + entry.at("data_offsets").at(0).get<std::uint64_t>();
        t.bytes  = entry.at("data_offsets").at(1).get<std::uint64_t>() -
                  entry.at("data_offsets").at(0).get<std::uint64_t>();
        return t;
    }

    std::vector<std::uint8_t> read(const SourceTensor& t) {
        std::vector<std::uint8_t> out(t.bytes);
        std::ifstream in(t.file, std::ios::binary);
        in.seekg(static_cast<std::streamoff>(t.offset));
        in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(t.bytes));
        if (!in) { throw std::runtime_error("short source read"); }
        return out;
    }

private:
    fs::path root_;
    std::map<std::string, std::string> file_;
    std::map<std::string, std::pair<Json, std::uint64_t>> headers_;
};

std::string module_of(const std::string& name) {
    static const std::map<std::string, std::string> roles = {
        {"attention/query", "self_attn.q_proj"}, {"attention/key", "self_attn.k_proj"},
        {"attention/value", "self_attn.v_proj"}, {"attention/gate", "self_attn.gate_proj"},
        {"attention/output", "self_attn.o_proj"}, {"mlp/gate", "mlp.gate_proj"},
        {"mlp/up", "mlp.up_proj"}, {"mlp/down", "mlp.down_proj"}};
    if (name == "text/token_embedding") { return "model.language_model.embed_tokens"; }
    if (name == "text/output_head") { return "lm_head"; }
    const auto after = name.substr(std::string("text/layers/").size());
    const auto slash = after.find('/');
    return "model.language_model.layers." + after.substr(0, slash) + "." +
           roles.at(after.substr(slash + 1));
}

std::string norm_source(const std::string& name) {
    static const std::map<std::string, std::string> roles = {
        {"input_norm", "input_layernorm"},
        {"post_attention_norm", "post_attention_layernorm"},
        {"pre_feedforward_norm", "pre_feedforward_layernorm"},
        {"post_feedforward_norm", "post_feedforward_layernorm"}};
    if (name == "text/final_norm") { return "model.language_model.norm.weight"; }
    const auto after = name.substr(std::string("text/layers/").size());
    const auto slash = after.find('/');
    return "model.language_model.layers." + after.substr(0, slash) + "." +
           roles.at(after.substr(slash + 1)) + ".weight";
}

struct ParentCache {
    artifact::ObjectHandle handle{};
    std::vector<std::byte> bytes;
    WeightGeometry geometry;
};

} // namespace

int main(int argc, char** argv) {
    std::string artifact_path = argc > 1 ? argv[1] : (std::getenv("NINFER_MUSE_ARTIFACT")
                                                          ? std::getenv("NINFER_MUSE_ARTIFACT")
                                                          : "");
    std::string source_path   = argc > 2 ? argv[2] : (std::getenv("NINFER_MUSE_SOURCE")
                                                          ? std::getenv("NINFER_MUSE_SOURCE")
                                                          : "");
    if (artifact_path.empty() || source_path.empty()) {
        std::cout << "SKIP: pass <artifact.ninfer> <checkpoint-dir>\n";
        return 77;
    }
    try {
        artifact::Reader reader(artifact_path);
        artifact::Binder binder(reader);
        const auto& config = reader.directory().component("text").config;
        const auto dims    = models::muse_glimmer::parse_dims(config);
        const auto text    = models::muse_glimmer::bind_text(binder, dims);
        Source source(source_path, "Muse-Glimmer-1.5-30B-INT4__");

        std::size_t fq4_count = 0, norm_count = 0;
        ParentCache cache;
        bool cached = false;
        models::muse_glimmer::for_each_parameter(text, [&](const models::muse_glimmer::Parameter& p) {
            const auto& ref = p.reference;
            require(ref.binding.parts.size() == 1, ref.name + ": one part expected");
            const auto& part = ref.binding.parts.at(0);
            const auto& obj  = reader.directory().tensor(part.object);
            const auto format = artifact::parse_format(obj.format);
            const std::uint64_t elements = ref.shape.size() == 2 ? ref.shape[0] * ref.shape[1] : ref.shape[0];
            require(part.end - part.begin == elements, ref.name + ": part covers the logical elements");

            if (format == QType::BF16) {
                // Norm: contiguous BF16 words equal to the source tensor.
                const auto src = source.describe(norm_source(ref.name));
                require(src.dtype == "BF16" && src.shape == ref.shape, ref.name + ": source dtype/shape");
                const auto parent_bytes = reader.read_object(part.object);
                const std::vector<std::byte> bytes(parent_bytes.begin() + part.begin * 2,
                                                   parent_bytes.begin() + part.end * 2);
                const auto expected = source.read(src);
                require(bytes.size() == expected.size() &&
                            std::memcmp(bytes.data(), expected.data(), bytes.size()) == 0,
                        ref.name + ": BF16 words differ from the source");
                ++norm_count;
                return;
            }
            require(format == QType::FQ4_G256_FP16 && obj.layout == "fq4_row_k256_v1",
                    ref.name + ": stored as fq4_g256_fp16/fq4_row_k256_v1");
            if (!cached || !(cache.handle == part.object)) {
                cache.handle   = part.object;
                cache.bytes    = reader.read_object(part.object);
                cache.geometry = reader.geometry(part.object);
                cached         = true;
            }
            const auto& g = cache.geometry;
            const std::uint64_t n = ref.shape[0], k = ref.shape[1];
            require(g.shape.size() == 2 && g.shape[1] == k && part.begin % k == 0,
                    ref.name + ": parent K and row-aligned part");
            const std::uint64_t row0 = part.begin / k;
            require(row0 + n <= g.shape[0], ref.name + ": rows inside the parent");
            require(g.group_size == 256 && g.code_bytes_per_row == k / 2 &&
                        g.scale_bytes_per_row == k / 256 * 4 && g.scale_offset % 256 == 0 &&
                        g.scale_offset >= g.code_bytes,
                    ref.name + ": plane geometry");
            // Zero padding between the planes.
            bool pad_zero = true;
            for (std::uint64_t i = g.code_bytes; i < g.scale_offset; ++i) {
                pad_zero &= cache.bytes[i] == std::byte{0};
            }
            require(pad_zero, ref.name + ": padding between planes is zero");

            const auto module = module_of(ref.name);
            const auto packed = source.describe(module + ".weight_packed");
            const auto scale  = source.describe(module + ".weight_scale");
            const auto offset = source.describe(module + ".weight_offset");
            require(packed.dtype == "U8" && scale.dtype == "F16" && offset.dtype == "F16" &&
                        packed.shape == std::vector<std::uint64_t>{n, k / 2} &&
                        scale.shape == std::vector<std::uint64_t>{n, k / 256} &&
                        offset.shape == scale.shape,
                    ref.name + ": source dtypes/shapes");
            const auto codes = source.read(packed);
            const auto sw    = source.read(scale);
            const auto ow    = source.read(offset);
            require(std::memcmp(cache.bytes.data() + row0 * (k / 2), codes.data(), codes.size()) == 0,
                    ref.name + ": code plane equals weight_packed");
            bool words_ok = true;
            const std::uint64_t groups = k / 256;
            for (std::uint64_t r = 0; r < n && words_ok; ++r) {
                for (std::uint64_t gr = 0; gr < groups; ++gr) {
                    const std::size_t s = (r * groups + gr) * 2;
                    const std::uint32_t expected =
                        (std::uint32_t(sw[s]) | std::uint32_t(sw[s + 1]) << 8) |
                        ((std::uint32_t(ow[s]) | std::uint32_t(ow[s + 1]) << 8) << 16);
                    std::uint32_t stored;
                    std::memcpy(&stored,
                                cache.bytes.data() + g.scale_offset + ((row0 + r) * groups + gr) * 4, 4);
                    if (stored != expected) {
                        words_ok = false;
                        break;
                    }
                }
            }
            require(words_ok, ref.name + ": group words equal scale | offset << 16");

            // The native Weight of the bound region: planes of the selected rows.
            const WeightParent parent{g, cache.bytes.data()};
            const WeightView view{{n, k}, {{&parent, part.begin, part.end}}};
            const Weight w = native_weight(view);
            require(w.qtype == QType::FQ4_G256_FP16 && w.layout == QuantLayout::Fq4RowK256 &&
                        w.n == static_cast<int>(n) && w.k == static_cast<int>(k) && w.group == 256 &&
                        w.qdata == cache.bytes.data() + row0 * (k / 2) &&
                        w.scales == cache.bytes.data() + g.scale_offset + row0 * (k / 256 * 4),
                    ref.name + ": native Weight planes");
            // Uses.
            require(p.uses.size() == (ref.name == "text/token_embedding" ? 0u : 1u),
                    ref.name + ": Use count");
            for (const auto& [input, policy] : p.uses) {
                require(policy == artifact::ActivationPolicy::AllowA8 ||
                            policy == artifact::ActivationPolicy::AllowA4,
                        ref.name + "@" + input + ": Use allows A8");
            }
            ++fq4_count;
        });
        const auto expected_fq4 = 2 + dims.layers * 8;
        const auto expected_norm = 1 + dims.layers * 4;
        require(fq4_count == expected_fq4 && norm_count == expected_norm,
                "all text parameters were checked (fq4 " + std::to_string(fq4_count) + ", bf16 " +
                    std::to_string(norm_count) + ")");
        // A16Only is rejected by bind-time validation: exercised by the Python recipe test; here
        // the stored Uses already passed bind_text.
        std::cout << (failures ? "FAIL" : "OK") << " muse artifact: " << fq4_count
                  << " fq4 parameters, " << norm_count << " norms, layers=" << dims.layers << "\n";
    } catch (const std::exception& error) {
        std::cout << "FAIL exception: " << error.what() << "\n";
        return 1;
    }
    return failures ? 1 : 0;
}
