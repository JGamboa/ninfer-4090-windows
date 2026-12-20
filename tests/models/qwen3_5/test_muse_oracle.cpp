// Muse Glimmer end-to-end qualification against the independent PyTorch oracle (E:/LLM/muse-oracle).
//
// Usage: ninfer_muse_oracle_test <artifact.ninfer> <oracle ref dir> [bf16|int4] [mode w|q]
// Skips (77) without arguments. The prompt token ids and every reference tensor come from the
// oracle's safetensors dumps; the model runs through the public Engine and the real Program, and
// the execution's probe hook (execution/muse_probe.h) exposes the activations the oracle dumps:
// embedding_out, L0.output, L3.output, final_norm_out and the last-position softcapped logits.
//
// Pass criteria (docs/maintainer/muse-glimmer-model.md): the oracle's `q` mode replicates the
// INT8 activation quantization and INT4 KV; the comparison is relative RMS per tensor plus
// top-1/top-5 agreement of the last-position logits.
#include "ninfer/engine.h"
#include "models/qwen3_5/execution/muse_probe.h"

#include <nlohmann/json.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <iostream>
#include <map>
#include <numeric>
#include <string>
#include <vector>

namespace {

namespace ex = ninfer::models::qwen3_5::execution;

struct HostTensor {
    std::vector<std::int64_t> shape;
    std::string dtype;
    std::vector<float> values;
};

float bf16_to_float(std::uint16_t bits) {
    const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

float f16_to_float(std::uint16_t h) {
    const std::uint32_t sign = (h >> 15) & 1U, exp = (h >> 10) & 31U, man = h & 1023U;
    float v;
    if (exp == 0) v = std::ldexp(static_cast<float>(man), -24);
    else if (exp == 31) v = man ? NAN : INFINITY;
    else v = std::ldexp(static_cast<float>(man | 1024U), static_cast<int>(exp) - 25);
    return sign ? -v : v;
}

std::map<std::string, HostTensor> load_safetensors(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::uint64_t header_size = 0;
    in.read(reinterpret_cast<char*>(&header_size), 8);
    std::string header(header_size, '\0');
    in.read(header.data(), static_cast<std::streamsize>(header_size));
    const auto json = nlohmann::json::parse(header);
    std::map<std::string, HostTensor> out;
    for (auto it = json.begin(); it != json.end(); ++it) {
        if (it.key() == "__metadata__") continue;
        HostTensor t;
        t.dtype = it.value().at("dtype").get<std::string>();
        for (const auto& d : it.value().at("shape")) t.shape.push_back(d.get<std::int64_t>());
        const auto begin = it.value().at("data_offsets")[0].get<std::uint64_t>();
        const auto end   = it.value().at("data_offsets")[1].get<std::uint64_t>();
        std::vector<char> raw(end - begin);
        in.seekg(static_cast<std::streamoff>(8 + header_size + begin));
        in.read(raw.data(), static_cast<std::streamsize>(raw.size()));
        const auto* p = raw.data();
        if (t.dtype == "BF16") {
            for (std::size_t i = 0; i < raw.size() / 2; ++i) {
                std::uint16_t b;
                std::memcpy(&b, p + 2 * i, 2);
                t.values.push_back(bf16_to_float(b));
            }
        } else if (t.dtype == "F16") {
            for (std::size_t i = 0; i < raw.size() / 2; ++i) {
                std::uint16_t b;
                std::memcpy(&b, p + 2 * i, 2);
                t.values.push_back(f16_to_float(b));
            }
        } else if (t.dtype == "F32") {
            t.values.resize(raw.size() / 4);
            std::memcpy(t.values.data(), p, raw.size());
        } else if (t.dtype == "I32") {
            for (std::size_t i = 0; i < raw.size() / 4; ++i) {
                std::int32_t v;
                std::memcpy(&v, p + 4 * i, 4);
                t.values.push_back(static_cast<float>(v));
            }
        }
        out.emplace(it.key(), std::move(t));
    }
    return out;
}

// Captured activations, assembled over prefill chunks into [T, width].
struct Capture {
    std::map<std::string, std::vector<float>> tensors;
    std::map<std::string, std::int64_t> width;
    std::int64_t total_tokens = 0;
    std::vector<float> logits;

    static void observe(void* user, const char* name, int layer, std::int64_t first_position,
                        const ninfer::Tensor& value, cudaStream_t stream) {
        auto& self = *static_cast<Capture*>(user);
        const std::string n(name);
        std::string key = n;
        if (n == "layer") {
            if (layer != 0 && layer != 3) return;
            key = "L" + std::to_string(layer) + ".output";
        } else if (n == "embedding") {
            key = "embedding_out";
        } else if (n == "final_norm") {
            key = "final_norm_out";
        }
        cudaStreamSynchronize(stream);
        if (!value.is_contiguous()) throw std::runtime_error("probe tensor not contiguous");
        if (n == "logits") {
            self.logits.assign(static_cast<std::size_t>(value.numel()), 0.0F);
            if (value.dtype == ninfer::DType::FP32) {
                cudaMemcpy(self.logits.data(), value.data, value.bytes(), cudaMemcpyDeviceToHost);
            } else {
                std::vector<std::uint16_t> raw(self.logits.size());
                cudaMemcpy(raw.data(), value.data, value.bytes(), cudaMemcpyDeviceToHost);
                for (std::size_t i = 0; i < raw.size(); ++i) self.logits[i] = bf16_to_float(raw[i]);
            }
            return;
        }
        std::vector<std::uint16_t> host(static_cast<std::size_t>(value.numel()));
        cudaMemcpy(host.data(), value.data, value.bytes(), cudaMemcpyDeviceToHost);
        const std::int64_t w = value.ne[0], cols = value.ne[1];
        self.width[key]      = w;
        auto& dst            = self.tensors[key];
        if (first_position < 0) return;
        const std::size_t need = static_cast<std::size_t>((first_position + cols) * w);
        if (dst.size() < need) dst.resize(need, 0.0F);
        for (std::int64_t i = 0; i < w * cols; ++i) {
            dst[static_cast<std::size_t>(first_position * w + i)] =
                bf16_to_float(host[static_cast<std::size_t>(i)]);
        }
    }
};

struct Diff {
    double rel_rms = 0;
    double max_abs = 0;
};

Diff compare(const std::vector<float>& got, const std::vector<float>& ref) {
    double se = 0, sr = 0, mx = 0;
    const std::size_t n = std::min(got.size(), ref.size());
    for (std::size_t i = 0; i < n; ++i) {
        const double d = double(got[i]) - double(ref[i]);
        se += d * d;
        sr += double(ref[i]) * double(ref[i]);
        mx = std::max(mx, std::abs(d));
    }
    return {std::sqrt(se / std::max(sr, 1e-30)), mx};
}

// Ring-wrap and chunk-boundary consistency: the same long text prefilled with different chunk
// sizes (ring capacities round_up(2048 + chunk - 1, 128)) must give the same last-position logits
// up to numerical noise, with and without wrapping the 2048-token sliding rings.
int run_chunk_consistency(const std::string& artifact, const std::string& text_file) {
    try {
        std::ifstream in(text_file, std::ios::binary);
        const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        std::vector<float> reference;
        int failures = 0;
        for (std::uint32_t chunk : {1024U, 512U, 256U}) {
            ninfer::EngineOptions options;
            options.artifact_path = artifact;
            options.max_context   = 16384;
            options.kv_capacity   = ninfer::KvCapacityPolicy::explicit_capacity(16384);
            options.kv_cache      = ninfer::KvCacheStorage::Int4Group32;
            options.prefill_chunk = chunk;
            ninfer::Engine engine(options);
            auto ids = engine.tokenize_text(text);
            ids.insert(ids.begin(), 200000);
            if (ids.size() > 9000) ids.resize(9000);
            Capture capture;
            ex::set_muse_probe({&Capture::observe, &capture});
            auto prepared = engine.prepare_tokens(ids, false);
            ninfer::RequestOptions request;
            request.execution.requested_output_tokens = 1;
            request.execution.sampling.temperature    = 0.0F;
            request.execution.allow_prefix_reuse      = false;
            (void)engine.generate(std::move(prepared), request);
            ex::set_muse_probe({});
            if (reference.empty()) {
                reference = capture.logits;
                std::printf("chunk %u: %zu tokens, reference logits captured\n", chunk, ids.size());
                continue;
            }
            const auto d = compare(capture.logits, reference);
            std::printf("chunk %u vs 1024 (%zu tokens): logits rel_rms %.5f max_abs %.4f\n", chunk,
                        ids.size(), d.rel_rms, d.max_abs);
            if (d.rel_rms > 0.05) ++failures;
        }
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        ex::set_muse_probe({});
        return 2;
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cout << "SKIP: usage: ninfer_muse_oracle_test <artifact> <oracle ref dir> [bf16|int4] "
                     "[w|q]\n";
        return 77;
    }
    const std::string artifact = argv[1], ref_dir = argv[2];
    if (ref_dir.rfind("chunks:", 0) == 0) { return run_chunk_consistency(artifact, ref_dir.substr(7)); }
    const std::string kv   = argc > 3 ? argv[3] : "int4";
    const std::string mode = argc > 4 ? argv[4] : "q";
    try {
        ninfer::EngineOptions options;
        options.artifact_path = artifact;
        options.max_context   = 4096;
        options.kv_capacity   = ninfer::KvCapacityPolicy::explicit_capacity(4096);
        options.kv_cache = kv == "bf16" ? ninfer::KvCacheStorage::BFloat16
                                         : ninfer::KvCacheStorage::Int4Group32;
        ninfer::Engine engine(options);

        int failures = 0;
        for (const char* prompt : {"p24", "plong"}) {
            const auto ref = load_safetensors(ref_dir + "/" + prompt + "_" + mode + ".safetensors");
            std::vector<ninfer::TokenId> ids;
            for (float v : ref.at("input_ids").values) ids.push_back(static_cast<int>(v));

            Capture capture;
            ex::set_muse_probe({&Capture::observe, &capture});
            auto prepared = engine.prepare_tokens(ids, false);
            ninfer::RequestOptions request;
            request.execution.requested_output_tokens = 1;
            request.execution.sampling.temperature    = 0.0F;
            request.execution.allow_prefix_reuse      = false;
            const auto result = engine.generate(std::move(prepared), request);
            ex::set_muse_probe({});

            std::printf("== %s (%zu tokens, kv=%s, oracle mode=%s)\n", prompt, ids.size(),
                        kv.c_str(), mode.c_str());
            for (const char* key : {"embedding_out", "L0.output", "L3.output", "final_norm_out"}) {
                const auto d = compare(capture.tensors[key], ref.at(key).values);
                std::printf("  %-16s rel_rms %.4f  max_abs %.3f\n", key, d.rel_rms, d.max_abs);
            }
            // Logits: restricted to the public vocabulary of the oracle.
            const auto& ref_logits = ref.at("logits_last").values;
            std::vector<float> got = capture.logits;
            got.resize(ref_logits.size());
            const auto dl = compare(got, ref_logits);
            std::vector<int> order(ref_logits.size());
            std::iota(order.begin(), order.end(), 0);
            std::partial_sort(order.begin(), order.begin() + 5, order.end(),
                              [&](int a, int b) { return got[a] > got[b]; });
            std::vector<int> ref_order(ref_logits.size());
            std::iota(ref_order.begin(), ref_order.end(), 0);
            std::partial_sort(ref_order.begin(), ref_order.begin() + 5, ref_order.end(),
                              [&](int a, int b) { return ref_logits[a] > ref_logits[b]; });
            double se = 0;
            for (std::size_t i = 0; i < ref_logits.size(); ++i) {
                const double d = double(got[i]) - double(ref_logits[i]);
                se += d * d;
            }
            const bool top1 = order[0] == ref_order[0];
            const bool in5  = std::find(order.begin(), order.begin() + 5, ref_order[0]) !=
                              order.begin() + 5;
            std::printf("  logits           rel_rms %.4f  abs_rms %.4f  top1 %s (ours %d, ref %d)  "
                        "ref-top1-in-our-top5 %s\n",
                        dl.rel_rms, std::sqrt(se / double(ref_logits.size())), top1 ? "ok" : "MISS",
                        order[0], ref_order[0], in5 ? "yes" : "no");
            std::printf("  generated token %d, content '%s'\n",
                        result.generated_token_ids.empty() ? -1 : result.generated_token_ids[0],
                        result.content.c_str());
            if (!in5) ++failures;
        }
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        ex::set_muse_probe({});
        return 2;
    }
}
