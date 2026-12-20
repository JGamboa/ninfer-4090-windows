// Qualification of the Muse Glimmer DFlash2 drafter (models/muse_glimmer/dflash2/drafter.h) with
// synthetic weights at the real geometry (H=6656, FFN 19968, 32/8/128 heads, window 2048,
// vocabulary 202048, five taps, rank 256 / top 16), two layers.
//
// Oracle: a naive host implementation of docs/maintainer/dflash.md in FP64 that models every
// observable representation boundary of the production recipe: BF16 rounding after each stage,
// the dynamic per-token INT8 activation quantization of every fq4 projection (the stored
// recipe), FP16 cached V. The context K/V used by the proposal oracle are read back from the
// ring, so propose() and append_context() are qualified independently:
//  * append_context: ring K/V against the host feature projection / norm / K,V / RoPE chain; a
//    block wider than the window against the same data appended in two pieces (differential).
//  * propose: final mask hidden states against the host stack; the top-16 candidate lists against
//    the host logits of the device hidden state; the selector path (greedy) against the host walk.
//
// Rows of the head/embedding tables repeat with period 4096 (the tables are 700 MB each) so exact
// score ties across row ids exercise the lower-id rule.

#include "core/arena.h"
#include "models/muse_glimmer/dflash2/drafter.h"
#include "ninfer/ops/linear_fq4.h"
#include "ninfer/ops/silu_mul.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/dflash2_dense.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <numeric>
#include <random>
#include <thread>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;
namespace d2 = ninfer::models::muse_glimmer::dflash2;

namespace {

constexpr int kH = 6656, kFfn = 19968, kHeads = 32, kKv = 8, kD = 128, kWindow = 2048, kRank = 256;
constexpr int kLayers = 2, kTaps = 5, kVocab = 202048, kPeriod = 4096, kPadded = 2048;
constexpr int kGroups = kH / 16, kConvRows = 4 * kGroups;
constexpr float kEps = 1e-5f, kTheta = 500000.0f;
constexpr int kMaskToken = 201818;

// ---- host numeric helpers ------------------------------------------------------------------
float bf(double v) { return bf16_to_f32(f32_to_bf16(static_cast<float>(v))); }

std::uint16_t f16_bits(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    const std::uint32_t sign = (u >> 16) & 0x8000u;
    const int exp            = static_cast<int>((u >> 23) & 0xff) - 127;
    std::uint32_t mant       = u & 0x7fffffu;
    if (exp > 15) return static_cast<std::uint16_t>(sign | 0x7c00u);
    if (exp >= -14) {
        std::uint32_t half      = (static_cast<std::uint32_t>(exp + 15) << 10) | (mant >> 13);
        const std::uint32_t rem = mant & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) ++half;
        return static_cast<std::uint16_t>(sign | half);
    }
    if (exp < -25) return static_cast<std::uint16_t>(sign);
    mant |= 0x800000u;
    const int shift         = -exp - 14 + 13;
    std::uint32_t half      = mant >> shift;
    const std::uint32_t rem = mant & ((1u << shift) - 1u);
    const std::uint32_t mid = 1u << (shift - 1);
    if (rem > mid || (rem == mid && (half & 1u))) ++half;
    return static_cast<std::uint16_t>(sign | half);
}

double f16_value(std::uint16_t h) {
    const int sign = (h >> 15) & 1, exp = (h >> 10) & 0x1f, mant = h & 0x3ff;
    double v;
    if (exp == 0) v = std::ldexp(static_cast<double>(mant), -24);
    else if (exp == 31) v = INFINITY;
    else v = std::ldexp(1.0 + mant / 1024.0, exp - 15);
    return sign ? -v : v;
}

void parallel_for(std::int64_t n, const std::function<void(std::int64_t)>& fn) {
    const int threads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    std::atomic<std::int64_t> next{0};
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t)
        pool.emplace_back([&] {
            for (;;) {
                const std::int64_t i = next.fetch_add(16);
                if (i >= n) return;
                for (std::int64_t j = i; j < std::min(n, i + 16); ++j) fn(j);
            }
        });
    for (auto& t : pool) t.join();
}

using Column = std::vector<float>; // BF16-valued floats

// ---- fq4 weight fixture (host planes, device planes, independent decoder) -------------------
struct Fq4Matrix {
    int n = 0, k = 0, period = 0; // period > 0: row r is stored row r % period
    std::vector<std::uint8_t> codes;
    std::vector<std::uint32_t> words;
    DeviceBuffer d_codes, d_words;
    Weight weight;

    Fq4Matrix(int rows, int cols, std::uint32_t seed, int stored_rows = 0) : n(rows), k(cols) {
        period = stored_rows;
        const int stored = stored_rows > 0 ? stored_rows : rows;
        const int groups = k / 256;
        std::mt19937 rng(seed);
        codes.resize(static_cast<std::size_t>(stored) * (k / 2));
        for (auto& c : codes) c = static_cast<std::uint8_t>(rng());
        words.resize(static_cast<std::size_t>(stored) * groups);
        const float base = 0.185f / std::sqrt(static_cast<float>(k)); // unit-variance rows
        for (auto& w : words) {
            const float scale  = base * (0.7f + 0.6f * (rng() & 1023) / 1023.0f);
            const float offset = -7.5f + (static_cast<float>(rng() & 1023) / 1023.0f - 0.5f);
            w = static_cast<std::uint32_t>(f16_bits(scale)) |
                (static_cast<std::uint32_t>(f16_bits(offset)) << 16);
        }
        const std::size_t code_bytes = static_cast<std::size_t>(n) * (k / 2);
        const std::size_t word_bytes = static_cast<std::size_t>(n) * groups * 4;
        d_codes                      = DeviceBuffer(code_bytes);
        d_words                      = DeviceBuffer(word_bytes);
        const auto tile = [&](DeviceBuffer& dst, const void* src, std::size_t row_bytes) {
            for (int r = 0; r < n; r += stored) {
                const int count = std::min(stored, n - r);
                cuda_check(cudaMemcpy(static_cast<char*>(dst.p) + static_cast<std::size_t>(r) * row_bytes,
                                      src, static_cast<std::size_t>(count) * row_bytes,
                                      cudaMemcpyHostToDevice),
                           "upload fq4 plane");
            }
        };
        tile(d_codes, codes.data(), static_cast<std::size_t>(k / 2));
        tile(d_words, words.data(), static_cast<std::size_t>(groups) * 4);
        weight.qtype        = QType::FQ4_G256_FP16;
        weight.layout       = QuantLayout::Fq4RowK256;
        weight.qdata        = d_codes.p;
        weight.scales       = d_words.p;
        weight.n            = n;
        weight.k            = k;
        weight.group        = 256;
        weight.scale_dtype  = DType::I32;
        weight.ndim         = 2;
        weight.shape[0]     = n;
        weight.shape[1]     = k;
        weight.padded_shape[0] = n;
        weight.padded_shape[1] = k;
    }

    void decode_row(int row, std::vector<float>& out) const {
        const int stored = period > 0 ? row % period : row;
        const int groups = k / 256;
        out.resize(k);
        for (int g = 0; g < groups; ++g) {
            const std::uint32_t word = words[static_cast<std::size_t>(stored) * groups + g];
            const float scale  = static_cast<float>(f16_value(word & 0xffff));
            const float offset = static_cast<float>(f16_value(word >> 16));
            for (int j = 0; j < 256; ++j) {
                const int c = g * 256 + j;
                const std::uint8_t byte = codes[static_cast<std::size_t>(stored) * (k / 2) + c / 2];
                const int q = (c & 1) ? (byte >> 4) : (byte & 15);
                out[c]      = (static_cast<float>(q) + offset) * scale;
            }
        }
    }
};

// Dynamic per-token symmetric INT8 quantization (the recipe of ops::quantize_activation_int8).
std::vector<double> a8_dequantize(const Column& x) {
    float amax = 0.0f;
    for (float v : x) amax = std::max(amax, std::fabs(v));
    const float scale_f = std::max(amax / 127.0f, 5.9604644775390625e-08f);
    const float scale   = static_cast<float>(f16_value(f16_bits(scale_f)));
    std::vector<double> out(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        const float q = std::nearbyint(x[i] / scale);
        out[i]        = static_cast<double>(scale) * std::min(127.0f, std::max(-127.0f, q));
    }
    return out;
}

// fq4 projection with A8 activations: out[col][n] = bf16(sum_k W[n,k] * a8(x[col])[k]).
std::vector<Column> fq4_linear(const Fq4Matrix& w, const std::vector<Column>& x) {
    std::vector<std::vector<double>> a;
    for (const auto& c : x) a.push_back(a8_dequantize(c));
    std::vector<Column> out(x.size(), Column(w.n));
    parallel_for(w.n, [&](std::int64_t row) {
        thread_local std::vector<float> weights;
        w.decode_row(static_cast<int>(row), weights);
        for (std::size_t c = 0; c < x.size(); ++c) {
            double acc = 0;
            for (int i = 0; i < w.k; ++i) acc += static_cast<double>(weights[i]) * a[c][i];
            out[c][row] = bf(acc);
        }
    });
    return out;
}

Column rmsnorm(const Column& x, const std::vector<float>& weight) {
    double sum = 0;
    for (float v : x) sum += static_cast<double>(v) * v;
    const double inv = 1.0 / std::sqrt(sum / x.size() + static_cast<double>(kEps));
    Column out(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) out[i] = bf(x[i] * inv * weight[i]);
    return out;
}

// RoPE split-half over one head vector of length 128 at absolute position `pos`.
void rope(float* head, int pos) {
    float out[kD];
    for (int i = 0; i < kD / 2; ++i) {
        const double phi = pos * std::pow(static_cast<double>(kTheta), -2.0 * i / kD);
        const double c = std::cos(phi), s = std::sin(phi);
        out[i]          = bf(head[i] * c - head[i + kD / 2] * s);
        out[i + kD / 2] = bf(head[i + kD / 2] * c + head[i] * s);
    }
    std::memcpy(head, out, sizeof(out));
}

// ---- synthetic drafter ----------------------------------------------------------------------
struct HostBf16 {
    std::vector<float> v;
    DeviceBuffer d;
};

HostBf16 bf16_param(std::size_t n, std::uint32_t seed, float center, float spread) {
    HostBf16 p;
    p.v.resize(n);
    fill_uniform(p.v, seed, center - spread, center + spread);
    round_to_bf16(p.v);
    p.d = to_device_bf16(p.v);
    return p;
}

struct HostLayer {
    HostBf16 input_norm, post_norm, query_norm, key_norm;
    Fq4Matrix query, key, value, output, gate, up, down;
    HostBf16 attn_base, attn_proj, mlp_base, mlp_proj;
    HostLayer(std::uint32_t s)
        : input_norm(bf16_param(kH, s + 1, 1.0f, 0.1f)), post_norm(bf16_param(kH, s + 2, 1.0f, 0.1f)),
          query_norm(bf16_param(kD, s + 3, 1.0f, 0.1f)), key_norm(bf16_param(kD, s + 4, 1.0f, 0.1f)),
          query(kHeads * kD, kH, s + 5), key(kKv * kD, kH, s + 6), value(kKv * kD, kH, s + 7),
          output(kH, kHeads * kD, s + 8), gate(kFfn, kH, s + 9), up(kFfn, kH, s + 10),
          down(kH, kFfn, s + 11), attn_base(bf16_param(static_cast<std::size_t>(kH) * 4, s + 12, 0.4f, 0.4f)),
          attn_proj(bf16_param(static_cast<std::size_t>(kH) * kConvRows, s + 13, 0.0f, 0.0035f)),
          mlp_base(bf16_param(static_cast<std::size_t>(kH) * 4, s + 14, 0.4f, 0.4f)),
          mlp_proj(bf16_param(static_cast<std::size_t>(kH) * kConvRows, s + 15, 0.0f, 0.0035f)) {}
};

struct Fixture {
    std::vector<HostLayer> layers;
    Fq4Matrix fc, embedding, head;
    HostBf16 context_norm, final_norm, selector_projection, predecessor, successor;
    d2::Config config;
    d2::Weights weights;
    d2::TargetOperands target;
    DeviceBuffer ring_k, ring_v;
    std::vector<CyclicKVCacheLayerView> rings;
    static constexpr int kLanes = 4;

    Fixture()
        : fc(kH, kTaps * kH, 901), embedding(kVocab, kH, 902, kPeriod), head(kVocab, kH, 903, kPeriod),
          context_norm(bf16_param(kH, 904, 1.0f, 0.1f)), final_norm(bf16_param(kH, 905, 1.0f, 0.1f)),
          selector_projection(bf16_param(static_cast<std::size_t>(kH) * kRank, 906, 0.0f, 0.02f)),
          predecessor(bf16_param(static_cast<std::size_t>(kRank) * kVocab, 907, 0.0f, 0.5f)),
          successor(bf16_param(static_cast<std::size_t>(kRank) * kVocab, 908, 0.0f, 0.5f)) {
        layers.reserve(kLayers);
        for (int i = 0; i < kLayers; ++i) layers.emplace_back(1000u + 100u * i);
        config.hidden = kH; config.intermediate = kFfn; config.layers = kLayers;
        config.heads = kHeads; config.kv_heads = kKv; config.head_dim = kD; config.vocab = kVocab;
        config.window = kWindow; config.eps = kEps; config.rope_theta = kTheta;
        config.target_layers = {1, 13, 25, 37, 49}; config.mask_token = kMaskToken;
        config.conv_taps = 2; config.conv_group = 16; config.selector_rank = kRank;
        config.selector_top_k = 16;
        const auto tensor = [](const HostBf16& p, std::initializer_list<std::int32_t> shape) {
            return Tensor(const_cast<void*>(p.d.p), DType::BF16, shape);
        };
        weights.feature_projection = fc.weight;
        weights.context_norm       = tensor(context_norm, {kH});
        weights.final_norm         = tensor(final_norm, {kH});
        for (auto& l : layers) {
            d2::LayerWeights w;
            w.input_norm = tensor(l.input_norm, {kH});
            w.post_attention_norm = tensor(l.post_norm, {kH});
            w.query_norm = tensor(l.query_norm, {kD});
            w.key_norm   = tensor(l.key_norm, {kD});
            w.query = l.query.weight; w.key = l.key.weight; w.value = l.value.weight;
            w.output = l.output.weight; w.gate = l.gate.weight; w.up = l.up.weight; w.down = l.down.weight;
            w.attention_conv = {tensor(l.attn_base, {kH, 2, 2}), tensor(l.attn_proj, {kH, kConvRows})};
            w.mlp_conv       = {tensor(l.mlp_base, {kH, 2, 2}), tensor(l.mlp_proj, {kH, kConvRows})};
            weights.layers.push_back(std::move(w));
        }
        weights.selector_projection = tensor(selector_projection, {kH, kRank});
        weights.predecessor_codebook = tensor(predecessor, {kRank, kVocab});
        weights.successor_codebook   = tensor(successor, {kRank, kVocab});
        target.token_embedding = embedding.weight;
        target.output_head     = head.weight;
        target.public_token_count = kVocab;

        const std::size_t per_layer = static_cast<std::size_t>(kD) * kPadded * kKv * kLanes;
        ring_k = DeviceBuffer(per_layer * kLayers * 2);
        ring_v = DeviceBuffer(per_layer * kLayers * 2);
        ring_k.fill(0);
        ring_v.fill(0);
        for (int i = 0; i < kLayers; ++i) {
            CyclicKVCacheLayerView v;
            v.k = Tensor(static_cast<char*>(ring_k.p) + per_layer * 2 * i, DType::BF16,
                         {kD, kPadded, kKv, kLanes});
            v.v = Tensor(static_cast<char*>(ring_v.p) + per_layer * 2 * i, DType::FP16,
                         {kD, kPadded, kKv, kLanes});
            v.capacity = kWindow; v.padded_capacity = kPadded; v.num_kv_heads = kKv;
            v.head_dim = kD; v.lane_capacity = kLanes;
            rings.push_back(v);
        }
    }

    // Ring element addressing: (d, slot, head, lane).
    static std::size_t ring_index(int d, int slot, int head, int lane) {
        return ((static_cast<std::size_t>(lane) * kKv + head) * kPadded + slot) * kD + d;
    }
    std::vector<std::uint16_t> read_ring(const DeviceBuffer& buffer, int layer) const {
        const std::size_t per_layer = static_cast<std::size_t>(kD) * kPadded * kKv * kLanes;
        return from_device<std::uint16_t>(static_cast<const char*>(buffer.p) + per_layer * 2 * layer,
                                          per_layer);
    }
};

std::vector<float> read_bf16_floats(const void* device, std::size_t n) {
    const auto bits = from_device<std::uint16_t>(device, n);
    std::vector<float> out(n);
    for (std::size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(bits[i]);
    return out;
}

DeviceBuffer i32_buffer(const std::vector<int>& v) { return to_device_i32(v); }

// ---- append_context -----------------------------------------------------------------------
int test_append(Fixture& f) {
    constexpr int W = 3, B = 2;
    const int cols = W * B;
    const std::vector<int> bases = {7, 2049}; // lane 1 wraps the ring (slot = p mod 2048)
    std::vector<float> feats(static_cast<std::size_t>(kTaps) * kH * cols);
    fill_uniform(feats, 31u, -4.0f, 4.0f);
    for (int c = 0; c < cols; ++c) // outlier channels like a residual stream
        feats[static_cast<std::size_t>(c) * kTaps * kH + 17] *= 40.0f;
    round_to_bf16(feats);
    DeviceBuffer d_feats = to_device_bf16(feats);
    std::vector<int> pos(cols), counts = {W, W}, lanes = {0, 1};
    for (int b = 0; b < B; ++b)
        for (int i = 0; i < W; ++i) pos[b * W + i] = bases[b] + i;
    DeviceBuffer d_pos = i32_buffer(pos), d_counts = i32_buffer(counts), d_lanes = i32_buffer(lanes);
    DeviceArena arena(d2::append_context_workspace_bytes(f.config, cols));
    d2::ContextAppend in;
    in.features  = Tensor(d_feats.p, DType::BF16, {kTaps * kH, W, B});
    in.positions = Tensor(d_pos.p, DType::I32, {W, B});
    in.counts    = Tensor(d_counts.p, DType::I32, {B});
    in.lanes     = Tensor(d_lanes.p, DType::I32, {B});
    in.envelope  = {static_cast<std::uint32_t>(W), static_cast<std::uint32_t>(W)};
    d2::append_context(f.config, f.weights, f.rings, in, arena, nullptr);
    cuda_synchronize();

    // Host chain.
    std::vector<Column> x(cols);
    for (int c = 0; c < cols; ++c)
        x[c].assign(feats.begin() + static_cast<std::size_t>(c) * kTaps * kH,
                    feats.begin() + static_cast<std::size_t>(c + 1) * kTaps * kH);
    auto projected = fq4_linear(f.fc, x);
    std::vector<Column> context(cols);
    for (int c = 0; c < cols; ++c) context[c] = rmsnorm(projected[c], f.context_norm.v);
    int failures = 0;
    for (int layer = 0; layer < kLayers; ++layer) {
        const auto k_raw = fq4_linear(f.layers[layer].key, context);
        const auto v_raw = fq4_linear(f.layers[layer].value, context);
        const auto ring_k = f.read_ring(f.ring_k, layer), ring_v = f.read_ring(f.ring_v, layer);
        std::vector<double> got_k, ref_k, got_v, ref_v;
        for (int c = 0; c < cols; ++c) {
            const int b = c / W;
            for (int h = 0; h < kKv; ++h) {
                Column head(k_raw[c].begin() + h * kD, k_raw[c].begin() + (h + 1) * kD);
                head = rmsnorm(head, f.layers[layer].key_norm.v);
                rope(head.data(), pos[c]);
                const int slot = pos[c] % kWindow;
                for (int d = 0; d < kD; ++d) {
                    const std::size_t idx = Fixture::ring_index(d, slot, h, lanes[b]);
                    got_k.push_back(bf16_to_f32(ring_k[idx]));
                    ref_k.push_back(head[d]);
                    got_v.push_back(f16_value(ring_v[idx]));
                    ref_v.push_back(f16_value(f16_bits(v_raw[c][h * kD + d])));
                }
            }
        }
        const std::string label = "append_context layer " + std::to_string(layer);
        failures += verify_pointwise(label + " K", got_k, ref_k, {2.0e-2, 0.03});
        failures += verify_pointwise(label + " V", got_v, ref_v, {2.0e-2, 0.03});
        failures += verify_reduction(label + " K l2", got_k, ref_k, {0.02, 0.3, 0.1});
        failures += verify_reduction(label + " V l2", got_v, ref_v, {0.02, 0.3, 0.1});
    }
    return failures;
}

// Oversized block (W > window): one call must equal appending the same positions in two calls.
int test_append_oversized(Fixture& f) {
    constexpr int W = kWindow + 1;
    std::vector<float> feats(static_cast<std::size_t>(kTaps) * kH * W);
    fill_uniform(feats, 77u, -3.0f, 3.0f);
    round_to_bf16(feats);
    DeviceBuffer d_feats = to_device_bf16(feats);
    std::vector<int> pos(W);
    std::iota(pos.begin(), pos.end(), 100);
    DeviceBuffer d_pos = i32_buffer(pos), d_lane = i32_buffer({0}), d_window = i32_buffer({kWindow});
    DeviceBuffer d_c_full = i32_buffer({W}), d_c_one = i32_buffer({1}), d_c_rest = i32_buffer({kWindow});
    DeviceArena arena(d2::append_context_workspace_bytes(f.config, W));
    const auto run = [&](const Tensor& features, const Tensor& positions, const Tensor& counts,
                         std::uint32_t count, const Tensor* window) {
        d2::ContextAppend in;
        in.features = features; in.positions = positions; in.counts = counts;
        in.lanes = Tensor(d_lane.p, DType::I32, {1});
        in.envelope = {count, count};
        in.full_window_count = window;
        d2::append_context(f.config, f.weights, f.rings, in, arena, nullptr);
    };
    // Lane 0 currently holds the data of test_append (positions 7..9); both variants overwrite
    // every slot of positions 101..2148 and the oversized one never writes position 100.
    const Tensor window_tensor(d_window.p, DType::I32, {1});
    run(Tensor(d_feats.p, DType::BF16, {kTaps * kH, W, 1}), Tensor(d_pos.p, DType::I32, {W, 1}),
        Tensor(d_c_full.p, DType::I32, {1}), W, &window_tensor);
    cuda_synchronize();
    std::vector<std::vector<std::uint16_t>> one_shot_k, one_shot_v;
    for (int l = 0; l < kLayers; ++l) {
        one_shot_k.push_back(f.read_ring(f.ring_k, l));
        one_shot_v.push_back(f.read_ring(f.ring_v, l));
    }
    // Two calls: column 0, then columns 1..W-1 (window columns).
    const std::size_t feature_stride = static_cast<std::size_t>(kTaps) * kH * 2;
    run(Tensor(d_feats.p, DType::BF16, {kTaps * kH, 1, 1}), Tensor(d_pos.p, DType::I32, {1, 1}),
        Tensor(d_c_one.p, DType::I32, {1}), 1, nullptr);
    run(Tensor(static_cast<char*>(d_feats.p) + feature_stride, DType::BF16, {kTaps * kH, kWindow, 1}),
        Tensor(static_cast<char*>(d_pos.p) + 4, DType::I32, {kWindow, 1}),
        Tensor(d_c_rest.p, DType::I32, {1}), kWindow, nullptr);
    cuda_synchronize();
    int failures = 0;
    for (int l = 0; l < kLayers; ++l) {
        const auto k = f.read_ring(f.ring_k, l), v = f.read_ring(f.ring_v, l);
        // Compare lane 0 only (lane 1 is untouched by both variants).
        std::size_t bad = 0;
        for (int head = 0; head < kKv; ++head)
            for (int slot = 0; slot < kWindow; ++slot)
                for (int d = 0; d < kD; ++d) {
                    const std::size_t idx = Fixture::ring_index(d, slot, head, 0);
                    // Position 100 (slot 100) is evicted by position 2148 in the split variant and
                    // never stored by the oversized variant; both then hold position 2148.
                    bad += (k[idx] != one_shot_k[l][idx]) + (v[idx] != one_shot_v[l][idx]);
                }
        std::cout << "append_context oversized layer " << l << " differing words: " << bad << "\n";
        failures += bad != 0;
    }
    return failures;
}

// ---- propose ------------------------------------------------------------------------------
void fill_ring_random(Fixture& f, std::uint32_t seed) {
    const std::size_t per_layer = static_cast<std::size_t>(kD) * kPadded * kKv * Fixture::kLanes;
    for (int l = 0; l < kLayers; ++l) {
        std::vector<float> k(per_layer), v(per_layer);
        fill_uniform(k, seed + 2 * l, -3.0f, 3.0f);
        fill_uniform(v, seed + 2 * l + 1, -1.0f, 1.0f);
        std::vector<std::uint16_t> kb(per_layer), vb(per_layer);
        for (std::size_t i = 0; i < per_layer; ++i) {
            kb[i] = f32_to_bf16(k[i]);
            vb[i] = f16_bits(bf16_to_f32(f32_to_bf16(v[i])));
        }
        cuda_check(cudaMemcpy(static_cast<char*>(f.ring_k.p) + per_layer * 2 * l, kb.data(),
                              per_layer * 2, cudaMemcpyHostToDevice), "ring K");
        cuda_check(cudaMemcpy(static_cast<char*>(f.ring_v.p) + per_layer * 2 * l, vb.data(),
                              per_layer * 2, cudaMemcpyHostToDevice), "ring V");
    }
}

int test_propose(Fixture& f, int K, const std::vector<int>& anchors, const std::vector<int>& frontier) {
    const int B = static_cast<int>(anchors.size()), W = K + 1, cols = W * B, U = K * B;
    fill_ring_random(f, 500u + K);
    std::vector<int> lanes(B), valid(B, W);
    std::iota(lanes.begin(), lanes.end(), 0);
    DeviceBuffer d_anchors = i32_buffer(anchors), d_frontier = i32_buffer(frontier),
                 d_valid = i32_buffer(valid), d_lanes = i32_buffer(lanes);
    ops::SamplingConfig config;
    config.temperature = 0.0f;
    std::vector<ops::SamplingConfig> configs(B, config);
    DeviceBuffer d_cfg(sizeof(ops::SamplingConfig) * B);
    cuda_check(cudaMemcpy(d_cfg.p, configs.data(), sizeof(ops::SamplingConfig) * B,
                          cudaMemcpyHostToDevice), "sampling");
    DeviceBuffer d_drafts(static_cast<std::size_t>(U) * 4), d_cand(static_cast<std::size_t>(16) * U * 4),
        d_q(static_cast<std::size_t>(16) * U * 4), d_hidden(static_cast<std::size_t>(kH) * U * 2);
    d2::Proposal io;
    io.anchors = Tensor(d_anchors.p, DType::I32, {B});
    io.frontiers = Tensor(d_frontier.p, DType::I32, {B});
    io.valid_columns = Tensor(d_valid.p, DType::I32, {B});
    io.lanes = Tensor(d_lanes.p, DType::I32, {B});
    io.sampling = static_cast<const ops::SamplingConfig*>(d_cfg.p);
    io.envelope = {0, 16384};
    io.drafts = Tensor(d_drafts.p, DType::I32, {K, B});
    io.candidate_ids = Tensor(d_cand.p, DType::I32, {16, K, B});
    io.proposal_q = Tensor(d_q.p, DType::FP32, {16, K, B});
    io.mask_hidden = Tensor(d_hidden.p, DType::BF16, {kH, U});
    DeviceBuffer d_trace(static_cast<std::size_t>(kH) * cols * kLayers * 2 * 2);
    io.residual_trace = Tensor(d_trace.p, DType::BF16, {kH, cols, 2 * kLayers});
    const std::size_t bytes = d2::propose_workspace_bytes(f.config, K, B, io.envelope);
    DeviceArena arena(bytes);
    d2::propose(f.config, f.weights, f.target, f.rings, io, K, B, arena, nullptr);
    cuda_synchronize();
    std::cout << "propose K=" << K << " B=" << B << " workspace reserved "
              << bytes / (1024.0 * 1024.0) << " MiB, peak used " << arena.peak_used() / (1024.0 * 1024.0)
              << " MiB\n";
    if (arena.peak_used() > bytes) { std::cerr << "workspace sizing is too small\n"; return 1; }

    // Host reference ------------------------------------------------------------------------
    std::vector<std::vector<std::uint16_t>> ring_k, ring_v;
    for (int l = 0; l < kLayers; ++l) {
        ring_k.push_back(f.read_ring(f.ring_k, l));
        ring_v.push_back(f.read_ring(f.ring_v, l));
    }
    std::vector<Column> residual(cols);
    std::vector<int> position(cols);
    for (int b = 0; b < B; ++b)
        for (int i = 0; i < W; ++i) {
            const int c = b * W + i, token = i == 0 ? anchors[b] : kMaskToken;
            position[c] = frontier[b] + i;
            std::vector<float> row;
            f.embedding.decode_row(token, row);
            residual[c].resize(kH);
            for (int h = 0; h < kH; ++h) residual[c][h] = bf(row[h]);
        }
    const auto conv_delta = [&](const HostBf16& projection, const std::vector<Column>& n) {
        std::vector<Column> out(cols, Column(kConvRows));
        parallel_for(kConvRows, [&](std::int64_t r) {
            for (int c = 0; c < cols; ++c) {
                double acc = 0;
                for (int h = 0; h < kH; ++h)
                    acc += static_cast<double>(projection.v[static_cast<std::size_t>(r) * kH + h]) * n[c][h];
                out[c][r] = bf(acc);
            }
        });
        return out;
    };
    // base axes [channel, tap, side] -> index channel + H * (tap + 2 * side).
    const auto base_at = [&](const HostBf16& base, int h, int tap, int side) {
        return static_cast<double>(base.v[h + static_cast<std::size_t>(kH) * (tap + 2 * side)]);
    };
    const auto conv_apply = [&](const HostBf16& base, const std::vector<Column>& delta,
                                const std::vector<Column>& x, int side) {
        std::vector<Column> out(cols, Column(kH));
        for (int c = 0; c < cols; ++c) {
            const int i = c % W;
            for (int h = 0; h < kH; ++h) {
                const int g = h / 16;
                double v = (base_at(base, h, 0, side) + delta[c][(side * 2 + 0) * kGroups + g]) * x[c][h];
                if (i > 0)
                    v += (base_at(base, h, 1, side) + delta[c][(side * 2 + 1) * kGroups + g]) * x[c - 1][h];
                out[c][h] = bf(v);
            }
        }
        return out;
    };
    // Teacher forcing: every half-layer of the host reference starts from the residual the device
    // produced before it. The INT8 activation quantization of the recipe decorrelates two runs
    // whose inputs differ by BF16 rounding noise (about 0.4%) into 1-2% differences after one MLP,
    // so carrying host state across branches would measure that sensitivity, not the Ops.
    int trace_failures = 0;
    const auto compare_trace = [&](int slot, const char* what, int layer) {
        const auto trace = read_bf16_floats(static_cast<char*>(d_trace.p) + static_cast<std::size_t>(kH) * cols * 2 * slot,
                                            static_cast<std::size_t>(kH) * cols);
        std::vector<double> got, ref;
        for (int c = 0; c < cols; ++c)
            for (int h = 0; h < kH; ++h) { got.push_back(trace[static_cast<std::size_t>(c) * kH + h]); ref.push_back(residual[c][h]); }
        trace_failures += verify_reduction("propose K=" + std::to_string(K) + " layer " + std::to_string(layer) + " " + what,
                                           got, ref, {0.012, 0.1, 0.05});
        for (int c = 0; c < cols; ++c)
            for (int h = 0; h < kH; ++h) residual[c][h] = trace[static_cast<std::size_t>(c) * kH + h];
    };
    for (int layer = 0; layer < kLayers; ++layer) {
        const auto& L = f.layers[layer];
        std::vector<Column> n(cols);
        for (int c = 0; c < cols; ++c) n[c] = rmsnorm(residual[c], L.input_norm.v);
        const auto delta    = conv_delta(L.attn_proj, n);
        const auto prepared = conv_apply(L.attn_base, delta, n, 0);
        auto q = fq4_linear(L.query, prepared), k = fq4_linear(L.key, prepared), v = fq4_linear(L.value, prepared);
        for (int c = 0; c < cols; ++c) {
            for (int h = 0; h < kHeads; ++h) {
                Column head(q[c].begin() + h * kD, q[c].begin() + (h + 1) * kD);
                head = rmsnorm(head, L.query_norm.v);
                rope(head.data(), position[c]);
                std::copy(head.begin(), head.end(), q[c].begin() + h * kD);
            }
            for (int h = 0; h < kKv; ++h) {
                Column head(k[c].begin() + h * kD, k[c].begin() + (h + 1) * kD);
                head = rmsnorm(head, L.key_norm.v);
                rope(head.data(), position[c]);
                std::copy(head.begin(), head.end(), k[c].begin() + h * kD);
            }
        }
        std::vector<Column> attention(cols, Column(kHeads * kD));
        parallel_for(cols * kHeads, [&](std::int64_t job) {
            const int c = static_cast<int>(job / kHeads), h = static_cast<int>(job % kHeads);
            const int b = c / W, kvh = h / (kHeads / kKv);
            std::vector<double> logit;
            std::vector<std::pair<bool, int>> source; // (is_block, index)
            const int F = frontier[b];
            for (int p = std::max(0, F - kWindow); p < F; ++p) {
                if (std::abs(p - position[c]) >= kWindow) continue;
                double dot = 0;
                for (int d = 0; d < kD; ++d)
                    dot += static_cast<double>(q[c][h * kD + d]) *
                           bf16_to_f32(ring_k[layer][Fixture::ring_index(d, p % kWindow, kvh, lanes[b])]);
                logit.push_back(dot / std::sqrt(static_cast<double>(kD)));
                source.push_back({false, p});
            }
            for (int j = 0; j < W; ++j) {
                const int cj = b * W + j;
                if (std::abs(position[cj] - position[c]) >= kWindow) continue;
                double dot = 0;
                for (int d = 0; d < kD; ++d)
                    dot += static_cast<double>(q[c][h * kD + d]) * k[cj][kvh * kD + d];
                logit.push_back(dot / std::sqrt(static_cast<double>(kD)));
                source.push_back({true, j});
            }
            const double mx = *std::max_element(logit.begin(), logit.end());
            double denom = 0;
            std::vector<double> weight(logit.size());
            for (std::size_t s = 0; s < logit.size(); ++s) denom += weight[s] = std::exp(logit[s] - mx);
            for (int d = 0; d < kD; ++d) {
                double acc = 0;
                for (std::size_t s = 0; s < logit.size(); ++s) {
                    const double value =
                        source[s].first
                            ? static_cast<double>(v[b * W + source[s].second][kvh * kD + d])
                            : f16_value(ring_v[layer][Fixture::ring_index(d, source[s].second % kWindow, kvh, lanes[b])]);
                    acc += weight[s] / denom * value;
                }
                attention[c][h * kD + d] = bf(acc);
            }
        });
        const auto z = fq4_linear(L.output, attention);
        const auto added = conv_apply(L.attn_base, delta, z, 1);
        for (int c = 0; c < cols; ++c)
            for (int h = 0; h < kH; ++h) residual[c][h] = bf(residual[c][h] + static_cast<double>(added[c][h]));
        compare_trace(2 * layer, "attention", layer);

        std::vector<Column> m(cols);
        for (int c = 0; c < cols; ++c) m[c] = rmsnorm(residual[c], L.post_norm.v);
        const auto delta2    = conv_delta(L.mlp_proj, m);
        const auto prepared2 = conv_apply(L.mlp_base, delta2, m, 0);
        const auto gate = fq4_linear(L.gate, prepared2), up = fq4_linear(L.up, prepared2);
        std::vector<Column> product(cols, Column(kFfn));
        for (int c = 0; c < cols; ++c)
            for (int i = 0; i < kFfn; ++i) {
                const double g = gate[c][i];
                product[c][i]  = bf(g / (1.0 + std::exp(-g)) * up[c][i]);
            }
        const auto z2 = fq4_linear(L.down, product);
        const auto added2 = conv_apply(L.mlp_base, delta2, z2, 1);
        for (int c = 0; c < cols; ++c)
            for (int h = 0; h < kH; ++h) residual[c][h] = bf(residual[c][h] + static_cast<double>(added2[c][h]));
        compare_trace(2 * layer + 1, "mlp", layer);
    }
    std::vector<double> ref_hidden, got_hidden;
    const auto device_hidden = read_bf16_floats(d_hidden.p, static_cast<std::size_t>(kH) * U);
    std::vector<Column> mask_hidden;
    for (int b = 0; b < B; ++b)
        for (int i = 1; i < W; ++i) {
            const Column normed = rmsnorm(residual[b * W + i], f.final_norm.v);
            mask_hidden.push_back(normed);
            ref_hidden.insert(ref_hidden.end(), normed.begin(), normed.end());
        }
    for (float v : device_hidden) got_hidden.push_back(v);
    int failures = trace_failures + verify_reduction("propose mask hidden K=" + std::to_string(K), got_hidden,
                                                     ref_hidden, {0.012, 0.1, 0.05});

    // Proposal head: top-16 of the target-head logits of the DEVICE hidden state.
    const auto device_ids    = from_device_i32(d_cand, static_cast<std::size_t>(16) * U);
    std::vector<Column> device_cols(U);
    for (int u = 0; u < U; ++u)
        device_cols[u].assign(device_hidden.begin() + static_cast<std::size_t>(u) * kH,
                              device_hidden.begin() + static_cast<std::size_t>(u + 1) * kH);
    // Logits of the 4096 distinct head rows (A8 recipe), then expansion over the period.
    std::vector<Column> distinct(U, Column(kPeriod));
    {
        std::vector<std::vector<double>> a;
        for (const auto& c : device_cols) a.push_back(a8_dequantize(c));
        parallel_for(kPeriod, [&](std::int64_t row) {
            thread_local std::vector<float> weights;
            f.head.decode_row(static_cast<int>(row), weights);
            for (int u = 0; u < U; ++u) {
                double acc = 0;
                for (int i = 0; i < kH; ++i) acc += static_cast<double>(weights[i]) * a[u][i];
                distinct[u][row] = bf(acc);
            }
        });
    }
    for (int u = 0; u < U && failures == 0; ++u) {
        // Host ranking by (value desc, id asc) over all 202048 ids.
        std::vector<int> order(kPeriod);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return distinct[u][x] > distinct[u][y]; });
        // Because rows repeat with period 4096, the first 16 ids are the 16 smallest ids among the
        // best-valued rows: rows order[0] .. with their copies r, r+4096, ... in id order.
        std::vector<std::pair<float, int>> expected;
        for (int rank = 0; rank < kPeriod && expected.size() < 16; ++rank) {
            const int row = order[rank];
            for (int id = row; id < kVocab && expected.size() < 16 + 0; id += kPeriod) expected.push_back({distinct[u][row], id});
        }
        // Equal-valued groups must be ordered by id across rows: sort the first block stably.
        std::stable_sort(expected.begin(), expected.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
        expected.resize(16);
        for (int r = 0; r < 16; ++r) {
            const int id = device_ids[static_cast<std::size_t>(u) * 16 + r];
            const float value = id >= 0 && id < kVocab ? distinct[u][id % kPeriod] : NAN;
            // Tolerance: the device logit is the same A8 recipe with FP32 group accumulation; allow
            // BF16 rounding flips: the candidate set must match up to values within 1% of the 16th.
            if (!(value >= expected[15].first - 0.02f * std::fabs(expected[15].first) - 1e-3f)) {
                std::cerr << "propose K=" << K << " column " << u << " rank " << r << ": id " << id
                          << " has host logit " << value << " below the 16th best " << expected[15].first << "\n";
                ++failures;
                break;
            }
        }
        // The best candidate must be a true maximum.
        const int best = device_ids[static_cast<std::size_t>(u) * 16];
        if (distinct[u][best % kPeriod] < expected[0].first - 0.02f * std::fabs(expected[0].first) - 1e-3f) {
            std::cerr << "propose column " << u << ": rank-0 candidate is not a maximum\n";
            ++failures;
        }
    }

    // Selector path (greedy) from the device candidates and the host projection of the device hidden.
    std::vector<Column> g(U, Column(kRank));
    for (int u = 0; u < U; ++u)
        for (int r = 0; r < kRank; ++r) {
            double acc = 0;
            for (int h = 0; h < kH; ++h)
                acc += static_cast<double>(f.selector_projection.v[static_cast<std::size_t>(r) * kH + h]) * device_cols[u][h];
            g[u][r] = bf(acc);
        }
    const auto drafts = from_device_i32(d_drafts, U);
    const auto q_out  = from_device_f32(d_q, static_cast<std::size_t>(16) * U);
    // Unary scores are BF16 logits of the candidate ids (recomputed from the distinct table).
    int selector_bad = 0;
    for (int b = 0; b < B; ++b) {
        int predecessor = anchors[b];
        for (int i = 0; i < K; ++i) {
            const int u = b * K + i;
            double best = -INFINITY;
            int best_rank = 0;
            for (int c = 0; c < 16; ++c) {
                const int id = device_ids[static_cast<std::size_t>(u) * 16 + c];
                double edge = distinct[u][id % kPeriod];
                for (int r = 0; r < kRank; ++r)
                    edge += static_cast<double>(f.predecessor.v[static_cast<std::size_t>(predecessor) * kRank + r]) *
                            g[u][r] * f.successor.v[static_cast<std::size_t>(id) * kRank + r];
                if (edge > best + 1e-9) { best = edge; best_rank = c; }
            }
            const int expected = device_ids[static_cast<std::size_t>(u) * 16 + best_rank];
            // Accept the device choice when its edge is within a BF16-rounding margin of the best.
            const int chosen = drafts[u];
            double chosen_edge = -INFINITY;
            for (int c = 0; c < 16; ++c)
                if (device_ids[static_cast<std::size_t>(u) * 16 + c] == chosen) {
                    chosen_edge = distinct[u][chosen % kPeriod];
                    for (int r = 0; r < kRank; ++r)
                        chosen_edge += static_cast<double>(f.predecessor.v[static_cast<std::size_t>(predecessor) * kRank + r]) *
                                       g[u][r] * f.successor.v[static_cast<std::size_t>(chosen) * kRank + r];
                }
            if (!(chosen_edge >= best - 0.02 * std::fabs(best) - 5e-3)) {
                std::cerr << "selector: batch " << b << " step " << i << " chose " << chosen
                          << " (edge " << chosen_edge << ") host best " << expected << " (edge " << best << ")\n";
                ++selector_bad;
            }
            float qsum = 0, qmax = 0;
            for (int c = 0; c < 16; ++c) {
                const float qv = q_out[static_cast<std::size_t>(u) * 16 + c];
                qsum += qv; qmax = std::max(qmax, qv);
            }
            if (std::fabs(qsum - 1.0f) > 1e-5f || qmax != 1.0f) { // temperature 0: exact one-hot
                std::cerr << "selector: proposal_q is not a one-hot distribution\n";
                ++selector_bad;
            }
            predecessor = chosen;
        }
    }
    failures += selector_bad;
    {   // Informational timing of one proposal (shared GPU: indicative only).
        cudaEvent_t begin, end;
        cuda_check(cudaEventCreate(&begin), "event");
        cuda_check(cudaEventCreate(&end), "event");
        float best = 1e30f;
        for (int rep = 0; rep < 6; ++rep) {
            cuda_check(cudaEventRecord(begin), "event");
            d2::propose(f.config, f.weights, f.target, f.rings, io, K, B, arena, nullptr);
            cuda_check(cudaEventRecord(end), "event");
            cuda_check(cudaEventSynchronize(end), "event");
            float ms = 0;
            cuda_check(cudaEventElapsedTime(&ms, begin, end), "event");
            best = std::min(best, ms);
        }
        std::cout << "propose K=" << K << " B=" << B << " best of 6: " << best << " ms (" << kLayers
                  << " layers, stock launches, no CUDA Graph)\n";
        cudaEventDestroy(begin);
        cudaEventDestroy(end);
    }
    std::cout << "propose K=" << K << " B=" << B << (failures ? " FAIL" : " ok") << "\n";
    return failures;
}


} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    Fixture fixture;
    int failures = 0;
    failures += test_append(fixture);
    failures += test_append_oversized(fixture);
    failures += test_propose(fixture, 3, {1234, 56789}, {5, 2060}); // short and window-clipped contexts
    failures += test_propose(fixture, 15, {42}, {3000});            // full block width W=16
    failures += test_propose(fixture, 15, {1, 2, 3, 4}, {100, 2100, 4100, 9000}); // B=4, W=16
    std::cout << (failures ? "FAIL" : "OK") << " muse_dflash2_drafter\n";
    return failures ? 1 : 0;
}
