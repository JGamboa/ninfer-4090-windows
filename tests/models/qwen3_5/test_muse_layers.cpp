// Synthetic-weights qualification of the Muse Glimmer layer composition (execution/muse_text.*).
//
// A tiny Muse-shaped model (4 layers: sliding x3 + global, hidden 256, FFN 512, vocab 512; the
// attention geometry is the real D=128/Hq=32/Hkv=2 one) with random fractional-Q4 weights runs a
// prompt in prefill chunks followed by single-token decode steps, with a sliding window (48) much
// shorter than the context so the ring wraps, in both global-KV profiles (paged BF16 and paged
// INT4-G32). The oracle is a test-owned FP64 evaluation of the model mathematics from the
// independently decoded weights: centered norms, weightless QK norm, q scale, RoPE on sliding
// layers only, windowed/global causal softmax, sigmoid gate, SwiGLU, sandwich residuals, final
// norm, output head and the logit softcap. BF16 is applied at every stored tensor, the INT8
// activation quantization of the recipe is replayed exactly, and the INT4 KV quantizer is the
// documented one.
#include "models/qwen3_5/execution/muse_text.h"

#include "ninfer/ops/logit_softcap.h"

#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::test;
using namespace ninfer::models::qwen3_5::execution;

namespace {

constexpr int kHidden = 256;
constexpr int kInter  = 512;
constexpr int kVocab  = 512;
static int kLayers = 4;
static int g_ref_window = 48; // negative control: MUSE_TEST_REF_WINDOW shifts the oracle window
constexpr int kWindow = 48;
constexpr int kRing   = 128;
constexpr double kEps     = 1.0e-5;
constexpr double kPostEps = 1.0e-8;
constexpr double kQScale  = 3.87;
constexpr double kTheta   = 500000.0;
constexpr double kAttn    = 0.08838834764831845;
constexpr float kMult     = 0.19611613513818404F;
constexpr float kCap      = 20.0F;

bool is_global(int layer) { return layer == 3; }

double bf(double x) { return bf16_to_f32(f32_to_bf16(static_cast<float>(x))); }

// ---- test-owned FP16 codec ----------------------------------------------------------------
double half_to_double(std::uint16_t h) {
    const int sign = (h >> 15) & 1, exp = (h >> 10) & 31, man = h & 1023;
    double v;
    if (exp == 0) v = std::ldexp(static_cast<double>(man), -24);
    else if (exp == 31) v = man ? std::nan("") : INFINITY;
    else v = std::ldexp(1024.0 + man, exp - 25);
    return sign ? -v : v;
}

std::uint16_t double_to_half_rne(double f) {
    const std::uint16_t sign = std::signbit(f) ? 0x8000 : 0;
    const double a           = std::fabs(f);
    if (a >= 65520.0) return sign | 0x7c00;
    if (a < std::ldexp(1.0, -14)) {
        return sign | static_cast<std::uint16_t>(std::nearbyint(std::ldexp(a, 24)));
    }
    const int e    = std::ilogb(a);
    const double q = std::nearbyint(std::ldexp(a, 10 - e));
    return sign | static_cast<std::uint16_t>(((e + 15) << 10) + static_cast<int>(q) - 1024);
}

// ---- fractional-Q4 weights --------------------------------------------------------------------
struct DevWeight {
    DeviceBuffer codes, scale_offset;
    Fq4Weight w;
    std::vector<double> decoded; // [n][k]
    int n = 0, k = 0;
};

DevWeight make_weight(int n, int k, std::mt19937& rng) {
    DevWeight out;
    out.n = n;
    out.k = k;
    const int groups = k / 256;
    std::vector<std::uint8_t> codes(static_cast<std::size_t>(n) * k / 2);
    std::vector<std::uint32_t> so(static_cast<std::size_t>(n) * groups);
    out.decoded.resize(static_cast<std::size_t>(n) * k);
    std::uniform_int_distribution<int> code(0, 15);
    std::uniform_real_distribution<double> off(-8.5, -6.5), scl(0.7, 1.3);
    for (int r = 0; r < n; ++r) {
        for (int g = 0; g < groups; ++g) {
            const std::uint16_t sh = double_to_half_rne(scl(rng) / (4.6 * std::sqrt(double(k))));
            const std::uint16_t oh = double_to_half_rne(off(rng));
            so[static_cast<std::size_t>(r) * groups + g] =
                static_cast<std::uint32_t>(sh) | (static_cast<std::uint32_t>(oh) << 16);
            const double s = half_to_double(sh), o = half_to_double(oh);
            for (int i = 0; i < 256; ++i) {
                const int c  = code(rng);
                const int kk = g * 256 + i;
                auto& byte   = codes[static_cast<std::size_t>(r) * (k / 2) + kk / 2];
                byte         = static_cast<std::uint8_t>((kk & 1) ? (byte | (c << 4)) : c);
                out.decoded[static_cast<std::size_t>(r) * k + kk] = (c + o) * s;
            }
        }
    }
    out.codes        = to_device(codes);
    out.scale_offset = to_device(so);
    out.w            = {out.codes.p, out.scale_offset.p, n, k};
    return out;
}

// INT8 activation quantization replayed from the contract, then FP64 dot with decoded weights.
std::vector<double> ref_linear(const DevWeight& w, const std::vector<double>& x) {
    float amax = 0;
    for (double v : x) amax = std::max(amax, std::fabs(static_cast<float>(v)));
    const float scale = static_cast<float>(half_to_double(
        double_to_half_rne(std::max(amax / 127.0F, 5.9604644775390625e-08F))));
    std::vector<double> a(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        const float q = std::nearbyint(static_cast<float>(x[i]) / scale);
        a[i]          = std::min(std::max(q, -127.0F), 127.0F) * static_cast<double>(scale);
    }
    std::vector<double> out(w.n);
    for (int r = 0; r < w.n; ++r) {
        double acc = 0;
        for (int kk = 0; kk < w.k; ++kk) acc += w.decoded[static_cast<std::size_t>(r) * w.k + kk] * a[kk];
        out[r] = bf(acc);
    }
    return out;
}

std::vector<double> ref_rmsnorm(const std::vector<double>& x, const std::vector<double>& w,
                                double eps, bool unit) {
    double ss = 0;
    for (double v : x) ss += v * v;
    const double inv = 1.0 / std::sqrt(ss / x.size() + eps);
    std::vector<double> out(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) out[i] = bf(x[i] * inv * (unit ? 1.0 + w[i] : w[i]));
    return out;
}

struct LayerHost {
    std::vector<double> in_norm, post_attn, pre_ff, post_ff; // BF16-representable
    DevWeight q, k, v, gate, o, gate_up, down;
    std::vector<float> norm_f[4];
    DeviceBuffer norm_dev[4];
};

// ---- INT4 KV quantizer (documented spec formula, FP32 arithmetic) ----------------------------
void int4_roundtrip(std::vector<double>& head /*128*/) {
    for (int g = 0; g < 4; ++g) {
        float lo = static_cast<float>(head[32 * g]), hi = lo;
        for (int i = 1; i < 32; ++i) {
            lo = std::min(lo, static_cast<float>(head[32 * g + i]));
            hi = std::max(hi, static_cast<float>(head[32 * g + i]));
        }
        const float span = (hi - lo > 0.0F) ? (hi - lo) : std::fabs(hi);
        const std::uint16_t sh =
            double_to_half_rne(std::max(span / 15.0F, 5.9604644775390625e-08F));
        const float s          = static_cast<float>(half_to_double(sh));
        const std::uint16_t oh = double_to_half_rne(lo / s);
        const float o          = static_cast<float>(half_to_double(oh));
        for (int i = 0; i < 32; ++i) {
            const float t = std::nearbyint(static_cast<float>(head[32 * g + i]) / s - o);
            const int c   = static_cast<int>(std::min(std::max(t, 0.0F), 15.0F));
            head[32 * g + i] = (c + static_cast<double>(o)) * static_cast<double>(s);
        }
    }
}

struct Model {
    std::vector<LayerHost> layers;
    std::vector<double> embed_zero, final_norm;
    DeviceBuffer embed_zero_dev, final_norm_dev;
    DevWeight head;
};

Model make_model(std::uint32_t seed) {
    std::mt19937 rng(seed);
    Model m;
    std::uniform_real_distribution<float> nw(-0.2F, 0.2F);
    const auto norm = [&](std::vector<double>& host, std::vector<float>& f, DeviceBuffer& dev) {
        f.resize(kHidden);
        host.resize(kHidden);
        for (int i = 0; i < kHidden; ++i) {
            f[i]    = nw(rng);
            f[i]    = bf16_to_f32(f32_to_bf16(f[i]));
            host[i] = f[i];
        }
        dev = to_device_bf16(f);
    };
    m.layers.resize(kLayers);
    for (auto& L : m.layers) {
        norm(L.in_norm, L.norm_f[0], L.norm_dev[0]);
        norm(L.post_attn, L.norm_f[1], L.norm_dev[1]);
        norm(L.pre_ff, L.norm_f[2], L.norm_dev[2]);
        norm(L.post_ff, L.norm_f[3], L.norm_dev[3]);
        L.q       = make_weight(4096, kHidden, rng);
        L.k       = make_weight(256, kHidden, rng);
        L.v       = make_weight(256, kHidden, rng);
        L.gate    = make_weight(4096, kHidden, rng);
        L.o       = make_weight(kHidden, 4096, rng);
        L.gate_up = make_weight(2 * kInter, kHidden, rng);
        L.down    = make_weight(kHidden, kInter, rng);
    }
    std::vector<float> zero(kHidden, 0.0F);
    m.embed_zero     = std::vector<double>(kHidden, 0.0);
    m.embed_zero_dev = to_device_bf16(zero);
    std::vector<float> fn;
    {
        fn.resize(kHidden);
        m.final_norm.resize(kHidden);
        std::uniform_real_distribution<float> fw(0.5F, 1.5F);
        for (int i = 0; i < kHidden; ++i) {
            fn[i]          = bf16_to_f32(f32_to_bf16(fw(rng)));
            m.final_norm[i] = fn[i];
        }
        m.final_norm_dev = to_device_bf16(fn);
    }
    m.head = make_weight(kVocab, kHidden, rng);
    return m;
}

// ---- oracle: full-sequence evaluation ---------------------------------------------------------
struct RefResult {
    // layer_in[l][p]: hidden entering layer l (l == kLayers: after the last layer, pre final norm)
    std::vector<std::vector<std::vector<double>>> layer_in;
    std::vector<std::vector<double>> hidden; // per position, after the last layer (pre final norm)
    std::vector<std::vector<double>> logits; // per position, after head + softcap
};

RefResult run_reference(const Model& m, const std::vector<std::vector<double>>& embedded,
                        bool int4_global, float mult, float cap) {
    const int P = static_cast<int>(embedded.size());
    RefResult out;
    // K/V history per layer: [pos][kv head][128]
    std::vector<std::vector<std::vector<double>>> K(kLayers), V(kLayers);
    for (int l = 0; l < kLayers; ++l) {
        K[l].assign(P, std::vector<double>(256));
        V[l].assign(P, std::vector<double>(256));
    }
    std::vector<std::vector<double>> x = embedded;
    for (int l = 0; l < kLayers; ++l) {
        out.layer_in.push_back(x);
        const LayerHost& L = m.layers[l];
        const bool glob    = is_global(l);
        std::vector<std::vector<double>> qs(P), gs(P);
        for (int p = 0; p < P; ++p) {
            const auto n = ref_rmsnorm(x[p], L.in_norm, kEps, true);
            auto q       = ref_linear(L.q, n);
            auto k       = ref_linear(L.k, n);
            auto v       = ref_linear(L.v, n);
            gs[p]        = ref_linear(L.gate, n);
            const auto prep = [&](std::vector<double>& vec, int heads, double scale) {
                for (int h = 0; h < heads; ++h) {
                    double ss = 0;
                    for (int d = 0; d < 128; ++d) ss += vec[h * 128 + d] * vec[h * 128 + d];
                    const double inv = 1.0 / std::sqrt(ss / 128 + kEps);
                    std::vector<double> nv(128);
                    for (int d = 0; d < 128; ++d) nv[d] = vec[h * 128 + d] * inv * scale;
                    for (int i = 0; i < 64; ++i) {
                        double a = nv[i], b = nv[i + 64];
                        if (!glob) {
                            const double ang = p * std::pow(kTheta, -2.0 * i / 128.0);
                            const double c = std::cos(ang), s = std::sin(ang);
                            a = nv[i] * c - nv[i + 64] * s;
                            b = nv[i + 64] * c + nv[i] * s;
                        }
                        vec[h * 128 + i]      = bf(a);
                        vec[h * 128 + i + 64] = bf(b);
                    }
                }
            };
            prep(q, 32, kQScale);
            prep(k, 2, 1.0);
            if (glob && int4_global) {
                for (int h = 0; h < 2; ++h) {
                    std::vector<double> kh(k.begin() + h * 128, k.begin() + (h + 1) * 128);
                    std::vector<double> vh(v.begin() + h * 128, v.begin() + (h + 1) * 128);
                    int4_roundtrip(kh);
                    int4_roundtrip(vh);
                    std::copy(kh.begin(), kh.end(), k.begin() + h * 128);
                    std::copy(vh.begin(), vh.end(), v.begin() + h * 128);
                }
            }
            qs[p]   = q;
            K[l][p] = k;
            V[l][p] = v;
        }
        for (int p = 0; p < P; ++p) {
            std::vector<double> att(4096);
            const int lo = glob ? 0 : std::max(0, p - g_ref_window + 1);
            for (int h = 0; h < 32; ++h) {
                const int kvh = h / 16;
                std::vector<double> s(p - lo + 1);
                double mx = -1e300;
                for (int j = lo; j <= p; ++j) {
                    double dot = 0;
                    for (int d = 0; d < 128; ++d) dot += qs[p][h * 128 + d] * K[l][j][kvh * 128 + d];
                    s[j - lo] = dot * kAttn;
                    mx        = std::max(mx, s[j - lo]);
                }
                double den = 0;
                for (double& t : s) { t = std::exp(t - mx); den += t; }
                for (int d = 0; d < 128; ++d) {
                    double acc = 0;
                    for (int j = lo; j <= p; ++j) acc += s[j - lo] * V[l][j][kvh * 128 + d];
                    const double g = gs[p][h * 128 + d];
                    att[h * 128 + d] = bf(acc / den * (1.0 / (1.0 + std::exp(-g))));
                }
            }
            auto o = ref_linear(L.o, att);
            auto a = ref_rmsnorm(o, L.post_attn, kPostEps, true);
            for (int i = 0; i < kHidden; ++i) x[p][i] = bf(x[p][i] + a[i]);
            const auto n2 = ref_rmsnorm(x[p], L.pre_ff, kEps, true);
            const auto gu = ref_linear(L.gate_up, n2);
            std::vector<double> h(kInter);
            for (int i = 0; i < kInter; ++i) {
                const double g = gu[i];
                h[i]           = bf(g / (1.0 + std::exp(-g)) * gu[kInter + i]);
            }
            const auto d  = ref_linear(L.down, h);
            const auto a2 = ref_rmsnorm(d, L.post_ff, kPostEps, true);
            for (int i = 0; i < kHidden; ++i) x[p][i] = bf(x[p][i] + a2[i]);
        }
    }
    out.layer_in.push_back(x);
    out.hidden = x;
    for (int p = 0; p < P; ++p) {
        const auto n  = ref_rmsnorm(x[p], m.final_norm, kEps, false);
        auto lg       = ref_linear(m.head, n);
        for (double& v : lg) v = bf(static_cast<double>(cap) * std::tanh(mult * v / cap));
        out.logits.push_back(std::move(lg));
    }
    return out;
}

// ---- device run -------------------------------------------------------------------------------
double rel_l2(const std::vector<double>& got, const std::vector<double>& ref) {
    double num = 0, den = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        num += (got[i] - ref[i]) * (got[i] - ref[i]);
        den += ref[i] * ref[i];
    }
    return std::sqrt(num / std::max(den, 1e-300));
}

struct Verdict {
    double worst_hidden = 0, worst_logits = 0;
    int argmax_mismatch = 0, columns = 0;
};

int run_case(bool int4, std::uint32_t seed, const char* label) {
    const Model model = make_model(seed);
    std::mt19937 rng(seed ^ 0x9e3779b9U);
    const std::vector<int> plan = {64, 80, 80, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                                   1,  1,  1,  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    const int P = std::accumulate(plan.begin(), plan.end(), 0);

    // Embedded prompt: N(0,1) rows -> the Op path applies muse_embed_norm; the oracle applies the
    // weightless norm per position.
    std::normal_distribution<float> nd(0.0F, 3.0F);
    std::vector<std::vector<double>> embedded(P);
    std::vector<float> raw(static_cast<std::size_t>(P) * kHidden);
    for (int p = 0; p < P; ++p) {
        std::vector<double> row(kHidden);
        for (int i = 0; i < kHidden; ++i) {
            const float v = bf16_to_f32(f32_to_bf16(nd(rng)));
            raw[static_cast<std::size_t>(p) * kHidden + i] = v;
            row[i] = v;
        }
        embedded[p] = ref_rmsnorm(row, model.embed_zero, kEps, true);
    }
    const RefResult ref = run_reference(model, embedded, int4, kMult, kCap);

    // KV storage: sliding ring per layer (lane 0 of 2 lanes, so the row index is exercised) and
    // one paged pool for the global layer with shuffled physical pages.
    const int lanes = 2, lane = 1;
    std::vector<DeviceBuffer> ring_k(4), ring_v(4);
    std::vector<MuseKvCacheView> views(4);
    const std::size_t ring_elems = 128ull * kRing * 2 * lanes;
    for (int l = 0; l < 3; ++l) {
        ring_k[l] = DeviceBuffer(ring_elems * 2);
        ring_v[l] = DeviceBuffer(ring_elems * 2);
        ring_k[l].fill(0xff);
        ring_v[l].fill(0xff);
        views[l].storage       = MuseKvStorage::SlidingRingBF16;
        views[l].k             = Tensor(ring_k[l].p, DType::BF16, {128, kRing, 2, lanes});
        views[l].v             = Tensor(ring_v[l].p, DType::BF16, {128, kRing, 2, lanes});
        views[l].ring_capacity = kRing;
    }
    const int logical = (P + 63) / 64, physical = logical + 3;
    std::vector<int> perm(physical);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<int> table(logical);
    for (int i = 0; i < logical; ++i) table[i] = perm[i];
    DeviceBuffer tables = to_device(table);
    DeviceBuffer gk, gv, gkm, gvm;
    {
        MuseKvCacheView& v = views[3];
        v.block_tables     = Tensor(tables.p, DType::I32, {logical, 1, 1, 1});
        if (!int4) {
            const std::size_t e = 128ull * 64 * physical * 2;
            gk = DeviceBuffer(e * 2);
            gv = DeviceBuffer(e * 2);
            gk.fill(0xff);
            gv.fill(0xff);
            v.storage = MuseKvStorage::PagedBF16;
            v.k       = Tensor(gk.p, DType::BF16, {128, 64, physical, 2});
            v.v       = Tensor(gv.p, DType::BF16, {128, 64, physical, 2});
        } else {
            const std::size_t c = 64ull * 64 * physical * 2, m = 8ull * 64 * physical * 2;
            gk  = DeviceBuffer(c);
            gv  = DeviceBuffer(c);
            gkm = DeviceBuffer(m * 2);
            gvm = DeviceBuffer(m * 2);
            gk.fill(0xff);
            gv.fill(0xff);
            gkm.fill(0xff);
            gvm.fill(0xff);
            v.storage = MuseKvStorage::PagedInt4G32;
            v.k       = Tensor(gk.p, DType::U8, {64, 64, physical, 2});
            v.v       = Tensor(gv.p, DType::U8, {64, 64, physical, 2});
            v.k_meta  = Tensor(gkm.p, DType::FP16, {8, 64, physical, 2});
            v.v_meta  = Tensor(gvm.p, DType::FP16, {8, 64, physical, 2});
        }
    }

    // Layer weights as Ops see them.
    std::vector<MuseLayerWeights> weights(kLayers);
    for (int l = 0; l < kLayers; ++l) {
        const LayerHost& L = model.layers[l];
        MuseLayerWeights& w = weights[l];
        const auto nt = [&](int i) { return Tensor(L.norm_dev[i].p, DType::BF16, {kHidden}); };
        w.input_norm = nt(0);
        w.post_attention_norm = nt(1);
        w.pre_feedforward_norm = nt(2);
        w.post_feedforward_norm = nt(3);
        w.q = L.q.w; w.k = L.k.w; w.v = L.v.w; w.gate = L.gate.w; w.o = L.o.w;
        w.gate_up = L.gate_up.w; w.down = L.down.w;
    }
    const Tensor zero_w(model.embed_zero_dev.p, DType::BF16, {kHidden});
    const Tensor final_w(model.final_norm_dev.p, DType::BF16, {kHidden});

    DeviceArena work(256ull << 20);
    DeviceBuffer logits_buf(static_cast<std::size_t>(kVocab) * 128 * 2);

    int failures = 0;
    Verdict verdict;
    std::vector<double> layer_worst(kLayers, 0.0);
    int pos = 0;
    for (int T : plan) {
        // Inputs for this call.
        std::vector<float> chunk(raw.begin() + static_cast<std::size_t>(pos) * kHidden,
                                 raw.begin() + static_cast<std::size_t>(pos + T) * kHidden);
        DeviceBuffer d_raw = to_device_bf16(chunk);
        std::vector<int> posv(T);
        std::iota(posv.begin(), posv.end(), pos);
        DeviceBuffer d_pos = to_device(posv);
        std::vector<int> rowv = {lane};
        DeviceBuffer d_rows = to_device(rowv);
        // Global layer addresses block-table row 0 and ring layers lane `lane`: rows differ per
        // layer kind, so build the paged rows tensor separately.
        std::vector<int> prow = {0};
        DeviceBuffer d_prow = to_device(prow);
        const Tensor positions(d_pos.p, DType::I32, {T, 1, 1, 1});
        const Tensor ring_rows(d_rows.p, DType::I32, {1, 1, 1, 1});
        const Tensor page_rows(d_prow.p, DType::I32, {1, 1, 1, 1});

        auto scope = work.scope();
        Tensor gathered(d_raw.p, DType::BF16, {kHidden, T});
        Tensor x = work.alloc(DType::BF16, {kHidden, T});
        muse_embed_norm(gathered, zero_w, static_cast<float>(kEps), x, nullptr);
        // Teacher forcing: every layer consumes the oracle's input for its layer, so the criterion
        // measures one layer's composition (norms, projections, rope, windowed attention against
        // the real cache history, gate, MLP) and not the depth-amplified chaos of a random model.
        const auto upload_in = [&](int l) {
            std::vector<float> h(static_cast<std::size_t>(kHidden) * T);
            for (int t = 0; t < T; ++t)
                for (int i = 0; i < kHidden; ++i)
                    h[static_cast<std::size_t>(t) * kHidden + i] =
                        static_cast<float>(ref.layer_in[l][pos + t][i]);
            DeviceBuffer d = to_device_bf16(h);
            cuda_check(cudaMemcpy(x.data, d.p, h.size() * 2, cudaMemcpyDeviceToDevice), "memcpy");
        };
        for (int l = 0; l < kLayers; ++l) {
            upload_in(l);
            MuseLayerGeometry g;
            g.hidden       = kHidden;
            g.intermediate = kInter;
            g.window       = kWindow;
            g.sliding      = !is_global(l);
            muse_layer(g, weights[l], T, 1, positions, g.sliding ? ring_rows : page_rows, views[l],
                       MuseAttentionEnvelope{static_cast<std::uint32_t>(pos + T)}, x, work, nullptr);
            cuda_synchronize();
            const auto out_l = from_device_bf16(x.data, static_cast<std::size_t>(kHidden) * T);
            for (int t = 0; t < T; ++t) {
                std::vector<double> gh(out_l.begin() + t * kHidden, out_l.begin() + (t + 1) * kHidden);
                layer_worst[l] = std::max(layer_worst[l], rel_l2(gh, ref.layer_in[l + 1][pos + t]));
            }
        }
        upload_in(kLayers);
        cuda_synchronize();
        const auto got_h = from_device_bf16(x.data, static_cast<std::size_t>(kHidden) * T);
        Tensor logits(logits_buf.p, DType::BF16, {kVocab, T});
        MuseHeadGeometry hg;
        hg.output_multiplier = kMult;
        hg.softcap           = kCap;
        muse_output_head(hg, final_w, model.head.w, x, logits, work, nullptr);
        cuda_synchronize();
        const auto got_l = from_device_bf16(logits_buf.p, static_cast<std::size_t>(kVocab) * T);
        for (int t = 0; t < T; ++t) {
            std::vector<double> gh(got_h.begin() + t * kHidden, got_h.begin() + (t + 1) * kHidden);
            std::vector<double> gl(got_l.begin() + t * kVocab, got_l.begin() + (t + 1) * kVocab);
            if (std::getenv("MUSE_TEST_VERBOSE") && (t < 4 || t == T - 1) && pos < 300) {
                std::printf("  pos %d hidden %.3e logits %.3e\n", pos + t,
                            rel_l2(gh, ref.hidden[pos + t]), rel_l2(gl, ref.logits[pos + t]));
            }
            verdict.worst_hidden = std::max(verdict.worst_hidden, rel_l2(gh, ref.hidden[pos + t]));
            verdict.worst_logits = std::max(verdict.worst_logits, rel_l2(gl, ref.logits[pos + t]));
            const auto am = [](const std::vector<double>& v) {
                return static_cast<int>(std::max_element(v.begin(), v.end()) - v.begin());
            };
            verdict.argmax_mismatch += am(gl) != am(ref.logits[pos + t]);
            ++verdict.columns;
            for (double v : gl) {
                if (!(std::fabs(v) <= kCap)) { ++failures; }
            }
        }
        pos += T;
    }
    std::printf("[%s] columns=%d worst hidden rel-L2=%.3e, worst logits rel-L2=%.3e, argmax "
                "mismatches=%d\n",
                label, verdict.columns, verdict.worst_hidden, verdict.worst_logits,
                verdict.argmax_mismatch);
    for (int l = 0; l < kLayers; ++l) {
        std::printf("  layer %d (%s): worst one-layer rel-L2 %.3e\n", l,
                    is_global(l) ? "global" : "sliding", layer_worst[l]);
        if (layer_worst[l] > 3e-2) {
            std::printf("FAIL [%s]: layer %d above the criterion (3e-2)\n", label, l);
            ++failures;
        }
    }
    if (verdict.worst_logits > 3e-2) {
        std::printf("FAIL [%s]: head above the criterion (3e-2)\n", label);
        ++failures;
    }
    return failures;
}

// The logit transform against an FP64 evaluation, including the saturated tails.
int softcap_case() {
    std::vector<float> in;
    for (float v = -400.0F; v <= 400.0F; v += 0.37F) in.push_back(bf16_to_f32(f32_to_bf16(v)));
    while (in.size() % 2) in.push_back(0.0F);
    DeviceBuffer d = to_device_bf16(in);
    Tensor t(d.p, DType::BF16, {static_cast<int>(in.size() / 2), 2});
    logit_softcap(t, kMult, kCap, nullptr);
    cuda_synchronize();
    const auto got = from_device_bf16(d, in.size());
    int failures   = 0;
    for (std::size_t i = 0; i < in.size(); ++i) {
        const double ref = kCap * std::tanh(static_cast<double>(kMult) * in[i] / kCap);
        // one BF16 rounding of an FP32 evaluation: 2^-8 relative plus FP32 slack
        if (std::fabs(got[i] - ref) > std::fabs(ref) * 0.00391 + 1e-4) {
            if (failures++ < 5) std::printf("softcap %g -> %g, want %g\n", in[i], got[i], ref);
        }
        if (std::fabs(got[i]) > kCap) { ++failures; }
    }
    std::printf("[logit_softcap] %zu values, failures=%d\n", in.size(), failures);
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no CUDA device\n";
        return 77;
    }
    int failures = 0;
    if (const char* env = std::getenv("MUSE_TEST_LAYERS")) { kLayers = std::atoi(env); }
    if (const char* env = std::getenv("MUSE_TEST_REF_WINDOW")) { g_ref_window = std::atoi(env); }
    try {
        failures += softcap_case();
        failures += run_case(false, 11, "paged-bf16 global");
        failures += run_case(true, 12, "paged-int4 global");
    } catch (const std::exception& e) {
        std::cerr << "exception: " << e.what() << "\n";
        return 1;
    }
    if (failures) {
        std::cerr << failures << " failures\n";
        return 1;
    }
    std::cout << "ninfer_muse_layers_test: OK\n";
    return 0;
}
