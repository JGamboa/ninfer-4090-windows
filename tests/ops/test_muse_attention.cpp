// Qualification for muse_qk_prepare and muse_attention (docs/maintainer/muse-attention.md).
//
// Oracles are test-owned FP64 evaluations of the complete formulas; packed cache bytes are
// decoded by test-owned INT4 / FP16 code. The attention oracle reads the cache only through that
// independent decoder.
#include "ninfer/ops/muse_attention.h"

#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::test;

namespace {

constexpr float kEps       = 1.0e-5F;
constexpr float kQScale    = 3.87F;
constexpr double kTheta    = 500000.0;
constexpr float kAttnScale = 0.08838834764831845F; // 128^-0.5
constexpr int kWindow      = 2048;
constexpr int kRing        = 4096;

// ---- test-owned FP16 codec ----------------------------------------------------------------
double half_to_double(std::uint16_t h) {
    const int sign = (h >> 15) & 1;
    const int exp  = (h >> 10) & 31;
    const int man  = h & 1023;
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
        const double q = std::nearbyint(std::ldexp(a, 24));
        return sign | static_cast<std::uint16_t>(q);
    }
    const int e    = std::ilogb(a);
    const double q = std::nearbyint(std::ldexp(a, 10 - e));
    return sign | static_cast<std::uint16_t>(((e + 15) << 10) + static_cast<int>(q) - 1024);
}

struct Int4Vector {
    std::uint8_t codes[64];
    std::uint16_t meta[8];
};

// Spec formula, FP32 arithmetic on the represented values.
Int4Vector quantize_int4(const float* x) {
    Int4Vector out{};
    for (int g = 0; g < 4; ++g) {
        float lo = x[32 * g], hi = x[32 * g];
        for (int i = 1; i < 32; ++i) {
            lo = std::min(lo, x[32 * g + i]);
            hi = std::max(hi, x[32 * g + i]);
        }
        const float span = (hi - lo > 0.0F) ? (hi - lo) : std::fabs(hi);
        const std::uint16_t sh = double_to_half_rne(std::max(span / 15.0F, 5.9604644775390625e-08F));
        const float s          = static_cast<float>(half_to_double(sh));
        const std::uint16_t oh = double_to_half_rne(lo / s);
        const float o          = static_cast<float>(half_to_double(oh));
        out.meta[2 * g]        = sh;
        out.meta[2 * g + 1]    = oh;
        for (int i = 0; i < 32; ++i) {
            const float t = std::nearbyint(x[32 * g + i] / s - o);
            const int c   = static_cast<int>(std::min(std::max(t, 0.0F), 15.0F));
            const int d   = 32 * g + i;
            if (d & 1) out.codes[d / 2] = static_cast<std::uint8_t>(out.codes[d / 2] | (c << 4));
            else out.codes[d / 2] = static_cast<std::uint8_t>(c);
        }
    }
    return out;
}

double decode_int4(const std::uint8_t* codes, const std::uint16_t* meta, int d) {
    const std::uint8_t byte = codes[d / 2];
    const int c             = (d & 1) ? (byte >> 4) : (byte & 15);
    const int g             = d / 32;
    return (c + half_to_double(meta[2 * g + 1])) * half_to_double(meta[2 * g]);
}

// ---- cache fixture --------------------------------------------------------------------------
struct CacheFixture {
    MuseKvStorage storage;
    int rows        = 1;
    int pages       = 0;
    int logical     = 0;
    std::vector<int> table; // [logical, rows]
    DeviceBuffer k, v, k_meta, v_meta, tables;
    MuseKvCacheView view;
    std::vector<int> row_tokens;

    CacheFixture(MuseKvStorage st, const std::vector<int>& tokens_per_row) : storage(st) {
        rows       = static_cast<int>(tokens_per_row.size());
        row_tokens = tokens_per_row;
        view.storage = st;
        if (st == MuseKvStorage::SlidingRingBF16) {
            const std::size_t elems = 128ull * kRing * 2 * rows;
            k = DeviceBuffer(elems * 2);
            v = DeviceBuffer(elems * 2);
            k.fill(0xff);
            v.fill(0xff);
            view.k = Tensor(k.p, DType::BF16, {128, kRing, 2, rows});
            view.v = Tensor(v.p, DType::BF16, {128, kRing, 2, rows});
            view.ring_capacity = kRing;
            return;
        }
        int total = 0;
        for (int t : tokens_per_row) {
            logical = std::max(logical, (t + 63) / 64);
            total += (t + 63) / 64;
        }
        pages = total + 3;
        std::vector<int> perm(pages);
        std::iota(perm.begin(), perm.end(), 0);
        std::mt19937 rng(77);
        std::shuffle(perm.begin(), perm.end(), rng);
        table.assign(static_cast<std::size_t>(logical) * rows, 0);
        int next = 0;
        for (int r = 0; r < rows; ++r)
            for (int b = 0; b < (tokens_per_row[r] + 63) / 64; ++b)
                table[static_cast<std::size_t>(r) * logical + b] = perm[next++];
        tables = to_device(table);
        view.block_tables = Tensor(tables.p, DType::I32, {logical, rows});
        const std::size_t vecs = 64ull * pages * 2;
        if (st == MuseKvStorage::PagedBF16) {
            k = DeviceBuffer(vecs * 256);
            v = DeviceBuffer(vecs * 256);
            k.fill(0xff);
            v.fill(0xff);
            view.k = Tensor(k.p, DType::BF16, {128, 64, pages, 2});
            view.v = Tensor(v.p, DType::BF16, {128, 64, pages, 2});
        } else {
            k = DeviceBuffer(vecs * 64);
            v = DeviceBuffer(vecs * 64);
            k_meta = DeviceBuffer(vecs * 16);
            v_meta = DeviceBuffer(vecs * 16);
            for (auto* b : {&k, &v, &k_meta, &v_meta}) b->fill(0xff);
            view.k      = Tensor(k.p, DType::U8, {64, 64, pages, 2});
            view.v      = Tensor(v.p, DType::U8, {64, 64, pages, 2});
            view.k_meta = Tensor(k_meta.p, DType::FP16, {8, 64, pages, 2});
            view.v_meta = Tensor(v_meta.p, DType::FP16, {8, 64, pages, 2});
        }
    }

    // Test-owned decode of position p, kv head h, row r, K (is_v=false) or V into 128 doubles.
    struct Host {
        std::vector<std::uint8_t> k, v, km, vm;
    };
    Host download() const {
        Host h;
        const auto grab = [](const DeviceBuffer& b) {
            std::vector<std::uint8_t> out(b.bytes);
            if (b.bytes) b.copy_to_host(out.data(), b.bytes);
            return out;
        };
        h.k = grab(k);
        h.v = grab(v);
        if (storage == MuseKvStorage::PagedInt4G32) {
            h.km = grab(k_meta);
            h.vm = grab(v_meta);
        }
        return h;
    }

    void decode(const Host& host, bool is_v, int row, int h, int p, double* out) const {
        const auto& plane = is_v ? host.v : host.k;
        if (storage == MuseKvStorage::SlidingRingBF16) {
            const std::size_t base =
                128ull * ((p % kRing) + static_cast<std::size_t>(kRing) * (h + 2 * row));
            for (int d = 0; d < 128; ++d) {
                std::uint16_t bits;
                std::memcpy(&bits, plane.data() + (base + d) * 2, 2);
                out[d] = bf16_to_f32(bits);
            }
            return;
        }
        const int page = table[static_cast<std::size_t>(row) * logical + p / 64];
        const std::size_t vec = (p % 64) + 64ull * (page + static_cast<std::size_t>(pages) * h);
        if (storage == MuseKvStorage::PagedBF16) {
            for (int d = 0; d < 128; ++d) {
                std::uint16_t bits;
                std::memcpy(&bits, plane.data() + (vec * 128 + d) * 2, 2);
                out[d] = bf16_to_f32(bits);
            }
            return;
        }
        const auto& meta = is_v ? host.vm : host.km;
        std::uint16_t m[8];
        std::memcpy(m, meta.data() + vec * 16, 16);
        for (int d = 0; d < 128; ++d) out[d] = decode_int4(plane.data() + vec * 64, m, d);
    }
};

struct Tokens {
    std::vector<float> q, k, v; // BF16-rounded host values, [d, head, t]
};

Tokens random_tokens(int n, std::uint32_t seed) {
    Tokens t;
    t.q.resize(static_cast<std::size_t>(n) * 32 * 128);
    t.k.resize(static_cast<std::size_t>(n) * 2 * 128);
    t.v.resize(static_cast<std::size_t>(n) * 2 * 128);
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0F, 1.0F);
    for (auto& x : t.q) x = nd(rng) * 2.0F + 0.3F;
    for (auto& x : t.k) x = nd(rng) * 1.5F - 0.2F;
    for (auto& x : t.v) x = nd(rng) * 0.7F + 0.1F;
    round_to_bf16(t.q);
    round_to_bf16(t.k);
    round_to_bf16(t.v);
    return t;
}

// One prepare call over n tokens [first, first+n) of one cache row (B=1).
void prepare_chunk(const CacheFixture& cache, int row, bool rope, const Tokens& tok, int first,
                   int n, void* q_out_device /*[128,32,n] or null*/, bool copy_q_back = false) {
    DeviceBuffer q = to_device_bf16(std::vector<float>(tok.q.begin() + static_cast<std::size_t>(first) * 4096,
                                                       tok.q.begin() + static_cast<std::size_t>(first + n) * 4096));
    DeviceBuffer k = to_device_bf16(std::vector<float>(tok.k.begin() + static_cast<std::size_t>(first) * 256,
                                                       tok.k.begin() + static_cast<std::size_t>(first + n) * 256));
    DeviceBuffer v = to_device_bf16(std::vector<float>(tok.v.begin() + static_cast<std::size_t>(first) * 256,
                                                       tok.v.begin() + static_cast<std::size_t>(first + n) * 256));
    std::vector<int> pos(n);
    std::iota(pos.begin(), pos.end(), first);
    DeviceBuffer dpos = to_device_i32(pos);
    DeviceBuffer drow = to_device_i32({row});
    Tensor tq(q.p, DType::BF16, {128, 32, n, 1});
    Tensor tk(k.p, DType::BF16, {128, 2, n, 1});
    Tensor tv(v.p, DType::BF16, {128, 2, n, 1});
    Tensor tpos(dpos.p, DType::I32, {n, 1});
    Tensor trow(drow.p, DType::I32, {1});
    MuseQkPrepareParams params;
    params.rope = rope;
    muse_qk_prepare(tpos, trow, tq, tk, tv, params, cache.view, nullptr);
    cuda_check_last_launch("prepare");
    cuda_synchronize();
    (void)copy_q_back;
    if (q_out_device != nullptr) {
        cuda_check(cudaMemcpy(q_out_device, q.p, static_cast<std::size_t>(n) * 4096 * 2,
                              cudaMemcpyDeviceToDevice),
                   "copy q");
    }
}


const char* name_of(MuseKvStorage s);

// A speculative verify block whose tail is not live repeats the last live position (with other
// K/V values). valid_columns must keep those columns out of the cache: the cache after a masked
// 6-column call (position of column 5 == position of column 4) is identical to the cache after a
// plain 5-column call, and without the mask the duplicate overwrites the live column (control).
int run_valid_columns_case(MuseKvStorage storage, int base) {
    const bool rope = storage == MuseKvStorage::SlidingRingBF16;
    const Tokens tok = random_tokens(6, 31337);
    const auto run = [&](bool masked, bool block_of_six) {
        CacheFixture cache(storage, {base + 8});
        const int n = block_of_six ? 6 : 5;
        DeviceBuffer q = to_device_bf16(std::vector<float>(tok.q.begin(), tok.q.begin() + static_cast<std::size_t>(n) * 4096));
        DeviceBuffer k = to_device_bf16(std::vector<float>(tok.k.begin(), tok.k.begin() + static_cast<std::size_t>(n) * 256));
        DeviceBuffer v = to_device_bf16(std::vector<float>(tok.v.begin(), tok.v.begin() + static_cast<std::size_t>(n) * 256));
        std::vector<int> pos(n);
        for (int i = 0; i < n; ++i) pos[i] = base + std::min(i, 4);
        DeviceBuffer dpos = to_device_i32(pos);
        DeviceBuffer drow = to_device_i32({0});
        DeviceBuffer dvalid = to_device_i32({5});
        Tensor tq(q.p, DType::BF16, {128, 32, n, 1});
        Tensor tk(k.p, DType::BF16, {128, 2, n, 1});
        Tensor tv(v.p, DType::BF16, {128, 2, n, 1});
        Tensor tpos(dpos.p, DType::I32, {n, 1});
        Tensor trow(drow.p, DType::I32, {1});
        Tensor tvalid(dvalid.p, DType::I32, {1});
        MuseQkPrepareParams params;
        params.rope = rope;
        if (masked) params.valid_columns = &tvalid;
        muse_qk_prepare(tpos, trow, tq, tk, tv, params, cache.view, nullptr);
        cuda_check_last_launch("prepare valid_columns");
        cuda_synchronize();
        const auto host = cache.download();
        std::vector<double> out;
        std::vector<double> one(128);
        for (int p = base; p <= base + 4; ++p)
            for (int h = 0; h < 2; ++h)
                for (const bool is_v : {false, true}) {
                    cache.decode(host, is_v, 0, h, p, one.data());
                    out.insert(out.end(), one.begin(), one.end());
                }
        return out;
    };
    const auto reference = run(false, false);
    const auto masked    = run(true, true);
    const auto unmasked  = run(false, true);
    int failures = 0;
    if (masked != reference) {
        std::cerr << "valid_columns " << name_of(storage) << " base=" << base
                  << ": masked cache differs from the 5-column call\n";
        ++failures;
    }
    if (unmasked == reference) {
        std::cerr << "valid_columns " << name_of(storage) << " base=" << base
                  << ": control failed (the duplicate position was not overwritten)\n";
        ++failures;
    }
    return failures;
}

// ---- attention conformance ---------------------------------------------------------------
// boundary=true: q is zeroed (uniform softmax) and V is huge exactly around the sliding-window
// edge, so a one-key off-by-one in either direction changes the output by O(1).
// edges=true exercises the operand ranges of the integer-code INT4 route (and, with the same
// data, the BF16 routes): K groups with zero span, with a tiny span on a large mean (large stored
// offset) and all-zero groups; |V| in the hundreds; query rows that are sharply peaked on one
// key, have one dominant dimension, are 1e-3 small or exactly zero.
int run_attention_case(const std::string& label, MuseKvStorage storage, const std::vector<int>& ctx,
                       int T, bool dense_check, bool boundary = false, bool edges = false) {
    const int B       = static_cast<int>(ctx.size());
    const bool global = storage != MuseKvStorage::SlidingRingBF16;
    const int window  = global ? 0 : kWindow;
    std::vector<int> total(B);
    for (int b = 0; b < B; ++b) total[b] = ctx[b] + T;
    CacheFixture cache(storage, total);

    std::vector<Tokens> tokens;
    DeviceBuffer q_dev(static_cast<std::size_t>(T) * B * 4096 * 2);
    for (int b = 0; b < B; ++b) {
        tokens.push_back(random_tokens(total[b], 1000 + b));
        if (boundary) {
            auto& tv = tokens.back().v;
            for (auto& x : tv) x = bf16_to_f32(f32_to_bf16(x * 0.01F));
            for (int pp = std::max(0, ctx[b] - 2052); pp <= std::min(total[b] - 1, ctx[b] - 2044); ++pp)
                for (int i = 0; i < 256; ++i)
                    tv[static_cast<std::size_t>(pp) * 256 + i] =
                        bf16_to_f32(f32_to_bf16(((pp % 3) - 1 + 0.25F * (i % 5)) * 1000.0F));
        }
        if (edges) {
            auto& tk = tokens.back().k;
            auto& tv = tokens.back().v;
            for (int pp = 0; pp < total[b]; ++pp)
                for (int h = 0; h < 2; ++h) {
                    const std::size_t base = (static_cast<std::size_t>(pp) * 2 + h) * 128;
                    for (int i = 0; i < 32; ++i) {
                        tk[base + i]      = (pp + h) % 2 ? 5.0F : -3.0F;
                        tk[base + 32 + i] = 4.0F + 2.0e-2F * static_cast<float>((i * 7 + pp) % 11);
                        if (pp % 3 == 0) tk[base + 64 + i] = 0.0F;
                    }
                }
            for (auto& x : tv) x *= 300.0F;
            round_to_bf16(tk);
            round_to_bf16(tv);
        }
        for (int first = 0; first < ctx[b];) {
            const int n = std::min(2048, ctx[b] - first);
            prepare_chunk(cache, b, !global, tokens[b], first, n, nullptr);
            first += n;
        }
        prepare_chunk(cache, b, !global, tokens[b], ctx[b], T,
                      static_cast<std::uint8_t*>(q_dev.p) +
                          static_cast<std::size_t>(b) * T * 4096 * 2);
    }

    if (boundary) cuda_check(cudaMemset(q_dev.p, 0, q_dev.bytes), "zero q");
    if (edges) {
        std::mt19937 qrng(99);
        std::normal_distribution<float> qn(0.0F, 1.0F);
        for (int b = 0; b < B; ++b) {
            std::vector<float> q = tokens[b].q;
            q.erase(q.begin(), q.begin() + static_cast<std::size_t>(ctx[b]) * 4096);
            for (int t = 0; t < T; ++t)
                for (int h = 0; h < 32; ++h) {
                    float* row = &q[(static_cast<std::size_t>(t) * 32 + h) * 128];
                    const int kind = (h + t) % 5;
                    if (kind == 0) { // peaked on one visible key of this KV head
                        const int key = static_cast<int>(qrng() % static_cast<unsigned>(ctx[b] + t + 1));
                        const float* kk = &tokens[b].k[(static_cast<std::size_t>(key) * 2 + h / 16) * 128];
                        double ss = 0;
                        for (int d = 0; d < 128; ++d) ss += static_cast<double>(kk[d]) * kk[d];
                        const float inv = static_cast<float>(3.87 / std::sqrt(ss / 128.0 + 1e-5));
                        for (int d = 0; d < 128; ++d) row[d] = kk[d] * inv;
                    } else if (kind == 1) { // one dominant dimension
                        for (int d = 0; d < 128; ++d) row[d] = 0.02F * qn(qrng);
                        row[(h * 37 + t) % 128] = 40.0F;
                    } else if (kind == 2) { // tiny row: nearly uniform softmax
                        for (int d = 0; d < 128; ++d) row[d] = 4.0e-3F * qn(qrng);
                    } else if (kind == 3) { // exactly zero
                        for (int d = 0; d < 128; ++d) row[d] = 0.0F;
                    } else { // ordinary normalized-scale row
                        for (int d = 0; d < 128; ++d) row[d] = 3.87F * qn(qrng);
                    }
                }
            round_to_bf16(q);
            DeviceBuffer staged = to_device_bf16(q);
            cuda_check(cudaMemcpy(static_cast<std::uint8_t*>(q_dev.p) +
                                      static_cast<std::size_t>(b) * T * 4096 * 2,
                                  staged.p, static_cast<std::size_t>(T) * 4096 * 2,
                                  cudaMemcpyDeviceToDevice),
                       "edge q");
        }
    }
    std::mt19937 rng(4242);
    std::normal_distribution<float> nd(0.0F, 2.0F);
    std::vector<float> gate(static_cast<std::size_t>(T) * B * 4096);
    for (auto& g : gate) g = nd(rng);
    round_to_bf16(gate);
    DeviceBuffer gate_dev = to_device_bf16(gate);
    std::vector<int> pos(static_cast<std::size_t>(T) * B);
    int max_keys = 1;
    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < T; ++t) pos[t + static_cast<std::size_t>(T) * b] = ctx[b] + t;
        max_keys = std::max(max_keys, total[b]);
    }
    DeviceBuffer pos_dev = to_device_i32(pos);
    std::vector<int> row_ids(B);
    std::iota(row_ids.begin(), row_ids.end(), 0);
    DeviceBuffer rows_dev = to_device_i32(row_ids);
    GuardedDeviceBuffer out_dev(static_cast<std::size_t>(T) * B * 4096 * 2);
    out_dev.fill(0x7f);

    Tensor tq(q_dev.p, DType::BF16, {128, 32, T, B});
    Tensor tg(gate_dev.p, DType::BF16, {128, 32, T, B});
    Tensor tpos(pos_dev.p, DType::I32, {T, B});
    Tensor trows(rows_dev.p, DType::I32, {B});
    Tensor tout(out_dev.data(), DType::BF16, {128, 32, T, B});
    MuseAttentionEnvelope env{static_cast<std::uint32_t>(max_keys)};
    const std::size_t cap = muse_attention_workspace_capacity_bytes(window, env, T, T, B);
    DeviceArena arena(std::max<std::size_t>(cap, 256));
    muse_attention(tq, tg, tpos, trows, cache.view, window, kAttnScale, env, arena, tout, nullptr);
    cuda_check_last_launch(label.c_str());
    cuda_synchronize();

    const std::size_t n_out = static_cast<std::size_t>(T) * B * 4096;
    const std::vector<double> got = from_device_bf16(out_dev.data(), n_out);
    const std::vector<double> qd  = from_device_bf16(q_dev, n_out);
    const auto host               = cache.download();

    int failures = out_dev.verify_guards(label);
    std::vector<double> g_sel, r_sel;
    std::vector<int> heads_sparse = {0, 15, 16, 31};
    std::vector<int> heads_all(32);
    std::iota(heads_all.begin(), heads_all.end(), 0);
    std::vector<double> K(128), V(128);
    for (int b = 0; b < B; ++b) {
        // Decode the visible key window once per kv head.
        const int lo_pos = window > 0 ? std::max(0, ctx[b] - window + 1) : 0;
        const int hi_pos = total[b] - 1;
        std::vector<std::vector<double>> Kd[2], Vd[2];
        for (int h = 0; h < 2; ++h) {
            for (int p = lo_pos; p <= hi_pos; ++p) {
                cache.decode(host, false, b, h, p, K.data());
                Kd[h].push_back(K);
                cache.decode(host, true, b, h, p, V.data());
                Vd[h].push_back(V);
            }
        }
        std::vector<int> cols;
        if (dense_check || T <= 16) {
            cols.resize(T);
            std::iota(cols.begin(), cols.end(), 0);
        } else {
            for (int c : {0, 1, 2, 7, 8, 9, 15, 16, 17, T / 2, T - 9, T - 2, T - 1}) {
                if (c >= 0 && c < T) cols.push_back(c);
            }
            for (int i = 0; i < 12; ++i) cols.push_back(static_cast<int>(rng() % T));
            std::sort(cols.begin(), cols.end());
            cols.erase(std::unique(cols.begin(), cols.end()), cols.end());
        }
        const auto& heads = (total[b] <= 2100 || T <= 8) && T * (hi_pos - lo_pos + 1) < 2'000'000
                                ? heads_all
                                : heads_sparse;
        for (int t : cols) {
            const int p = ctx[b] + t;
            for (int h : heads) {
                const int kvh = h / 16;
                const std::size_t qbase =
                    ((static_cast<std::size_t>(b) * T + t) * 32 + h) * 128;
                const int first = window > 0 ? std::max(0, p - window + 1) : 0;
                std::vector<double> score;
                double mx = -1e300;
                for (int j = first; j <= p; ++j) {
                    double s = 0;
                    const auto& kk = Kd[kvh][j - lo_pos];
                    for (int d = 0; d < 128; ++d) s += qd[qbase + d] * kk[d];
                    s *= kAttnScale;
                    score.push_back(s);
                    mx = std::max(mx, s);
                }
                double den = 0;
                std::vector<double> acc(128, 0.0);
                for (int j = first; j <= p; ++j) {
                    const double w = std::exp(score[j - first] - mx);
                    den += w;
                    const auto& vv = Vd[kvh][j - lo_pos];
                    for (int d = 0; d < 128; ++d) acc[d] += w * vv[d];
                }
                for (int d = 0; d < 128; ++d) {
                    const double gt = gate[qbase + d];
                    r_sel.push_back(acc[d] / den / (1.0 + std::exp(-gt)));
                    g_sel.push_back(got[qbase + d]);
                }
            }
        }
    }
    // Every output element must be finite (no garbage-cache NaN leaked, no unwritten output).
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) {
            std::cerr << label << ": non-finite output at " << i << '\n';
            ++failures;
            break;
        }
    }
    const ReductionCriterion crit{8.0e-3, 0.02, 0.03};
    failures += verify_reduction(label, g_sel, r_sel, crit);
    std::printf("  %-60s %s (%zu values)\n", label.c_str(), failures == 0 ? "ok" : "FAIL",
                g_sel.size());
    return failures;
}

// ---- prepare conformance ---------------------------------------------------------------
int run_prepare_case(const std::string& label, MuseKvStorage storage, bool rope, int T, int B,
                     const std::vector<int>& first_positions) {
    const bool ring = storage == MuseKvStorage::SlidingRingBF16;
    std::vector<int> total(B);
    for (int b = 0; b < B; ++b) total[b] = first_positions[b] + T;
    // Paged fixtures size the table for positions up to total; ring holds any position.
    CacheFixture cache(storage, total);
    Tokens tok = random_tokens(T * B, 31337 + T);
    std::vector<int> pos(static_cast<std::size_t>(T) * B);
    for (int b = 0; b < B; ++b)
        for (int t = 0; t < T; ++t) pos[t + static_cast<std::size_t>(T) * b] = first_positions[b] + t;
    std::vector<int> row_ids(B);
    std::iota(row_ids.begin(), row_ids.end(), 0);
    DeviceBuffer q = to_device_bf16(tok.q), k = to_device_bf16(tok.k), v = to_device_bf16(tok.v);
    DeviceBuffer dpos = to_device_i32(pos), drows = to_device_i32(row_ids);
    Tensor tq(q.p, DType::BF16, {128, 32, T, B});
    Tensor tk(k.p, DType::BF16, {128, 2, T, B});
    Tensor tv(v.p, DType::BF16, {128, 2, T, B});
    Tensor tpos(dpos.p, DType::I32, {T, B});
    Tensor trows(drows.p, DType::I32, {B});
    MuseQkPrepareParams params;
    params.rope = rope;
    muse_qk_prepare(tpos, trows, tq, tk, tv, params, cache.view, nullptr);
    cuda_check_last_launch(label.c_str());
    cuda_synchronize();

    int failures = 0;
    // Oracle: FP64 norm / scale / rotation.
    std::vector<double> ref_q(tok.q.size()), ref_k(tok.k.size());
    const auto norm_rope = [&](const float* x, int position, double scale, double* out) {
        double ss = 0;
        for (int d = 0; d < 128; ++d) ss += static_cast<double>(x[d]) * x[d];
        const double inv = 1.0 / std::sqrt(ss / 128.0 + static_cast<double>(kEps));
        double n[128];
        for (int d = 0; d < 128; ++d) n[d] = x[d] * inv * scale;
        if (!rope) {
            for (int d = 0; d < 128; ++d) out[d] = n[d];
            return;
        }
        for (int i = 0; i < 64; ++i) {
            const double ang = position * std::pow(kTheta, -2.0 * i / 128.0);
            out[i]      = n[i] * std::cos(ang) - n[i + 64] * std::sin(ang);
            out[i + 64] = n[i + 64] * std::cos(ang) + n[i] * std::sin(ang);
        }
    };
    for (int tb = 0; tb < T * B; ++tb) {
        for (int h = 0; h < 32; ++h)
            norm_rope(&tok.q[(static_cast<std::size_t>(tb) * 32 + h) * 128], pos[tb], kQScale,
                      &ref_q[(static_cast<std::size_t>(tb) * 32 + h) * 128]);
        for (int h = 0; h < 2; ++h)
            norm_rope(&tok.k[(static_cast<std::size_t>(tb) * 2 + h) * 128], pos[tb], 1.0,
                      &ref_k[(static_cast<std::size_t>(tb) * 2 + h) * 128]);
    }
    const PointwiseCriterion crit{2.0e-3, 8.0e-3}; // BF16 output rounding + FP32 arithmetic
    failures += verify_pointwise(label + " q", from_device_bf16(q, tok.q.size()), ref_q, crit);

    const auto host = cache.download();
    std::vector<double> got_k(tok.k.size()), got_v(tok.v.size()), exp_v(tok.v.size());
    std::vector<double> dec(128);
    // INT4 profile: compare codes exactly with the host quantizer applied to the same values.
    for (int b = 0; b < B; ++b)
        for (int t = 0; t < T; ++t)
            for (int h = 0; h < 2; ++h) {
                const std::size_t tb = static_cast<std::size_t>(t) + static_cast<std::size_t>(T) * b;
                const std::size_t base = (tb * 2 + h) * 128;
                cache.decode(host, false, b, h, pos[tb], dec.data());
                for (int d = 0; d < 128; ++d) got_k[base + d] = dec[d];
                cache.decode(host, true, b, h, pos[tb], dec.data());
                for (int d = 0; d < 128; ++d) got_v[base + d] = dec[d];
                for (int d = 0; d < 128; ++d) exp_v[base + d] = tok.v[base + d];
            }
    if (storage == MuseKvStorage::PagedInt4G32) {
        // V: exact codec check of every addressed vector.
        int bad = 0;
        for (int b = 0; b < B && !bad; ++b)
            for (int t = 0; t < T && !bad; ++t)
                for (int h = 0; h < 2 && !bad; ++h) {
                    const std::size_t tb = static_cast<std::size_t>(t) + static_cast<std::size_t>(T) * b;
                    const Int4Vector ev = quantize_int4(&tok.v[(tb * 2 + h) * 128]);
                    const int page = cache.table[static_cast<std::size_t>(b) * cache.logical + pos[tb] / 64];
                    const std::size_t vec = (pos[tb] % 64) + 64ull * (page + static_cast<std::size_t>(cache.pages) * h);
                    bad = std::memcmp(host.v.data() + vec * 64, ev.codes, 64) != 0 ||
                          std::memcmp(host.vm.data() + vec * 16, ev.meta, 16) != 0;
                }
        if (bad) {
            std::cerr << label << ": INT4 V codes/meta differ from the exact quantizer\n";
            ++failures;
        }
        // K: quantizer input is BF16(k'); the BF16 profile run provides exactly those bytes.
        CacheFixture bf16(MuseKvStorage::PagedBF16, total);
        DeviceBuffer q2 = to_device_bf16(tok.q);
        Tensor tq2(q2.p, DType::BF16, {128, 32, T, B});
        muse_qk_prepare(tpos, trows, tq2, tk, tv, params, bf16.view, nullptr);
        cuda_synchronize();
        const auto host2 = bf16.download();
        bad = 0;
        // Page tables are generated by the same seed, so positions map to identical pages.
        for (int b = 0; b < B && !bad; ++b)
            for (int t = 0; t < T && !bad; ++t)
                for (int h = 0; h < 2 && !bad; ++h) {
                    const std::size_t tb = static_cast<std::size_t>(t) + static_cast<std::size_t>(T) * b;
                    std::vector<double> kd(128);
                    bf16.decode(host2, false, b, h, pos[tb], kd.data());
                    float kf[128];
                    for (int d = 0; d < 128; ++d) kf[d] = static_cast<float>(kd[d]);
                    const Int4Vector ev = quantize_int4(kf);
                    const int page = cache.table[static_cast<std::size_t>(b) * cache.logical + pos[tb] / 64];
                    const std::size_t vec = (pos[tb] % 64) + 64ull * (page + static_cast<std::size_t>(cache.pages) * h);
                    bad = std::memcmp(host.k.data() + vec * 64, ev.codes, 64) != 0 ||
                          std::memcmp(host.km.data() + vec * 16, ev.meta, 16) != 0;
                    // And the BF16 K must itself match the FP64 oracle.
                    for (int d = 0; d < 128; ++d) got_k[(tb * 2 + h) * 128 + d] = kd[d];
                }
        if (bad) {
            std::cerr << label << ": INT4 K codes/meta differ from the exact quantizer\n";
            ++failures;
        }
        failures += verify_pointwise(label + " k(bf16 profile)", got_k, ref_k, crit);
    } else {
        failures += verify_pointwise(label + " k", got_k, ref_k, crit);
        failures += verify_exact((label + " v bits").c_str(), got_v, exp_v);
    }
    (void)ring;
    std::printf("  %-60s %s\n", label.c_str(), failures == 0 ? "ok" : "FAIL");
    return failures;
}

const char* name_of(MuseKvStorage s) {
    switch (s) {
    case MuseKvStorage::SlidingRingBF16: return "ring-bf16";
    case MuseKvStorage::PagedBF16: return "paged-bf16";
    case MuseKvStorage::PagedInt4G32: return "paged-int4";
    }
    return "?";
}

} // namespace

int main(int argc, char** argv) {
    if (cuda_unavailable()) {
        std::cout << "muse_attention: SKIP (no CUDA device)\n";
        return 77;
    }
    const bool quick = argc > 1 && std::string(argv[1]) == "--quick";
    int failures     = 0;

    std::puts("workspace capacity monotonic over T intervals");
    for (std::uint32_t window : {0u, 2048u}) {
        for (int B : {1, 3}) {
            const MuseAttentionEnvelope env{50000};
            const std::size_t all = muse_attention_workspace_capacity_bytes(window, env, 1, 16, B);
            for (int T = 1; T <= 16; ++T) {
                if (muse_attention_workspace_capacity_bytes(window, env, T, T, B) > all) {
                    std::cerr << "capacity interval smaller than exact T=" << T << '\n';
                    ++failures;
                }
            }
        }
    }

    std::puts("muse_qk_prepare");
    for (const auto st : {MuseKvStorage::SlidingRingBF16, MuseKvStorage::PagedBF16,
                          MuseKvStorage::PagedInt4G32}) {
        const bool rope = st == MuseKvStorage::SlidingRingBF16;
        for (int T : {1, 3, 8, 65, 2048}) {
            failures += run_prepare_case(std::string("prepare ") + name_of(st) + " T=" + std::to_string(T),
                                         st, rope, T, 1, {T == 1 ? 40000 : 0});
        }
        failures += run_prepare_case(std::string("prepare ") + name_of(st) + " B=3 T=4 mixed",
                                     st, rope, 4, 3, {0, 2045, 100000});
        if (st == MuseKvStorage::PagedBF16) {
            // NoPE with RoPE disabled on a ring is also valid; cover rope on a paged cache.
            failures += run_prepare_case("prepare paged-bf16 rope T=5", st, true, 5, 1, {1000});
        }
    }

    std::puts("muse_qk_prepare valid_columns");
    for (const auto st : {MuseKvStorage::SlidingRingBF16, MuseKvStorage::PagedBF16,
                          MuseKvStorage::PagedInt4G32}) {
        for (int base : {0, 61, 2046, 5000}) failures += run_valid_columns_case(st, base);
    }

    std::puts("muse_attention decode / speculative verify (T = 1..16 columns)");
    const std::vector<int> contexts = {1, 100, 2047, 2048, 2049, 5000, 40000};
    for (const auto st : {MuseKvStorage::SlidingRingBF16, MuseKvStorage::PagedBF16,
                          MuseKvStorage::PagedInt4G32}) {
        for (int ctx : contexts) {
            std::vector<int> ts = {1, 2, 3, 4, 5, 6, 7, 8, 12, 16};
            if (ctx >= 40000 || quick) ts = {1, 3, 8, 16};
            for (int T : ts) {
                failures += run_attention_case(std::string(name_of(st)) + " ctx=" + std::to_string(ctx) +
                                                   " T=" + std::to_string(T),
                                               st, {ctx}, T, true);
            }
        }
    }

    std::puts("muse_attention sliding-window boundary (uniform softmax, huge V at the edge)");
    for (int ctx : {2048, 2049, 2050, 2055, 5000, 40000}) {
        for (int T : {1, 2, 3, 8}) {
            failures += run_attention_case("ring-bf16 boundary ctx=" + std::to_string(ctx) +
                                               " T=" + std::to_string(T),
                                           MuseKvStorage::SlidingRingBF16, {ctx}, T, true, true);
        }
    }

    std::puts("muse_attention batched rows");
    for (const auto st : {MuseKvStorage::SlidingRingBF16, MuseKvStorage::PagedBF16,
                          MuseKvStorage::PagedInt4G32}) {
        failures += run_attention_case(std::string(name_of(st)) + " B=3 ctx={5,2048,3000} T=2", st,
                                       {5, 2048, 3000}, 2, true);
        // Speculative verify blocks of several lanes (the one-CTA-per-SM split plan).
        for (int T : {8, 16}) {
            failures += run_attention_case(std::string(name_of(st)) + " B=4 ctx={5,2048,3000,7000} T=" +
                                               std::to_string(T),
                                           st, {5, 2048, 3000, 7000}, T, true);
        }
    }

    std::puts("muse_attention operand-range edges (integer-code INT4 route and BF16 routes)");
    for (const auto st : {MuseKvStorage::SlidingRingBF16, MuseKvStorage::PagedBF16,
                          MuseKvStorage::PagedInt4G32}) {
        std::vector<std::pair<int, int>> shapes = {{0, 1},   {0, 8},    {31, 8},    {33, 16},
                                                   {700, 3}, {3000, 16}, {0, 300},  {5000, 600}};
        if (!quick) shapes.push_back({40000, 2048});
        for (auto [ctx, T] : shapes) {
            failures += run_attention_case(std::string(name_of(st)) + " edges ctx=" +
                                               std::to_string(ctx) + " T=" + std::to_string(T),
                                           st, {ctx}, T, false, false, true);
        }
        failures += run_attention_case(std::string(name_of(st)) + " edges B=4 ctx={5,2048,3000,7000} T=16",
                                       st, {5, 2048, 3000, 7000}, 16, false, false, true);
    }

    std::puts("muse_attention prefill chunks");
    for (const auto st : {MuseKvStorage::SlidingRingBF16, MuseKvStorage::PagedBF16,
                          MuseKvStorage::PagedInt4G32}) {
        const bool g = st != MuseKvStorage::SlidingRingBF16;
        std::vector<std::pair<int, int>> shapes = {{0, 1},    {0, 9},    {0, 100},   {0, 2048},
                                                   {1, 17},   {2047, 5},  {2048, 129}, {2040, 2048},
                                                   {5000, 1000}, {5000, 2048}};
        if (g) {
            shapes.push_back({40000, 300});
            // Long global contexts: many key stages per row and the 8-column tile of a full chunk.
            if (!quick) shapes.push_back({100000, 2048});
        }
        for (auto [ctx, T] : shapes) {
            if (quick && T == 2048 && ctx != 0) continue;
            failures += run_attention_case(std::string(name_of(st)) + " prefill ctx=" + std::to_string(ctx) +
                                               " T=" + std::to_string(T),
                                           st, {ctx}, T, false);
        }
    }

    std::cout << (failures == 0 ? "muse_attention: PASS\n" : "muse_attention: FAIL\n");
    return failures == 0 ? 0 : 1;
}
