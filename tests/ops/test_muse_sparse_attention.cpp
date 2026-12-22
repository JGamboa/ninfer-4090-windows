// Qualification for muse_key_summary_update and muse_sparse_attention
// (docs/maintainer/muse-attention.md, "Block-sparse global attention").
//
// Oracles are test-owned FP64 evaluations of the documented rules. Cache and summary bytes are
// decoded by test-owned INT4 / FP16 / BF16 code; the selection oracle reads the stored summary
// plane (the Op's input representation) and applies the tie rule (equal score -> lower block).
#include "ninfer/ops/muse_sparse_attention.h"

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

constexpr float kAttnScale = 0.08838834764831845F; // 128^-0.5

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

double decode_int4(const std::uint8_t* codes, const std::uint16_t* meta, int d) {
    const std::uint8_t byte = codes[d / 2];
    const int c             = (d & 1) ? (byte >> 4) : (byte & 15);
    const int g             = d / 32;
    return (c + half_to_double(meta[2 * g + 1])) * half_to_double(meta[2 * g]);
}

const char* name_of(MuseKvStorage s) {
    return s == MuseKvStorage::PagedBF16 ? "paged-bf16" : "paged-int4";
}

struct Fixture {
    MuseKvStorage storage;
    int rows    = 1;
    int pages   = 0;
    int logical = 0;
    int sub     = 1;
    std::vector<int> table; // [logical, rows]
    DeviceBuffer k, v, k_meta, v_meta, tables, summary;
    MuseKvCacheView view;
    Tensor summary_t;

    Fixture(MuseKvStorage st, const std::vector<int>& tokens_per_row, int sub_blocks)
        : storage(st), sub(sub_blocks) {
        rows = static_cast<int>(tokens_per_row.size());
        int total = 0;
        for (int t : tokens_per_row) {
            logical = std::max(logical, (t + 63) / 64);
            total += (t + 63) / 64;
        }
        pages = total + 3;
        std::vector<int> perm(pages);
        std::iota(perm.begin(), perm.end(), 0);
        std::mt19937 rng(91);
        std::shuffle(perm.begin(), perm.end(), rng);
        table.assign(static_cast<std::size_t>(logical) * rows, 0);
        int next = 0;
        for (int r = 0; r < rows; ++r)
            for (int b = 0; b < (tokens_per_row[r] + 63) / 64; ++b)
                table[static_cast<std::size_t>(r) * logical + b] = perm[next++];
        tables            = to_device(table);
        view.storage      = st;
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
            k      = DeviceBuffer(vecs * 64);
            v      = DeviceBuffer(vecs * 64);
            k_meta = DeviceBuffer(vecs * 16);
            v_meta = DeviceBuffer(vecs * 16);
            for (auto* b : {&k, &v, &k_meta, &v_meta}) b->fill(0xff);
            view.k      = Tensor(k.p, DType::U8, {64, 64, pages, 2});
            view.v      = Tensor(v.p, DType::U8, {64, 64, pages, 2});
            view.k_meta = Tensor(k_meta.p, DType::FP16, {8, 64, pages, 2});
            view.v_meta = Tensor(v_meta.p, DType::FP16, {8, 64, pages, 2});
        }
        // NaN pattern: a summary row that was never computed poisons any score that reads it.
        summary = DeviceBuffer(static_cast<std::size_t>(pages) * 2 * sub * 128 * 2);
        summary.fill(0xff);
        summary_t = Tensor(summary.p, DType::FP16, {128, sub, pages, 2});
    }

    struct Host {
        std::vector<std::uint8_t> k, v, km, vm, sum;
    };
    Host download() const {
        Host h;
        const auto grab = [](const DeviceBuffer& b) {
            std::vector<std::uint8_t> out(b.bytes);
            if (b.bytes) b.copy_to_host(out.data(), b.bytes);
            return out;
        };
        h.k   = grab(k);
        h.v   = grab(v);
        h.sum = grab(summary);
        if (storage == MuseKvStorage::PagedInt4G32) {
            h.km = grab(k_meta);
            h.vm = grab(v_meta);
        }
        return h;
    }

    int page_of(int row, int block) const {
        return table[static_cast<std::size_t>(row) * logical + block];
    }

    void decode(const Host& host, bool is_v, int row, int h, int p, double* out) const {
        const auto& plane     = is_v ? host.v : host.k;
        const std::size_t vec = (p % 64) + 64ull * (page_of(row, p / 64) + static_cast<std::size_t>(pages) * h);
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

    // Stored summary (mean key, 128 values) of sub-block s of a logical block.
    void decode_summary(const Host& host, int row, int h, int block, int s, double* out) const {
        const std::size_t base =
            128ull * (s + static_cast<std::size_t>(sub) * (page_of(row, block) + static_cast<std::size_t>(pages) * h));
        for (int e = 0; e < 128; ++e) {
            std::uint16_t bits;
            std::memcpy(&bits, host.sum.data() + (base + e) * 2, 2);
            out[e] = half_to_double(bits);
        }
    }
};

struct Tokens {
    std::vector<float> q, k, v; // BF16-rounded host values, [d, head, t]
};

// Keys carry a per-64-token-block center so block scores differ materially.
Tokens random_tokens(int n, std::uint32_t seed) {
    Tokens t;
    t.q.resize(static_cast<std::size_t>(n) * 32 * 128);
    t.k.resize(static_cast<std::size_t>(n) * 2 * 128);
    t.v.resize(static_cast<std::size_t>(n) * 2 * 128);
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0F, 1.0F);
    for (auto& x : t.q) x = nd(rng) * 2.0F + 0.3F;
    std::vector<float> center(256);
    for (int p = 0; p < n; ++p) {
        if (p % 64 == 0)
            for (auto& c : center) c = nd(rng) * 1.2F;
        for (int i = 0; i < 256; ++i) t.k[static_cast<std::size_t>(p) * 256 + i] = nd(rng) + center[i];
    }
    for (auto& x : t.v) x = nd(rng) * 0.7F + 0.1F;
    round_to_bf16(t.q);
    round_to_bf16(t.k);
    round_to_bf16(t.v);
    return t;
}

// muse_qk_prepare (NoPE) then muse_key_summary_update over tokens [first, first+n) of one row.
void append_chunk(Fixture& fx, int row, const Tokens& tok, int first, int n, void* q_out_device) {
    const auto slice = [&](const std::vector<float>& v, std::size_t per) {
        return std::vector<float>(v.begin() + static_cast<std::size_t>(first) * per,
                                  v.begin() + static_cast<std::size_t>(first + n) * per);
    };
    DeviceBuffer q = to_device_bf16(slice(tok.q, 4096));
    DeviceBuffer k = to_device_bf16(slice(tok.k, 256));
    DeviceBuffer v = to_device_bf16(slice(tok.v, 256));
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
    params.rope = false;
    muse_qk_prepare(tpos, trow, tq, tk, tv, params, fx.view, nullptr);
    muse_key_summary_update(tpos, trow, fx.view, {}, fx.summary_t, nullptr);
    cuda_check_last_launch("append");
    cuda_synchronize();
    if (q_out_device != nullptr) {
        cuda_check(cudaMemcpy(q_out_device, q.p, static_cast<std::size_t>(n) * 4096 * 2,
                              cudaMemcpyDeviceToDevice),
                   "copy q");
    }
}

// ---- summary -------------------------------------------------------------------------------
// Appends [0, total) in the given chunk sizes and checks every sub-block summary that holds at
// least one token against the FP64 rule; untouched rows must keep the fill pattern.
int run_summary_case(MuseKvStorage storage, int sub, const std::vector<int>& chunks) {
    int total = 0;
    for (int c : chunks) total += c;
    Fixture fx(storage, {total, total}, sub);
    int failures = 0;
    for (int row = 0; row < 2; ++row) {
        const Tokens tok = random_tokens(total, 300 + row);
        int first        = 0;
        for (int c : chunks) {
            append_chunk(fx, row, tok, first, c, nullptr);
            first += c;
        }
    }
    const auto host = fx.download();
    const int G     = 64 / sub;
    std::vector<double> got, ref;
    std::vector<double> K(128), S(128);
    std::vector<char> touched(static_cast<std::size_t>(fx.pages) * 2 * sub, 0);
    for (int row = 0; row < 2; ++row)
        for (int h = 0; h < 2; ++h)
            for (int sb = 0; sb * G < total; ++sb) {
                const int start = sb * G;
                const int end   = std::min(start + G, total);
                std::vector<double> sum(128, 0.0);
                for (int p = start; p < end; ++p) {
                    fx.decode(host, false, row, h, p, K.data());
                    for (int d = 0; d < 128; ++d) sum[d] += K[d];
                }
                const int block = start / 64;
                const int s     = (start % 64) / G;
                fx.decode_summary(host, row, h, block, s, S.data());
                touched[s + static_cast<std::size_t>(sub) * (fx.page_of(row, block) + static_cast<std::size_t>(fx.pages) * h)] = 1;
                for (int d = 0; d < 128; ++d) {
                    ref.push_back(sum[d] / (end - start));
                    got.push_back(S[d]);
                }
            }
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double tol = 1.1e-3 * std::fabs(ref[i]) + 1.0e-5;
        if (!(std::fabs(got[i] - ref[i]) <= tol)) {
            if (failures < 5)
                std::cerr << "summary mismatch at " << i << ": got " << got[i] << " ref " << ref[i] << '\n';
            ++failures;
        }
    }
    for (std::size_t row = 0; row < touched.size(); ++row) {
        if (touched[row]) continue;
        for (int e = 0; e < 256; ++e) {
            if (host.sum[row * 256 + e] != 0xff) {
                std::cerr << "summary row " << row << " written outside the touched set\n";
                ++failures;
                break;
            }
        }
    }
    std::printf("  summary %-10s R=%d chunks=%zu total=%-5d %s (%zu values)\n", name_of(storage), sub,
                chunks.size(), total, failures == 0 ? "ok" : "FAIL", ref.size());
    return failures;
}

// A speculative block with a dead tail writes only its live columns.
int run_summary_valid_columns(MuseKvStorage storage, int sub) {
    const int base = 150, live = 5, width = 9;
    Fixture masked(storage, {base + width}, sub);
    Fixture plain(storage, {base + width}, sub);
    const Tokens tok = random_tokens(base + width, 77);
    append_chunk(masked, 0, tok, 0, base, nullptr);
    append_chunk(plain, 0, tok, 0, base, nullptr);
    append_chunk(plain, 0, tok, base, live, nullptr);
    {
        // width columns: live ones sequential, the tail repeats the last live position.
        std::vector<float> q(static_cast<std::size_t>(width) * 4096), k(static_cast<std::size_t>(width) * 256),
            v(static_cast<std::size_t>(width) * 256);
        std::vector<int> pos(width);
        for (int t = 0; t < width; ++t) {
            const int src = base + std::min(t, live - 1) + (t >= live ? 1 : 0); // tail: other data
            pos[t]        = base + std::min(t, live - 1);
            std::copy_n(tok.q.begin() + static_cast<std::size_t>(src) * 4096, 4096, q.begin() + static_cast<std::size_t>(t) * 4096);
            std::copy_n(tok.k.begin() + static_cast<std::size_t>(src) * 256, 256, k.begin() + static_cast<std::size_t>(t) * 256);
            std::copy_n(tok.v.begin() + static_cast<std::size_t>(src) * 256, 256, v.begin() + static_cast<std::size_t>(t) * 256);
        }
        DeviceBuffer dq = to_device_bf16(q), dk = to_device_bf16(k), dv = to_device_bf16(v);
        DeviceBuffer dpos = to_device_i32(pos), drow = to_device_i32({0}), dvalid = to_device_i32({live});
        Tensor tq(dq.p, DType::BF16, {128, 32, width, 1}), tk(dk.p, DType::BF16, {128, 2, width, 1}),
            tv(dv.p, DType::BF16, {128, 2, width, 1});
        Tensor tpos(dpos.p, DType::I32, {width, 1}), trow(drow.p, DType::I32, {1}), tvalid(dvalid.p, DType::I32, {1});
        MuseQkPrepareParams params;
        params.rope          = false;
        params.valid_columns = &tvalid;
        muse_qk_prepare(tpos, trow, tq, tk, tv, params, masked.view, nullptr);
        MuseKeySummaryParams sp;
        sp.valid_columns = &tvalid;
        muse_key_summary_update(tpos, trow, masked.view, sp, masked.summary_t, nullptr);
        cuda_check_last_launch("masked append");
        cuda_synchronize();
    }
    const auto a = masked.download();
    const auto b = plain.download();
    int failures = 0;
    std::vector<double> sa(128), sb(128);
    for (int h = 0; h < 2; ++h)
        for (int block = 0; block <= (base + live - 1) / 64; ++block)
            for (int s = 0; s < sub; ++s) {
                if (block * 64 + s * (64 / sub) > base + live - 1) continue;
                masked.decode_summary(a, 0, h, block, s, sa.data());
                plain.decode_summary(b, 0, h, block, s, sb.data());
                for (int e = 0; e < 128; ++e)
                    if (!(sa[e] == sb[e])) ++failures;
            }
    std::printf("  summary valid_columns %-10s R=%d %s\n", name_of(storage), sub,
                failures == 0 ? "ok" : "FAIL");
    return failures;
}

// ---- sparse attention -------------------------------------------------------------------------
struct Case {
    MuseKvStorage storage = MuseKvStorage::PagedInt4G32;
    int sub               = 1;
    std::vector<int> ctx; // per row: tokens before the call
    int T                 = 1;
    MuseSparseSelection sel;
    int envelope_extra = 0; // envelope.max_keys beyond the last position + 1
    bool zero_q        = false; // exact score ties; V marks the blocks
    bool sample        = false; // check a sample of columns/heads only
    bool expect_shortlist = false; // the case must exercise the call shortlist
    // Data seed. A selection whose K-th and (K+1)-th oracle scores are closer than the FP16
    // summary / FP32 score resolution has no defined answer, so the driver moves to the next seed.
    std::uint32_t seed = 0;
};

constexpr int kAmbiguous = -1;

int tile_width(const MuseSparseSelection& sel, int T) {
    const int natural = T <= 1 ? 1 : T <= 2 ? 2 : T <= 4 ? 4 : 8;
    return std::min<int>(natural, static_cast<int>(sel.tile_columns));
}

int run_sparse_seed(const std::string& label, const Case& c) {
    const int B = static_cast<int>(c.ctx.size());
    const int T = c.T;
    std::vector<int> total(B);
    for (int b = 0; b < B; ++b) total[b] = c.ctx[b] + T;
    Fixture fx(c.storage, total, c.sub);

    DeviceBuffer q_dev(static_cast<std::size_t>(T) * B * 4096 * 2);
    for (int b = 0; b < B; ++b) {
        Tokens tok = random_tokens(total[b], 2000 + b + 1000 * c.seed);
        if (c.zero_q) {
            // Small V everywhere, one large marker value per block, so a wrong block is visible.
            for (int p = 0; p < total[b]; ++p)
                for (int i = 0; i < 256; ++i)
                    tok.v[static_cast<std::size_t>(p) * 256 + i] =
                        bf16_to_f32(f32_to_bf16(((p / 64) % 37 - 18) * 8.0F + 0.01F * (i % 7)));
        }
        for (int first = 0; first < c.ctx[b];) {
            const int n = std::min(1000, c.ctx[b] - first);
            append_chunk(fx, b, tok, first, n, nullptr);
            first += n;
        }
        append_chunk(fx, b, tok, c.ctx[b], T,
                     static_cast<std::uint8_t*>(q_dev.p) + static_cast<std::size_t>(b) * T * 4096 * 2);
    }
    if (c.zero_q) cuda_check(cudaMemset(q_dev.p, 0, q_dev.bytes), "zero q");

    std::mt19937 rng(515 + c.seed);
    std::normal_distribution<float> nd(0.0F, 2.0F);
    std::vector<float> gate(static_cast<std::size_t>(T) * B * 4096);
    for (auto& g : gate) g = nd(rng);
    round_to_bf16(gate);
    DeviceBuffer gate_dev = to_device_bf16(gate);
    std::vector<int> pos(static_cast<std::size_t>(T) * B);
    int max_keys = 1;
    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < T; ++t) pos[t + static_cast<std::size_t>(T) * b] = c.ctx[b] + t;
        max_keys = std::max(max_keys, total[b]);
    }
    max_keys += c.envelope_extra;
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
    const MuseAttentionEnvelope env{static_cast<std::uint32_t>(max_keys)};
    const std::size_t cap = muse_sparse_attention_workspace_capacity_bytes(c.sel, env, T, T, B);
    DeviceArena arena(std::max<std::size_t>(cap, 256));
    muse_sparse_attention(tq, tg, tpos, trows, fx.view, fx.summary_t, c.sel, kAttnScale, env, arena,
                          tout, nullptr);
    cuda_check_last_launch(label.c_str());
    cuda_synchronize();

    const std::size_t n_out       = static_cast<std::size_t>(T) * B * 4096;
    const std::vector<double> got = from_device_bf16(out_dev.data(), n_out);
    const std::vector<double> qd  = from_device_bf16(q_dev, n_out);
    const auto host               = fx.download();

    int failures     = out_dev.verify_guards(label);
    int sparse_tiles = 0;
    std::vector<double> g_sel, r_sel;
    const int W  = tile_width(c.sel, T);
    const int S  = static_cast<int>(c.sel.sink_blocks);
    const int Wb = static_cast<int>(c.sel.local_blocks);
    const int K  = static_cast<int>(c.sel.top_blocks);
    const int M  = static_cast<int>(c.sel.shortlist_blocks);
    int short_lists = 0;
    std::vector<double> sum(128), Kv(128), Vv(128);
    // score[i] = sum_r sum_s exp(u[r, cand[i], s]) / Z[r] over the rows (16 query heads of kv
    // head kvh) of the given columns; Z[r] over every candidate and sub-block.
    const auto block_scores = [&](const std::vector<int>& cand, const std::vector<int>& cols, int b,
                                  int kvh) {
        const int rows  = static_cast<int>(cols.size()) * 16;
        const int nkeys = static_cast<int>(cand.size()) * c.sub;
        std::vector<double> u(static_cast<std::size_t>(rows) * nkeys);
        for (std::size_t ci = 0; ci < cand.size(); ++ci)
            for (int s = 0; s < c.sub; ++s) {
                fx.decode_summary(host, b, kvh, cand[ci], s, sum.data());
                for (int r = 0; r < rows; ++r) {
                    const int head       = kvh * 16 + r % 16;
                    const std::size_t qb = ((static_cast<std::size_t>(b) * T + cols[r / 16]) * 32 + head) * 128;
                    double acc = 0;
                    for (int d = 0; d < 128; ++d) acc += qd[qb + d] * sum[d];
                    u[static_cast<std::size_t>(r) * nkeys + ci * c.sub + s] = acc * kAttnScale;
                }
            }
        std::vector<double> score(cand.size(), 0.0);
        for (int r = 0; r < rows; ++r) {
            const double* ur = u.data() + static_cast<std::size_t>(r) * nkeys;
            const double mx  = *std::max_element(ur, ur + nkeys);
            double z         = 0;
            for (int i = 0; i < nkeys; ++i) z += std::exp(ur[i] - mx);
            for (int i = 0; i < nkeys; ++i) score[i / c.sub] += std::exp(ur[i] - mx) / z;
        }
        return score;
    };
    // The k candidates of largest score in ascending block order (equal scores: lower block).
    // False when the k-th and (k+1)-th scores are too close to define the answer.
    const auto pick_top = [&](const std::vector<double>& score, const std::vector<int>& cand, int k,
                              std::vector<int>& out) {
        std::vector<int> order(cand.size());
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return score[x] > score[y]; });
        if (!c.zero_q) {
            const double gap = (score[order[k - 1]] - score[order[k]]) / score[order[k - 1]];
            if (gap < 1.0e-3) { return false; }
        } else if (score[order[0]] != score[order.back()]) {
            std::cerr << label << ": tie case does not tie in the oracle\n";
            ++failures;
        }
        std::vector<int> chosen(order.begin(), order.begin() + k);
        std::sort(chosen.begin(), chosen.end());
        out.clear();
        for (int i : chosen) out.push_back(cand[i]);
        return true;
    };
    for (int b = 0; b < B; ++b) {
        std::vector<int> shortlist[2];
        std::vector<int> tiles;
        for (int t0 = 0; t0 < T; t0 += W) tiles.push_back(t0);
        if (c.sample && tiles.size() > 10) {
            std::vector<int> pick = {tiles[0], tiles[1], tiles[tiles.size() / 2], tiles[tiles.size() - 2], tiles.back()};
            for (int i = 0; i < 5; ++i) pick.push_back(tiles[rng() % tiles.size()]);
            std::sort(pick.begin(), pick.end());
            pick.erase(std::unique(pick.begin(), pick.end()), pick.end());
            tiles = pick;
        }
        for (int t0 : tiles) {
            const int ncols  = std::min(W, T - t0);
            const int pfirst = c.ctx[b] + t0;
            const int plast  = pfirst + ncols - 1;
            const int lb     = std::max(0, pfirst / 64 - Wb + 1);
            for (int kvh = 0; kvh < 2; ++kvh) {
                std::vector<int> blocks;
                for (int i = 0; i < std::min(S, lb); ++i) blocks.push_back(i);
                // Candidates: [S, lb), or the call shortlist plus the blocks that left the local
                // window since the call's first position.
                std::vector<int> cand;
                const int l0 = std::max(0, c.ctx[b] / 64 - Wb + 1);
                if (M > 0 && T > kMuseSparseFixedSequenceTokens && l0 - S > M) {
                    if (shortlist[kvh].empty()) {
                        std::vector<int> c0, cols;
                        for (int i = S; i < l0; ++i) c0.push_back(i);
                        for (int i = 0; i < 16; ++i) cols.push_back(i * (T / 16));
                        const std::vector<double> score = block_scores(c0, cols, b, kvh);
                        if (!pick_top(score, c0, M, shortlist[kvh])) { return kAmbiguous; }
                        ++short_lists;
                    }
                    cand = shortlist[kvh];
                    for (int i = std::max(l0, S); i < lb; ++i) cand.push_back(i);
                } else {
                    for (int i = S; i < lb; ++i) cand.push_back(i);
                }
                if (static_cast<int>(cand.size()) <= K) {
                    blocks.insert(blocks.end(), cand.begin(), cand.end());
                } else {
                    ++sparse_tiles;
                    std::vector<int> cols, chosen;
                    for (int col = t0; col < t0 + ncols; ++col) cols.push_back(col);
                    const std::vector<double> score = block_scores(cand, cols, b, kvh);
                    if (!pick_top(score, cand, K, chosen)) { return kAmbiguous; }
                    blocks.insert(blocks.end(), chosen.begin(), chosen.end());
                }
                for (int i = lb; i <= plast / 64; ++i) blocks.push_back(i);

                // Decode the attended keys once.
                std::vector<int> key_pos;
                std::vector<std::vector<double>> Kd, Vd;
                for (int blk : blocks)
                    for (int p = blk * 64; p < blk * 64 + 64 && p <= plast; ++p) {
                        fx.decode(host, false, b, kvh, p, Kv.data());
                        fx.decode(host, true, b, kvh, p, Vv.data());
                        key_pos.push_back(p);
                        Kd.push_back(Kv);
                        Vd.push_back(Vv);
                    }
                std::vector<int> heads;
                if (c.sample) heads = {0, 15};
                else
                    for (int i = 0; i < 16; ++i) heads.push_back(i);
                for (int col = t0; col < t0 + ncols; ++col) {
                    const int p = c.ctx[b] + col;
                    for (int hh : heads) {
                        const int head       = kvh * 16 + hh;
                        const std::size_t qb = ((static_cast<std::size_t>(b) * T + col) * 32 + head) * 128;
                        std::vector<double> sc(key_pos.size(), -1e300);
                        double mx = -1e300;
                        for (std::size_t j = 0; j < key_pos.size(); ++j) {
                            if (key_pos[j] > p) continue;
                            double s = 0;
                            for (int d = 0; d < 128; ++d) s += qd[qb + d] * Kd[j][d];
                            sc[j] = s * kAttnScale;
                            mx    = std::max(mx, sc[j]);
                        }
                        double den = 0;
                        std::vector<double> acc(128, 0.0);
                        for (std::size_t j = 0; j < key_pos.size(); ++j) {
                            if (key_pos[j] > p) continue;
                            const double w = std::exp(sc[j] - mx);
                            den += w;
                            for (int d = 0; d < 128; ++d) acc[d] += w * Vd[j][d];
                        }
                        for (int d = 0; d < 128; ++d) {
                            r_sel.push_back(acc[d] / den / (1.0 + std::exp(-static_cast<double>(gate[qb + d]))));
                            g_sel.push_back(got[qb + d]);
                        }
                    }
                }
            }
        }
    }
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) {
            std::cerr << label << ": non-finite output at " << i << '\n';
            ++failures;
            break;
        }
    }
    const ReductionCriterion crit{8.0e-3, 0.02, 0.03};
    failures += verify_reduction(label, g_sel, r_sel, crit);
    if (c.expect_shortlist && short_lists == 0) {
        std::cerr << label << ": the case does not reach the shortlist rule\n";
        ++failures;
    }
    std::printf("  %-66s %s (%zu values, %d sparse tile-heads, %d shortlists, seed %u)\n",
                label.c_str(), failures == 0 ? "ok" : "FAIL", g_sel.size(), sparse_tiles, short_lists,
                c.seed);
    return failures;
}

int run_sparse_case(const std::string& label, Case c) {
    for (c.seed = 0; c.seed < 8; ++c.seed) {
        const int failures = run_sparse_seed(label, c);
        if (failures != kAmbiguous) { return failures; }
    }
    std::printf("  %-66s FAIL (no seed with an unambiguous selection)\n", label.c_str());
    return 1;
}

} // namespace

int main(int argc, char** argv) {
    if (cuda_unavailable()) {
        std::cout << "CUDA unavailable; skipping muse sparse attention tests\n";
        return 0;
    }
    const bool quick = argc > 1 && std::string(argv[1]) == "--quick";
    int failures     = 0;
    const MuseKvStorage storages[] = {MuseKvStorage::PagedBF16, MuseKvStorage::PagedInt4G32};

    std::printf("muse_key_summary_update\n");
    for (MuseKvStorage st : storages)
        for (int sub : {1, 2, 4}) {
            failures += run_summary_case(st, sub, {1, 1, 1, 13, 48, 1, 63, 64, 65, 200, 7});
            failures += run_summary_case(st, sub, {300, 1, 1, 1, 30});
            failures += run_summary_case(st, sub, {2048, 5});
            failures += run_summary_valid_columns(st, sub);
        }

    std::printf("muse_sparse_attention\n");
    for (MuseKvStorage st : storages) {
        const std::string sn = name_of(st);
        for (int sub : {1, 2, 4}) {
            const std::string tag = sn + " R=" + std::to_string(sub);
            // Decode shapes; small budgets so 3000 tokens is deep in the sparse regime.
            for (int T : {1, 2, 3, 5, 8, 12, 16}) {
                Case c;
                c.storage = st;
                c.sub     = sub;
                c.ctx     = {3000};
                c.T       = T;
                c.sel     = {4, 1, 2, 8};
                failures += run_sparse_case(tag + " decode ctx=3000 K4 S1 W2 T=" + std::to_string(T), c);
            }
            {
                Case c;
                c.storage = st;
                c.sub     = sub;
                c.ctx     = {3000, 517, 64, 1999};
                c.T       = 5;
                c.sel     = {6, 2, 3, 8};
                failures += run_sparse_case(tag + " batch ctx={3000,517,64,1999} K6 S2 W3 T=5", c);
                c.sel.tile_columns = 1;
                failures += run_sparse_case(tag + " batch per-column selection", c);
                c.sel.tile_columns = 2;
                c.envelope_extra   = 100000;
                failures += run_sparse_case(tag + " batch tile=2, wide envelope", c);
            }
            {
                // Block and budget boundaries: the first query block boundary and |candidates| = K, K+1.
                for (int ctx : {63, 64, 447, 448, 511, 512, 513, 575, 576}) {
                    Case c;
                    c.storage = st;
                    c.sub     = sub;
                    c.ctx     = {ctx};
                    c.T       = 3;
                    c.sel     = {4, 1, 3, 8};
                    c.envelope_extra = 4096;
                    failures += run_sparse_case(tag + " boundary ctx=" + std::to_string(ctx) + " K4 S1 W3 T=3", c);
                }
                // Envelopes inside the budget: the decode shape keeps the sparse kernel sequence
                // (it must attend every key), the prefill shape runs muse_attention.
                for (int T : {1, 16, 17, 200}) {
                    Case c;
                    c.storage = st;
                    c.sub     = sub;
                    c.ctx     = {300};
                    c.T       = T;
                    c.sel     = {8, 1, 3, 8};
                    c.sample  = T > 16;
                    failures += run_sparse_case(tag + " in-budget envelope ctx=300 T=" + std::to_string(T), c);
                }
            }
            // Call shortlist (M = 12 of the call's candidates, then K = 4 per tile): chunks whose
            // tiles gain candidates that leave the local window during the call, a batch whose
            // second row is inside the shortlist (|C0| <= M), equal scores, and decode shapes,
            // which do not use the shortlist.
            {
                Case c;
                c.storage = st;
                c.sub     = sub;
                c.sel     = {4, 1, 2, 8, 12};
                c.sample  = true;
                c.expect_shortlist = true;
                c.ctx = {3001};
                c.T   = 333;
                failures += run_sparse_case(tag + " shortlist M12 K4 prefill T=333 ctx=3001", c);
                c.ctx = {2990, 700};
                c.T   = 40;
                failures += run_sparse_case(tag + " shortlist M12 K4 T=40 ctx={2990,700}", c);
                c.ctx = {1990};
                c.T   = 17;
                c.sel = {4, 0, 1, 8, 6};
                failures += run_sparse_case(tag + " shortlist M6 K4 S0 W1 T=17 ctx=1990", c);
                c.ctx    = {2500};
                c.T      = 200;
                c.sel    = {5, 1, 2, 8, 9};
                c.zero_q = true;
                failures += run_sparse_case(tag + " shortlist equal scores resolve to the lowest blocks", c);
                c.zero_q = false;
                c.expect_shortlist = false;
                c.sample = false;
                c.ctx    = {3000};
                c.T      = 16;
                c.sel    = {4, 1, 2, 8, 12};
                failures += run_sparse_case(tag + " shortlist set, decode shape T=16 ctx=3000", c);
            }
            {
                Case c;
                c.storage = st;
                c.sub     = sub;
                c.ctx     = {2500};
                c.T       = 4;
                c.sel     = {5, 0, 1, 8};
                failures += run_sparse_case(tag + " no sink, one local block", c);
                c.zero_q = true;
                c.sel    = {5, 1, 2, 8};
                failures += run_sparse_case(tag + " equal scores resolve to the lowest blocks", c);
            }
            {
                // Prefill chunks: causal inside the chunk, exact tiles followed by sparse tiles.
                Case c;
                c.storage = st;
                c.sub     = sub;
                c.ctx     = {0};
                c.T       = 900;
                c.sel     = {4, 1, 2, 8};
                c.sample  = true;
                failures += run_sparse_case(tag + " prefill T=900 ctx=0", c);
                c.ctx = {3001};
                c.T   = 333;
                failures += run_sparse_case(tag + " prefill T=333 ctx=3001", c);
            }
        }
        if (!quick) {
            Case c;
            c.storage = st;
            c.sub     = 1;
            c.ctx     = {40000};
            c.T       = 8;
            c.sel     = {32, 1, 8, 8};
            c.sample  = true;
            failures += run_sparse_case(sn + " decode ctx=40000 K32 S1 W8 T=8", c);
            c.T = 1;
            failures += run_sparse_case(sn + " decode ctx=40000 K32 S1 W8 T=1", c);
            c.ctx = {40000, 20000};
            c.T   = 16;
            c.sub = 4;
            failures += run_sparse_case(sn + " verify ctx={40000,20000} K32 S1 W8 T=16 R=4", c);
            c.ctx = {38000};
            c.T   = 2048;
            c.sub = 1;
            failures += run_sparse_case(sn + " prefill T=2048 ctx=38000 K32 S1 W8", c);
        }
    }

    // Workspace capacity over an interval bounds every exact-T capacity; exactness predicate.
    {
        const MuseSparseSelection sel{64, 1, 8, 8};
        const MuseAttentionEnvelope env{200000};
        const std::size_t all = muse_sparse_attention_workspace_capacity_bytes(sel, env, 1, 64, 4);
        bool ok               = true;
        for (int t = 1; t <= 64; ++t)
            ok = ok && muse_sparse_attention_workspace_capacity_bytes(sel, env, t, t, 4) <= all;
        // 73 blocks: sink 1 + local 8 + 64 candidates.
        ok = ok && muse_sparse_attention_is_exact(sel, MuseAttentionEnvelope{73 * 64});
        ok = ok && !muse_sparse_attention_is_exact(sel, MuseAttentionEnvelope{73 * 64 + 1});
        std::printf("  workspace interval / exactness predicate %s\n", ok ? "ok" : "FAIL");
        failures += ok ? 0 : 1;
    }

    std::printf("%s (%d failures)\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
