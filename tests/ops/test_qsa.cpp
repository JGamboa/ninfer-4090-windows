// Derived from sybrix ninfer-flash-next@a2fd69b (Apache-2.0): tests/ops/test_qsa.cpp.
// Changes: pooled-key plane maintained by qsa_index_append (pooled plane, rollback and boundary cases), Hq 16 / Hkv 2, MSVC-portable popcount, whole-path FP64 oracle cases (extents 2000..40000, paged shuffled rows, prefill chunks), tie-order case, --bench mode, workspace arg for sparse attention.
#include "ninfer/ops/qsa.h"
#include "ninfer/ops/softmax_attention.h"
#include "ops/op_tester.h"

#include <array>
#include <bit>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr int kDi = 128, kHi = 4, kRatio = 4, kBudget = 512, kRotary = 64;
constexpr float kTheta = 1.0e7F, kEps = 1.0e-6F;
constexpr int kPage = kPagedKVPageSize;

float bfr(double x) { return bf16_to_f32(f32_to_bf16(static_cast<float>(x))); }

std::vector<std::uint16_t> bits(const std::vector<float>& v) {
    std::vector<std::uint16_t> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) out[i] = f32_to_bf16(v[i]);
    return out;
}

// Mirror of the contract's rounding points: BF16 norm output, BF16 cos/sin and BF16 products.
// pos[a] is the RoPE position of axis a; pair i rotates with axis i%3 (Text MRoPE).
std::vector<float> norm_rope(const float* x, const std::vector<float>& w,
                             std::array<std::int64_t, 3> pos) {
    double sum = 0;
    for (int d = 0; d < kDi; ++d) sum += double(x[d]) * x[d];
    const double inv = 1.0 / std::sqrt(sum / kDi + kEps);
    std::vector<float> n(kDi), out(kDi);
    for (int d = 0; d < kDi; ++d) n[d] = bfr(x[d] * inv * (1.0 + w[d]));
    for (int d = 0; d < kDi; ++d) {
        if (d >= kRotary) {
            out[d] = n[d];
            continue;
        }
        const int half = kRotary / 2, pair = d < half ? d : d - half;
        const float inv_freq = 1.0f / std::pow(kTheta, float(2 * pair) / kRotary);
        const float angle    = float(pos[pair % 3]) * inv_freq;
        const float c = bfr(std::cos(angle)), s = bfr(std::sin(angle));
        const float rotated = d < half ? -n[d + half] : n[d - half];
        out[d]              = bfr(bfr(double(n[d]) * c) + bfr(double(rotated) * s));
    }
    return out;
}

std::vector<float> norm_rope(const float* x, const std::vector<float>& w, std::int64_t pos) {
    return norm_rope(x, w, std::array<std::int64_t, 3>{pos, pos, pos});
}

struct Cache {
    int pages = 0, logical = 0, rows = 0;
    std::vector<int> table; // [logical, rows], row-major by row
    int slot(int row, std::int64_t pos) const {
        return table[row * logical + int(pos / kPage)] * kPage + int(pos % kPage);
    }
};

// Pooled-key plane of a cache: BF16 [Di/R, 64, 1, pages].
std::size_t pooled_bytes(const Cache& c) { return std::size_t(c.pages) * (kPage / kRatio) * kDi * 2; }

// Pooled vector of block b of `row` as stored on the device.
std::vector<float> stored_pooled(const std::vector<std::uint16_t>& plane, const Cache& c, int row, int b) {
    const int per_page = kPage / kRatio;
    const std::size_t at =
        (std::size_t(c.table[row * c.logical + b / per_page]) * per_page + b % per_page) * kDi;
    std::vector<float> out(kDi);
    for (int d = 0; d < kDi; ++d) out[d] = bf16_to_f32(plane[at + d]);
    return out;
}

Cache make_cache(int rows, int logical, std::mt19937& rng) {
    Cache c;
    c.rows = rows, c.logical = logical, c.pages = rows * logical;
    std::vector<int> ids(c.pages);
    std::iota(ids.begin(), ids.end(), 0);
    std::shuffle(ids.begin(), ids.end(), rng);
    c.table = ids;
    return c;
}

int prepare_query_case(std::mt19937& rng) {
    const int width = 37, seqs = 2;
    std::vector<float> q(std::size_t(kDi) * kHi * width * seqs), w(kDi);
    std::vector<int> pos(width * seqs);
    std::uniform_real_distribution<float> u(-3, 3);
    for (auto& v : q) v = bfr(u(rng));
    for (auto& v : w) v = bfr(u(rng) * 0.1f);
    for (int i = 0; i < width * seqs; ++i) pos[i] = 1000 + 97 * i;
    std::vector<double> expected(q.size());
    for (std::size_t v = 0; v < q.size() / kDi; ++v) {
        const auto r = norm_rope(&q[v * kDi], w, pos[v / kHi]);
        for (int d = 0; d < kDi; ++d) expected[v * kDi + d] = r[d];
    }
    auto dq = to_device(bits(q)), dw = to_device(bits(w)), dp = to_device_i32(pos);
    GuardedDeviceBuffer dout(q.size() * 2);
    Tensor tq(dq.p, DType::BF16, {kDi, kHi, width, seqs}), tw(dw.p, DType::BF16, {kDi});
    Tensor tp(dp.p, DType::I32, {width, seqs}), to(dout.data(), DType::BF16, {kDi, kHi, width, seqs});
    ops::qsa_prepare_query(tq, tw, tp, kRotary, kTheta, kEps, to, nullptr);
    cuda_synchronize();
    return verify_pointwise("qsa_prepare_query", from_device_bf16(dout.data(), q.size()), expected,
                            PointwiseCriterion{2.0e-3, 1.6e-2}) +
           dout.verify_guards("qsa_prepare_query");
}

// Multimodal query positions: [T,3] axis-major with distinct axes per column.
int prepare_query_mrope_case(std::mt19937& rng) {
    const int width = 19, seqs = 2, columns = width * seqs;
    std::vector<float> q(std::size_t(kDi) * kHi * columns), w(kDi);
    std::vector<int> pos(3 * columns);
    std::uniform_real_distribution<float> u(-3, 3);
    std::uniform_int_distribution<int> p(0, 5000);
    for (auto& v : q) v = bfr(u(rng));
    for (auto& v : w) v = bfr(u(rng) * 0.1f);
    for (auto& v : pos) v = p(rng);
    std::vector<double> expected(q.size());
    for (std::size_t v = 0; v < q.size() / kDi; ++v) {
        const int c = int(v / kHi);
        const auto r = norm_rope(&q[v * kDi], w, {pos[c], pos[columns + c], pos[2 * columns + c]});
        for (int d = 0; d < kDi; ++d) expected[v * kDi + d] = r[d];
    }
    auto dq = to_device(bits(q)), dw = to_device(bits(w)), dp = to_device_i32(pos);
    GuardedDeviceBuffer dout(q.size() * 2);
    Tensor tq(dq.p, DType::BF16, {kDi, kHi, width, seqs}), tw(dw.p, DType::BF16, {kDi});
    Tensor tp(dp.p, DType::I32, {columns, 3}), to(dout.data(), DType::BF16, {kDi, kHi, width, seqs});
    ops::qsa_prepare_query(tq, tw, tp, kRotary, kTheta, kEps, to, nullptr);
    cuda_synchronize();
    return verify_pointwise("qsa_prepare_query mrope", from_device_bf16(dout.data(), q.size()),
                            expected, PointwiseCriterion{2.0e-3, 1.6e-2}) +
           dout.verify_guards("qsa_prepare_query mrope");
}

// Reference selection for one column; returns ascending token list and the scores used.
std::vector<int> select_reference(const std::vector<float>& query_col, // [Di,Hi]
                                  const std::vector<std::vector<float>>& pooled, std::int64_t pos,
                                  std::vector<double>* scores_out, double* threshold) {
    const int visible = int(pos + 1), nb = visible / kRatio;
    std::vector<int> tokens;
    if (nb <= kBudget) {
        for (int t = 0; t < visible; ++t) tokens.push_back(t);
        return tokens;
    }
    std::vector<double> score(nb);
    for (int b = 0; b < nb; ++b) {
        double s = 0;
        for (int h = 0; h < kHi; ++h) {
            double dot = 0;
            for (int d = 0; d < kDi; ++d) dot += double(query_col[h * kDi + d]) * pooled[b][d];
            s += std::max(dot, 0.0);
        }
        score[b] = s / std::sqrt(double(kDi));
    }
    std::vector<int> order(nb);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return score[a] > score[b]; });
    std::vector<int> chosen(order.begin(), order.begin() + kBudget);
    std::sort(chosen.begin(), chosen.end());
    for (int b : chosen)
        for (int j = 0; j < kRatio; ++j) tokens.push_back(b * kRatio + j);
    for (int t = nb * kRatio; t < visible; ++t) tokens.push_back(t);
    *scores_out = score;
    *threshold  = score[order[kBudget - 1]];
    return tokens;
}

// With `mrope`, every token carries a recorded 3-axis RoPE position (a text run, then an image
// grid with spatial axes, then text shifted by a rope delta) and pooled blocks must rotate with
// their first token's recorded position.
int select_case(const std::string& label, int width, const std::vector<int>& last_positions,
                std::mt19937& rng, bool mrope = false, bool zero_query = false) {
    const int seqs        = int(last_positions.size());
    const int max_visible = *std::max_element(last_positions.begin(), last_positions.end()) + 1;
    const int logical     = (max_visible + kPage - 1) / kPage + 1;
    Cache cache           = make_cache(seqs, logical, rng);
    std::uniform_real_distribution<float> u(-2, 2);
    std::vector<float> norm(kDi);
    for (auto& v : norm) v = bfr(u(rng) * 0.1f);
    std::vector<std::vector<float>> raw(seqs);
    for (int s = 0; s < seqs; ++s) {
        raw[s].resize(std::size_t(last_positions[s] + 1) * kDi);
        for (auto& v : raw[s]) v = bfr(u(rng));
    }
    // rope[s][t] = RoPE axes of token t.
    std::vector<std::vector<std::array<std::int64_t, 3>>> rope(seqs);
    for (int s = 0; s < seqs; ++s) {
        rope[s].resize(std::size_t(last_positions[s] + 1));
        const int image_begin = 300, side = 24, image_end = image_begin + side * side;
        for (int t = 0; t <= last_positions[s]; ++t) {
            if (!mrope || t < image_begin) {
                rope[s][t] = {t, t, t};
            } else if (t < image_end) {
                const int i = t - image_begin;
                rope[s][t] = {image_begin, image_begin + i / side, image_begin + i % side};
            } else {
                const int shifted = t - (image_end - image_begin) + side;
                rope[s][t] = {shifted, shifted, shifted};
            }
        }
    }
    GuardedDeviceBuffer dpages(std::size_t(cache.pages) * kPage * kDi * 2);
    dpages.fill(0);
    GuardedDeviceBuffer dpositions(std::size_t(cache.pages) * kPage * 4 * 4);
    dpositions.fill(0);
    GuardedDeviceBuffer dpooled(pooled_bytes(cache));
    dpooled.fill(0);
    Tensor tpositions(dpositions.data(), DType::I32, {4, kPage, 1, cache.pages});
    auto dtable = to_device_i32(cache.table);
    Tensor tpages(dpages.data(), DType::BF16, {kDi, kPage, 1, cache.pages});
    Tensor tpooled(dpooled.data(), DType::BF16, {kDi / kRatio, kPage, 1, cache.pages});
    Tensor ttable(dtable.p, DType::I32, {logical, seqs});
    const ops::QsaGeometry geometry{};
    auto dnorm = to_device(bits(norm));
    Tensor tnorm(dnorm.p, DType::BF16, {kDi});
    for (int s = 0; s < seqs; ++s) {
        for (int start = 0; start <= last_positions[s]; start += 512) {
            const int n = std::min(512, last_positions[s] + 1 - start);
            std::vector<float> k(raw[s].begin() + std::size_t(start) * kDi,
                                 raw[s].begin() + std::size_t(start + n) * kDi);
            std::vector<int> p(n);
            std::iota(p.begin(), p.end(), start);
            std::vector<int> r{s};
            auto dk = to_device(bits(k));
            auto dp = to_device_i32(p);
            auto dr = to_device_i32(r);
            Tensor tk(dk.p, DType::BF16, {kDi, n, 1}), tp(dp.p, DType::I32, {n, 1});
            Tensor tr(dr.p, DType::I32, {1});
            if (mrope) {
                std::vector<int> axes(3 * n);
                for (int a = 0; a < 3; ++a)
                    for (int i = 0; i < n; ++i) axes[a * n + i] = int(rope[s][start + i][a]);
                auto da = to_device_i32(axes);
                Tensor ta(da.p, DType::I32, {n, 3});
                ops::qsa_index_append(tk, tp, Tensor{}, tr, tpages, tpooled, ttable, tnorm, geometry,
                                      ta, tpositions, nullptr);
            } else {
                ops::qsa_index_append(tk, tp, Tensor{}, tr, tpages, tpooled, ttable, tnorm, geometry,
                                      Tensor{}, Tensor{}, nullptr);
            }
        }
    }
    std::vector<float> query(std::size_t(kDi) * kHi * width * seqs);
    for (auto& v : query) v = zero_query ? 0.0f : bfr(u(rng));
    std::vector<int> positions(width * seqs), rows(seqs);
    std::iota(rows.begin(), rows.end(), 0);
    for (int s = 0; s < seqs; ++s)
        for (int w = 0; w < width; ++w) positions[s * width + w] = last_positions[s] - (width - 1 - w);
    auto dq = to_device(bits(query)), dpos = to_device_i32(positions), drows = to_device_i32(rows);
    const int max_selected = geometry.max_selected();
    GuardedDeviceBuffer dsel(std::size_t(max_selected) * width * seqs * 4);
    GuardedDeviceBuffer dcount(std::size_t(width) * seqs * 4);
    WorkspaceArena ws(ops::qsa_select_workspace_bytes(geometry, width * seqs, max_visible) + 4096);
    Tensor tq(dq.p, DType::BF16, {kDi, kHi, width, seqs}), tpos(dpos.p, DType::I32, {width, seqs});
    Tensor trows(drows.p, DType::I32, {seqs});
    Tensor tsel(dsel.data(), DType::I32, {max_selected, width, seqs});
    Tensor tcount(dcount.data(), DType::I32, {width, seqs});
    ops::qsa_select(tq, tpos, trows, tpooled, ttable, geometry, max_visible, ws, tsel, tcount, nullptr);
    cuda_synchronize();
    const auto got    = from_device<std::int32_t>(dsel.data(), std::size_t(max_selected) * width * seqs);
    const auto counts = from_device<std::int32_t>(dcount.data(), std::size_t(width) * seqs);

    int failures = 0, borderline = 0;
    for (int s = 0; s < seqs; ++s) {
        // Pooled keys for this sequence (query independent).
        const int nb_max = (last_positions[s] + 1) / kRatio;
        std::vector<std::vector<float>> pooled(nb_max);
        for (int b = 0; b < nb_max; ++b) {
            std::vector<float> mean(kDi);
            for (int d = 0; d < kDi; ++d) {
                double sum = 0;
                for (int j = 0; j < kRatio; ++j) sum += raw[s][std::size_t(b * kRatio + j) * kDi + d];
                mean[d] = bfr(sum / kRatio);
            }
            pooled[b] = norm_rope(mean.data(), norm, rope[s][std::size_t(b) * kRatio]);
        }
        for (int w = 0; w < width; ++w) {
            const int column = s * width + w;
            std::vector<float> qcol(query.begin() + std::size_t(column) * kDi * kHi,
                                    query.begin() + std::size_t(column + 1) * kDi * kHi);
            std::vector<double> scores;
            double threshold = 0;
            const auto expected = select_reference(qcol, pooled, positions[column], &scores, &threshold);
            std::vector<int> actual(got.begin() + std::size_t(column) * max_selected,
                                    got.begin() + std::size_t(column) * max_selected + counts[column]);
            if (actual == expected) continue;
            if (zero_query) { ++failures; std::cerr << label << ": tie order wrong at column " << column << '\n'; continue; }
            // Accept only swaps of blocks whose scores sit at the threshold within FP32 rounding.
            std::set<int> a(actual.begin(), actual.end()), e(expected.begin(), expected.end());
            bool explained = actual.size() == expected.size() && std::is_sorted(actual.begin(), actual.end());
            for (int t : a) if (!e.count(t)) explained = explained && std::abs(scores[t / kRatio] - threshold) <= 1e-5 * threshold;
            for (int t : e) if (!a.count(t)) explained = explained && std::abs(scores[t / kRatio] - threshold) <= 1e-5 * threshold;
            if (explained) { ++borderline; continue; }
            ++failures;
            if (failures <= 3) {
                std::cerr << label << ": column " << column << " pos " << positions[column]
                          << " count " << counts[column] << " expected " << expected.size() << '\n';
            }
        }
    }
    std::cout << label << ": " << (failures ? "FAIL" : "ok") << " (" << borderline
              << " threshold-tie columns)\n";
    return failures + dsel.verify_guards(label) + dcount.verify_guards(label);
}

// Selection of a long context against the FP64 oracle at real shapes (4 index heads, Di 128,
// ratio 4, budget 512 blocks). The pooled plane is written directly with N(0,1) BF16 keys and the
// query is N(0,1) BF16, so oracle and kernel see identical stored operands. `samples` columns
// spread over the chunk are checked: the selected block set must equal the oracle's top-512 set
// except for blocks whose oracle score sits within `kTieTolerance` (relative) of the threshold
// (the 512th largest score); every differing block is reported with its distance to the
// threshold. The per-column tail (tokens of the incomplete last block) is exact.
constexpr double kTieTolerance = 1.0e-5;
int g_quality_scale = 1; // `--quality-scale N` multiplies the sampled columns per selection case

int select_quality_case(const std::string& label, int width, int last_position, int samples,
                        std::mt19937& rng) {
    samples = std::min(width, samples * g_quality_scale);
    const int visible = last_position + 1, nb_max = visible / kRatio;
    const int logical = (visible + kPage - 1) / kPage + 1;
    Cache cache       = make_cache(1, logical, rng);
    std::normal_distribution<float> n01(0.0f, 1.0f);
    const int per_page = kPage / kRatio;
    std::vector<std::uint16_t> plane(std::size_t(cache.pages) * per_page * kDi, 0);
    std::vector<float> pooled(std::size_t(nb_max) * kDi);
    for (int b = 0; b < nb_max; ++b) {
        const std::size_t at =
            (std::size_t(cache.table[b / per_page]) * per_page + b % per_page) * kDi;
        for (int d = 0; d < kDi; ++d) {
            const float v = bfr(n01(rng));
            pooled[std::size_t(b) * kDi + d] = v;
            plane[at + d] = f32_to_bf16(v);
        }
    }
    std::vector<float> query(std::size_t(kDi) * kHi * width);
    for (auto& v : query) v = bfr(n01(rng));
    std::vector<int> positions(width), rows{0};
    for (int w = 0; w < width; ++w) positions[w] = last_position - (width - 1 - w);
    auto dplane = to_device(plane);
    auto dtable = to_device_i32(cache.table);
    auto dq = to_device(bits(query)), dpos = to_device_i32(positions), drows = to_device_i32(rows);
    const ops::QsaGeometry geometry{};
    const int max_selected = geometry.max_selected();
    GuardedDeviceBuffer dsel(std::size_t(max_selected) * width * 4);
    GuardedDeviceBuffer dcount(std::size_t(width) * 4);
    WorkspaceArena ws(ops::qsa_select_workspace_bytes(geometry, width, visible) + 4096);
    Tensor tpooled(dplane.p, DType::BF16, {kDi / kRatio, kPage, 1, cache.pages});
    Tensor ttable(dtable.p, DType::I32, {logical, 1});
    Tensor tq(dq.p, DType::BF16, {kDi, kHi, width, 1}), tpos(dpos.p, DType::I32, {width, 1});
    Tensor trows(drows.p, DType::I32, {1});
    Tensor tsel(dsel.data(), DType::I32, {max_selected, width, 1});
    Tensor tcount(dcount.data(), DType::I32, {width, 1});
    ops::qsa_select(tq, tpos, trows, tpooled, ttable, geometry, visible, ws, tsel, tcount, nullptr);
    cuda_synchronize();
    const auto got    = from_device<std::int32_t>(dsel.data(), std::size_t(max_selected) * width);
    const auto counts = from_device<std::int32_t>(dcount.data(), std::size_t(width));

    int failures = 0, differing_columns = 0, differing_blocks = 0, checked = 0, close_columns = 0;
    double max_distance = 0, min_gap = 1e300;
    std::vector<double> score(nb_max);
    for (int sample = 0; sample < samples; ++sample) {
        const int w = samples == 1 ? width - 1 : int(std::int64_t(width - 1) * sample / (samples - 1));
        const int nb = (positions[w] + 1) / kRatio;
        if (nb <= kBudget) continue;
        ++checked;
        for (int b = 0; b < nb; ++b) {
            double s = 0;
            for (int h = 0; h < kHi; ++h) {
                double dot = 0;
                for (int d = 0; d < kDi; ++d)
                    dot += double(query[(std::size_t(w) * kHi + h) * kDi + d]) * pooled[std::size_t(b) * kDi + d];
                s += std::max(dot, 0.0);
            }
            score[b] = s / std::sqrt(double(kDi));
        }
        std::vector<int> order(nb);
        std::iota(order.begin(), order.end(), 0);
        std::nth_element(order.begin(), order.begin() + (kBudget - 1), order.begin() + nb,
                         [&](int a, int b) { return score[a] > score[b]; });
        const double threshold = score[*std::max_element(order.begin(), order.begin() + kBudget,
                                                         [&](int a, int b) { return score[a] > score[b]; })];
        // Relative gap between the 512th and 513th largest scores: how fragile this column's cut is.
        double next = -1;
        for (int i = kBudget; i < nb; ++i) next = std::max(next, score[order[i]]);
        const double gap = (threshold - next) / threshold;
        min_gap = std::min(min_gap, gap);
        close_columns += gap < 1.0e-5;
        std::set<int> expected(order.begin(), order.begin() + kBudget), actual;
        const int count = counts[w];
        bool shape_ok = count == kBudget * kRatio + (positions[w] + 1 - nb * kRatio);
        for (int i = 0; shape_ok && i < kBudget * kRatio; ++i) {
            const int token = got[std::size_t(w) * max_selected + i];
            shape_ok = token / kRatio * kRatio + i % kRatio == token && (i == 0 || token > got[std::size_t(w) * max_selected + i - 1]);
            actual.insert(token / kRatio);
        }
        for (int t = nb * kRatio; shape_ok && t < positions[w] + 1; ++t)
            shape_ok = got[std::size_t(w) * max_selected + kBudget * kRatio + (t - nb * kRatio)] == t;
        if (!shape_ok || int(actual.size()) != kBudget) {
            ++failures;
            std::cerr << label << ": malformed selection at column " << w << '\n';
            continue;
        }
        int column_diff = 0;
        for (int b : actual)
            if (!expected.count(b)) {
                ++column_diff;
                const double d = std::abs(score[b] - threshold) / threshold;
                max_distance   = std::max(max_distance, d);
                if (d > kTieTolerance) { ++failures; std::cerr << label << ": block " << b << " is " << d << " from the threshold\n"; }
            }
        for (int b : expected)
            if (!actual.count(b)) {
                const double d = std::abs(score[b] - threshold) / threshold;
                max_distance   = std::max(max_distance, d);
                if (d > kTieTolerance) { ++failures; std::cerr << label << ": block " << b << " is " << d << " from the threshold\n"; }
            }
        differing_blocks += column_diff;
        differing_columns += column_diff > 0;
    }
    std::cout << label << ": " << checked << " columns checked, " << differing_columns
              << " differ from the oracle (" << differing_blocks
              << " blocks), max |score - threshold| / threshold of a differing block " << max_distance
              << "; smallest 512th/513th relative gap " << min_gap << " (" << close_columns
              << " columns under 1e-5)\n";
    return failures + dsel.verify_guards(label) + dcount.verify_guards(label);
}

// Writes K/V for `count` tokens of row 0 into BF16 or FP8 page planes and checks attention over a
// random ascending subset per column.
int sparse_attention_case(KvCacheStorage storage, std::mt19937& rng) {
    const bool fp8  = storage == KvCacheStorage::Fp8E4M3Row256;
    const int D = 256, Hkv = 2, Hq = 16, group = Hq / Hkv, tokens = 3000, width = 3;
    const int logical = (tokens + kPage - 1) / kPage;
    Cache cache = make_cache(1, logical, rng);
    std::uniform_real_distribution<float> u(-1, 1);
    // Decoded K/V values in logical [token][head][d] order.
    std::vector<double> K(std::size_t(tokens) * Hkv * D), V(K.size());
    const std::size_t plane = std::size_t(cache.pages) * kPage * Hkv;
    std::vector<std::uint8_t> kbytes(plane * D * (fp8 ? 1 : 2)), vbytes(kbytes.size());
    std::vector<std::uint16_t> kscale(plane), vscale(plane);
    // Normalized Sylvester H256 (FP8 K is stored Hadamard-transformed).
    auto hadamard = [](int i, int j) { return (std::popcount(unsigned(i & j)) & 1 ? -1.0 : 1.0) / 16.0; };
    for (int t = 0; t < tokens; ++t) {
        for (int h = 0; h < Hkv; ++h) {
            const std::size_t row = std::size_t(cache.slot(0, t) / kPage) * Hkv * kPage + h * kPage + t % kPage;
            std::vector<float> k(D), v(D);
            for (auto& x : k) x = bfr(u(rng));
            for (auto& x : v) x = bfr(u(rng));
            if (!fp8) {
                for (int d = 0; d < D; ++d) {
                    const std::uint16_t kb = f32_to_bf16(k[d]);
                    const __half vh       = __float2half_rn(v[d]);
                    std::memcpy(&kbytes[(row * D + d) * 2], &kb, 2);
                    std::memcpy(&vbytes[(row * D + d) * 2], &vh, 2);
                    K[(std::size_t(t) * Hkv + h) * D + d] = k[d];
                    V[(std::size_t(t) * Hkv + h) * D + d] = __half2float(vh);
                }
                continue;
            }
            std::vector<double> hk(D, 0.0);
            for (int i = 0; i < D; ++i)
                for (int j = 0; j < D; ++j) hk[i] += hadamard(i, j) * k[j];
            for (int pass = 0; pass < 2; ++pass) {
                const std::vector<double> x = pass == 0 ? hk : std::vector<double>(v.begin(), v.end());
                double a = 0;
                for (double y : x) a = std::max(a, std::abs(y));
                const __half sh = __float2half_rn(float(std::clamp(a / 448.0, 0x1p-24, 65504.0)));
                const float sc  = __half2float(sh);
                for (int d = 0; d < D; ++d) {
                    const __nv_fp8_e4m3 code(float(x[d]) / sc);
                    (pass == 0 ? kbytes : vbytes)[row * D + d] = code.__x;
                    // Oracle uses the decoded stored row; Q is transformed by the same H.
                    (pass == 0 ? K : V)[(std::size_t(t) * Hkv + h) * D + d] = double(float(code)) * sc;
                }
                std::memcpy(&(pass == 0 ? kscale : vscale)[row], &sh, 2);
            }
        }
    }
    std::vector<float> q(std::size_t(D) * Hq * width);
    for (auto& x : q) x = bfr(u(rng));
    const int max_selected = 2051;
    std::vector<int> selected(std::size_t(max_selected) * width, 0), counts(width);
    std::vector<int> all(tokens);
    std::iota(all.begin(), all.end(), 0);
    for (int c = 0; c < width; ++c) {
        std::shuffle(all.begin(), all.end(), rng);
        counts[c] = c == 0 ? 1 : (c == 1 ? 77 : max_selected);
        std::vector<int> pick(all.begin(), all.begin() + counts[c]);
        std::sort(pick.begin(), pick.end());
        std::copy(pick.begin(), pick.end(), selected.begin() + std::size_t(c) * max_selected);
    }
    std::vector<double> expected(q.size());
    const double scale = 1.0 / 16.0;
    for (int c = 0; c < width; ++c) {
        for (int head = 0; head < Hq; ++head) {
            const int h = head / group;
            std::vector<double> qv(D);
            for (int d = 0; d < D; ++d) qv[d] = q[(std::size_t(c) * Hq + head) * D + d];
            if (fp8) {
                std::vector<double> hq(D, 0.0);
                for (int i = 0; i < D; ++i)
                    for (int j = 0; j < D; ++j) hq[i] += hadamard(i, j) * qv[j];
                qv = hq;
            }
            std::vector<double> s(counts[c]);
            double m = -1e300;
            for (int j = 0; j < counts[c]; ++j) {
                const int t = selected[std::size_t(c) * max_selected + j];
                double dot  = 0;
                for (int d = 0; d < D; ++d) dot += qv[d] * K[(std::size_t(t) * Hkv + h) * D + d];
                s[j] = dot * scale;
                m    = std::max(m, s[j]);
            }
            double sum = 0;
            for (auto& x : s) sum += (x = std::exp(x - m));
            for (int d = 0; d < D; ++d) {
                double acc = 0;
                for (int j = 0; j < counts[c]; ++j)
                    acc += s[j] * V[(std::size_t(selected[std::size_t(c) * max_selected + j]) * Hkv + h) * D + d];
                expected[(std::size_t(c) * Hq + head) * D + d] = acc / sum;
            }
        }
    }
    auto dk = to_device(kbytes), dv = to_device(vbytes), dks = to_device(kscale), dvs = to_device(vscale);
    auto dtable = to_device_i32(cache.table), dsel = to_device_i32(selected), dcnt = to_device_i32(counts);
    std::vector<int> rows{0};
    auto drows = to_device_i32(rows);
    auto dq    = to_device(bits(q));
    GuardedDeviceBuffer dout(q.size() * 2);
    PagedKVBatchLayerView view;
    view.k_pages       = Tensor(dk.p, fp8 ? DType::FP8_E4M3FN : DType::BF16, {D, kPage, Hkv, cache.pages});
    view.v_pages       = Tensor(dv.p, fp8 ? DType::FP8_E4M3FN : DType::FP16, {D, kPage, Hkv, cache.pages});
    if (fp8) {
        view.k_scale_pages = Tensor(dks.p, DType::FP16, {1, kPage, Hkv, cache.pages});
        view.v_scale_pages = Tensor(dvs.p, DType::FP16, {1, kPage, Hkv, cache.pages});
    }
    view.block_tables  = Tensor(dtable.p, DType::I32, {logical, 1});
    view.head_dim      = D;
    view.num_kv_heads  = Hkv;
    view.storage       = storage;
    Tensor tq(dq.p, DType::BF16, {D, Hq, width, 1}), tout(dout.data(), DType::BF16, {D, Hq, width, 1});
    Tensor tsel(dsel.p, DType::I32, {max_selected, width, 1}), tcnt(dcnt.p, DType::I32, {width, 1});
    Tensor trows(drows.p, DType::I32, {1});
    WorkspaceArena sws(ops::qsa_sparse_attention_workspace_bytes(Hq, Hkv, width) + 4096);
    ops::qsa_sparse_attention(tq, tsel, tcnt, trows, view, float(scale), sws, tout, nullptr);
    cuda_synchronize();
    const std::string label = std::string("qsa_sparse_attention ") + (fp8 ? "fp8" : "bf16");
    return verify_reduction(label, from_device_bf16(dout.data(), q.size()), expected,
                            ReductionCriterion{4.0e-3, 1.0e-3, 1.0e-2}) +
           dout.verify_guards(label);
}

// Whole QSA path (index append -> select -> sparse attention) against an independent FP64 oracle
// on a paged Main cache with shuffled (non-contiguous) pages and per-sequence block-table rows.
// Selection: per-block score, top block_budget blocks, ties to the lower block index (exercised
// exactly by select_case with a zero query); then attention over the selected set. Columns whose
// selection differs from the oracle only by blocks tied with the threshold inside FP32 rounding
// are counted as borderline and their attention is not compared (the swapped block legitimately
// changes the attended set). Visible extents <= 2051 must select every token, i.e. the output
// equals dense causal attention over [0, p].
int full_path_case(const std::string& label, int width, const std::vector<int>& last_positions,
                   std::mt19937& rng) {
    constexpr int D = 256, Hkv = 2, Hq = 16, group = Hq / Hkv;
    const int seqs        = int(last_positions.size());
    const int max_visible = *std::max_element(last_positions.begin(), last_positions.end()) + 1;
    const int logical     = (max_visible + kPage - 1) / kPage + 1;
    Cache cache           = make_cache(seqs, logical, rng);
    std::uniform_real_distribution<float> u(-2, 2), uq(-3, 3);
    std::vector<float> norm(kDi);
    for (auto& v : norm) v = bfr(u(rng) * 0.1f);
    const std::size_t kv_rows = std::size_t(cache.pages) * Hkv * kPage;
    std::vector<std::uint16_t> kbits(kv_rows * D), vbits(kv_rows * D);
    std::vector<std::vector<float>> raw(seqs), K(seqs), V(seqs); // K,V [token][head][d]
    for (int s = 0; s < seqs; ++s) {
        const int n = last_positions[s] + 1;
        raw[s].resize(std::size_t(n) * kDi);
        for (auto& v : raw[s]) v = bfr(u(rng));
        K[s].resize(std::size_t(n) * Hkv * D);
        V[s].resize(K[s].size());
        for (int t = 0; t < n; ++t) {
            for (int h = 0; h < Hkv; ++h) {
                const std::size_t row =
                    (std::size_t(cache.table[s * logical + t / kPage]) * Hkv + h) * kPage + t % kPage;
                for (int d = 0; d < D; ++d) {
                    const float k = bfr(u(rng));
                    const __half vh = __float2half_rn(u(rng));
                    K[s][(std::size_t(t) * Hkv + h) * D + d] = k;
                    V[s][(std::size_t(t) * Hkv + h) * D + d] = __half2float(vh);
                    kbits[row * D + d] = f32_to_bf16(k);
                    std::memcpy(&vbits[row * D + d], &vh, 2);
                }
            }
        }
    }
    GuardedDeviceBuffer dindex(std::size_t(cache.pages) * kPage * kDi * 2);
    dindex.fill(0);
    GuardedDeviceBuffer dpooled(pooled_bytes(cache));
    dpooled.fill(0);
    auto dtable = to_device_i32(cache.table);
    Tensor tindex(dindex.data(), DType::BF16, {kDi, kPage, 1, cache.pages});
    Tensor tpooled(dpooled.data(), DType::BF16, {kDi / kRatio, kPage, 1, cache.pages});
    Tensor ttable(dtable.p, DType::I32, {logical, seqs});
    const ops::QsaGeometry geometry{};
    auto dnorm = to_device(bits(norm));
    Tensor tnorm(dnorm.p, DType::BF16, {kDi});
    for (int s = 0; s < seqs; ++s) {
        for (int start = 0; start <= last_positions[s]; start += 512) {
            const int n = std::min(512, last_positions[s] + 1 - start);
            std::vector<float> k(raw[s].begin() + std::size_t(start) * kDi,
                                 raw[s].begin() + std::size_t(start + n) * kDi);
            std::vector<int> p(n), r{s};
            std::iota(p.begin(), p.end(), start);
            auto dk = to_device(bits(k));
            auto dp = to_device_i32(p);
            auto dr = to_device_i32(r);
            Tensor tk(dk.p, DType::BF16, {kDi, n, 1}), tp(dp.p, DType::I32, {n, 1});
            Tensor tr(dr.p, DType::I32, {1});
            ops::qsa_index_append(tk, tp, Tensor{}, tr, tindex, tpooled, ttable, tnorm, geometry,
                                  Tensor{}, Tensor{}, nullptr);
        }
    }
    std::vector<float> iq(std::size_t(kDi) * kHi * width * seqs),
        q(std::size_t(D) * Hq * width * seqs);
    for (auto& v : iq) v = bfr(u(rng));
    for (auto& v : q) v = bfr(uq(rng));
    std::vector<int> positions(width * seqs), rows(seqs);
    std::iota(rows.begin(), rows.end(), 0);
    for (int s = 0; s < seqs; ++s)
        for (int w = 0; w < width; ++w)
            positions[s * width + w] = last_positions[s] - (width - 1 - w);
    auto diq = to_device(bits(iq)), dq = to_device(bits(q)), dpos = to_device_i32(positions),
         drows = to_device_i32(rows);
    auto dk = to_device(kbits), dv = to_device(vbits);
    const int max_selected = geometry.max_selected();
    GuardedDeviceBuffer dsel(std::size_t(max_selected) * width * seqs * 4);
    GuardedDeviceBuffer dcount(std::size_t(width) * seqs * 4);
    GuardedDeviceBuffer dout(q.size() * 2);
    WorkspaceArena ws(ops::qsa_select_workspace_bytes(geometry, width * seqs, max_visible) + 4096);
    Tensor tiq(diq.p, DType::BF16, {kDi, kHi, width, seqs}), tpos(dpos.p, DType::I32, {width, seqs});
    Tensor trows(drows.p, DType::I32, {seqs});
    Tensor tsel(dsel.data(), DType::I32, {max_selected, width, seqs});
    Tensor tcount(dcount.data(), DType::I32, {width, seqs});
    ops::qsa_select(tiq, tpos, trows, tpooled, ttable, geometry, max_visible, ws, tsel, tcount,
                    nullptr);
    PagedKVBatchLayerView view;
    view.k_pages      = Tensor(dk.p, DType::BF16, {D, kPage, Hkv, cache.pages});
    view.v_pages      = Tensor(dv.p, DType::FP16, {D, kPage, Hkv, cache.pages});
    view.block_tables = ttable;
    view.head_dim     = D;
    view.num_kv_heads = Hkv;
    view.storage      = KvCacheStorage::BFloat16;
    Tensor tq(dq.p, DType::BF16, {D, Hq, width, seqs});
    Tensor tout(dout.data(), DType::BF16, {D, Hq, width, seqs});
    WorkspaceArena sws(ops::qsa_sparse_attention_workspace_bytes(Hq, Hkv, width * seqs) + 4096);
    ops::qsa_sparse_attention(tq, tsel, tcount, trows, view, 1.0f / 16.0f, sws, tout, nullptr);
    cuda_synchronize();
    const auto got = from_device<std::int32_t>(dsel.data(), std::size_t(max_selected) * width * seqs);
    const auto counts = from_device<std::int32_t>(dcount.data(), std::size_t(width) * seqs);
    const auto out    = from_device_bf16(dout.data(), q.size());

    int failures = 0, borderline = 0, compared = 0, sparse_columns = 0;
    std::vector<double> got_out, ref_out;
    for (int s = 0; s < seqs; ++s) {
        const int nb_max = (last_positions[s] + 1) / kRatio;
        std::vector<std::vector<float>> pooled(nb_max);
        for (int b = 0; b < nb_max; ++b) {
            std::vector<float> mean(kDi);
            for (int d = 0; d < kDi; ++d) {
                double sum = 0;
                for (int j = 0; j < kRatio; ++j) sum += raw[s][std::size_t(b * kRatio + j) * kDi + d];
                mean[d] = bfr(sum / kRatio);
            }
            pooled[b] = norm_rope(mean.data(), norm, std::int64_t(b) * kRatio);
        }
        for (int w = 0; w < width; ++w) {
            const int column = s * width + w;
            std::vector<float> qcol(iq.begin() + std::size_t(column) * kDi * kHi,
                                    iq.begin() + std::size_t(column + 1) * kDi * kHi);
            std::vector<double> scores;
            double threshold = 0;
            const auto expected =
                select_reference(qcol, pooled, positions[column], &scores, &threshold);
            if (positions[column] + 1 > 2051) {
                ++sparse_columns;
            } else if (int(expected.size()) != positions[column] + 1) {
                ++failures;
                continue;
            }
            std::vector<int> actual(got.begin() + std::size_t(column) * max_selected,
                                    got.begin() + std::size_t(column) * max_selected + counts[column]);
            if (actual != expected) {
                std::set<int> a(actual.begin(), actual.end()), e(expected.begin(), expected.end());
                bool explained = !scores.empty() && actual.size() == expected.size() &&
                                 std::is_sorted(actual.begin(), actual.end());
                for (int t : a)
                    if (!e.count(t))
                        explained = explained && std::abs(scores[t / kRatio] - threshold) <= 1e-5 * threshold;
                for (int t : e)
                    if (!a.count(t))
                        explained = explained && std::abs(scores[t / kRatio] - threshold) <= 1e-5 * threshold;
                if (explained) {
                    ++borderline;
                    continue;
                }
                ++failures;
                std::cerr << label << ": selection mismatch at column " << column << " pos "
                          << positions[column] << '\n';
                continue;
            }
            ++compared;
            for (int head = 0; head < Hq; ++head) {
                const int h = head / group;
                std::vector<double> sc(expected.size());
                double m = -1e300;
                for (std::size_t j = 0; j < expected.size(); ++j) {
                    double dot = 0;
                    for (int d = 0; d < D; ++d)
                        dot += double(q[(std::size_t(column) * Hq + head) * D + d]) *
                               K[s][(std::size_t(expected[j]) * Hkv + h) * D + d];
                    sc[j] = dot / 16.0;
                    m     = std::max(m, sc[j]);
                }
                double sum = 0;
                for (auto& x : sc) sum += (x = std::exp(x - m));
                for (int d = 0; d < D; ++d) {
                    double acc = 0;
                    for (std::size_t j = 0; j < expected.size(); ++j)
                        acc += sc[j] * V[s][(std::size_t(expected[j]) * Hkv + h) * D + d];
                    ref_out.push_back(acc / sum);
                    got_out.push_back(out[(std::size_t(column) * Hq + head) * D + d]);
                }
            }
        }
    }
    std::cout << label << ": " << compared << " columns compared (" << sparse_columns
              << " sparse), " << borderline << " threshold-tie columns skipped\n";
    if (!ref_out.empty()) {
        failures += verify_reduction(label, got_out, ref_out, ReductionCriterion{4.0e-3, 1.0e-3, 1.0e-2});
    }
    return failures + dsel.verify_guards(label) + dcount.verify_guards(label) +
           dout.verify_guards(label);
}

// `ninfer_qsa_test --bench`: latency of the QSA stages and of the dense cached attention at the
// same extent, on synthetic random data (selection cost is data-independent apart from ties).
// One layer, B=1, Hq=16/Hkv=2/D=256, BF16 K / FP16 V, Di=128/Hi=4. Prints mean ms over `iters`.
void fill_device_pattern(void* device, std::size_t bytes, std::mt19937& rng) {
    std::vector<std::uint16_t> pattern(1u << 20); // 2 MB of BF16 values in [-1,1]
    std::uniform_real_distribution<float> u(-1, 1);
    for (auto& v : pattern) v = f32_to_bf16(u(rng));
    for (std::size_t off = 0; off < bytes; off += pattern.size() * 2) {
        const std::size_t n = std::min(pattern.size() * 2, bytes - off);
        cuda_check(cudaMemcpy(static_cast<char*>(device) + off, pattern.data(), n, cudaMemcpyHostToDevice),
                   "fill");
    }
}

template <class F> double time_ms(F&& f, int iters) {
    cudaEvent_t a, b;
    cuda_check(cudaEventCreate(&a), "event");
    cuda_check(cudaEventCreate(&b), "event");
    for (int i = 0; i < 3; ++i) f();
    cuda_check(cudaEventRecord(a), "record");
    for (int i = 0; i < iters; ++i) f();
    cuda_check(cudaEventRecord(b), "record");
    cuda_check(cudaEventSynchronize(b), "sync");
    float ms = 0;
    cuda_check(cudaEventElapsedTime(&ms, a, b), "elapsed");
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return ms / iters;
}

void bench_case(int visible, int width, int iters, std::mt19937& rng) {
    constexpr int D = 256, Hkv = 2, Hq = 16;
    const int logical = (visible + kPage - 1) / kPage;
    const int pages   = logical;
    std::vector<int> table(logical);
    std::iota(table.begin(), table.end(), 0);
    std::shuffle(table.begin(), table.end(), rng);
    auto dtable = to_device_i32(table);
    const std::size_t kv_bytes = std::size_t(pages) * Hkv * kPage * D * 2;
    DeviceBuffer dk(kv_bytes), dv(kv_bytes), dindex(std::size_t(pages) * kPage * kDi * 2),
        dpooled(std::size_t(pages) * (kPage / kRatio) * kDi * 2);
    fill_device_pattern(dk.p, kv_bytes, rng);
    cuda_check(cudaMemset(dv.p, 0x30, kv_bytes), "memset v"); // FP16 0x3030 ~ 0.13, finite
    fill_device_pattern(dindex.p, std::size_t(pages) * kPage * kDi * 2, rng);
    fill_device_pattern(dpooled.p, std::size_t(pages) * (kPage / kRatio) * kDi * 2, rng);
    std::vector<float> small(std::size_t(kDi) * kHi * width + kDi);
    std::uniform_real_distribution<float> u(-1, 1);
    for (auto& v : small) v = bfr(u(rng));
    std::vector<float> qh(std::size_t(D) * Hq * width);
    for (auto& v : qh) v = bfr(u(rng));
    std::vector<int> positions(width), rows{0}, rope_pos(width);
    for (int w = 0; w < width; ++w) positions[w] = visible - width + w;
    auto diq = to_device(bits(std::vector<float>(small.begin(), small.begin() + std::size_t(kDi) * kHi * width)));
    auto draw = to_device(bits(std::vector<float>(std::size_t(kDi) * width, 0.25f)));
    auto dnorm = to_device(bits(std::vector<float>(kDi, 0.0f)));
    auto dq = to_device(bits(qh)), dpos = to_device_i32(positions), drows = to_device_i32(rows);
    const ops::QsaGeometry geometry{};
    const int max_selected = geometry.max_selected();
    DeviceBuffer dsel(std::size_t(max_selected) * width * 4), dcount(std::size_t(width) * 4),
        dprep(std::size_t(kDi) * kHi * width * 2), dout(std::size_t(D) * Hq * width * 2);
    WorkspaceArena ws(ops::qsa_select_workspace_bytes(geometry, width, visible) + 4096);
    Tensor tiq(diq.p, DType::BF16, {kDi, kHi, width, 1}), tpos(dpos.p, DType::I32, {width, 1});
    Tensor trows(drows.p, DType::I32, {1}), tnorm(dnorm.p, DType::BF16, {kDi});
    Tensor tindex(dindex.p, DType::BF16, {kDi, kPage, 1, pages}), ttable(dtable.p, DType::I32, {logical, 1});
    Tensor tpooled(dpooled.p, DType::BF16, {kDi / kRatio, kPage, 1, pages});
    Tensor tsel(dsel.p, DType::I32, {max_selected, width, 1}), tcount(dcount.p, DType::I32, {width, 1});
    Tensor tprep(dprep.p, DType::BF16, {kDi, kHi, width, 1});
    Tensor traw(draw.p, DType::BF16, {kDi, width, 1});
    PagedKVBatchLayerView view;
    view.k_pages      = Tensor(dk.p, DType::BF16, {D, kPage, Hkv, pages});
    view.v_pages      = Tensor(dv.p, DType::FP16, {D, kPage, Hkv, pages});
    view.block_tables = ttable;
    view.head_dim     = D;
    view.num_kv_heads = Hkv;
    view.storage      = KvCacheStorage::BFloat16;
    Tensor tq(dq.p, DType::BF16, {D, Hq, width, 1}), tout(dout.p, DType::BF16, {D, Hq, width, 1});

    const double t_prep   = time_ms([&] { ops::qsa_prepare_query(tiq, tnorm, tpos, kRotary, kTheta, kEps, tprep, nullptr); }, iters);
    const double t_append = time_ms([&] { ops::qsa_index_append(traw, tpos, Tensor{}, trows, tindex, tpooled, ttable, tnorm, geometry, Tensor{}, Tensor{}, nullptr); }, iters);
    const double t_select = time_ms([&] { ops::qsa_select(tiq, tpos, trows, tpooled, ttable, geometry, visible, ws, tsel, tcount, nullptr); }, iters);
    WorkspaceArena sws(ops::qsa_sparse_attention_workspace_bytes(Hq, Hkv, width) + 4096);
    const double t_attn   = time_ms([&] { ops::qsa_sparse_attention(tq, tsel, tcount, trows, view, 1.0f / 16.0f, sws, tout, nullptr); }, iters);

    // Dense reference: the repo's cached causal attention over the same cache.
    PagedKVLayerView dense_cache;
    dense_cache.k_pages     = view.k_pages;
    dense_cache.v_pages     = view.v_pages;
    dense_cache.block_table = Tensor(dtable.p, DType::I32, {logical});
    dense_cache.head_dim    = D;
    dense_cache.num_kv_heads = Hkv;
    dense_cache.storage     = KvCacheStorage::BFloat16;
    const ops::AttentionHeadGeometry geo{D, Hq, Hkv};
    const ops::CausalAttentionExecutionEnvelope env{std::uint32_t(visible - width + 1), std::uint32_t(visible)};
    WorkspaceArena dws(ops::causal_softmax_attention_workspace_capacity_bytes(
                           geo, KvCacheStorage::BFloat16, env, 1, width, width) + 4096);
    double t_dense = -1;
    try {
        t_dense = time_ms([&] { ops::causal_softmax_attention_cached(tq, tpos, geo, 1.0f / 16.0f, dense_cache, env, dws, tout, nullptr); }, iters);
    } catch (const std::exception& e) {
        std::cout << "  dense attention unavailable: " << e.what() << '\n';
    }
    std::cout << "bench visible=" << visible << " T=" << width << ": prepare_query " << t_prep * 1e3
              << " us, index_append " << t_append * 1e3 << " us, select " << t_select * 1e3
              << " us, sparse_attention " << t_attn * 1e3 << " us, QSA total "
              << (t_prep + t_append + t_select + t_attn) * 1e3 << " us, dense_cached " << t_dense * 1e3
              << " us\n";
}

// `ninfer_qsa_test --bench-attn`: latency of the FP8 sparse attention alone at prefill shapes
// (Hq 16 / Hkv 2 / D 256, Row256 FP8 K/V with FP16 row scales, shuffled pages). Column c sits at
// position visible - width + c and attends 512 random complete blocks of its visible tokens (in
// ascending order, as select emits them) plus its tail tokens. Prints the mean time and an FNV-1a
// hash of the output bits, which is the same for two builds exactly when their results are
// bit-identical.
void bench_attn_case(int visible, int width, int iters, std::mt19937& rng, bool fp8 = true) {
    constexpr int D = 256, Hkv = 2, Hq = 16;
    const int logical = (visible + kPage - 1) / kPage;
    const int pages   = logical;
    std::vector<int> table(logical);
    std::iota(table.begin(), table.end(), 0);
    std::shuffle(table.begin(), table.end(), rng);
    auto dtable = to_device_i32(table);
    const std::size_t plane = std::size_t(pages) * Hkv * kPage;
    std::vector<std::uint8_t> kb(plane * D * (fp8 ? 1 : 2)), vb(kb.size());
    std::vector<std::uint16_t> ks(plane), vs(plane);
    std::uniform_int_distribution<int> code(0, 0x7e);
    std::uniform_real_distribution<float> scale(0.002f, 0.02f);
    if (fp8) {
        for (std::size_t i = 0; i < kb.size(); ++i) {
            kb[i] = std::uint8_t(code(rng) | (rng() & 0x80));
            vb[i] = std::uint8_t(code(rng) | (rng() & 0x80));
        }
    } else {
        std::uniform_real_distribution<float> value(-1, 1);
        for (std::size_t i = 0; i < kb.size(); i += 2) {
            const std::uint16_t k = f32_to_bf16(value(rng));
            const __half v        = __float2half_rn(value(rng));
            std::memcpy(&kb[i], &k, 2);
            std::memcpy(&vb[i], &v, 2);
        }
    }
    for (std::size_t i = 0; i < plane; ++i) {
        const __half a = __float2half_rn(scale(rng)), b = __float2half_rn(scale(rng));
        std::memcpy(&ks[i], &a, 2);
        std::memcpy(&vs[i], &b, 2);
    }
    auto dk = to_device(kb), dv = to_device(vb), dks = to_device(ks), dvs = to_device(vs);
    std::vector<float> qh(std::size_t(D) * Hq * width);
    std::uniform_real_distribution<float> u(-1, 1);
    for (auto& v : qh) v = bfr(u(rng));
    const ops::QsaGeometry geometry{};
    const int max_selected = geometry.max_selected();
    std::vector<int> selected(std::size_t(max_selected) * width, 0), counts(width), rows{0};
    std::vector<int> blocks;
    for (int c = 0; c < width; ++c) {
        const int v = visible - width + c + 1, nb = v / kRatio;
        blocks.resize(nb);
        std::iota(blocks.begin(), blocks.end(), 0);
        const int take = std::min(nb, kBudget);
        for (int i = 0; i < take; ++i) {
            std::uniform_int_distribution<int> pick(i, nb - 1);
            std::swap(blocks[i], blocks[pick(rng)]);
        }
        std::sort(blocks.begin(), blocks.begin() + take);
        int* out = &selected[std::size_t(c) * max_selected];
        int n    = 0;
        for (int i = 0; i < take; ++i)
            for (int j = 0; j < kRatio; ++j) out[n++] = blocks[i] * kRatio + j;
        for (int t = nb * kRatio; t < v; ++t) out[n++] = t;
        counts[c] = n;
    }
    auto dq = to_device(bits(qh)), dsel = to_device_i32(selected), dcnt = to_device_i32(counts);
    auto drows = to_device_i32(rows);
    DeviceBuffer dout(std::size_t(D) * Hq * width * 2);
    PagedKVBatchLayerView view;
    view.k_pages = Tensor(dk.p, fp8 ? DType::FP8_E4M3FN : DType::BF16, {D, kPage, Hkv, pages});
    view.v_pages = Tensor(dv.p, fp8 ? DType::FP8_E4M3FN : DType::FP16, {D, kPage, Hkv, pages});
    if (fp8) {
        view.k_scale_pages = Tensor(dks.p, DType::FP16, {1, kPage, Hkv, pages});
        view.v_scale_pages = Tensor(dvs.p, DType::FP16, {1, kPage, Hkv, pages});
    }
    view.block_tables  = Tensor(dtable.p, DType::I32, {logical, 1});
    view.head_dim      = D;
    view.num_kv_heads  = Hkv;
    view.storage       = fp8 ? KvCacheStorage::Fp8E4M3Row256 : KvCacheStorage::BFloat16;
    Tensor tq(dq.p, DType::BF16, {D, Hq, width, 1}), tout(dout.p, DType::BF16, {D, Hq, width, 1});
    Tensor tsel(dsel.p, DType::I32, {max_selected, width, 1}), tcnt(dcnt.p, DType::I32, {width, 1});
    Tensor trows(drows.p, DType::I32, {1});
    WorkspaceArena sws(ops::qsa_sparse_attention_workspace_bytes(Hq, Hkv, width) + 4096);
    const double t = time_ms(
        [&] { ops::qsa_sparse_attention(tq, tsel, tcnt, trows, view, 1.0f / 16.0f, sws, tout, nullptr); },
        iters);
    cuda_synchronize();
    const auto out = from_device_bf16(dout.p, std::size_t(D) * Hq * width);
    std::uint64_t hash = 1469598103934665603ull;
    for (float v : out) {
        std::uint32_t b;
        std::memcpy(&b, &v, 4);
        hash = (hash ^ b) * 1099511628211ull;
    }
    std::cout << "bench-attn " << (fp8 ? "fp8" : "bf16") << " visible=" << visible << " T=" << width << ": sparse_attention "
              << t * 1e3 << " us, hash " << std::hex << hash << std::dec << '\n';
}

// Verify windows whose tail columns repeat a live position must leave that slot to its live
// column: exact comparison of every written slot against the live keys, untouched slots stay 0.
int append_valid_columns_case(std::mt19937& rng) {
    const int seqs = 3, width = 5, logical = 2;
    const std::vector<int> valid{2, 5, 1}, base{20, 60, 7};
    Cache cache = make_cache(seqs, logical, rng);
    std::uniform_real_distribution<float> u(-2, 2);
    std::vector<float> keys(std::size_t(kDi) * width * seqs);
    for (auto& v : keys) v = bfr(u(rng));
    std::vector<int> positions(width * seqs), rows(seqs);
    std::iota(rows.begin(), rows.end(), 0);
    for (int s = 0; s < seqs; ++s)
        for (int w = 0; w < width; ++w)
            positions[s * width + w] = base[s] + std::min(w, valid[s] - 1);
    GuardedDeviceBuffer dindex(std::size_t(cache.pages) * kPage * kDi * 2);
    dindex.fill(0);
    GuardedDeviceBuffer dpooled(pooled_bytes(cache));
    dpooled.fill(0);
    auto dtable = to_device_i32(cache.table);
    auto dk = to_device(bits(keys));
    auto dp = to_device_i32(positions), dr = to_device_i32(rows), dv = to_device_i32(valid);
    auto dnorm = to_device(bits(std::vector<float>(kDi, 0.0f)));
    Tensor tindex(dindex.data(), DType::BF16, {kDi, kPage, 1, cache.pages});
    Tensor tpooled(dpooled.data(), DType::BF16, {kDi / kRatio, kPage, 1, cache.pages});
    Tensor ttable(dtable.p, DType::I32, {logical, seqs});
    ops::qsa_index_append(Tensor(dk.p, DType::BF16, {kDi, width, seqs}),
                          Tensor(dp.p, DType::I32, {width, seqs}),
                          Tensor(dv.p, DType::I32, {seqs}), Tensor(dr.p, DType::I32, {seqs}),
                          tindex, tpooled, ttable, Tensor(dnorm.p, DType::BF16, {kDi}),
                          ops::QsaGeometry{}, Tensor{}, Tensor{}, nullptr);
    std::vector<std::uint16_t> out(std::size_t(cache.pages) * kPage * kDi);
    cuda_check(cudaMemcpy(out.data(), dindex.data(), out.size() * 2, cudaMemcpyDeviceToHost),
               "copy index pages");
    const auto expected = bits(keys);
    std::vector<std::uint16_t> want(out.size(), 0);
    for (int s = 0; s < seqs; ++s)
        for (int w = 0; w < valid[s]; ++w)
            std::copy_n(expected.begin() + (std::size_t(s) * width + w) * kDi, kDi,
                        want.begin() + std::size_t(cache.slot(s, positions[s * width + w])) * kDi);
    const bool ok = out == want;
    std::cout << (ok ? "OK" : "FAIL") << " qsa_index_append valid_columns" << std::endl;
    return ok ? 0 : 1;
}

// One sequence driven like the Program drives it. `live[t]` is the raw key currently stored at
// token t (the last key any column wrote there). After every append the pooled plane must hold, for
// every block below floor(frontier / R), the pooled key of the live keys, compared with the
// FP64 oracle (RMSNorm of the BF16 mean, zero-centred weight, RoPE at the block's first token).
struct PoolHarness {
    std::mt19937& rng;
    int capacity;
    Cache cache;
    std::vector<float> norm;
    GuardedDeviceBuffer dindex, dpooled;
    DeviceBuffer dnorm_buffer;
    DeviceBuffer dtable_buffer;
    std::vector<std::vector<float>> live; // [token][Di]
    std::vector<char> written;
    ops::QsaGeometry geometry{};
    // Past ~1e5 positions the FP32 RoPE angle is large enough that device cosf/sinf and the host
    // oracle may round a BF16 cos/sin to neighbouring values: one extra BF16 ulp is allowed there.
    PointwiseCriterion criterion{2.0e-3, 1.6e-2};

    static std::vector<float> make_norm(std::mt19937& rng) {
        std::uniform_real_distribution<float> u(-2, 2);
        std::vector<float> w(kDi);
        for (auto& v : w) v = bfr(u(rng) * 0.1f);
        return w;
    }

    PoolHarness(std::mt19937& generator, int cap)
        : rng(generator), capacity(cap), cache(make_cache(1, (cap + kPage - 1) / kPage + 1, generator)),
          norm(make_norm(generator)), dindex(std::size_t(cache.pages) * kPage * kDi * 2),
          dpooled(pooled_bytes(cache)), dnorm_buffer(kDi * 2),
          dtable_buffer(cache.table.size() * 4), live(cap), written(cap, 0) {
        dindex.fill(0);
        dpooled.fill(0);
        const auto nb = bits(norm);
        cuda_check(cudaMemcpy(dnorm_buffer.p, nb.data(), nb.size() * 2, cudaMemcpyHostToDevice), "norm");
        cuda_check(cudaMemcpy(dtable_buffer.p, cache.table.data(), cache.table.size() * 4,
                              cudaMemcpyHostToDevice), "table");
    }

    // Appends `n` columns at `positions` (ascending, may repeat the last live position beyond
    // `valid`), with fresh random keys; the first `valid` columns become live.
    void append(const std::vector<int>& positions, int valid) {
        const int n = int(positions.size());
        std::uniform_real_distribution<float> u(-2, 2);
        std::vector<float> keys(std::size_t(n) * kDi);
        for (auto& v : keys) v = bfr(u(rng));
        for (int c = 0; c < valid; ++c) {
            live[positions[c]].assign(keys.begin() + std::size_t(c) * kDi,
                                      keys.begin() + std::size_t(c + 1) * kDi);
            written[positions[c]] = 1;
        }
        auto dk = to_device(bits(keys));
        auto dp = to_device_i32(positions);
        auto dr = to_device_i32(std::vector<int>{0});
        auto dv = to_device_i32(std::vector<int>{valid});
        Tensor tindex(dindex.data(), DType::BF16, {kDi, kPage, 1, cache.pages});
        Tensor tpooled(dpooled.data(), DType::BF16, {kDi / kRatio, kPage, 1, cache.pages});
        Tensor ttable(dtable_buffer.p, DType::I32, {cache.logical, 1});
        ops::qsa_index_append(Tensor(dk.p, DType::BF16, {kDi, n, 1}), Tensor(dp.p, DType::I32, {n, 1}),
                              valid == n ? Tensor{} : Tensor(dv.p, DType::I32, {1}),
                              Tensor(dr.p, DType::I32, {1}), tindex, tpooled, ttable,
                              Tensor(dnorm_buffer.p, DType::BF16, {kDi}), geometry, Tensor{},
                              Tensor{}, nullptr);
        cuda_synchronize();
    }

    // Checks blocks [first, floor(frontier / R)) of the pooled plane against the live keys.
    int check(const std::string& label, int frontier, int first = 0) {
        const auto plane = from_device<std::uint16_t>(dpooled.data(), pooled_bytes(cache) / 2);
        std::vector<double> got, want;
        for (int b = first; b < frontier / kRatio; ++b) {
            std::vector<float> mean(kDi);
            for (int d = 0; d < kDi; ++d) {
                double sum = 0;
                for (int j = 0; j < kRatio; ++j) sum += live[b * kRatio + j][d];
                mean[d] = bfr(sum / kRatio);
            }
            const auto expected = norm_rope(mean.data(), norm, std::int64_t(b) * kRatio);
            const auto stored   = stored_pooled(plane, cache, 0, b);
            for (int d = 0; d < kDi; ++d) {
                got.push_back(stored[d]);
                want.push_back(expected[d]);
            }
        }
        if (want.empty()) return 0;
        return verify_pointwise(label, got, want, criterion);
    }
};

// Prefill in chunks, then decode and speculative verify rounds with rollback. Verify windows of W
// columns start at the frontier; `accepted` of them stay live, the rest are rejected drafts whose
// keys were written (valid_columns = W: every column writes) and are overwritten by the next window.
// Lengths straddle block boundaries (L % 4 = 0..3), the 2051 dense/sparse boundary, a page edge and
// long contexts. Every step re-checks the whole pooled plane against the oracle, so a stale block
// (a draft that completed a block and was then rejected) or a skipped block is a failure.
int rollback_case(const std::string& label, int length, int chunk, std::mt19937& rng) {
    PoolHarness h(rng, length + 64);
    if (length > 100000) h.criterion = PointwiseCriterion{3.2e-2, 5.0e-2};
    int failures = 0;
    for (int start = 0; start < length; start += chunk) {
        std::vector<int> p(std::min(chunk, length - start));
        std::iota(p.begin(), p.end(), start);
        h.append(p, int(p.size()));
    }
    failures += h.check(label + " prefill", length);
    int frontier = length;
    // accepted-token counts per round (1 = all drafts rejected, 3 = all accepted).
    for (int accepted : {1, 2, 3, 1, 1, 2, 3}) {
        std::vector<int> p{frontier, frontier + 1, frontier + 2};
        h.append(p, 3); // every column writes, drafts included
        // The block a rejected draft completed is stale until the live token takes its slot:
        // only the accepted prefix is live, so only blocks below the new frontier are read.
        const int new_frontier = frontier + accepted;
        for (int t = new_frontier; t < frontier + 3; ++t) h.written[t] = 0;
        failures += h.check(label + " verify", new_frontier, std::max(0, frontier / kRatio - 1));
        frontier = new_frontier;
    }
    // Plain decode steps (W=1) across the next block boundaries, then a final full check.
    for (int i = 0; i < 9; ++i) {
        h.append({frontier}, 1);
        ++frontier;
    }
    failures += h.check(label + " decode", frontier);
    // Tail columns that repeat a live position and are not written (valid_columns < W).
    h.append({frontier, frontier + 1, frontier + 1, frontier + 1}, 2);
    frontier += 2;
    failures += h.check(label + " valid_columns", frontier);
    std::cout << label << ": " << (failures ? "FAIL" : "ok") << '\n';
    return failures;
}

} // namespace

int main(int argc, char** argv) {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    std::mt19937 rng(20261001);
    if (argc > 1 && std::string(argv[1]) == "--bench") {
        for (int v : {32768, 131072, 262144}) bench_case(v, 1, 50, rng);
        bench_case(65536, 1024, 10, rng);
        bench_case(98304, 1024, 10, rng);
        bench_case(98304, 2048, 10, rng);
        bench_case(262144, 2048, 5, rng);
        return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "--bench-attn") {
        bench_attn_case(4096, 1, 500, rng);
        bench_attn_case(32768, 1, 500, rng);
        bench_attn_case(98304, 1, 500, rng);
        bench_attn_case(32768, 3, 200, rng);
        bench_attn_case(6000, 1024, 20, rng);
        bench_attn_case(10240, 1024, 20, rng);
        bench_attn_case(32768, 1024, 20, rng);
        bench_attn_case(98304, 1024, 20, rng);
        bench_attn_case(10240, 4096, 10, rng);
        bench_attn_case(4096, 1, 500, rng, false);
        bench_attn_case(10240, 1024, 20, rng, false);
        return 0;
    }
    if (argc > 2 && std::string(argv[1]) == "--quality-scale") g_quality_scale = std::max(1, std::atoi(argv[2]));
    int failures = prepare_query_case(rng);
    failures += prepare_query_mrope_case(rng);
    failures += append_valid_columns_case(rng);
    // Pooled-plane maintenance: lengths around multiples of 4, the 2051 dense/sparse boundary,
    // page edges, 32K and 128K, prefill chunks of 512 (a chunk edge inside a block when
    // length % 4 != 0 is not possible: chunks are multiples of 4, the tails exercise W=1 and W=3).
    for (int length : {1, 2, 3, 4, 5, 63, 64, 65, 2047, 2048, 2049, 2050, 2051, 2052, 2053})
        failures += rollback_case("qsa pooled rollback L=" + std::to_string(length), length, 512, rng);
    failures += rollback_case("qsa pooled rollback L=32767", 32767, 4096, rng);
    failures += rollback_case("qsa pooled rollback L=32769", 32769, 4096, rng);
    failures += rollback_case("qsa pooled rollback L=131071", 131071, 16384, rng);
    failures += rollback_case("qsa pooled rollback L=4099 prefill chunk 6", 4099, 6, rng);
    // Prefill chunk crossing the dense-equivalent boundary (positions 1950..2149).
    failures += select_case("qsa_select prefill", 200, {2149}, rng);
    // Decode rows: dense, exactly at the boundary (2051 visible), first sparse (2052), long.
    failures += select_case("qsa_select decode", 1, {99, 2050, 2051, 9000}, rng);
    // Multimodal: recorded image-grid / rope-delta positions, prefill and decode.
    failures += select_case("qsa_select mrope prefill", 200, {2149}, rng, true);
    failures += select_case("qsa_select mrope decode", 1, {2051, 5000}, rng, true);
    // Zero query: every block scores 0, so the tie rule (lower block index first) is exact.
    failures += select_case("qsa_select tie order", 1, {4099, 9000}, rng, false, true);
    // Whole path, GQA 16/2, shuffled pages, T=1 decode below/at/above the dense extent
    // (visible 2000, 2051, 2052 [first sparse], 2053, 4099 [V%4=3], 6001 [V%4=1], 8192, 40000).
    failures += full_path_case("qsa path decode <=4099", 1, {1999, 2050, 2051, 2052, 4098}, rng);
    failures += full_path_case("qsa path decode 6001/8192", 1, {6000, 8191}, rng);
    failures += full_path_case("qsa path decode 40000", 1, {39999}, rng);
    // Prefill chunks: crossing 2051, and a 64-column chunk ending at 4099 visible (V%4=3).
    failures += full_path_case("qsa path prefill cross-2051", 200, {2149}, rng);
    failures += full_path_case("qsa path prefill 64@4099", 64, {4098}, rng);
    failures += full_path_case("qsa path prefill 512@6000 (many CTAs per SM, 2048-key sets)", 512, {5999}, rng);
    // Real shapes: chunk widths 1, 3 (verify), 64, 1024 and 2048 at 98K, a 2048 chunk at 262K.
    failures += select_quality_case("qsa select 98K decode", 1, 98303, 1, rng);
    failures += select_quality_case("qsa select 98K verify", 3, 98303, 3, rng);
    failures += select_quality_case("qsa select 98K W=64", 64, 98303, 16, rng);
    failures += select_quality_case("qsa select 98K chunk 1024", 1024, 98303, 64, rng);
    failures += select_quality_case("qsa select 98K chunk 2048", 2048, 98303, 64, rng);
    failures += select_quality_case("qsa select 262K chunk 2048", 2048, 262143, 24, rng);
    failures += sparse_attention_case(KvCacheStorage::BFloat16, rng);
    failures += sparse_attention_case(KvCacheStorage::Fp8E4M3Row256, rng);
    std::cout << (failures ? "FAIL" : "OK") << " qsa\n";
    return failures ? 1 : 0;
}
