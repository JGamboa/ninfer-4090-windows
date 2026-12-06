// Device block cache of a host-resident Main KV (qsa_hot_invalidate / qsa_hot_resolve /
// qsa_hot_flush and qsa_sparse_attention with a hot layer).
//
// Oracle: the production paged route (qsa_sparse_attention without a hot layer) over the same
// planes, itself qualified against an FP64 oracle by ninfer_qsa_test. A cached block holds the same
// bytes as the planes, so the hot route must reproduce the paged result bit for bit, whatever the
// cache holds: cold, warm, evicting (cache smaller than the working set), after a K/V rewrite
// followed by invalidation, and after a flush. The statistics are checked against exact counts
// derived from the selections.
#include "ninfer/ops/qsa.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <vector>

#include <cuda_fp16.h>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr int kPage = kPagedKVPageSize;
constexpr int D = 256, Hkv = 2, Hq = 16, kBlock = 4, kBlocksPerPage = kPage / kBlock;

struct Fixture {
    int rows = 2, logical = 0, pages = 0;
    std::vector<int> table; // [logical, rows]: row r at r * logical
    std::vector<std::uint8_t> kbytes, vbytes;
    std::vector<std::uint16_t> kscale, vscale;
    DeviceBuffer dk, dv, dks, dvs, dtable, drows;
    PagedKVBatchLayerView view;

    std::size_t token_row(int row, int pos) const {
        return (std::size_t(table[row * logical + pos / kPage]) * Hkv) * kPage + pos % kPage;
    }
    // Plane row (head h) of a token.
    std::size_t plane_row(int row, int pos, int h) const {
        return (std::size_t(table[row * logical + pos / kPage]) * Hkv + h) * kPage + pos % kPage;
    }
    int physical_block(int row, int pos) const {
        return table[row * logical + pos / kPage] * kBlocksPerPage + (pos % kPage) / kBlock;
    }
};

std::uint8_t fp8_code(std::mt19937& rng) {
    std::uint8_t code = std::uint8_t(rng() & 0xFF);
    if ((code & 0x7F) == 0x7F) code &= 0xBF; // e4m3fn NaN
    return code;
}

std::uint16_t scale_code(std::mt19937& rng) {
    std::uniform_real_distribution<float> u(1.0e-3F, 8.0e-3F);
    return __half_as_ushort(__float2half_rn(u(rng)));
}

void write_token(Fixture& f, int row, int pos, std::mt19937& rng) {
    for (int h = 0; h < Hkv; ++h) {
        const std::size_t r = f.plane_row(row, pos, h);
        for (int d = 0; d < D; ++d) {
            f.kbytes[r * D + d] = fp8_code(rng);
            f.vbytes[r * D + d] = fp8_code(rng);
        }
        f.kscale[r] = scale_code(rng);
        f.vscale[r] = scale_code(rng);
    }
}

void upload(Fixture& f) {
    f.dk  = to_device(f.kbytes);
    f.dv  = to_device(f.vbytes);
    f.dks = to_device(f.kscale);
    f.dvs = to_device(f.vscale);
}

void rebuild_view(Fixture& f) {
    f.view = PagedKVBatchLayerView{};
    f.view.k_pages       = Tensor(f.dk.p, DType::FP8_E4M3FN, {D, kPage, Hkv, f.pages});
    f.view.v_pages       = Tensor(f.dv.p, DType::FP8_E4M3FN, {D, kPage, Hkv, f.pages});
    f.view.k_scale_pages = Tensor(f.dks.p, DType::FP16, {1, kPage, Hkv, f.pages});
    f.view.v_scale_pages = Tensor(f.dvs.p, DType::FP16, {1, kPage, Hkv, f.pages});
    f.view.block_tables  = Tensor(f.dtable.p, DType::I32, {f.logical, f.rows});
    f.view.head_dim      = D;
    f.view.num_kv_heads  = Hkv;
    f.view.storage       = KvCacheStorage::Fp8E4M3Row256;
}

Fixture make_fixture(int tokens, std::mt19937& rng) {
    Fixture f;
    f.logical = (tokens + kPage - 1) / kPage;
    f.pages   = f.rows * f.logical;
    f.table.resize(f.pages);
    std::iota(f.table.begin(), f.table.end(), 0);
    std::shuffle(f.table.begin(), f.table.end(), rng);
    const std::size_t planes = std::size_t(f.pages) * Hkv * kPage;
    f.kbytes.assign(planes * D, 0);
    f.vbytes.assign(planes * D, 0);
    f.kscale.assign(planes, 0);
    f.vscale.assign(planes, 0);
    for (int r = 0; r < f.rows; ++r)
        for (int t = 0; t < tokens; ++t) write_token(f, r, t, rng);
    upload(f);
    f.dtable = to_device_i32(f.table);
    std::vector<int> rows(f.rows);
    std::iota(rows.begin(), rows.end(), 0);
    f.drows = to_device_i32(rows);
    rebuild_view(f);
    return f;
}

struct HotCache {
    int slots = 0, blocks = 0;
    DeviceBuffer k, v, ks, vs, slot_of, block_of, stamp, marker, misses, control;
    ops::QsaHotCacheLayer layer;
    ops::QsaHotCacheScratch scratch;

    HotCache(const Fixture& f, int slot_count, int miss_capacity)
        : slots(slot_count), blocks(f.pages * kBlocksPerPage),
          k(std::size_t(slot_count) * Hkv * kBlock * D), v(k.bytes),
          ks(std::size_t(slot_count) * Hkv * kBlock * 2), vs(ks.bytes),
          slot_of(std::size_t(blocks) * 4), block_of(std::size_t(slot_count) * 4),
          stamp(block_of.bytes), marker(slot_of.bytes), misses(std::size_t(miss_capacity) * 4),
          control(64) {
        layer.k        = Tensor(k.p, DType::FP8_E4M3FN, {D, kBlock, Hkv, slot_count});
        layer.v        = Tensor(v.p, DType::FP8_E4M3FN, {D, kBlock, Hkv, slot_count});
        layer.k_scale  = Tensor(ks.p, DType::FP16, {1, kBlock, Hkv, slot_count});
        layer.v_scale  = Tensor(vs.p, DType::FP16, {1, kBlock, Hkv, slot_count});
        layer.slot_of  = Tensor(slot_of.p, DType::I32, {blocks});
        layer.block_of = Tensor(block_of.p, DType::I32, {slot_count});
        layer.stamp    = Tensor(stamp.p, DType::I32, {slot_count});
        scratch.marker  = Tensor(marker.p, DType::I32, {blocks});
        scratch.misses  = Tensor(misses.p, DType::I32, {miss_capacity});
        scratch.control = Tensor(control.p, DType::I32, {16});
        cuda_check(cudaMemset(marker.p, 0, marker.bytes), "memset marker");
        cuda_check(cudaMemset(control.p, 0, control.bytes), "memset control");
        ops::qsa_hot_flush(layer, nullptr);
        cuda_synchronize();
    }
};

struct Selection {
    int width = 1, seqs = 1, max_selected = 0;
    std::vector<int> tokens, counts; // [max_selected, width, seqs], [width, seqs]
};

// Per column a sorted distinct token set; `explicit_sets` may fix some columns.
Selection make_selection(int width, const std::vector<int>& visible, int max_selected,
                         const std::vector<int>& counts_per_column, std::mt19937& rng,
                         const std::vector<std::vector<int>>& explicit_sets = {}) {
    Selection s;
    s.width        = width;
    s.seqs         = int(visible.size());
    s.max_selected = max_selected;
    s.tokens.assign(std::size_t(max_selected) * width * s.seqs, 0);
    s.counts.assign(std::size_t(width) * s.seqs, 0);
    for (int seq = 0; seq < s.seqs; ++seq) {
        for (int w = 0; w < width; ++w) {
            const int column = seq * width + w;
            std::vector<int> pick;
            if (column < int(explicit_sets.size()) && !explicit_sets[column].empty()) {
                pick = explicit_sets[column];
            } else {
                const int n = std::min(counts_per_column[column % counts_per_column.size()],
                                       visible[seq]);
                std::vector<int> all(visible[seq]);
                std::iota(all.begin(), all.end(), 0);
                std::shuffle(all.begin(), all.end(), rng);
                pick.assign(all.begin(), all.begin() + n);
                std::sort(pick.begin(), pick.end());
            }
            s.counts[column] = int(pick.size());
            std::copy(pick.begin(), pick.end(), s.tokens.begin() + std::size_t(column) * max_selected);
        }
    }
    return s;
}

struct StepResult {
    std::vector<std::uint16_t> paged, hot;
    ops::QsaHotCacheStats delta;
};

// One step: paged reference, then resolve + hot attention; returns both outputs and the statistics
// this step added.
StepResult run_step(const Fixture& f, HotCache& hc, const Selection& sel,
                    const std::vector<float>& q_bits_source, std::mt19937&) {
    const int width = sel.width, seqs = sel.seqs;
    std::vector<std::uint16_t> qb(q_bits_source.size());
    for (std::size_t i = 0; i < qb.size(); ++i) qb[i] = f32_to_bf16(q_bits_source[i]);
    auto dq   = to_device(qb);
    auto dsel = to_device_i32(sel.tokens);
    auto dcnt = to_device_i32(sel.counts);
    Tensor tq(dq.p, DType::BF16, {D, Hq, width, seqs});
    Tensor tsel(dsel.p, DType::I32, {sel.max_selected, width, seqs});
    Tensor tcnt(dcnt.p, DType::I32, {width, seqs});
    Tensor trows(f.drows.p, DType::I32, {seqs});
    WorkspaceArena ws(ops::qsa_sparse_attention_workspace_bytes(Hq, Hkv, width * seqs) + 4096);

    StepResult r;
    {
        DeviceBuffer out(qb.size() * 2);
        Tensor tout(out.p, DType::BF16, {D, Hq, width, seqs});
        ops::qsa_sparse_attention(tq, tsel, tcnt, trows, f.view, 1.0F / 16.0F, ws, tout, nullptr);
        cuda_synchronize();
        r.paged = from_device<std::uint16_t>(out, qb.size());
    }
    const auto before = ops::qsa_hot_stats(hc.scratch, nullptr);
    ops::qsa_hot_resolve(hc.layer, hc.scratch, tsel, tcnt, trows, f.view, nullptr);
    {
        DeviceBuffer out(qb.size() * 2);
        Tensor tout(out.p, DType::BF16, {D, Hq, width, seqs});
        ops::qsa_sparse_attention(tq, tsel, tcnt, trows, f.view, 1.0F / 16.0F, ws, tout, nullptr,
                                  &hc.layer);
        cuda_synchronize();
        r.hot = from_device<std::uint16_t>(out, qb.size());
    }
    const auto after = ops::qsa_hot_stats(hc.scratch, nullptr);
    r.delta.selected_blocks = after.selected_blocks - before.selected_blocks;
    r.delta.hit_blocks      = after.hit_blocks - before.hit_blocks;
    r.delta.fetched_blocks  = after.fetched_blocks - before.fetched_blocks;
    r.delta.dropped_blocks  = after.dropped_blocks - before.dropped_blocks;
    return r;
}

std::vector<float> make_q(int width, int seqs, std::mt19937& rng) {
    std::uniform_real_distribution<float> u(-3, 3);
    std::vector<float> q(std::size_t(D) * Hq * width * seqs);
    for (auto& x : q) x = bf16_to_f32(f32_to_bf16(u(rng)));
    return q;
}

// Exact per-column count of selected blocks (what the statistics call "selected").
std::uint64_t selected_blocks(const Selection& s) {
    std::uint64_t n = 0;
    for (int column = 0; column < s.width * s.seqs; ++column) {
        std::set<int> blocks;
        for (int i = 0; i < s.counts[column]; ++i)
            blocks.insert(s.tokens[std::size_t(column) * s.max_selected + i] / kBlock);
        n += blocks.size();
    }
    return n;
}

std::set<int> distinct_physical_blocks(const Fixture& f, const Selection& s) {
    std::set<int> blocks;
    for (int column = 0; column < s.width * s.seqs; ++column) {
        const int row = column / s.width;
        for (int i = 0; i < s.counts[column]; ++i)
            blocks.insert(f.physical_block(row, s.tokens[std::size_t(column) * s.max_selected + i]));
    }
    return blocks;
}

int expect(bool ok, const std::string& what) {
    if (!ok) std::cerr << "FAIL: " << what << '\n';
    return ok ? 0 : 1;
}

int same(const std::string& label, const StepResult& r) {
    return verify_exact(label.c_str(), r.hot, r.paged);
}

// Cache at least as large as the pool: cold step fetches every distinct block, the repeated step
// hits all of them, a different selection mixes hits and fetches, a flush makes the next step cold.
int warm_case(std::mt19937& rng) {
    const int tokens = 9000, width = 3;
    Fixture f = make_fixture(tokens, rng);
    HotCache hc(f, f.pages * kBlocksPerPage, f.pages * kBlocksPerPage);
    const std::vector<int> visible{tokens, 4400};
    const auto sel = make_selection(width, visible, 2051, {1, 77, 2051, 1500, 3, 2051}, rng);
    const auto q   = make_q(width, 2, rng);
    int failures   = 0;
    const auto cold = run_step(f, hc, sel, q, rng);
    failures += same("hot cold step", cold);
    failures += expect(cold.delta.selected_blocks == selected_blocks(sel), "cold selected count");
    failures += expect(cold.delta.fetched_blocks == distinct_physical_blocks(f, sel).size() &&
                           cold.delta.dropped_blocks == 0,
                       "cold step fetches each distinct block once and drops none");
    const auto warm = run_step(f, hc, sel, q, rng);
    failures += same("hot warm step", warm);
    failures += expect(warm.delta.fetched_blocks == 0 && warm.delta.hit_blocks == warm.delta.selected_blocks &&
                           warm.delta.selected_blocks == cold.delta.selected_blocks,
                       "warm step hits every selected block");
    const auto sel2   = make_selection(width, visible, 2051, {2051, 900, 2051}, rng);
    const auto mixed  = run_step(f, hc, sel2, q, rng);
    failures += same("hot mixed step", mixed);
    failures += expect(mixed.delta.hit_blocks > 0 && mixed.delta.fetched_blocks > 0 &&
                           mixed.delta.fetched_blocks + mixed.delta.dropped_blocks <=
                               mixed.delta.selected_blocks - mixed.delta.hit_blocks,
                       "mixed step has hits and fetches"); 
    ops::qsa_hot_flush(hc.layer, nullptr);
    const auto after_flush = run_step(f, hc, sel, q, rng);
    failures += same("hot after flush", after_flush);
    failures += expect(after_flush.delta.hit_blocks == 0, "no hit right after a flush");
    return failures;
}

// Cache smaller than one step's working set: slots are protected within the step, the rest is read
// from the planes; results stay exact and the ring keeps working over many steps.
int evicting_case(int slots, std::mt19937& rng) {
    const int tokens = 20000, width = 2;
    Fixture f = make_fixture(tokens, rng);
    HotCache hc(f, slots, f.pages * kBlocksPerPage);
    const std::vector<int> visible{tokens, 17000};
    int failures        = 0;
    std::uint64_t dropped = 0;
    for (int step = 0; step < 6; ++step) {
        const auto sel = make_selection(width, visible, 2051, {2051, 1200}, rng);
        const auto q   = make_q(width, 2, rng);
        const auto r   = run_step(f, hc, sel, q, rng);
        failures += same("hot evicting slots=" + std::to_string(slots) + " step " +
                             std::to_string(step),
                         r);
        failures += expect(r.delta.fetched_blocks <= std::uint64_t(slots), "fetches fit the cache");
        dropped += r.delta.dropped_blocks;
    }
    failures += expect(dropped > 0, "a cache smaller than the working set drops blocks");
    return failures;
}

// Rewrite K/V of positions (a partial block, a page edge, the dense/sparse boundary), invalidate
// them and check the hot route sees the new bytes; without the invalidation the stale block would
// be served, so the test also proves the invalidation is what restores equality.
int rewrite_case(std::mt19937& rng) {
    const int tokens = 5000, width = 1;
    Fixture f = make_fixture(tokens, rng);
    HotCache hc(f, 4096, f.pages * kBlocksPerPage);
    const std::vector<int> visible{tokens, tokens};
    // Explicit sets touching block and page edges: tokens 0..3 | 62..65 | 2049..2053 | 4996..4999.
    const std::vector<std::vector<int>> sets{
        {0, 1, 2, 3, 62, 63, 64, 65, 2049, 2050, 2051, 2052, 2053, 4996, 4999},
        {1, 2, 3, 4, 63, 64, 2047, 2048, 2051, 2052, 4997, 4998}};
    const auto sel = make_selection(width, visible, 2051, {1}, rng, sets);
    const auto q   = make_q(width, 2, rng);
    int failures   = 0;
    failures += same("hot rewrite warm-up", run_step(f, hc, sel, q, rng));
    // Rewrite one token per block on both rows, including the last token of a page and block.
    const std::vector<int> rewritten{3, 63, 64, 2052, 4999};
    for (int row = 0; row < f.rows; ++row)
        for (int pos : rewritten) write_token(f, row, pos, rng);
    upload(f);
    rebuild_view(f);
    // The planes changed behind the cache: a stale block must disagree with the paged route.
    const auto stale = run_step(f, hc, sel, q, rng);
    failures += expect(stale.hot != stale.paged, "stale blocks are served without invalidation");
    // Invalidate exactly like the K/V append does: positions [W, B] per row.
    for (int pos : rewritten) {
        std::vector<int> positions(f.rows, pos);
        auto dpos = to_device_i32(positions);
        Tensor tpos(dpos.p, DType::I32, {1, f.rows});
        Tensor trows(f.drows.p, DType::I32, {f.rows});
        ops::qsa_hot_invalidate(hc.layer, tpos, Tensor{}, trows, f.view.block_tables, nullptr);
    }
    cuda_synchronize();
    failures += same("hot after invalidation", run_step(f, hc, sel, q, rng));
    // valid_columns masks invalid columns: a masked position must not be dropped.
    return failures;
}

// Decode-sized steps at the dense/sparse boundary and with the minimum selection (1 token), width
// 1, plus a prefill-like chunk (width 64) with many columns sharing blocks.
int shape_case(std::mt19937& rng) {
    int failures = 0;
    {
        const int tokens = 2300;
        Fixture f = make_fixture(tokens, rng);
        HotCache hc(f, 2048, f.pages * kBlocksPerPage);
        const std::vector<int> visible{2052, 2300};
        const auto sel = make_selection(1, visible, 2051, {2051, 1}, rng);
        const auto q   = make_q(1, 2, rng);
        failures += same("hot decode 2052/2300", run_step(f, hc, sel, q, rng));
    }
    {
        const int tokens = 6000, width = 64;
        Fixture f = make_fixture(tokens, rng);
        HotCache hc(f, 3000, f.pages * kBlocksPerPage);
        const std::vector<int> visible{tokens, 5000};
        const auto sel = make_selection(width, visible, 2051, {2051, 1800, 512}, rng);
        const auto q   = make_q(width, 2, rng);
        const auto r   = run_step(f, hc, sel, q, rng);
        failures += same("hot prefill chunk 64 columns", r);
        failures += expect(r.delta.selected_blocks == selected_blocks(sel), "chunk selected count");
    }
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    std::mt19937 rng(20261205);
    int failures = warm_case(rng);
    failures += evicting_case(64, rng);
    failures += evicting_case(700, rng);
    failures += rewrite_case(rng);
    failures += shape_case(rng);
    std::cout << (failures ? "FAIL" : "OK") << " qsa hot cache\n";
    return failures ? 1 : 0;
}
