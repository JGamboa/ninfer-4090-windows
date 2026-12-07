// Host PLE row gather (Qwen4 n-gram hashing). Expected rows come from an independent Python
// transcription of transformers' Qwen4MoeTextNGramEmbedding (segment-aware right shift, int64
// wrapping multiply, floor remainder); the multipliers are large so the products wrap.
#include "models/qwen3_5/execution/ple_rows.h"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <span>
#include <stdexcept>
#include <vector>

using namespace ninfer::models::qwen3_5;
using namespace ninfer::models::qwen3_5::execution;

namespace {

constexpr int kEos = 7;
constexpr std::int64_t kMultipliers[3] = {INT64_C(-7046029254386353131), INT64_C(-3335678366873096957), INT64_C(-8306560040656073257)};
constexpr std::int64_t kSizes[16] = {1009, 1013, 1019, 1021, 1031, 1033, 1039, 1049, 1051, 1061, 1063, 1069, 1087, 1091, 1093, 1097};
constexpr std::int64_t kOffsets[16] = {0, 1009, 2022, 3041, 4062, 5093, 6126, 7165, 8214, 9265, 10326, 11389, 12458, 13545, 14636, 15729};
constexpr int kTokens[20] = {5, 12, 7, 3, 99, 7, 7, 41, 1000, 2, 7, 8, 9, 10, 11, 12, 13, 7, 14, 15};
constexpr std::int64_t kRows[20][16] = {
    {618, 1231, 3039, 3729, 4866, 5175, 6163, 7409, 9226, 10269, 11043, 11823, 13292, 14105, 15449, 16721},
    {310, 1795, 2169, 3269, 4333, 5723, 6863, 7293, 9239, 10061, 10424, 11632, 13089, 14448, 15300, 16313},
    {693, 1700, 2232, 3570, 4769, 5328, 6187, 7498, 8902, 9628, 10455, 11453, 13404, 14405, 15698, 16637},
    {911, 1298, 2778, 3941, 4832, 5400, 6759, 7730, 9061, 9614, 10934, 11593, 13215, 13643, 15186, 16094},
    {60, 1658, 2797, 3732, 4822, 6079, 6288, 7524, 9003, 9499, 10657, 12337, 13516, 14305, 14784, 16569},
    {254, 1523, 2219, 3499, 4810, 5765, 6692, 7462, 8405, 9662, 10535, 11904, 12697, 13755, 15089, 16440},
    {907, 1269, 2133, 3417, 4225, 5962, 7134, 7849, 8763, 9455, 11139, 11938, 13478, 14318, 15085, 16275},
    {500, 1840, 2104, 3609, 4459, 5400, 6769, 7476, 8219, 10320, 10825, 11417, 12521, 14291, 15544, 16488},
    {826, 1360, 2579, 3914, 4129, 5887, 6922, 7915, 8624, 9975, 10929, 12292, 12676, 13753, 15444, 16052},
    {833, 1708, 2674, 3576, 4818, 5705, 6672, 7778, 9144, 9870, 10654, 11770, 13367, 13636, 15446, 16334},
    {628, 1219, 2303, 3338, 4750, 5196, 6411, 7262, 9251, 9473, 10809, 11848, 12484, 14001, 14639, 15885},
    {350, 1429, 2670, 3747, 4223, 6102, 6178, 7913, 8324, 9969, 11104, 12341, 12678, 13617, 14654, 15970},
    {725, 1257, 2091, 3257, 4415, 5161, 6644, 7846, 8604, 10324, 10481, 11995, 13052, 14372, 15237, 16416},
    {709, 1160, 2696, 3198, 5029, 5806, 6883, 7735, 8648, 9572, 10651, 11770, 12474, 13706, 14877, 16119},
    {279, 1408, 2440, 3728, 4760, 5262, 6735, 7616, 8305, 9726, 10840, 12256, 13401, 13798, 15449, 16479},
    {694, 1848, 2041, 3374, 4993, 5571, 6285, 7717, 8721, 9652, 10949, 11962, 12800, 14456, 15684, 16066},
    {635, 1168, 2900, 3854, 4968, 5944, 7087, 7780, 9110, 9568, 10801, 12085, 13104, 14250, 15594, 16396},
    {99, 1115, 2031, 3406, 4831, 5946, 6642, 7291, 9078, 9974, 10997, 11665, 12906, 13809, 15662, 15942},
    {520, 1643, 2920, 3934, 5005, 5968, 6597, 8191, 9160, 10319, 10669, 11984, 12508, 14165, 15063, 16809},
    {798, 1548, 2358, 3960, 4472, 5456, 6536, 8069, 9183, 9954, 11279, 11946, 13345, 13821, 15110, 15769},
};

constexpr std::uint64_t kTotalRows = 16826;
constexpr std::uint64_t kShardRows = 8413; // two equal shards
constexpr std::uint32_t kRowBytes  = 8;    // each row stores its own global index

constexpr std::uint8_t kPadding = 0xAB;

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << "\n";
        ++failures;
    }
}

struct Fixture {
    std::vector<std::uint8_t> shards[2];
    PleLayerConfig layer;
    PleConfig config;
    PleParameters parameters;

    Fixture() {
        for (int s = 0; s < 2; ++s) {
            shards[s].resize(kShardRows * kRowBytes);
            for (std::uint64_t r = 0; r < kShardRows; ++r) {
                const std::uint64_t global = static_cast<std::uint64_t>(s) * kShardRows + r;
                std::memcpy(&shards[s][r * kRowBytes], &global, sizeof(global));
            }
        }
        layer.layer = 1;
        layer.multipliers.assign(std::begin(kMultipliers), std::end(kMultipliers));
        layer.head_vocab_sizes.assign(std::begin(kSizes), std::end(kSizes));
        layer.head_offsets.assign(std::begin(kOffsets), std::end(kOffsets));
        layer.table_rows   = kTotalRows;
        layer.table_shards = 2;
        config.ngram_size      = 3;
        config.heads_per_ngram = 8;
        config.embed_dim       = 16 * kRowBytes;
        config.conv_kernel     = 4;
        config.eos_token_id    = kEos;
        parameters.config      = &layer;
        parameters.table       = {shards[0].data(), shards[1].data()};
        parameters.shard_rows  = kShardRows;
        parameters.row_bytes   = kRowBytes;
    }

    std::vector<std::uint8_t> gather(std::span<const int> window, std::size_t origin,
                                     std::size_t begin, std::size_t count,
                                     std::size_t pitch = 16 * kRowBytes) const {
        std::vector<std::uint8_t> out(count * pitch, kPadding);
        gather_ple_rows(parameters, config, window, origin, begin, count, out.data(), pitch);
        return out;
    }
};

std::uint64_t row_at(const std::vector<std::uint8_t>& out, std::size_t column, int head,
                     std::size_t pitch = 16 * kRowBytes) {
    std::uint64_t value = 0;
    std::memcpy(&value, &out[column * pitch + static_cast<std::size_t>(head) * kRowBytes],
                sizeof(value));
    return value;
}

} // namespace

int main() {
    const Fixture f;
    const std::span<const int> tokens(kTokens);

    // The whole sequence against the transformers transcription.
    {
        const auto out = f.gather(tokens, 0, 0, 20);
        bool ok        = true;
        for (std::size_t p = 0; p < 20; ++p) {
            for (int h = 0; h < 16; ++h) {
                ok = ok && row_at(out, p, h) == static_cast<std::uint64_t>(kRows[p][h]);
            }
        }
        check(ok, "full-sequence hash and gather");
    }
    // A decode-style window: only the last n-1 tokens before the position are present.
    for (std::size_t begin : {2UL, 5UL, 6UL, 11UL, 19UL}) {
        const std::size_t origin = begin >= 2 ? begin - 2 : 0;
        const auto out =
            f.gather(tokens.subspan(origin, begin + 1 - origin), origin, begin, 1);
        bool ok = true;
        for (int h = 0; h < 16; ++h) {
            ok = ok && row_at(out, 0, h) == static_cast<std::uint64_t>(kRows[begin][h]);
        }
        check(ok, "windowed single-position gather");
    }
    // A chunk that continues a prompt: begin > 0 with a window from begin-2.
    {
        const auto out = f.gather(tokens.subspan(3), 3, 5, 12);
        bool ok        = true;
        for (std::size_t i = 0; i < 12; ++i) {
            for (int h = 0; h < 16; ++h) {
                ok = ok && row_at(out, i, h) == static_cast<std::uint64_t>(kRows[5 + i][h]);
            }
        }
        check(ok, "continuation chunk gather");
    }
    // A window that does not reach back far enough is an error, not a silent EOS.
    {
        bool threw = false;
        try {
            (void)f.gather(tokens.subspan(4), 4, 5, 1);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "short window throws");
    }
    // Threaded gather (>= 128 columns) equals the per-position serial gather.
    {
        std::vector<int> long_tokens(700);
        std::uint32_t state = 12345;
        for (auto& t : long_tokens) {
            state = state * 1664525U + 1013904223U;
            t     = (state >> 24) % 5 == 0 ? kEos : static_cast<int>((state >> 8) % 100000);
        }
        for (int i = 0; i < 20; ++i) { long_tokens[static_cast<std::size_t>(i)] = kTokens[i]; }
        const auto bulk = f.gather(long_tokens, 0, 0, long_tokens.size());
        bool ok         = true;
        for (std::size_t p = 0; p < long_tokens.size(); ++p) {
            const std::size_t origin = p >= 2 ? p - 2 : 0;
            const auto one           = f.gather(
                std::span<const int>(long_tokens).subspan(origin, p + 1 - origin), origin, p, 1);
            ok = ok && std::memcmp(one.data(), &bulk[p * 16 * kRowBytes], one.size()) == 0;
        }
        check(ok, "parallel gather equals serial gather");
        bool prefix_ok = true;
        for (std::size_t p = 0; p < 20; ++p) {
            for (int h = 0; h < 16; ++h) {
                prefix_ok = prefix_ok && row_at(bulk, p, h) == static_cast<std::uint64_t>(kRows[p][h]);
            }
        }
        check(prefix_ok, "parallel gather prefix matches the oracle");
    }
    // A column pitch wider than the gathered rows (the slot of a table whose rows are narrower than
    // the slot): rows land at column * pitch, the padding bytes are never written, and the
    // threaded gather agrees with the serial one.
    {
        constexpr std::size_t kPitch = 16 * kRowBytes + 24;
        const auto out               = f.gather(tokens, 0, 0, 20, kPitch);
        bool ok                      = out.size() == 20 * kPitch;
        for (std::size_t p = 0; p < 20; ++p) {
            for (int h = 0; h < 16; ++h) {
                ok = ok && row_at(out, p, h, kPitch) == static_cast<std::uint64_t>(kRows[p][h]);
            }
            for (std::size_t b = 16 * kRowBytes; b < kPitch; ++b) {
                ok = ok && out[p * kPitch + b] == kPadding;
            }
        }
        check(ok, "pitched gather places rows and leaves the padding alone");
        std::vector<int> long_tokens(400);
        std::uint32_t state = 777;
        for (auto& t : long_tokens) {
            state = state * 1664525U + 1013904223U;
            t     = static_cast<int>((state >> 8) % 100000);
        }
        const auto bulk = f.gather(long_tokens, 0, 0, long_tokens.size(), kPitch);
        bool same       = true;
        for (std::size_t p = 0; p < long_tokens.size(); p += 37) {
            const std::size_t origin = p >= 2 ? p - 2 : 0;
            const auto one           = f.gather(
                std::span<const int>(long_tokens).subspan(origin, p + 1 - origin), origin, p, 1,
                kPitch);
            same = same && std::memcmp(one.data(), &bulk[p * kPitch], kPitch) == 0;
        }
        check(same, "pitched parallel gather equals the serial gather");
    }
    // Prefetch is a pure hint: it validates like a gather, never changes a later gather, and
    // tolerates memory that is not a file mapping.
    {
        const auto before = f.gather(tokens, 0, 0, 20);
        prefetch_ple_rows(f.parameters, f.config, tokens, 0, 0, 20);
        check(f.gather(tokens, 0, 0, 20) == before, "gather after prefetch is unchanged");
        bool threw = false;
        try {
            prefetch_ple_rows(f.parameters, f.config, tokens.subspan(4), 4, 5, 1);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "prefetch with a short window throws");
    }
    if (failures != 0) { return 1; }
    std::cout << "PASS: ple_rows\n";
    return 0;
}
