#pragma once

#include "ninfer/types.h"

#include <charconv>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::product {

// `--global-attention exact|sparse` (Muse Glimmer global layers).
[[nodiscard]] inline GlobalAttentionMode parse_global_attention_mode(std::string_view value) {
    if (value == "exact") { return GlobalAttentionMode::Exact; }
    if (value == "sparse") { return GlobalAttentionMode::Sparse; }
    throw std::invalid_argument("invalid global-attention (exact or sparse): " + std::string(value));
}

inline constexpr const char* kSparseAttentionUsage =
    "--global-attention sparse replaces the exact global attention of a Muse Glimmer model by a "
    "training-free block selection (an approximation; exact is the default): each query tile "
    "attends the first `sink` 64-token blocks, the `local` most recent blocks and the `top` "
    "highest-scoring earlier blocks. --sparse-attention top=N,sink=N,local=N,tile=1|2|4|8,"
    "summary=16|32|64,shortlist=N tunes it (defaults top=128,sink=1,local=32,tile=8,summary=64,"
    "shortlist=1024; shortlist=0 or > top: prefill chunks first keep their best N earlier "
    "blocks); contexts up to (sink+top+local)*64 tokens stay exact.\n";

// `--sparse-attention key=value[,key=value...]`; keys: top, sink, local, tile, summary, shortlist.
// Range checks belong to the Engine; this only parses.
inline void parse_sparse_attention_spec(std::string_view spec, GlobalAttentionOptions& out) {
    const auto fail = [&](std::string_view item) {
        throw std::invalid_argument("invalid sparse-attention item: " + std::string(item));
    };
    while (!spec.empty()) {
        const std::size_t comma     = spec.find(',');
        const std::string_view item = spec.substr(0, comma);
        spec = comma == std::string_view::npos ? std::string_view{} : spec.substr(comma + 1);
        const std::size_t eq = item.find('=');
        if (eq == std::string_view::npos || eq == 0 || eq + 1 >= item.size()) { fail(item); }
        const std::string_view key   = item.substr(0, eq);
        const std::string_view value = item.substr(eq + 1);
        std::uint32_t number = 0;
        const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), number);
        if (error != std::errc{} || end != value.data() + value.size()) { fail(item); }
        if (key == "top") {
            out.top_blocks = number;
        } else if (key == "sink") {
            out.sink_blocks = number;
        } else if (key == "local") {
            out.local_blocks = number;
        } else if (key == "tile") {
            out.tile_columns = number;
        } else if (key == "summary") {
            out.summary_tokens = number;
        } else if (key == "shortlist") {
            out.shortlist_blocks = number;
        } else {
            fail(item);
        }
    }
}

[[nodiscard]] inline std::string global_attention_description(const GlobalAttentionOptions& g) {
    if (!g.sparse()) { return "exact"; }
    return "sparse top=" + std::to_string(g.top_blocks) + ",sink=" + std::to_string(g.sink_blocks) +
           ",local=" + std::to_string(g.local_blocks) + ",tile=" + std::to_string(g.tile_columns) +
           ",summary=" + std::to_string(g.summary_tokens) + ",shortlist=" +
           std::to_string(g.shortlist_blocks);
}

} // namespace ninfer::product
