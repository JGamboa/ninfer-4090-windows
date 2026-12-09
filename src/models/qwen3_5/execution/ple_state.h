#pragma once

#include "core/tensor.h"
#include "models/qwen3_5/execution/qsa_cache.h"
#include "models/qwen3_5/state/read_ahead_lanes.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::models::qwen3_5::execution {

using qwen3_5::ReadAheadLanes;

/**
 * The PLE rows of the next Prefill chunk, gathered on the host while the device runs the current
 * chunk: `rows` holds `count` column slots of embed_dim bytes for the prompt positions
 * [begin, begin+count), hashed from `tokens` (the prompt from `window_begin`). The consumer uses
 * them only if its own prompt window holds the same tokens.
 */
struct PleLookahead {
    std::vector<std::uint8_t> rows;
    std::vector<int> tokens;
    std::size_t window_begin = 0;
    std::size_t begin        = 0;
    std::size_t count        = 0;
};

/**
 * PLE inputs the Program (state owner) provides to the text execution. Qwen4 has one PLE layer
 * (config.ple->layers.size() == 1); its hashed rows are gathered on the host and its convolution
 * window is request state.
 */
struct PleRuntime {
    // BF16 [S*H, 9, slots] convolution-window pool (9 = ops::kPleConvState) of each PLE layer, in
    // PleConfig::layers order. A window is addressed by the same Linear Attention state slot ids
    // as the GDN states: prefill reads linear_state_source_slot and writes
    // linear_state_destination_slot; ordinary decode (width 1) reads
    // linear_state_source_slots[b] and writes linear_state_destination_slots[b]. A new request
    // starts from an all-zero window.
    std::span<const Tensor> conv_states;

    // Pinned host staging for the rows gathered by a prefill chunk: at least
    // chunk_tokens * PleConfig::embed_dim bytes: a slot of embed_dim bytes per column, of which
    // the stored rows (FP8: all, IQ4_NL: 9/16) fill the head. Prefill hashes from the full
    // prompt it is handed, so it needs no token state.
    std::uint8_t* staging       = nullptr;
    std::size_t staging_bytes   = 0;
    // Rows of the next Prefill chunk (Program state); null: every chunk gathers its own.
    PleLookahead* lookahead     = nullptr;

    // Speculative verify binds the same pointer to U8 slots [embed_dim, W*B], column b*W+j the
    // rows of lane b's j-th verify column.
    // Ordinary decode: device U8 slots [embed_dim, batch], column b the rows of lane b's input
    // token, hashed by the Program's ingress with gather_ple_rows (ple_rows.h) from that lane's
    // last PleConfig::history() committed tokens plus the input token (a new request's history is
    // EOS) and uploaded before the round, outside the captured Graph.
    const Tensor* decode_rows = nullptr;

    // Speculative verify: per PLE layer a BF16 buffer holding at least C*W*B elements (C = S*H,
    // W the round width, B the lanes). A verify round binds the contiguous [C,W,B] prefix to
    // ple_conv_residual_record and the host fold commits the accepted prefix of it.
    std::span<const Tensor> records;
};

struct Qwen4Runtime {
    PleRuntime ple;
    QsaCacheView qsa;
    // BF16 [Di,64,1,pages] index-key plane of the MTP layer's cache (empty without MTP).
    Tensor mtp_index_pages;
    // BF16 [Di/ratio,64,1,pages] pooled-key plane of the MTP layer's cache (empty without MTP).
    Tensor mtp_pooled_pages;
    // FP32 [S, max_columns] filled with 1.0f. When present the stream broadcast of the embedding
    // is a kernel (zero, then a unit injection) so CUDA Graph updates stay legal across
    // workspace layouts; absent, it is a strided copy (prefill, eager decode).
    Tensor stream_ones;
    // The decode passes' weight read-ahead lanes (Program state, state/read_ahead_lanes.h); null
    // where a pass has none (it then launches nothing).
    ReadAheadLanes* read_ahead = nullptr;
};

} // namespace ninfer::models::qwen3_5::execution
