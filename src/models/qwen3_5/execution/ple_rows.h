// Derived from sybrix ninfer-flash-next@a2fd69b (Apache-2.0): src/models/qwen3_5/execution/ple_rows.h.
// Changes: the token history is a window with an explicit absolute origin (decode needs only the last
// n-1 tokens, not the whole sequence); hashing uses unsigned wrapping arithmetic.
#pragma once

#include "models/qwen3_5/execution/parameters.h"

#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer::models::qwen3_5::execution {

/**
 * Host half of Qwen4 PLE: hashes the n-grams ending at `count` consecutive absolute positions
 * [begin, begin+count) of one sequence and copies their stored table rows (FP8 or IQ4_NL bytes,
 * `PleParameters::row_bytes` each, undecoded).
 *
 * `window` holds the sequence tokens from absolute position `origin` through at least
 * begin+count-1. It must reach back to max(0, begin - history) so every token a hash reads is
 * present (history = ngram_size-1). Positions before the start of the token's EOS-delimited
 * segment, or before position 0, read as EOS. `out` receives `count` column slots of
 * `column_pitch` bytes (at least heads*row_bytes); a column's first heads*row_bytes bytes are its
 * rows, head-major, and the slot tail is not written. Throws on a short window or a narrower pitch.
 */
void gather_ple_rows(const PleParameters& ple, const PleConfig& config,
                     std::span<const int> window, std::size_t origin, std::size_t begin,
                     std::size_t count, std::uint8_t* out, std::size_t column_pitch);

/**
 * Hash and OS-prefetch the same rows as gather_ple_rows without copying them, so a later gather
 * (the next prefill chunk, which is known while the GPU runs the current one) finds them in
 * memory. A hint: it never changes a result.
 */
void prefetch_ple_rows(const PleParameters& ple, const PleConfig& config,
                       std::span<const int> window, std::size_t origin, std::size_t begin,
                       std::size_t count);

} // namespace ninfer::models::qwen3_5::execution
