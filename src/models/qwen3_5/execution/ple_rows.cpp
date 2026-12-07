// Derived from sybrix ninfer-flash-next@a2fd69b (Apache-2.0): src/models/qwen3_5/execution/ple_rows.cpp.
// Changes: the token history is a window with an explicit absolute origin; hashing uses unsigned
// wrapping arithmetic; rows are bounds-checked against the configured table size; the gather is
// split into hashing, an OS prefetch of every row, and the copy (prefetch_ple_rows is the
// first two steps alone); rows of any stored width are copied into column slots of a given pitch.
#include "models/qwen3_5/execution/ple_rows.h"

#include "artifact/file_io.h"

#include <algorithm>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <thread>
#include <vector>

namespace ninfer::models::qwen3_5::execution {
namespace {

constexpr std::uint32_t kMaximumOrder = 8;

// Hashes the n-grams ending at positions [begin, begin+count) and stores the address of each
// table row, column-major: sources[i * heads + head].
void hash_sources(const PleParameters& ple, const PleConfig& config, std::span<const int> window,
                  std::size_t origin, std::size_t begin, std::size_t count,
                  const std::uint8_t** sources) {
    if (ple.config == nullptr || ple.shard_rows == 0 || ple.row_bytes == 0) {
        throw std::invalid_argument("PLE row gather: parameters are not bound");
    }
    const auto& layer       = *ple.config;
    const std::uint32_t n   = config.ngram_size;
    const std::uint32_t per = config.heads_per_ngram;
    const std::int64_t eos  = config.eos_token_id;
    const std::size_t reach = n - 1;
    if (n < 2 || n > kMaximumOrder || layer.multipliers.size() < n ||
        layer.head_vocab_sizes.size() < config.heads() ||
        layer.head_offsets.size() < config.heads()) {
        throw std::invalid_argument("PLE row gather: inconsistent hash parameters");
    }
    if (origin > (begin >= reach ? begin - reach : 0) || begin + count > origin + window.size()) {
        throw std::invalid_argument("PLE row gather exceeds its token history");
    }
    std::int64_t shifted[kMaximumOrder];
    for (std::size_t i = 0; i < count; ++i) {
        const std::size_t p = begin + i;
        // shifted[j] is the token at p-j when p >= j and no EOS lies in [p-j+1, p-1] (the
        // segment containing p starts after the last EOS before p); otherwise EOS.
        shifted[0] = window[p - origin];
        for (std::uint32_t j = 1; j < n; ++j) {
            bool valid = p >= j;
            for (std::uint32_t q = 1; valid && q < j; ++q) { valid = window[p - q - origin] != eos; }
            shifted[j] = valid ? window[p - j - origin] : eos;
        }
        const std::uint8_t** column = sources + i * static_cast<std::size_t>(config.heads());
        for (std::uint32_t order = 2; order <= n; ++order) {
            // int64 wrapping multiply and XOR, as the checkpoint's reference computes them.
            auto mixed = static_cast<std::uint64_t>(shifted[0]) *
                         static_cast<std::uint64_t>(layer.multipliers[0]);
            for (std::uint32_t j = 1; j < order; ++j) {
                mixed ^= static_cast<std::uint64_t>(shifted[j]) *
                         static_cast<std::uint64_t>(layer.multipliers[j]);
            }
            const auto mix = static_cast<std::int64_t>(mixed);
            for (std::uint32_t h = 0; h < per; ++h) {
                const std::uint32_t head = (order - 2) * per + h;
                const std::int64_t size  = layer.head_vocab_sizes[head];
                if (size <= 0) { throw std::invalid_argument("PLE head vocabulary is empty"); }
                std::int64_t id = mix % size;
                if (id < 0) { id += size; } // torch.remainder: floor modulo
                const auto row = static_cast<std::uint64_t>(id + layer.head_offsets[head]);
                if (row >= layer.table_rows) {
                    throw std::out_of_range("PLE row is outside the table");
                }
                const auto shard = row / ple.shard_rows;
                if (shard >= ple.table.size()) {
                    throw std::out_of_range("PLE row is outside the mapped table");
                }
                column[head] = ple.table[shard] + (row - shard * ple.shard_rows) * ple.row_bytes;
            }
        }
    }
}

void prefetch_sources(const PleParameters& ple, const std::vector<const std::uint8_t*>& sources) {
    std::vector<artifact::PrefetchRange> ranges;
    ranges.reserve(sources.size());
    for (const std::uint8_t* source : sources) { ranges.push_back({source, ple.row_bytes}); }
    artifact::prefetch_pages(ranges);
}

void copy_columns(const PleParameters& ple, std::size_t heads, const std::uint8_t* const* sources,
                  std::size_t count, std::uint8_t* out, std::size_t pitch) {
    for (std::size_t column = 0; column < count; ++column) {
        std::uint8_t* slot = out + column * pitch;
        for (std::size_t head = 0; head < heads; ++head) {
            std::memcpy(slot + head * ple.row_bytes, sources[column * heads + head], ple.row_bytes);
        }
    }
}

} // namespace

void prefetch_ple_rows(const PleParameters& ple, const PleConfig& config,
                       std::span<const int> window, std::size_t origin, std::size_t begin,
                       std::size_t count) {
    std::vector<const std::uint8_t*> sources(count * config.heads());
    hash_sources(ple, config, window, origin, begin, count, sources.data());
    prefetch_sources(ple, sources);
}

void gather_ple_rows(const PleParameters& ple, const PleConfig& config,
                     std::span<const int> window, std::size_t origin, std::size_t begin,
                     std::size_t count, std::uint8_t* out, std::size_t column_pitch) {
    const std::size_t heads = config.heads();
    if (column_pitch < heads * ple.row_bytes) {
        throw std::invalid_argument("PLE row gather: column pitch is narrower than its rows");
    }
    std::vector<const std::uint8_t*> sources(count * heads);
    hash_sources(ple, config, window, origin, begin, count, sources.data());
    // Every row is a random read from the (possibly memory-mapped) table; with a cold page cache
    // each is a synchronous page fault. A few rows (a decode step, a verify round) queue all
    // their faults at once so the storage reads overlap: one round trip for the gather instead
    // of one per row. Prefill-sized gathers instead fan the copies out across threads, whose
    // faults overlap on their own (soft faults of cached pages still cost about a microsecond
    // each), and their rows were queued by prefetch_ple_rows during the previous chunk; each
    // thread writes its own columns, so the result is identical to the serial gather.
    constexpr std::size_t kParallelMinimum = 128;
    constexpr std::size_t kMaximumThreads  = 16;
    if (count < kParallelMinimum) {
        prefetch_sources(ple, sources);
        copy_columns(ple, heads, sources.data(), count, out, column_pitch);
        return;
    }
    const std::size_t threads =
        std::min<std::size_t>(kMaximumThreads,
                              (count + kParallelMinimum / 2 - 1) / (kParallelMinimum / 2));
    const std::size_t per = (count + threads - 1) / threads;
    std::vector<std::exception_ptr> errors(threads);
    std::vector<std::thread> workers;
    workers.reserve(threads);
    for (std::size_t t = 0; t < threads; ++t) {
        const std::size_t first = t * per;
        if (first >= count) { break; }
        const std::size_t n = std::min(per, count - first);
        workers.emplace_back([&, t, first, n] {
            try {
                copy_columns(ple, heads, sources.data() + first * heads, n,
                             out + first * column_pitch, column_pitch);
            } catch (...) {
                errors[t] = std::current_exception();
            }
        });
    }
    for (auto& worker : workers) { worker.join(); }
    for (const auto& error : errors) {
        if (error) { std::rethrow_exception(error); }
    }
}

} // namespace ninfer::models::qwen3_5::execution
