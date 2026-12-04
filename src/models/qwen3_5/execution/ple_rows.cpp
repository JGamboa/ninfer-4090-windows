// Derived from sybrix ninfer-flash-next@a2fd69b (Apache-2.0): src/models/qwen3_5/execution/ple_rows.cpp.
// Changes: the token history is a window with an explicit absolute origin; hashing uses unsigned
// wrapping arithmetic; rows are bounds-checked against the configured table size.
#include "models/qwen3_5/execution/ple_rows.h"

#include <algorithm>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <thread>
#include <vector>

namespace ninfer::models::qwen3_5::execution {
namespace {

constexpr std::uint32_t kMaximumOrder = 8;

void gather_range(const PleParameters& ple, const PleConfig& config, std::span<const int> window,
                  std::size_t origin, std::size_t begin, std::size_t count, std::uint8_t* out) {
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
        std::uint8_t* column = out + i * static_cast<std::size_t>(config.heads()) * ple.row_bytes;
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
                std::memcpy(column + static_cast<std::size_t>(head) * ple.row_bytes,
                            ple.table[shard] + (row - shard * ple.shard_rows) * ple.row_bytes,
                            ple.row_bytes);
            }
        }
    }
}

} // namespace

void gather_ple_rows(const PleParameters& ple, const PleConfig& config,
                     std::span<const int> window, std::size_t origin, std::size_t begin,
                     std::size_t count, std::uint8_t* out) {
    if (ple.config == nullptr || ple.shard_rows == 0 || ple.row_bytes == 0) {
        throw std::invalid_argument("PLE row gather: parameters are not bound");
    }
    // Every row is a random read from the (possibly memory-mapped) table; with a cold page cache
    // each is a synchronous page fault. Prefill-sized gathers therefore fan out across threads so
    // the faults overlap; each thread writes its own columns, so the result is identical to the
    // serial gather.
    constexpr std::size_t kParallelMinimum = 128;
    constexpr std::size_t kMaximumThreads  = 16;
    if (count < kParallelMinimum) {
        gather_range(ple, config, window, origin, begin, count, out);
        return;
    }
    const std::size_t column = static_cast<std::size_t>(config.heads()) * ple.row_bytes;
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
                gather_range(ple, config, window, origin, begin + first, n, out + first * column);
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
