#pragma once

#include "ninfer/types.h"

#include <array>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace ninfer::runtime {

// Content name of a saved prefix; the fields of the Program's PrefixShortlistKey.
struct SavedPrefixKey {
    std::array<std::uint64_t, 2> digests{};
    std::uint32_t frontier     = 0;
    std::uint32_t identity_tag = 0;

    [[nodiscard]] friend bool operator==(const SavedPrefixKey&,
                                         const SavedPrefixKey&) noexcept = default;
};

// The snapshot bytes of one saved prefix, as the Program wrote them and with their checksum
// verified. Whether they fit this model and configuration is the Program's decision.
struct LoadedPrefix {
    SavedPrefixKey key;
    std::unique_ptr<std::byte[]> bytes;
    std::size_t size    = 0;
    double file_seconds = 0.0;

    [[nodiscard]] std::span<const std::uint8_t> snapshot() const noexcept {
        return {reinterpret_cast<const std::uint8_t*>(bytes.get()), size};
    }
};

// Directory of saved shared prefixes (EngineOptions::prefix_save_path).
//
// Each file holds one Program snapshot followed by a checksum footer, under a name made of the
// configuration binding and the prefix's content key, so a file is never overwritten with other
// content and the directory listing is the whole index. Only files with such a name are ever
// deleted. Files of other configurations are never offered but count toward the size limit.
//
// One background thread does all file reads and writes; reads go first because a request waits for
// them. The caller owns policy (what to save, when to load) and the physical restore, and reports
// how the restore of each taken prefix ended.
class SavedPrefixStore {
public:
    using Listener = std::function<void(const PrefixSaveEvent&)>;

    // Prefixes below this are cheaper to prefill again than to keep on disk.
    static constexpr std::uint32_t kMinimumTokens = 4096;

    // `binding` names everything a snapshot depends on (model bytes and execution configuration).
    // The directory must exist.
    SavedPrefixStore(std::filesystem::path directory, std::string binding, std::uint64_t limit_bytes,
                     Listener listener);
    // Finishes the queued writes.
    ~SavedPrefixStore();
    SavedPrefixStore(const SavedPrefixStore&)            = delete;
    SavedPrefixStore& operator=(const SavedPrefixStore&) = delete;

    [[nodiscard]] const std::string& binding() const noexcept { return binding_; }

    // Whether a snapshot of this prefix would add a file.
    [[nodiscard]] bool wants(const SavedPrefixKey& key) const;
    // Queues the write. The least recently used files make room for it. `device_seconds` is what
    // taking the snapshot cost, for the event.
    void save(const SavedPrefixKey& key, std::vector<std::uint8_t> snapshot, double device_seconds);
    void report_save_failure(const SavedPrefixKey& key, std::string reason);

    // Deepest file of at least `minimum_frontier` tokens whose key equals `key_at(frontier)`.
    [[nodiscard]] std::optional<SavedPrefixKey>
    find(std::uint32_t minimum_frontier,
         const std::function<std::optional<SavedPrefixKey>(std::uint32_t)>& key_at) const;

    // Starts reading a prefix; no effect while it is already loading. It stays `loading` until its
    // read fails or its restore is reported below.
    void load(const SavedPrefixKey& key);
    [[nodiscard]] bool loading(const SavedPrefixKey& key) const;
    [[nodiscard]] bool has_loaded() const;
    [[nodiscard]] std::optional<LoadedPrefix> take_loaded();

    void report_restored(const LoadedPrefix& prefix, double device_seconds);
    // The file cannot be used by the configuration it names: it is deleted.
    void report_rejected(const LoadedPrefix& prefix, std::string reason);
    // The restore could not happen now: the file stays.
    void report_not_restored(const LoadedPrefix& prefix, std::string reason);

    // Called on the background thread after a load ends either way. Replacing the callback waits
    // for a running call.
    void set_load_callback(std::function<void()> callback);

private:
    struct Entry {
        std::string name;
        std::optional<SavedPrefixKey> key; // unset for a file of another configuration
        std::uint64_t bytes = 0;
        std::uint64_t use   = 0; // larger is more recent
    };
    struct Write {
        SavedPrefixKey key;
        std::vector<std::uint8_t> snapshot;
        double device_seconds = 0.0;
    };

    [[nodiscard]] std::string file_name(const SavedPrefixKey& key) const;
    [[nodiscard]] PrefixSaveEvent event(PrefixSaveEventKind kind, const SavedPrefixKey& key) const;
    void notify(const PrefixSaveEvent& event) const noexcept;
    void scan();
    void worker_loop();
    void write_file(const Write& write);
    void read_file(const SavedPrefixKey& key);
    // Frees room for `bytes`; false when the limit cannot hold them.
    [[nodiscard]] bool make_room(std::uint64_t bytes);
    [[nodiscard]] Entry* find_entry(const SavedPrefixKey& key);
    void forget(const SavedPrefixKey& key);
    void end_load(const SavedPrefixKey& key);

    const std::filesystem::path directory_;
    const std::string binding_;
    const std::uint64_t binding_hash_;
    const std::uint64_t limit_bytes_;
    const Listener listener_;

    mutable std::mutex mutex_;
    std::condition_variable work_ready_;
    std::vector<Entry> entries_;
    std::uint64_t used_bytes_ = 0;
    std::uint64_t next_use_   = 1;
    std::deque<Write> writes_;
    std::optional<SavedPrefixKey> writing_;
    std::deque<SavedPrefixKey> reads_;
    std::vector<SavedPrefixKey> loading_;
    std::deque<LoadedPrefix> loaded_;
    bool stopping_ = false;

    std::mutex callback_mutex_;
    std::function<void()> load_callback_;
    std::thread worker_;
};

} // namespace ninfer::runtime
