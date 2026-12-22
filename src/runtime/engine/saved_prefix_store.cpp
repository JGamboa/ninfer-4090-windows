#include "runtime/engine/saved_prefix_store.h"

#include "artifact/file_io.h"

#include <algorithm>
#include <bit>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace ninfer::runtime {
namespace {

using Clock = std::chrono::steady_clock;

constexpr std::string_view kNamePrefix = "prefix-";
constexpr std::string_view kNameSuffix = ".snapshot";
constexpr std::string_view kTemporary  = ".tmp";

struct Footer {
    std::array<char, 8> magic{'N', 'I', 'N', 'F', 'P', 'F', 'X', '1'};
    std::uint64_t checksum = 0;
};
static_assert(sizeof(Footer) == 16);

double seconds_since(Clock::time_point started) {
    return std::chrono::duration<double>(Clock::now() - started).count();
}

// Damage detection only: every step is a bijection of the lane, so one changed word always changes
// the result. Eight lanes keep it at memory speed.
std::uint64_t checksum_of(std::span<const std::uint8_t> bytes) {
    constexpr std::uint64_t kMultiplier = 0x9e3779b97f4a7c15ULL;
    std::array<std::uint64_t, 8> lanes{};
    for (std::size_t lane = 0; lane < lanes.size(); ++lane) {
        lanes[lane] = kMultiplier * (lane + 1U);
    }
    std::array<std::uint64_t, 8> words{};
    const auto mix = [&] {
        for (std::size_t lane = 0; lane < lanes.size(); ++lane) {
            lanes[lane] = std::rotl((lanes[lane] ^ words[lane]) * kMultiplier, 29);
        }
    };
    std::size_t offset = 0;
    for (; bytes.size() - offset >= sizeof(words); offset += sizeof(words)) {
        std::memcpy(words.data(), bytes.data() + offset, sizeof(words));
        mix();
    }
    words.fill(0);
    if (offset != bytes.size()) {
        std::memcpy(words.data(), bytes.data() + offset, bytes.size() - offset);
    }
    mix();
    std::uint64_t result = bytes.size() * kMultiplier;
    for (const std::uint64_t lane : lanes) {
        result = std::rotl((result ^ lane) * kMultiplier, 31);
    }
    return result;
}

std::string hexadecimal(std::uint64_t value, int digits) {
    std::array<char, 17> text{};
    std::snprintf(text.data(), text.size(), "%0*llx", digits,
                  static_cast<unsigned long long>(value));
    return text.data();
}

// Events carry paths as UTF-8, whatever the narrow code page is.
std::string utf8(const std::filesystem::path& path) {
    const std::u8string text = path.u8string();
    return {text.begin(), text.end()};
}

struct FileName {
    std::uint64_t binding_hash = 0;
    SavedPrefixKey key;
};

std::string format_name(const FileName& name) {
    return std::string(kNamePrefix) + std::to_string(name.key.frontier) + '-' +
           hexadecimal(name.binding_hash, 16) + '-' + hexadecimal(name.key.identity_tag, 8) + '-' +
           hexadecimal(name.key.digests[0], 16) + hexadecimal(name.key.digests[1], 16) +
           std::string(kNameSuffix);
}

// Accepts exactly the names format_name writes.
std::optional<FileName> parse_name(std::string_view text) {
    const std::string_view whole = text;
    FileName name;
    const auto number = [&](auto& value, int base, std::size_t digits, char terminator) {
        const char* const begin  = text.data();
        const std::size_t length = digits == 0 ? text.size() : std::min(digits, text.size());
        const auto parsed        = std::from_chars(begin, begin + length, value, base);
        if (parsed.ec != std::errc{}) { return false; }
        text.remove_prefix(static_cast<std::size_t>(parsed.ptr - begin));
        if (terminator == '\0') { return true; }
        if (text.empty() || text.front() != terminator) { return false; }
        text.remove_prefix(1);
        return true;
    };
    if (!text.starts_with(kNamePrefix)) { return std::nullopt; }
    text.remove_prefix(kNamePrefix.size());
    if (!number(name.key.frontier, 10, 0, '-') || !number(name.binding_hash, 16, 16, '-') ||
        !number(name.key.identity_tag, 16, 8, '-') || !number(name.key.digests[0], 16, 16, '\0') ||
        !number(name.key.digests[1], 16, 16, '\0') || format_name(name) != whole) {
        return std::nullopt;
    }
    return name;
}

} // namespace

SavedPrefixStore::SavedPrefixStore(std::filesystem::path directory, std::string binding,
                                   std::uint64_t limit_bytes, Listener listener)
    : directory_(std::move(directory)), binding_(std::move(binding)),
      binding_hash_(checksum_of({reinterpret_cast<const std::uint8_t*>(binding_.data()),
                                 binding_.size()})),
      limit_bytes_(limit_bytes), listener_(std::move(listener)) {
    if (limit_bytes_ == 0) { throw std::invalid_argument("prefix save limit must be nonzero"); }
    scan();
    worker_ = std::thread([this] { worker_loop(); });
}

SavedPrefixStore::~SavedPrefixStore() {
    {
        std::lock_guard lock(mutex_);
        stopping_ = true;
    }
    work_ready_.notify_all();
    if (worker_.joinable()) { worker_.join(); }
}

void SavedPrefixStore::scan() {
    struct Found {
        std::filesystem::file_time_type time;
        Entry entry;
    };
    std::vector<Found> found;
    for (const auto& file : std::filesystem::directory_iterator(directory_)) {
        std::error_code error;
        if (!file.is_regular_file(error)) { continue; }
        std::string name = utf8(file.path().filename());
        if (name.ends_with(kTemporary) &&
            parse_name(std::string_view(name).substr(0, name.size() - kTemporary.size()))) {
            // Left by a process that stopped while writing.
            std::filesystem::remove(file.path(), error);
            continue;
        }
        const std::optional<FileName> parsed = parse_name(name);
        if (!parsed) { continue; }
        const std::uint64_t bytes = file.file_size(error);
        if (error) { continue; }
        const auto time = file.last_write_time(error);
        if (error) { continue; }
        found.push_back(Found{
            .time  = time,
            .entry = Entry{.name = std::move(name),
                           .key  = parsed->binding_hash == binding_hash_
                                       ? std::optional<SavedPrefixKey>(parsed->key)
                                       : std::nullopt,
                           .bytes = bytes},
        });
    }
    std::sort(found.begin(), found.end(),
              [](const Found& left, const Found& right) { return left.time < right.time; });
    for (Found& file : found) {
        file.entry.use = next_use_++;
        used_bytes_ += file.entry.bytes;
        entries_.push_back(std::move(file.entry));
    }
    (void)make_room(0); // the limit may have been lowered
}

std::string SavedPrefixStore::file_name(const SavedPrefixKey& key) const {
    return format_name(FileName{.binding_hash = binding_hash_, .key = key});
}

PrefixSaveEvent SavedPrefixStore::event(PrefixSaveEventKind kind, const SavedPrefixKey& key) const {
    PrefixSaveEvent result;
    result.kind   = kind;
    result.path   = utf8(directory_ / file_name(key));
    result.tokens = key.frontier;
    return result;
}

void SavedPrefixStore::notify(const PrefixSaveEvent& event) const noexcept {
    if (!listener_) { return; }
    try {
        listener_(event);
    } catch (...) {}
}

SavedPrefixStore::Entry* SavedPrefixStore::find_entry(const SavedPrefixKey& key) {
    const auto found = std::find_if(entries_.begin(), entries_.end(),
                                    [&](const Entry& entry) { return entry.key == key; });
    return found == entries_.end() ? nullptr : &*found;
}

bool SavedPrefixStore::wants(const SavedPrefixKey& key) const {
    if (key.frontier < kMinimumTokens) { return false; }
    std::lock_guard lock(mutex_);
    return !stopping_ && writing_ != key &&
           std::none_of(entries_.begin(), entries_.end(),
                        [&](const Entry& entry) { return entry.key == key; }) &&
           std::none_of(writes_.begin(), writes_.end(),
                        [&](const Write& write) { return write.key == key; });
}

void SavedPrefixStore::save(const SavedPrefixKey& key, std::vector<std::uint8_t> snapshot,
                            double device_seconds) {
    {
        std::lock_guard lock(mutex_);
        writes_.push_back(Write{
            .key = key, .snapshot = std::move(snapshot), .device_seconds = device_seconds});
    }
    work_ready_.notify_one();
}

void SavedPrefixStore::report_save_failure(const SavedPrefixKey& key, std::string reason) {
    PrefixSaveEvent failed = event(PrefixSaveEventKind::Failed, key);
    failed.reason          = std::move(reason);
    notify(failed);
}

std::optional<SavedPrefixKey> SavedPrefixStore::find(
    std::uint32_t minimum_frontier,
    const std::function<std::optional<SavedPrefixKey>(std::uint32_t)>& key_at) const {
    std::lock_guard lock(mutex_);
    std::optional<SavedPrefixKey> best;
    for (const Entry& entry : entries_) {
        if (!entry.key || entry.key->frontier < minimum_frontier ||
            (best && entry.key->frontier <= best->frontier)) {
            continue;
        }
        if (key_at(entry.key->frontier) == entry.key) { best = entry.key; }
    }
    return best;
}

void SavedPrefixStore::load(const SavedPrefixKey& key) {
    {
        std::lock_guard lock(mutex_);
        if (std::find(loading_.begin(), loading_.end(), key) != loading_.end()) { return; }
        loading_.push_back(key);
        reads_.push_back(key);
    }
    work_ready_.notify_one();
}

bool SavedPrefixStore::loading(const SavedPrefixKey& key) const {
    std::lock_guard lock(mutex_);
    return std::find(loading_.begin(), loading_.end(), key) != loading_.end();
}

bool SavedPrefixStore::has_loaded() const {
    std::lock_guard lock(mutex_);
    return !loaded_.empty();
}

std::optional<LoadedPrefix> SavedPrefixStore::take_loaded() {
    std::lock_guard lock(mutex_);
    if (loaded_.empty()) { return std::nullopt; }
    LoadedPrefix prefix = std::move(loaded_.front());
    loaded_.pop_front();
    return prefix;
}

void SavedPrefixStore::end_load(const SavedPrefixKey& key) {
    std::lock_guard lock(mutex_);
    std::erase(loading_, key);
}

void SavedPrefixStore::report_restored(const LoadedPrefix& prefix, double device_seconds) {
    end_load(prefix.key);
    PrefixSaveEvent restored = event(PrefixSaveEventKind::Restored, prefix.key);
    {
        std::lock_guard lock(mutex_);
        if (Entry* entry = find_entry(prefix.key)) { entry->use = next_use_++; }
    }
    // The next process orders the files by this time.
    std::error_code error;
    std::filesystem::last_write_time(directory_ / file_name(prefix.key),
                                     std::filesystem::file_time_type::clock::now(), error);
    restored.bytes          = prefix.size + sizeof(Footer);
    restored.file_seconds   = prefix.file_seconds;
    restored.device_seconds = device_seconds;
    notify(restored);
}

void SavedPrefixStore::report_rejected(const LoadedPrefix& prefix, std::string reason) {
    forget(prefix.key);
    std::error_code error;
    std::filesystem::remove(directory_ / file_name(prefix.key), error);
    end_load(prefix.key);
    PrefixSaveEvent rejected = event(PrefixSaveEventKind::Rejected, prefix.key);
    rejected.bytes           = prefix.size + sizeof(Footer);
    rejected.reason          = std::move(reason);
    notify(rejected);
}

void SavedPrefixStore::report_not_restored(const LoadedPrefix& prefix, std::string reason) {
    end_load(prefix.key);
    PrefixSaveEvent failed = event(PrefixSaveEventKind::Failed, prefix.key);
    failed.bytes           = prefix.size + sizeof(Footer);
    failed.reason          = std::move(reason);
    notify(failed);
}

void SavedPrefixStore::set_load_callback(std::function<void()> callback) {
    std::lock_guard lock(callback_mutex_);
    load_callback_ = std::move(callback);
}

void SavedPrefixStore::forget(const SavedPrefixKey& key) {
    std::lock_guard lock(mutex_);
    if (const Entry* entry = find_entry(key)) {
        used_bytes_ -= entry->bytes;
        entries_.erase(entries_.begin() + (entry - entries_.data()));
    }
}

void SavedPrefixStore::worker_loop() {
    std::unique_lock lock(mutex_);
    for (;;) {
        work_ready_.wait(lock, [this] { return stopping_ || !reads_.empty() || !writes_.empty(); });
        if (!reads_.empty() && !stopping_) {
            const SavedPrefixKey key = reads_.front();
            reads_.pop_front();
            lock.unlock();
            read_file(key);
            {
                std::lock_guard callback_lock(callback_mutex_);
                if (load_callback_) { load_callback_(); }
            }
            lock.lock();
            continue;
        }
        if (writes_.empty()) { return; }
        const Write write = std::move(writes_.front());
        writes_.pop_front();
        writing_ = write.key;
        lock.unlock();
        write_file(write);
        lock.lock();
        writing_.reset();
    }
}

bool SavedPrefixStore::make_room(std::uint64_t bytes) {
    if (bytes > limit_bytes_) { return false; }
    for (;;) {
        PrefixSaveEvent evicted;
        evicted.kind = PrefixSaveEventKind::Evicted;
        std::filesystem::path path;
        {
            std::lock_guard lock(mutex_);
            if (used_bytes_ <= limit_bytes_ - bytes) { return true; }
            const auto oldest = std::min_element(
                entries_.begin(), entries_.end(),
                [](const Entry& left, const Entry& right) { return left.use < right.use; });
            path           = directory_ / oldest->name;
            evicted.path   = utf8(path);
            evicted.bytes  = oldest->bytes;
            evicted.tokens = parse_name(oldest->name)->key.frontier;
            used_bytes_ -= oldest->bytes;
            entries_.erase(oldest);
        }
        std::error_code error;
        std::filesystem::remove(path, error);
        notify(evicted);
    }
}

void SavedPrefixStore::write_file(const Write& write) {
    const std::uint64_t bytes = write.snapshot.size() + sizeof(Footer);
    PrefixSaveEvent saved     = event(PrefixSaveEventKind::Saved, write.key);
    saved.bytes               = bytes;
    if (!make_room(bytes)) {
        saved.kind   = PrefixSaveEventKind::Failed;
        saved.reason = "the prefix is larger than the save limit";
        notify(saved);
        return;
    }
    const std::string name                = file_name(write.key);
    const std::filesystem::path temporary = directory_ / (name + std::string(kTemporary));
    const Clock::time_point started       = Clock::now();
    try {
        const Footer footer{.checksum = checksum_of(write.snapshot)};
        std::ofstream file(temporary, std::ios::binary | std::ios::trunc);
        file.write(reinterpret_cast<const char*>(write.snapshot.data()),
                   static_cast<std::streamsize>(write.snapshot.size()));
        file.write(reinterpret_cast<const char*>(&footer), sizeof(footer));
        file.close();
        if (!file) { throw std::runtime_error("failed to write the prefix file"); }
        std::filesystem::rename(temporary, directory_ / name);
    } catch (const std::exception& error) {
        std::error_code ignored;
        std::filesystem::remove(temporary, ignored);
        saved.kind   = PrefixSaveEventKind::Failed;
        saved.reason = error.what();
        notify(saved);
        return;
    }
    {
        std::lock_guard lock(mutex_);
        entries_.push_back(
            Entry{.name = name, .key = write.key, .bytes = bytes, .use = next_use_++});
        used_bytes_ += bytes;
    }
    saved.file_seconds   = seconds_since(started);
    saved.device_seconds = write.device_seconds;
    notify(saved);
}

void SavedPrefixStore::read_file(const SavedPrefixKey& key) {
    const std::filesystem::path path = directory_ / file_name(key);
    const Clock::time_point started  = Clock::now();
    PrefixSaveEvent failed           = event(PrefixSaveEventKind::Failed, key);
    LoadedPrefix prefix;
    prefix.key = key;
    try {
        const artifact::InputFile file(path);
        failed.bytes = file.bytes();
        Footer footer;
        if (file.bytes() > sizeof(Footer)) {
            prefix.size  = static_cast<std::size_t>(file.bytes() - sizeof(Footer));
            prefix.bytes = std::make_unique_for_overwrite<std::byte[]>(prefix.size);
            file.read_exact(0, {prefix.bytes.get(), prefix.size});
            file.read_exact(prefix.size, std::as_writable_bytes(std::span(&footer, 1)));
        }
        if (prefix.size == 0 || footer.magic != Footer{}.magic ||
            footer.checksum != checksum_of(prefix.snapshot())) {
            failed.kind   = PrefixSaveEventKind::Rejected;
            failed.reason = "the file is damaged";
        }
    } catch (const std::exception& error) {
        // Unreadable, or removed by someone else: nothing to delete, but do not offer it again.
        failed.reason = error.what();
    }
    if (failed.reason.empty()) {
        prefix.file_seconds = seconds_since(started);
        std::lock_guard lock(mutex_);
        loaded_.push_back(std::move(prefix));
        return;
    }
    forget(key);
    if (failed.kind == PrefixSaveEventKind::Rejected) {
        std::error_code error;
        std::filesystem::remove(path, error);
    }
    end_load(key);
    notify(failed);
}

} // namespace ninfer::runtime
