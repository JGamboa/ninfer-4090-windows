// The directory of saved shared prefixes: what is offered, what is deleted, and what a damaged or
// foreign file does. Restart is a second store on the same directory.
#include "runtime/engine/saved_prefix_store.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace fs = std::filesystem;
using ninfer::PrefixSaveEvent;
using ninfer::PrefixSaveEventKind;
using ninfer::runtime::LoadedPrefix;
using ninfer::runtime::SavedPrefixKey;
using ninfer::runtime::SavedPrefixStore;

int failures = 0;

void check(bool condition, const char* message) {
    if (condition) { return; }
    std::cerr << message << '\n';
    ++failures;
}

struct Events {
    std::mutex mutex;
    std::condition_variable changed;
    std::vector<PrefixSaveEvent> list;

    SavedPrefixStore::Listener listener() {
        return [this](const PrefixSaveEvent& event) {
            std::lock_guard lock(mutex);
            list.push_back(event);
            changed.notify_all();
        };
    }
    std::size_t count(PrefixSaveEventKind kind) {
        std::lock_guard lock(mutex);
        return static_cast<std::size_t>(std::count_if(
            list.begin(), list.end(), [&](const auto& event) { return event.kind == kind; }));
    }
    bool wait(PrefixSaveEventKind kind, std::size_t wanted) {
        std::unique_lock lock(mutex);
        return changed.wait_for(lock, std::chrono::seconds(20), [&] {
            return static_cast<std::size_t>(
                       std::count_if(list.begin(), list.end(), [&](const auto& event) {
                           return event.kind == kind;
                       })) >= wanted;
        });
    }
};

struct Directory {
    fs::path path = fs::temp_directory_path() /
                    ("ninfer_saved_prefix_store_" +
                     std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    Directory() { fs::create_directories(path); }
    ~Directory() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
    [[nodiscard]] std::vector<fs::path> files() const {
        std::vector<fs::path> result;
        for (const auto& file : fs::directory_iterator(path)) { result.push_back(file.path()); }
        return result;
    }
};

SavedPrefixKey key(std::uint32_t frontier, std::uint64_t content = 1) {
    return {.digests = {content, ~content}, .frontier = frontier, .identity_tag = 7};
}

std::vector<std::uint8_t> bytes(std::size_t size, std::uint8_t seed) {
    std::vector<std::uint8_t> result(size);
    for (std::size_t index = 0; index < size; ++index) {
        result[index] = static_cast<std::uint8_t>(index * 31U + seed);
    }
    return result;
}

// The prompt whose prefixes are exactly `keys`.
auto prompt(std::vector<SavedPrefixKey> keys) {
    return [keys = std::move(keys)](std::uint32_t frontier) -> std::optional<SavedPrefixKey> {
        for (const SavedPrefixKey& key : keys) {
            if (key.frontier == frontier) { return key; }
        }
        return SavedPrefixKey{.digests = {99, 99}, .frontier = frontier, .identity_tag = 7};
    };
}

std::optional<LoadedPrefix> load(SavedPrefixStore& store, const SavedPrefixKey& key) {
    std::mutex mutex;
    std::condition_variable ended;
    bool done = false;
    store.set_load_callback([&] {
        std::lock_guard lock(mutex);
        done = true;
        ended.notify_all();
    });
    store.load(key);
    {
        std::unique_lock lock(mutex);
        check(ended.wait_for(lock, std::chrono::seconds(20), [&] { return done; }),
              "a load never ended");
    }
    store.set_load_callback({});
    return store.take_loaded();
}

void test_restart_offers_the_deepest_match() {
    Directory directory;
    Events events;
    const SavedPrefixKey tools        = key(5000);
    const SavedPrefixKey instructions = key(9000);
    {
        SavedPrefixStore store(directory.path, "config-a", 1 << 20, events.listener());
        check(!store.wants(key(SavedPrefixStore::kMinimumTokens - 1)),
              "a prefix cheaper to prefill than to store was wanted");
        check(store.wants(tools), "a new prefix was not wanted");
        store.save(tools, bytes(1000, 1), 0.0);
        store.save(instructions, bytes(2001, 2), 0.0);
        check(!store.wants(tools), "a queued prefix was wanted twice");
    } // the destructor finishes the writes
    check(events.count(PrefixSaveEventKind::Saved) == 2, "a queued prefix was lost at shutdown");
    check(directory.files().size() == 2, "a save left something besides its file");

    SavedPrefixStore store(directory.path, "config-a", 1 << 20, events.listener());
    check(!store.wants(instructions), "a restart forgot which prefixes are on disk");
    check(store.find(0, prompt({tools, instructions})) == instructions,
          "the deepest matching prefix was not offered");
    check(store.find(0, prompt({tools})) == tools, "a shallower matching prefix was not offered");
    check(!store.find(9001, prompt({tools, instructions})),
          "a prefix below the useful depth was offered");
    check(!store.find(0, prompt({})), "a prefix of other content was offered");

    store.load(instructions);
    check(store.loading(instructions), "a requested prefix does not count as loading");
    const auto loaded = load(store, tools); // two reads: the first result is `instructions`
    check(loaded && loaded->key == instructions && loaded->size == 2001 &&
              std::ranges::equal(loaded->snapshot(), bytes(2001, 2)),
          "a restored snapshot is not the saved one");
    check(store.loading(instructions), "a taken prefix stopped loading before its restore ended");
    if (loaded) { store.report_restored(*loaded, 0.5); }
    check(!store.loading(instructions) && events.count(PrefixSaveEventKind::Restored) == 1,
          "a finished restore was not reported");
}

void test_other_configuration_is_not_offered() {
    Directory directory;
    Events events;
    {
        SavedPrefixStore store(directory.path, "config-a", 1 << 20, events.listener());
        store.save(key(5000), bytes(1000, 1), 0.0);
    }
    SavedPrefixStore store(directory.path, "config-b", 1 << 20, events.listener());
    check(!store.find(0, prompt({key(5000)})), "another configuration's prefix was offered");
    check(store.wants(key(5000)), "another configuration's file stood in for this one's");
    check(directory.files().size() == 1, "another configuration's file was deleted");
}

void test_damaged_files_are_deleted_and_never_loaded() {
    for (const char* damage : {"flip", "truncate", "empty"}) {
        Directory directory;
        Events events;
        {
            SavedPrefixStore store(directory.path, "config-a", 1 << 20, events.listener());
            store.save(key(5000), bytes(100000, 1), 0.0);
        }
        const fs::path file = directory.files().front();
        if (std::string(damage) == "flip") {
            std::fstream stream(file, std::ios::binary | std::ios::in | std::ios::out);
            stream.seekg(54321);
            const char value = static_cast<char>(stream.get());
            stream.seekp(54321);
            stream.put(static_cast<char>(value ^ 0x10));
        } else {
            fs::resize_file(file, std::string(damage) == "truncate" ? 60000 : 0);
        }
        SavedPrefixStore store(directory.path, "config-a", 1 << 20, events.listener());
        check(!load(store, key(5000)), "a damaged file was loaded");
        check(events.wait(PrefixSaveEventKind::Rejected, 1), "a damaged file was not reported");
        check(!store.loading(key(5000)), "a damaged file keeps its request waiting");
        check(directory.files().empty(), "a damaged file was kept");
        check(store.wants(key(5000)), "a damaged file prevents a new save");
    }
}

void test_rejected_and_postponed_restores() {
    Directory directory;
    Events events;
    {
        SavedPrefixStore store(directory.path, "config-a", 1 << 20, events.listener());
        store.save(key(5000), bytes(1000, 1), 0.0);
        store.save(key(6000), bytes(1000, 2), 0.0);
    }
    SavedPrefixStore store(directory.path, "config-a", 1 << 20, events.listener());
    if (const auto loaded = load(store, key(5000))) { store.report_not_restored(*loaded, "full"); }
    check(!store.loading(key(5000)) && !store.wants(key(5000)),
          "a restore that had no room lost its file");
    if (const auto loaded = load(store, key(6000))) { store.report_rejected(*loaded, "foreign"); }
    check(!store.loading(key(6000)) && store.wants(key(6000)) && directory.files().size() == 1,
          "a file the Program rejected was kept");

    // Removed by someone else while the store runs.
    fs::remove(directory.files().front());
    check(!load(store, key(5000)) && store.wants(key(5000)) &&
              events.count(PrefixSaveEventKind::Failed) == 2,
          "a file that disappeared is still offered");
}

void test_size_limit_deletes_the_least_recently_used() {
    Directory directory;
    Events events;
    const std::uint64_t limit = 3500;
    // Files of other owners, one with a name that no narrow code page holds.
    const fs::path foreign = directory.path / u8"\u4f1a\u8bdd-\u0416.bin";
    std::ofstream(directory.path / "session.bin") << std::string(5000, 'x');
    std::ofstream(foreign) << "x";
    {
        SavedPrefixStore other(directory.path, "config-b", limit, events.listener());
        other.save(key(4096), bytes(1000, 0), 0.0);
    }
    {
        SavedPrefixStore store(directory.path, "config-a", limit, events.listener());
        store.save(key(5000), bytes(1000, 1), 0.0);
        store.save(key(6000), bytes(1000, 2), 0.0);
        check(events.wait(PrefixSaveEventKind::Saved, 3),
              "a prefix within the limit was not saved");
        if (const auto loaded = load(store, key(5000))) { store.report_restored(*loaded, 0.0); }
        store.save(key(7000), bytes(2000, 3), 0.0); // needs the room of the two oldest
        store.save(key(8000), bytes(4000, 4), 0.0); // can never fit
    }
    check(events.count(PrefixSaveEventKind::Evicted) == 2 &&
              events.count(PrefixSaveEventKind::Failed) == 1,
          "the size limit did not delete exactly what a save needs");
    SavedPrefixStore store(directory.path, "config-a", limit, events.listener());
    check(!store.wants(key(5000)) && store.wants(key(6000)) && !store.wants(key(7000)),
          "the size limit deleted a prefix that was used more recently");
    check(fs::exists(directory.path / "session.bin") && fs::exists(foreign),
          "a file the store did not write was deleted");
}

void test_lowered_limit_and_interrupted_write() {
    Directory directory;
    Events events;
    {
        SavedPrefixStore store(directory.path, "config-a", 1 << 20, events.listener());
        store.save(key(5000), bytes(1000, 1), 0.0);
        check(events.wait(PrefixSaveEventKind::Saved, 1), "a prefix was not saved");
        std::this_thread::sleep_for(std::chrono::milliseconds(30)); // distinct file times
        store.save(key(6000), bytes(1000, 2), 0.0);
    }
    // What a process killed during a write leaves behind.
    fs::copy_file(directory.files().front(), directory.files().front().string() + ".tmp");
    SavedPrefixStore store(directory.path, "config-a", 1500, events.listener());
    check(directory.files().size() == 1 && store.wants(key(5000)) && !store.wants(key(6000)),
          "a restart did not apply the limit or clean up an interrupted write");
}

} // namespace

int main() {
    test_restart_offers_the_deepest_match();
    test_other_configuration_is_not_offered();
    test_damaged_files_are_deleted_and_never_loaded();
    test_rejected_and_postponed_restores();
    test_size_limit_deletes_the_least_recently_used();
    test_lowered_limit_and_interrupted_write();
    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
