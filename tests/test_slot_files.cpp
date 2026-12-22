#include "serve/slot_files.h"
#include "runtime/engine/snapshot_checksum.h"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

} // namespace

int main() {
    using ninfer::serve::kSlotFilenameMaxBytes;
    using ninfer::serve::sanitize_slot_filename;

    int failures = 0;

    failures += check(sanitize_slot_filename("session.bin") == "session.bin",
                      "plain filename was rejected");
    failures += check(sanitize_slot_filename("A-1_b.2") == "A-1_b.2",
                      "allowlisted punctuation was rejected");
    failures += check(sanitize_slot_filename(std::string(kSlotFilenameMaxBytes, 'a')).has_value(),
                      "maximum-length filename was rejected");

    failures += check(!sanitize_slot_filename("").has_value(), "empty filename was accepted");
    failures += check(!sanitize_slot_filename(std::string(kSlotFilenameMaxBytes + 1, 'a')),
                      "oversized filename was accepted");
    failures += check(!sanitize_slot_filename(".."), "dot-dot filename was accepted");
    failures += check(!sanitize_slot_filename(".hidden"), "dot-leading filename was accepted");
    failures += check(!sanitize_slot_filename("a/b"), "path separator was accepted");
    failures += check(!sanitize_slot_filename("a\\b"), "backslash was accepted");
    failures += check(!sanitize_slot_filename("a b"), "space was accepted");
    failures += check(!sanitize_slot_filename(std::string("a\0b", 3)), "NUL byte was accepted");
    failures += check(!sanitize_slot_filename("s\xc3\xa9ssion"), "non-ASCII byte was accepted");

    std::vector<std::uint8_t> payload(1000);
    for (std::size_t index = 0; index < payload.size(); ++index) {
        payload[index] = static_cast<std::uint8_t>(index * 7U);
    }
    const ninfer::runtime::SlotFileFooter footer{.checksum =
                                                     ninfer::runtime::checksum_of(payload)};
    std::vector<std::uint8_t> file = payload;
    file.resize(payload.size() + sizeof(footer));
    std::memcpy(file.data() + payload.size(), &footer, sizeof(footer));

    for (const std::size_t damaged : {std::size_t{0}, std::size_t{517}, file.size() - 1U}) {
        std::vector<std::uint8_t> copy = file;
        copy[damaged] ^= 1U;
        failures += check(!ninfer::runtime::strip_slot_file_footer(copy) &&
                              copy.size() == file.size(),
                          "a damaged slot file was accepted");
    }
    std::vector<std::uint8_t> truncated(file.begin(), file.end() - 40);
    failures += check(!ninfer::runtime::strip_slot_file_footer(truncated),
                      "a truncated slot file was accepted");
    std::vector<std::uint8_t> unsigned_file = payload;
    failures += check(!ninfer::runtime::strip_slot_file_footer(unsigned_file),
                      "a slot file without a footer was accepted");
    failures += check(ninfer::runtime::strip_slot_file_footer(file) && file == payload,
                      "an intact slot file was not restored to its payload");

    if (failures != 0) {
        std::cerr << failures << " slot file checks failed\n";
        return 1;
    }
    std::cout << "OK\n";
    return 0;
}
