#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

namespace ninfer::runtime {

// Damage detection only: every step is a bijection of the lane, so one changed word always changes
// the result. Eight lanes keep it at memory speed.
inline std::uint64_t checksum_of(std::span<const std::uint8_t> bytes) {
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

// Trails a slot file; saved prefix files carry their own magic.
struct SlotFileFooter {
    std::array<char, 8> magic{'N', 'I', 'N', 'F', 'S', 'L', 'T', '1'};
    std::uint64_t checksum = 0;
};
static_assert(sizeof(SlotFileFooter) == 16);

// Removes the footer of a slot file image. False when the file is damaged or has no footer; the
// image is then left unchanged.
template <class Bytes>
[[nodiscard]] bool strip_slot_file_footer(Bytes& image) noexcept {
    SlotFileFooter footer;
    if (image.size() <= sizeof(footer)) { return false; }
    const std::size_t size = image.size() - sizeof(footer);
    std::memcpy(&footer, image.data() + size, sizeof(footer));
    if (footer.magic != SlotFileFooter{}.magic ||
        footer.checksum != checksum_of({image.data(), size})) {
        return false;
    }
    image.resize(size);
    return true;
}

} // namespace ninfer::runtime
