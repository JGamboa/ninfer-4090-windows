#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace ninfer::runtime {

// Session-local indexed membership for opaque Program target ordinals. Storage is acquired when a
// bounded search begins; discovering, assessing, and expanding targets performs no allocation and
// no linear handle scan.
// Targets assessed outside the optional search budget, beside one identity target per candidate:
// the Root-maximal fallback and the maximal target of the cheapest reusable source. A target table
// sized for one of them is one entry short when the optional search spends its whole budget.
// Diagnosed by xploit9 in JGamboa/ninfer-4090-windows#10.
inline constexpr std::size_t kMandatoryMaximalTargets = 2U;

class BoundedTargetLedger {
public:
    static constexpr std::uint8_t Discovered = 1U;
    static constexpr std::uint8_t Assessed   = 2U;
    static constexpr std::uint8_t Expanded   = 4U;

    explicit BoundedTargetLedger(std::size_t reserve_capacity = 0) {
        states_.reserve(reserve_capacity);
    }

    void reset(std::size_t capacity) { states_.assign(capacity, 0); }

    [[nodiscard]] bool contains(std::uint32_t ordinal, std::uint8_t mark) const {
        require_ordinal(ordinal);
        return (states_[ordinal] & mark) != 0;
    }

    void mark(std::uint32_t ordinal, std::uint8_t mark) {
        require_ordinal(ordinal);
        states_[ordinal] |= mark;
    }

private:
    void require_ordinal(std::uint32_t ordinal) const {
        if (ordinal >= states_.size()) {
            throw std::logic_error("Program target ordinal exceeds the bounded search ledger");
        }
    }

    std::vector<std::uint8_t> states_;
};

} // namespace ninfer::runtime
