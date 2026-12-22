#include "models/qwen3_5/program/speculative/draft_width_policy.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <span>
#include <stdexcept>
#include <vector>

namespace {

using ninfer::models::qwen3_5::DraftAcceptance;
using ninfer::models::qwen3_5::DraftWidthRow;
using ninfer::models::qwen3_5::select_round_drafts;

constexpr std::uint32_t kNarrow = 7;
constexpr std::uint32_t kWide   = 15;

int failures = 0;

void check(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

template <class F>
bool throws_invalid(F&& f) {
    try {
        f();
    } catch (const std::invalid_argument&) { return true; }
    return false;
}

DraftAcceptance after(std::uint32_t accepted, std::uint32_t verified, int rounds) {
    DraftAcceptance acceptance;
    for (int i = 0; i < rounds; ++i) { acceptance.observe(accepted, verified); }
    return acceptance;
}

DraftWidthRow row(const DraftAcceptance& acceptance, std::uint32_t usable = kWide,
                  std::uint32_t pending = 1) {
    return {.acceptance = acceptance, .usable_drafts = usable, .pending_columns = pending};
}

std::uint32_t select(const std::vector<DraftWidthRow>& rows) {
    return select_round_drafts(rows, kNarrow, kWide);
}

// Rounds cut at the verified extent are censored: they never lower the estimate, so a request
// verified only through the narrow width still shows that a wide round would pay.
void test_acceptance_estimate() {
    const DraftAcceptance fresh;
    const DraftAcceptance full = after(kNarrow, kNarrow, 8);
    const DraftAcceptance none = after(0, kNarrow, 8);
    check(full.probability() > fresh.probability() && full.probability() < 1.0,
          "fully accepted rounds must raise the estimate");
    check(none.probability() < fresh.probability() && none.probability() > 0.0,
          "rejected first drafts must lower the estimate");
    // A long steady acceptance of 3 drafts then a rejection is a success rate of 3/4.
    check(std::abs(after(3, kNarrow, 200).probability() - 0.75) < 0.03,
          "a steady round outcome must converge to its success rate");
    DraftAcceptance unused = full;
    unused.observe(0, 0);
    check(unused.probability() == full.probability(),
          "a round without drafts must not change the estimate");
    check(std::abs(none.expected_tokens(0) - 1.0) < 1e-12 &&
              full.expected_tokens(kWide) > full.expected_tokens(kNarrow) &&
              full.expected_tokens(kWide) < 1.0 + kWide,
          "expected tokens must count the correction and grow with the drafts");
    check(throws_invalid([] { DraftAcceptance().observe(3, 2); }),
          "more accepted than verified drafts must be rejected");
}

void test_single_request() {
    check(select({row(after(kNarrow, kNarrow, 4))}) == kWide,
          "a request accepting whole narrow rounds must get wide ones");
    check(select({row(after(0, kNarrow, 4))}) == kNarrow,
          "a request rejecting its drafts must stay narrow");
    DraftAcceptance changed = after(kWide, kWide, 50);
    for (int i = 0; i < 12; ++i) { changed.observe(0, kWide); }
    check(select({row(changed)}) == kNarrow, "old rounds must not hold the width");
}

// The width is shared: the added columns of every row must be paid by the rows that use them.
void test_batch_shares_one_width() {
    const DraftWidthRow good = row(after(kWide, kWide, 8));
    const DraftWidthRow poor = row(after(0, kNarrow, 8));
    check(select({good, good, good, good}) == kWide, "a uniform good batch must be wide");
    check(select({poor, poor, poor, poor}) == kNarrow, "a uniform poor batch must be narrow");
    check(select({good, poor, poor, poor}) == kWide,
          "one request with long accepted runs must widen a batch of four");
}

void test_physical_limits() {
    const DraftAcceptance good = after(kWide, kWide, 8);
    check(select({row(good, kNarrow)}) == kNarrow,
          "drafts beyond the token budget must not widen a round");
    check(select({row(after(0, kNarrow, 8), kWide, kNarrow + 2)}) == kWide,
          "pending columns beyond the narrow width need a wide round");
    check(select({row(after(0, kNarrow, 8), kWide, kNarrow + 1)}) == kNarrow,
          "pending columns that fit the narrow width must not widen the round");
    check(select_round_drafts(std::vector<DraftWidthRow>{row({})}, kWide, kWide) == kWide,
          "a fixed width must be returned unchanged");
    check(throws_invalid([] { (void)select_round_drafts({}, kNarrow, kWide); }) &&
              throws_invalid([&] {
                  (void)select_round_drafts(std::vector<DraftWidthRow>{row(good)}, kWide, kNarrow);
              }),
          "an empty batch or an inverted range must be rejected");
}

} // namespace

int main() {
    test_acceptance_estimate();
    test_single_request();
    test_batch_shares_one_width();
    test_physical_limits();
    if (failures == 0) { std::cout << "draft width policy: all checks passed\n"; }
    return failures == 0 ? 0 : 1;
}
