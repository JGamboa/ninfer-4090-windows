// CUDA Graph decode profiles of a Qwen4 Program: dense and query-sparse attention are different
// node topologies, so the profiles split into two classes at the dense-equivalent extent.
#include "models/qwen3_5/program/planning/graph_profiles.h"

#include <cstdint>
#include <iostream>
#include <set>
#include <string_view>
#include <vector>

namespace {

namespace detail = ninfer::models::qwen3_5::detail;

int failures = 0;

void expect(bool condition, std::string_view message) {
    if (condition) { return; }
    ++failures;
    std::cerr << "FAIL: " << message << '\n';
}

void expect_cover(const std::vector<ninfer::models::qwen3_5::GraphExecutionProfile>& profiles,
                  std::uint32_t capacity, std::string_view label) {
    expect(!profiles.empty() && profiles.front().min == 0 && profiles.back().max == capacity - 1,
           label);
    for (std::size_t i = 1; i < profiles.size(); ++i) {
        expect(profiles[i].min == profiles[i - 1].max + 1, label);
    }
}

} // namespace

int main() {
    constexpr std::uint32_t kExtent = 2051; // budget 2048 + compress ratio 4 - 1

    // Without QSA nothing changes: one class everywhere.
    for (const std::uint32_t capacity : {100U, 4096U, 262144U}) {
        const auto profiles = detail::ordinary_graph_profiles(capacity);
        expect_cover(profiles, capacity, "dense profiles cover [0,capacity)");
        for (const auto& profile : profiles) {
            expect(profile.topology_class == 0, "a dense model has a single topology class");
        }
    }

    // A context inside the dense-equivalent extent never selects: still one class.
    for (const std::uint32_t capacity : {1U, 128U, 2048U, kExtent}) {
        const auto profiles = detail::ordinary_graph_profiles(capacity, kExtent);
        expect_cover(profiles, capacity, "small QSA contexts are covered");
        for (const auto& profile : profiles) {
            expect(profile.topology_class == 0, "contexts within the extent are all dense");
        }
    }

    // Beyond it the profiles split: ranges whose largest visible extent (max+1) stays within the
    // extent are dense, every later range runs selection.
    for (const std::uint32_t capacity : {kExtent + 1, 4096U, 32768U, 262144U}) {
        const auto profiles = detail::ordinary_graph_profiles(capacity, kExtent);
        expect_cover(profiles, capacity, "QSA contexts are covered");
        std::set<std::uint32_t> classes;
        bool seen_sparse = false;
        for (const auto& profile : profiles) {
            const bool sparse = profile.max + 1ULL > kExtent;
            expect(profile.topology_class == (sparse ? 1U : 0U),
                   "profile class follows its largest visible extent");
            expect(!seen_sparse || sparse, "dense profiles precede sparse ones");
            seen_sparse = seen_sparse || sparse;
            classes.insert(profile.topology_class);
        }
        expect(classes.size() == 2, "a context beyond the extent has dense and sparse classes");
        expect(profiles.front().topology_class == 0, "the first profile is dense");
        expect(profiles.back().topology_class == 1, "the last profile is sparse");
    }

    // The qualified split-policy boundaries of the dense profiles are unchanged by QSA.
    {
        const auto dense = detail::ordinary_graph_profiles(262144);
        const auto qsa   = detail::ordinary_graph_profiles(262144, kExtent);
        expect(dense.size() == qsa.size(), "QSA adds classes, not profiles");
        for (std::size_t i = 0; i < dense.size() && i < qsa.size(); ++i) {
            expect(dense[i].min == qsa[i].min && dense[i].max == qsa[i].max,
                   "profile ranges are unchanged");
        }
    }

    return failures == 0 ? 0 : 1;
}
