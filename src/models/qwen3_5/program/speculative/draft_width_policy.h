#pragma once

#include <algorithm>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace ninfer::models::qwen3_5 {

// Weight an earlier round keeps after each new one, and the acceptance assumed before any: 1.4
// accepted of 2 tried drafts. Replayed over recorded acceptance traces, retentions of 0.5 to 0.9
// change throughput by about 1 %.
inline constexpr double kDraftRetention     = 0.8;
inline constexpr double kDraftPriorTrials   = 2.0;
inline constexpr double kDraftPriorAccepted = 1.4;

/**
 * Relative time of a round that verifies `columns` columns over all its rows. A round mostly
 * streams the weights once whatever its width; past 32 columns the fq4 GEMM uses its tiled kernel,
 * a step of about 1.2 ms. Milliseconds of Muse Glimmer 30B INT4 on an RTX 4090 (one and four rows,
 * 4 to 64 columns, within about 0.5 ms); only the ratio of two widths matters.
 */
[[nodiscard]] constexpr double draft_round_cost(std::uint32_t columns) noexcept {
    return 19.1 + 0.06 * columns + (columns > 32U ? 1.2 : 0.0);
}

/**
 * Recent acceptance of one request's drafts: the probability that the next draft is accepted
 * given that every earlier draft of its round was. A round that accepts A of P verified drafts
 * is A successes and, when A < P, one failure; a fully accepted round is censored, not failed,
 * so narrow rounds still show when a wide one would pay. Older rounds decay geometrically.
 */
class DraftAcceptance {
public:
    void observe(std::uint32_t accepted, std::uint32_t verified) {
        if (accepted > verified) {
            throw std::invalid_argument("accepted drafts exceed the verified extent");
        }
        if (verified == 0) { return; }
        accepted_ = accepted_ * kDraftRetention + accepted;
        trials_   = trials_ * kDraftRetention + accepted + (accepted < verified ? 1.0 : 0.0);
    }

    [[nodiscard]] double probability() const noexcept {
        return (accepted_ + kDraftPriorAccepted) / (trials_ + kDraftPriorTrials);
    }

    /** Tokens a round verifying `drafts` drafts is expected to license, the correction included. */
    [[nodiscard]] double expected_tokens(std::uint32_t drafts) const noexcept {
        const double p = probability();
        double tokens  = 1.0;
        double reach   = 1.0;
        for (std::uint32_t i = 0; i < drafts; ++i) {
            reach *= p;
            tokens += reach;
        }
        return tokens;
    }

private:
    double accepted_ = 0.0;
    double trials_   = 0.0;
};

struct DraftWidthRow {
    DraftAcceptance acceptance;
    std::uint32_t usable_drafts   = 0; // after the budget and context clamps
    std::uint32_t pending_columns = 0; // committed columns the round must append to its context
};

/**
 * Drafts of a round over `rows`: `narrow` or `wide`, whichever is expected to license more tokens
 * per unit of time. All rows share the physical width, so the choice weighs the batch as a whole.
 * A round first appends each row's pending columns through its own width, so it stays wide while
 * some row has more than narrow + 1 of them.
 */
[[nodiscard]] inline std::uint32_t select_round_drafts(std::span<const DraftWidthRow> rows,
                                                       std::uint32_t narrow, std::uint32_t wide) {
    if (rows.empty() || narrow == 0 || wide < narrow) {
        throw std::invalid_argument("draft width needs rows and 1 <= narrow <= wide");
    }
    if (narrow == wide) { return wide; }
    if (std::any_of(rows.begin(), rows.end(), [&](const DraftWidthRow& row) {
            return row.pending_columns > narrow + 1U;
        })) {
        return wide;
    }
    const auto rate = [&](std::uint32_t drafts) {
        double tokens = 0.0;
        for (const DraftWidthRow& row : rows) {
            tokens += row.acceptance.expected_tokens(std::min(drafts, row.usable_drafts));
        }
        return tokens / draft_round_cost(static_cast<std::uint32_t>(rows.size()) * (drafts + 1U));
    };
    return rate(wide) > rate(narrow) ? wide : narrow;
}

} // namespace ninfer::models::qwen3_5
