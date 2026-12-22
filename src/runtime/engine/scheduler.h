#pragma once

#include "ninfer/types.h"
#include "runtime/contract/execution.h"
#include "runtime/engine/admission_policy.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::runtime {

// A request whose planned prompt suffix (prompt tokens minus the reused prefix) is at most this
// many tokens is hot: a fork, a restore or a short continuation. A hot request is admitted beside
// any running prefill and may pass a cold FIFO head.
inline constexpr std::uint32_t kHotPrefillTokens = 4096;
// Admissions that may pass one FIFO head before strict FIFO order resumes for it.
inline constexpr std::uint32_t kMaximumHeadBypasses = 8;
// Cold prefills that may be staged at once, and how much shorter than the running cold prefill's
// remaining suffix a second one must be to start beside it.
inline constexpr std::uint32_t kMaximumColdPrefills       = 2;
inline constexpr std::uint32_t kColdPrefillAdmissionRatio = 4;
// Prefill step bounds while other lanes decode.
inline constexpr std::uint32_t kPrefillStepAlignment = 128;
inline constexpr std::uint32_t kMinimumSharedPrefillStep = 256;
inline constexpr std::uint32_t kFirstSharedPrefillStep   = 1024;
inline constexpr std::uint32_t kMaximumDecodeSharePercent = 90;

template <class Request>
class Scheduler {
public:
    using RequestPtr     = std::shared_ptr<Request>;
    using SequenceHandle = typename Request::SequenceHandle;

    enum class ExecutionAction : std::uint8_t {
        Prefill,
        Decode,
        Wait,
    };

    enum class GrantKind : std::uint8_t {
        Head,
        Backfill,
        Bypass,
    };

    class AdmissionGrant {
    public:
        AdmissionGrant(AdmissionGrant&&) noexcept            = default;
        AdmissionGrant& operator=(AdmissionGrant&&) noexcept = default;
        AdmissionGrant(const AdmissionGrant&)                = delete;
        AdmissionGrant& operator=(const AdmissionGrant&)     = delete;

        [[nodiscard]] std::uint64_t request_id() const noexcept { return request_id_; }

        [[nodiscard]] GrantKind kind() const noexcept { return kind_; }

        [[nodiscard]] BackfillClass backfill_class() const noexcept { return backfill_class_; }

        [[nodiscard]] std::uint64_t protection_epoch() const noexcept { return protection_epoch_; }

        [[nodiscard]] ProgramResourceRevision resource_revision() const noexcept {
            return resource_revision_;
        }

        [[nodiscard]] std::uint64_t service_work_quanta() const noexcept {
            return service_work_quanta_;
        }

    private:
        AdmissionGrant(std::uint64_t request_id, BackfillClass backfill_class,
                       std::uint64_t protection_epoch, ProgramResourceRevision resource_revision,
                       std::uint64_t service_work_quanta) noexcept
            : request_id_(request_id), backfill_class_(backfill_class),
              protection_epoch_(protection_epoch), resource_revision_(resource_revision),
              service_work_quanta_(service_work_quanta) {}

        std::uint64_t request_id_       = 0;
        BackfillClass backfill_class_   = BackfillClass::None;
        std::uint64_t protection_epoch_ = 0;
        ProgramResourceRevision resource_revision_;
        std::uint64_t service_work_quanta_ = 0;
        GrantKind kind_                    = GrantKind::Head;
        std::uint64_t bypassed_head_id_    = 0;

        friend class Scheduler;
    };

    struct PrefillOwner {
        std::uint64_t order            = 0; // admission order among staged prefills
        std::uint32_t remaining_tokens = 0;
        bool cold                      = false;
        std::uint64_t last_step_ns     = 0;
        std::uint32_t last_step_tokens = 0;
        bool started                   = false; // has run a prefill step
    };

    class FifoSnapshot {
    public:
        [[nodiscard]] bool empty() const noexcept { return requests_.empty(); }

        [[nodiscard]] const RequestPtr& head() const {
            if (requests_.empty()) { throw std::logic_error("FIFO snapshot has no head"); }
            return requests_.front();
        }

        [[nodiscard]] std::span<const RequestPtr> backfill_candidates() const noexcept {
            if (requests_.size() <= 1) { return {}; }
            return {requests_.data() + 1, requests_.size() - 1};
        }

    private:
        explicit FifoSnapshot(const std::deque<RequestPtr>& pending)
            : requests_(pending.begin(), pending.end()) {}

        std::vector<RequestPtr> requests_;

        friend class Scheduler;
    };

    struct RoundMembership {
        std::array<std::uint32_t, kMaximumConcurrency> lanes{};
        std::array<SequenceHandle, kMaximumConcurrency> sequences{};
        std::array<RoundBudget, kMaximumConcurrency> budgets{};
        std::size_t size = 0;

        [[nodiscard]] bool empty() const noexcept { return size == 0; }

        [[nodiscard]] std::span<const std::uint32_t> lane_span() const noexcept {
            return {lanes.data(), size};
        }

        [[nodiscard]] std::span<const SequenceHandle> sequence_span() const noexcept {
            return {sequences.data(), size};
        }

        [[nodiscard]] std::span<const RoundBudget> budget_span() const noexcept {
            return {budgets.data(), size};
        }
    };

    struct ControlMembership {
        std::array<std::uint32_t, kMaximumConcurrency> lanes{};
        std::array<SequenceHandle, kMaximumConcurrency> sequences{};
        std::vector<TokenId> tokens;
        std::uint32_t row_stride = 0;
        std::size_t size         = 0;

        [[nodiscard]] bool empty() const noexcept { return size == 0; }

        [[nodiscard]] std::span<const std::uint32_t> lane_span() const noexcept {
            return {lanes.data(), size};
        }

        [[nodiscard]] std::span<const SequenceHandle> sequence_span() const noexcept {
            return {sequences.data(), size};
        }
    };

    struct ActiveAdmissionSet {
        std::array<ActiveAdmissionSnapshot, kMaximumConcurrency> requests{};
        std::size_t size = 0;

        [[nodiscard]] std::span<const ActiveAdmissionSnapshot> span() const noexcept {
            return {requests.data(), size};
        }
    };

    [[nodiscard]] static FifoSnapshot fifo_snapshot(const std::deque<RequestPtr>& pending) {
        return FifoSnapshot(pending);
    }

    template <class Slots>
    [[nodiscard]] RoundMembership build_round_membership(const Slots& slots,
                                                         std::uint32_t max_concurrency) const {
        RoundMembership membership;
        for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
            const auto& request = slots[lane];
            if (request == nullptr || !request->is_decode_ready() || request->capture_pending) {
                continue;
            }
            if (!request->budget) {
                throw std::logic_error("decode-ready request has no generation budget");
            }
            if (!request->sequence) {
                throw std::logic_error("decode-ready request has no sequence handle");
            }
            membership.lanes[membership.size]     = lane;
            membership.sequences[membership.size] = *request->sequence;
            membership.budgets[membership.size]   = RoundBudget{
                  .generated_tokens_remaining =
                    request->output.model_token_budget_remaining(request->budget->remaining()),
            };
            if (membership.budgets[membership.size].generated_tokens_remaining == 0) {
                throw std::logic_error("decode-ready request has no licensed model tokens");
            }
            ++membership.size;
        }
        return membership;
    }

    template <class Slots>
    [[nodiscard]] ControlMembership build_control_membership(const Slots& slots,
                                                             std::uint32_t max_concurrency) const {
        ControlMembership membership;
        for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
            const auto& request = slots[lane];
            if (request == nullptr || !request->is_control_ready() || request->capture_pending) {
                continue;
            }
            if (!request->budget || !request->sequence) {
                throw std::logic_error("control-ready request has no generation state");
            }
            const std::span<const TokenId> control = request->output.pending_control_tokens();
            if (control.empty() || control.size() > request->budget->remaining()) {
                throw std::logic_error("control-ready request has no admissible control span");
            }
            if (membership.row_stride == 0) {
                membership.row_stride = static_cast<std::uint32_t>(control.size());
                membership.tokens.reserve(static_cast<std::size_t>(membership.row_stride) *
                                          max_concurrency);
            } else if (control.size() != membership.row_stride) {
                throw std::logic_error("compact control membership has ragged target spans");
            }
            membership.lanes[membership.size]     = lane;
            membership.sequences[membership.size] = *request->sequence;
            membership.tokens.insert(membership.tokens.end(), control.begin(), control.end());
            ++membership.size;
        }
        return membership;
    }

    template <class Slots>
    [[nodiscard]] ActiveAdmissionSet active_admission_set(const Slots& slots,
                                                          std::uint32_t max_concurrency) const {
        ActiveAdmissionSet active;
        for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
            const auto& request = slots[lane];
            if (request == nullptr) { continue; }
            if (request->remaining_service_work == 0) {
                throw std::logic_error("active request has no admission accounting");
            }
            active.requests[active.size++] = ActiveAdmissionSnapshot{
                .request_id     = request->id,
                .backfill_epoch = request->backfill_epoch,
                .backfill_class = request->backfill_class,
            };
        }
        return active;
    }

    static void consume_service_work(Request& request, std::uint64_t work) {
        if (work == 0 || work > request.remaining_service_work) {
            throw std::logic_error("request service projection consumed " + std::to_string(work) +
                                   " quanta with " +
                                   std::to_string(request.remaining_service_work) + " remaining");
        }
        request.remaining_service_work -= work;
    }

    // A staged prefill does not close admission: which waiting request may start beside it is
    // decided per candidate by prefill_gate_admits.
    [[nodiscard]] bool should_attempt_admission(bool have_pending, bool admission_check_pending,
                                                bool have_decode, bool previous_unit_was_decode,
                                                bool context_transaction) const noexcept {
        return have_pending && admission_check_pending && !context_transaction &&
               (!have_decode || previous_unit_was_decode);
    }

    [[nodiscard]] static bool is_hot(std::uint32_t suffix_tokens) noexcept {
        return suffix_tokens <= kHotPrefillTokens;
    }

    // Whether a request with this planned prompt suffix may start while the staged prefills run.
    // A hot request always may. A cold one may when no cold prefill is staged, or when it is at
    // least kColdPrefillAdmissionRatio times shorter than what every staged cold prefill still
    // has to compute and fewer than kMaximumColdPrefills are staged: it then finishes well before
    // them, and the oldest prefill keeps every other prefill step.
    [[nodiscard]] bool prefill_gate_admits(std::uint32_t suffix_tokens) const noexcept {
        if (is_hot(suffix_tokens)) { return true; }
        std::uint32_t cold      = 0;
        std::uint32_t remaining = std::numeric_limits<std::uint32_t>::max();
        for (const auto& owner : prefill_owners_) {
            if (!owner || !owner->cold) { continue; }
            ++cold;
            remaining = std::min(remaining, owner->remaining_tokens);
        }
        if (cold == 0) { return true; }
        if (cold >= kMaximumColdPrefills) { return false; }
        return std::uint64_t{suffix_tokens} * kColdPrefillAdmissionRatio <= remaining;
    }

    // Decode time the other lanes are owed after a prefill step that took `step_ns`, so that they
    // receive `share_percent` of the GPU while a prefill runs beside them.
    [[nodiscard]] static std::uint64_t decode_time_after_prefill(std::uint64_t step_ns,
                                                                 std::uint32_t share_percent) noexcept {
        if (share_percent == 0) { return 0; }
        const std::uint64_t share = std::min(share_percent, kMaximumDecodeSharePercent);
        return step_ns / (100U - share) * share + step_ns % (100U - share) * share / (100U - share);
    }

    // Prompt tokens the next prefill step of `lane` may compute; 0 is a full chunk. With no lane
    // decoding the step is a full chunk. Beside decoding lanes it is sized from the lane's last
    // measured step so that one step lasts about `target_step_ns`, which bounds the pause it puts
    // in their streams; it is a multiple of kPrefillStepAlignment in
    // [kMinimumSharedPrefillStep, chunk].
    [[nodiscard]] std::uint32_t prefill_step_limit(std::uint32_t lane, bool have_decode,
                                                   std::uint32_t chunk,
                                                   std::uint64_t target_step_ns) const {
        const PrefillOwner& owner = prefill_owner(lane);
        if (!have_decode || target_step_ns == 0) { return 0; }
        std::uint64_t tokens = kFirstSharedPrefillStep;
        if (owner.last_step_ns != 0 && owner.last_step_tokens != 0) {
            tokens = std::uint64_t{owner.last_step_tokens} * target_step_ns / owner.last_step_ns;
        }
        tokens -= tokens % kPrefillStepAlignment;
        tokens = std::max<std::uint64_t>(tokens, kMinimumSharedPrefillStep);
        return tokens >= chunk ? 0U : static_cast<std::uint32_t>(tokens);
    }

    // Decode rounds the other lanes are owed after one prefill step of `step_tokens`, where a full
    // `chunk` owes `rounds_per_chunk`: proportionally fewer for a shorter step, never fewer than
    // one, so a prompt's tail step cannot starve the lanes that decode beside it.
    [[nodiscard]] static std::uint32_t decode_rounds_after_prefill(std::uint32_t rounds_per_chunk,
                                                                   std::uint32_t step_tokens,
                                                                   std::uint32_t chunk) noexcept {
        if (rounds_per_chunk <= 1 || chunk == 0) { return 1; }
        const std::uint64_t tokens = step_tokens < chunk ? step_tokens : chunk;
        const std::uint64_t owed   = (std::uint64_t{rounds_per_chunk} * tokens + chunk - 1) / chunk;
        return owed == 0 ? 1U : static_cast<std::uint32_t>(owed);
    }

    // `decode_rounds_owed` counts the rounds still due since the last prefill step. While it is
    // positive the decoding lanes run before the next prefill step; with no step run yet, one
    // round precedes it.
    [[nodiscard]] ExecutionAction choose_execution(bool have_decode, bool prefill_runnable,
                                                   bool previous_unit_was_decode,
                                                   std::uint32_t decode_rounds_owed) const noexcept {
        if (prefill_runnable) {
            return have_decode && (decode_rounds_owed > 0 || !previous_unit_was_decode)
                       ? ExecutionAction::Decode
                       : ExecutionAction::Prefill;
        }
        return have_decode ? ExecutionAction::Decode : ExecutionAction::Wait;
    }

    [[nodiscard]] bool has_prefill() const noexcept {
        return std::any_of(prefill_owners_.begin(), prefill_owners_.end(),
                           [](const auto& owner) { return owner.has_value(); });
    }

    [[nodiscard]] bool is_prefill_lane(std::uint32_t lane) const noexcept {
        return lane < prefill_owners_.size() && prefill_owners_[lane].has_value();
    }

    [[nodiscard]] std::uint32_t prefill_count() const noexcept {
        return static_cast<std::uint32_t>(
            std::count_if(prefill_owners_.begin(), prefill_owners_.end(),
                          [](const auto& owner) { return owner.has_value(); }));
    }

    [[nodiscard]] const PrefillOwner& prefill_owner(std::uint32_t lane) const {
        if (!is_prefill_lane(lane)) { throw std::logic_error("lane does not own staged prefill"); }
        return *prefill_owners_[lane];
    }

    // The lane whose prefill runs next among the runnable staged prefills. Steps alternate
    // between the oldest prefill and the one with the least prompt left: a short suffix admitted
    // beside a long prompt runs at once, and the long prompt keeps at least every other step.
    //
    // `state_fork_open` reports that an admitted lane still reads the state it was forked from.
    // Its first step closes that Fork, and no capture can be reserved before it does: a prefill
    // that has not stepped yet then runs ahead of every prefill that could reach a capture
    // frontier.
    [[nodiscard]] std::optional<std::uint32_t>
    select_prefill_lane(const std::array<bool, kMaximumConcurrency>& runnable,
                        bool state_fork_open = false) const noexcept {
        bool unstarted_only = false;
        if (state_fork_open) {
            for (std::uint32_t lane = 0; lane < prefill_owners_.size(); ++lane) {
                unstarted_only = unstarted_only || (prefill_owners_[lane] && runnable[lane] &&
                                                    !prefill_owners_[lane]->started);
            }
        }
        std::optional<std::uint32_t> oldest;
        std::optional<std::uint32_t> shortest;
        for (std::uint32_t lane = 0; lane < prefill_owners_.size(); ++lane) {
            if (!prefill_owners_[lane] || !runnable[lane]) { continue; }
            if (unstarted_only && prefill_owners_[lane]->started) { continue; }
            const PrefillOwner& owner = *prefill_owners_[lane];
            if (!oldest || owner.order < prefill_owners_[*oldest]->order) { oldest = lane; }
            if (!shortest ||
                owner.remaining_tokens < prefill_owners_[*shortest]->remaining_tokens ||
                (owner.remaining_tokens == prefill_owners_[*shortest]->remaining_tokens &&
                 owner.order < prefill_owners_[*shortest]->order)) {
                shortest = lane;
            }
        }
        return oldest_prefill_owed_ ? oldest : shortest;
    }

    [[nodiscard]] std::optional<std::uint64_t> protection_epoch() const noexcept {
        return protection_ ? std::optional<std::uint64_t>(protection_->epoch_id) : std::nullopt;
    }

    void add_prefill(std::uint32_t lane, std::uint32_t suffix_tokens) {
        if (lane >= prefill_owners_.size() || prefill_owners_[lane]) {
            throw std::logic_error("lane already owns staged prefill");
        }
        if (next_prefill_order_ == 0) { throw std::overflow_error("prefill order exhausted"); }
        prefill_owners_[lane] = PrefillOwner{
            .order            = next_prefill_order_++,
            .remaining_tokens = suffix_tokens,
            .cold             = !is_hot(suffix_tokens),
        };
    }

    void on_prefill_step(std::uint32_t lane, std::uint32_t tokens, std::uint64_t step_ns) {
        if (!is_prefill_lane(lane)) { throw std::logic_error("lane does not own staged prefill"); }
        std::uint32_t oldest = lane;
        for (std::uint32_t other = 0; other < prefill_owners_.size(); ++other) {
            if (prefill_owners_[other] &&
                prefill_owners_[other]->order < prefill_owners_[oldest]->order) {
                oldest = other;
            }
        }
        oldest_prefill_owed_ = oldest != lane;
        PrefillOwner& owner  = *prefill_owners_[lane];
        owner.started        = true;
        owner.remaining_tokens -= std::min(owner.remaining_tokens, tokens);
        if (tokens != 0 && step_ns != 0) {
            owner.last_step_tokens = tokens;
            owner.last_step_ns     = step_ns;
        }
    }

    void remove_prefill(std::uint32_t lane) {
        if (!is_prefill_lane(lane)) { throw std::logic_error("lane does not own staged prefill"); }
        prefill_owners_[lane].reset();
        if (!has_prefill()) { oldest_prefill_owed_ = false; }
    }

    void observe_fifo_head(std::optional<std::uint64_t> request_id) noexcept {
        if (fifo_head_id_ == request_id) { return; }
        fifo_head_id_       = request_id;
        head_bypass_count_  = 0;
        protection_.reset();
    }

    void on_waiting_removed(std::uint64_t request_id) noexcept {
        if (fifo_head_id_ && *fifo_head_id_ == request_id) {
            fifo_head_id_.reset();
            head_bypass_count_ = 0;
            protection_.reset();
        }
    }

    [[nodiscard]] AdmissionGrant grant_head(std::uint64_t request_id,
                                            std::uint64_t service_work_quanta) const {
        if (!fifo_head_id_ || *fifo_head_id_ != request_id || request_id == 0 ||
            service_work_quanta == 0) {
            throw std::logic_error("head admission is not bound to the observed FIFO head");
        }
        return AdmissionGrant(request_id, BackfillClass::None, 0, {}, service_work_quanta);
    }

    // Whether a later request may still be admitted ahead of the observed FIFO head. The count is
    // per head and bounded, so a head is delayed by at most kMaximumHeadBypasses admissions and,
    // the queue being bounded, no waiting request is passed without limit.
    [[nodiscard]] bool head_bypass_available() const noexcept {
        return fifo_head_id_.has_value() && head_bypass_count_ < kMaximumHeadBypasses;
    }

    [[nodiscard]] std::uint32_t head_bypass_count() const noexcept { return head_bypass_count_; }

    // Admission of a later request ahead of a FIFO head that could itself be admitted or is held
    // only by the prefill gate. A head blocked on resources is passed only through
    // qualify_backfill, which carries the Program's proof that the head is not delayed.
    [[nodiscard]] AdmissionGrant grant_bypass(std::uint64_t request_id,
                                              std::uint64_t service_work_quanta) const {
        if (!head_bypass_available() || request_id == 0 || request_id == *fifo_head_id_ ||
            service_work_quanta == 0) {
            throw std::logic_error("bypass admission has no FIFO head with bypass budget");
        }
        AdmissionGrant grant(request_id, BackfillClass::None, 0, {}, service_work_quanta);
        grant.kind_             = GrantKind::Bypass;
        grant.bypassed_head_id_ = *fifo_head_id_;
        return grant;
    }

    [[nodiscard]] bool protect_blocked_head(std::uint64_t request_id,
                                            std::span<const ActiveAdmissionSnapshot> active,
                                            ProgramResourceRevision resource_revision) {
        if (!fifo_head_id_ || *fifo_head_id_ != request_id) {
            throw std::logic_error("blocked admission does not match the observed FIFO head");
        }
        if (!protection_) {
            protection_.emplace(make_admission_protection(next_protection_epoch_++, request_id,
                                                          resource_revision, active));
        } else if (protection_->head_request_id != request_id) {
            throw std::logic_error("protected head changed without a FIFO transition");
        } else {
            rebind_admission_protection(*protection_, active, resource_revision);
        }
        return protection_has_live_donor(*protection_, active);
    }

    [[nodiscard]] std::optional<AdmissionGrant>
    qualify_backfill(std::uint64_t request_id, std::uint64_t service_work_quanta,
                     std::span<const ActiveAdmissionSnapshot> active,
                     ProgramResourceRevision program_proof_revision) const {
        if (!fifo_head_id_ || !protection_ || protection_->head_request_id != *fifo_head_id_) {
            throw std::logic_error("backfill qualification has no open protected head");
        }
        if (request_id == 0 || request_id == *fifo_head_id_ || service_work_quanta == 0) {
            throw std::logic_error("backfill candidate has invalid scheduling identity");
        }
        if (persistent_backfill_is_authorized(*protection_, request_id, active,
                                              program_proof_revision)) {
            AdmissionGrant grant(request_id, BackfillClass::Persistent, protection_->epoch_id,
                                 program_proof_revision, service_work_quanta);
            grant.kind_ = GrantKind::Backfill;
            return grant;
        }
        return std::nullopt;
    }

    [[nodiscard]] bool validate_grant(const AdmissionGrant& grant) const noexcept {
        if (grant.request_id_ == 0 || grant.service_work_quanta_ == 0) { return false; }
        switch (grant.kind_) {
        case GrantKind::Head:
            return grant.backfill_class_ == BackfillClass::None && grant.protection_epoch_ == 0 &&
                   grant.resource_revision_.value == 0 && fifo_head_id_ &&
                   *fifo_head_id_ == grant.request_id_;
        case GrantKind::Bypass:
            return grant.backfill_class_ == BackfillClass::None && grant.protection_epoch_ == 0 &&
                   grant.resource_revision_.value == 0 && head_bypass_available() &&
                   *fifo_head_id_ == grant.bypassed_head_id_ &&
                   grant.request_id_ != *fifo_head_id_;
        case GrantKind::Backfill:
            break;
        }
        if (!fifo_head_id_ || !protection_ || protection_->head_request_id != *fifo_head_id_ ||
            protection_->epoch_id != grant.protection_epoch_ ||
            protection_->resource_revision != grant.resource_revision_ ||
            grant.request_id_ == *fifo_head_id_) {
            return false;
        }
        return grant.backfill_class_ == BackfillClass::Persistent;
    }

    void commit_admission(AdmissionGrant&& grant) {
        if (!validate_grant(grant)) {
            throw std::logic_error("admission grant is stale or inconsistent");
        }
        switch (grant.kind_) {
        case GrantKind::Head:
            fifo_head_id_.reset();
            head_bypass_count_ = 0;
            protection_.reset();
            break;
        case GrantKind::Bypass:
            // The head keeps its place. A donor epoch opened while it was blocked on resources no
            // longer describes the active set: the next blocked inspection opens a new one.
            ++head_bypass_count_;
            protection_.reset();
            break;
        case GrantKind::Backfill:
            break;
        }
        grant.request_id_          = 0;
        grant.service_work_quanta_ = 0;
    }

    void reset() noexcept {
        for (auto& owner : prefill_owners_) { owner.reset(); }
        oldest_prefill_owed_ = false;
        fifo_head_id_.reset();
        head_bypass_count_ = 0;
        protection_.reset();
    }

private:
    std::array<std::optional<PrefillOwner>, kMaximumConcurrency> prefill_owners_{};
    std::uint64_t next_prefill_order_ = 1;
    // Set after a step that served a prefill other than the oldest: the oldest runs next.
    bool oldest_prefill_owed_ = false;
    std::optional<std::uint64_t> fifo_head_id_;
    std::uint32_t head_bypass_count_ = 0;
    std::optional<AdmissionProtection> protection_;
    std::uint64_t next_protection_epoch_ = 1;
};

} // namespace ninfer::runtime
