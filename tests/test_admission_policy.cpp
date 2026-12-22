#include "runtime/engine/admission_policy.h"
#include "runtime/engine/scheduler.h"

#include <algorithm>
#include <array>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace {

struct SchedulerRequest {
    using SequenceHandle = std::uint64_t;

    struct Budget {
        std::uint32_t tokens = 0;

        [[nodiscard]] std::uint32_t remaining() const noexcept { return tokens; }
    };

    struct Output {
        std::uint32_t model_tokens = 0;
        std::vector<ninfer::TokenId> control;

        [[nodiscard]] std::uint32_t
        model_token_budget_remaining(std::uint32_t total) const noexcept {
            return std::min(total, model_tokens);
        }

        [[nodiscard]] std::span<const ninfer::TokenId> pending_control_tokens() const noexcept {
            return control;
        }
    };

    enum class State : std::uint8_t { Decode, Control };

    [[nodiscard]] bool is_decode_ready() const noexcept { return state == State::Decode; }

    [[nodiscard]] bool is_control_ready() const noexcept { return state == State::Control; }

    std::uint64_t id                              = 0;
    std::uint64_t remaining_service_work          = 1;
    std::uint64_t backfill_epoch                  = 0;
    ninfer::runtime::BackfillClass backfill_class = ninfer::runtime::BackfillClass::None;
    State state                                   = State::Decode;
    bool capture_pending                          = false;
    std::optional<Budget> budget;
    std::optional<SequenceHandle> sequence;
    Output output;
};

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

template <class Function>
bool throws_logic(Function&& function) {
    try {
        function();
    } catch (const std::logic_error&) { return true; }
    return false;
}

} // namespace

int main() {
    using ninfer::runtime::ActiveAdmissionSnapshot;
    using ninfer::runtime::BackfillClass;
    using ninfer::runtime::ProgramResourceRevision;
    using Scheduler     = ninfer::runtime::Scheduler<SchedulerRequest>;
    const auto revision = [](std::uint64_t value) {
        return ProgramResourceRevision{.value = value};
    };

    int failures = 0;
    const std::array<ActiveAdmissionSnapshot, 2> incumbents{
        ActiveAdmissionSnapshot{.request_id = 1},
        ActiveAdmissionSnapshot{.request_id = 2},
    };

    auto protection = ninfer::runtime::make_admission_protection(7, 10, revision(31), incumbents);
    failures +=
        check(protection.donor_count == 2 && protection.donor_ids[0] == 1 &&
                  protection.donor_ids[1] == 2 && protection.resource_revision == revision(31),
              "protection did not freeze every incumbent donor");
    failures += check(ninfer::runtime::protection_has_live_donor(protection, incumbents),
                      "live donor was not recognized");
    failures += check(ninfer::runtime::persistent_backfill_is_authorized(protection, 11, incumbents,
                                                                         revision(31)),
                      "matching Program proof did not authorize persistent backfill");
    failures += check(!ninfer::runtime::persistent_backfill_is_authorized(protection, 11,
                                                                          incumbents, revision(30)),
                      "stale Program proof authorized persistent backfill");

    const std::array<ActiveAdmissionSnapshot, 3> with_borrower{
        incumbents[0],
        incumbents[1],
        ActiveAdmissionSnapshot{
            .request_id     = 11,
            .backfill_epoch = 7,
            .backfill_class = BackfillClass::Persistent,
        },
    };
    ninfer::runtime::rebind_admission_protection(protection, with_borrower, revision(32));
    failures += check(protection.donor_count == 2 && protection.resource_revision == revision(32) &&
                          ninfer::runtime::persistent_backfill_is_authorized(
                              protection, 12, with_borrower, revision(32)),
                      "revision rebind changed the frozen donor partition");

    const std::array<ActiveAdmissionSnapshot, 1> borrower_only{with_borrower[2]};
    ninfer::runtime::rebind_admission_protection(protection, borrower_only, revision(33));
    failures += check(!ninfer::runtime::protection_has_live_donor(protection, borrower_only) &&
                          !ninfer::runtime::persistent_backfill_is_authorized(
                              protection, 12, borrower_only, revision(33)),
                      "backfill remained open after every frozen donor completed");

    const std::array<ActiveAdmissionSnapshot, 1> unknown_active{
        ActiveAdmissionSnapshot{.request_id = 99},
    };
    failures += check(throws_logic([&] {
                          ninfer::runtime::rebind_admission_protection(protection, unknown_active,
                                                                       revision(34));
                      }),
                      "unclassified post-protection active request was accepted as a donor");

    Scheduler scheduler;
    scheduler.observe_fifo_head(10);
    failures += check(scheduler.protect_blocked_head(10, incumbents, revision(40)),
                      "blocked FIFO head did not open a donor epoch");
    auto stale = scheduler.qualify_backfill(11, 50, incumbents, revision(40));
    failures += check(stale && stale->backfill_class() == BackfillClass::Persistent &&
                          scheduler.validate_grant(*stale),
                      "Program-proved borrower did not receive a persistent grant");
    if (!stale) { return 1; }
    const std::uint64_t epoch = stale->protection_epoch();
    failures += check(scheduler.protect_blocked_head(10, incumbents, revision(41)) &&
                          !scheduler.validate_grant(*stale),
                      "resource revision did not invalidate an uncommitted grant");

    auto first = scheduler.qualify_backfill(11, 50, incumbents, revision(41));
    failures += check(first && first->protection_epoch() == epoch &&
                          first->resource_revision() == revision(41),
                      "revalidated borrower changed the logical protection epoch");
    if (!first) { return 1; }
    scheduler.commit_admission(std::move(*first));

    const std::array<ActiveAdmissionSnapshot, 3> active_after_first{
        incumbents[0],
        incumbents[1],
        ActiveAdmissionSnapshot{
            .request_id     = 11,
            .backfill_epoch = epoch,
            .backfill_class = BackfillClass::Persistent,
        },
    };
    failures += check(scheduler.protect_blocked_head(10, active_after_first, revision(42)),
                      "existing persistent borrower prevented revision revalidation");
    auto second = scheduler.qualify_backfill(12, 1, active_after_first, revision(42));
    failures += check(second && scheduler.validate_grant(*second),
                      "second Program-proved borrower was not cumulatively admitted");

    scheduler.on_waiting_removed(10);
    scheduler.observe_fifo_head(14);
    auto head_grant = scheduler.grant_head(14, 1);
    failures += check(scheduler.validate_grant(head_grant),
                      "new FIFO head inherited stale protection state");
    scheduler.commit_admission(std::move(head_grant));

    using ExecutionAction = Scheduler::ExecutionAction;
    failures += check(scheduler.should_attempt_admission(true, true, false, false, false) &&
                          !scheduler.should_attempt_admission(false, true, true, true, false) &&
                          !scheduler.should_attempt_admission(true, false, true, true, false) &&
                          !scheduler.should_attempt_admission(true, true, true, false, false) &&
                          scheduler.should_attempt_admission(true, true, true, true, false) &&
                          !scheduler.should_attempt_admission(true, true, false, false, true) &&
                          scheduler.choose_execution(true, false, false, 0) == ExecutionAction::Decode,
                      "admission and GPU-unit fairness gates changed");
    // A staged prefill no longer closes admission; the per-candidate prefill gate decides.
    scheduler.add_prefill(0, 200000);
    failures +=
        check(scheduler.should_attempt_admission(true, true, true, true, false) &&
                  !scheduler.should_attempt_admission(true, true, true, false, false) &&
                  scheduler.choose_execution(true, true, false, 1) == ExecutionAction::Decode &&
                  scheduler.choose_execution(true, true, true, 0) == ExecutionAction::Prefill,
              "prefill/decode alternation changed");
    // Decode rounds owed per prefill chunk: the lanes keep decoding until the debt is paid, a
    // prompt with no decoding lane never waits, and a prefix with nothing owed still alternates.
    failures += check(scheduler.choose_execution(true, true, true, 3) == ExecutionAction::Decode &&
                          scheduler.choose_execution(true, true, true, 1) == ExecutionAction::Decode &&
                          scheduler.choose_execution(true, true, true, 0) == ExecutionAction::Prefill &&
                          scheduler.choose_execution(false, true, true, 5) == ExecutionAction::Prefill &&
                          scheduler.choose_execution(false, false, true, 5) == ExecutionAction::Wait &&
                          scheduler.choose_execution(true, false, false, 5) == ExecutionAction::Decode,
                      "decode rounds owed to decoding lanes changed");
    {
        using Sched = Scheduler;
        failures += check(Sched::decode_rounds_after_prefill(1, 1024, 1024) == 1 &&
                              Sched::decode_rounds_after_prefill(16, 1024, 1024) == 16 &&
                              Sched::decode_rounds_after_prefill(16, 512, 1024) == 8 &&
                              Sched::decode_rounds_after_prefill(16, 64, 1024) == 1 &&
                              Sched::decode_rounds_after_prefill(16, 1, 1024) == 1 &&
                              Sched::decode_rounds_after_prefill(16, 4096, 1024) == 16 &&
                              Sched::decode_rounds_after_prefill(16, 0, 1024) == 1 &&
                              Sched::decode_rounds_after_prefill(16, 1024, 0) == 1 &&
                              Sched::decode_rounds_after_prefill(1024, 1024, 1024) == 1024,
                          "decode rounds owed after a prefill step changed");
    }
    scheduler.remove_prefill(0);

    {
        // Prefill gate: hot requests always start beside a prefill; a cold one only when no
        // cold prefill is staged, or when it is at least four times shorter than what the staged
        // cold prefill has left and it would be the second.
        using namespace ninfer::runtime;
        Scheduler gate;
        failures += check(Scheduler::is_hot(kHotPrefillTokens) &&
                              !Scheduler::is_hot(kHotPrefillTokens + 1) &&
                              gate.prefill_gate_admits(214000),
                          "an idle prefill gate refused a cold request");
        gate.add_prefill(0, 214000);
        failures += check(gate.prefill_gate_admits(0) && gate.prefill_gate_admits(4096) &&
                              gate.prefill_gate_admits(40000) && gate.prefill_gate_admits(53500) &&
                              !gate.prefill_gate_admits(53501) && !gate.prefill_gate_admits(214000),
                          "prefill gate beside one cold prefill changed");
        gate.on_prefill_step(0, 100000, 0);
        failures += check(!gate.prefill_gate_admits(40000) && gate.prefill_gate_admits(28500),
                          "prefill gate did not follow the remaining cold suffix");
        gate.add_prefill(1, 20000);
        failures += check(!gate.prefill_gate_admits(4097) && gate.prefill_gate_admits(4096) &&
                              gate.prefill_count() == 2,
                          "prefill gate admitted a third cold prefill");
        gate.add_prefill(2, 512);
        failures += check(!gate.prefill_gate_admits(4097) && gate.prefill_gate_admits(1),
                          "a hot prefill changed the cold prefill gate");

        // Step order: the shortest prefill and the oldest alternate, so a hot suffix runs at
        // once and the oldest prompt keeps every other step.
        std::array<bool, ninfer::kMaximumConcurrency> runnable{};
        runnable[0] = runnable[1] = runnable[2] = true;
        failures += check(gate.select_prefill_lane(runnable) == 2U,
                          "the shortest prefill did not run first");
        gate.on_prefill_step(2, 256, 1000);
        failures += check(gate.select_prefill_lane(runnable) == 0U,
                          "the oldest prefill did not get the step after a younger one");
        gate.on_prefill_step(0, 2048, 1000);
        failures += check(gate.select_prefill_lane(runnable) == 2U,
                          "the shortest prefill did not resume after the oldest ran");
        gate.on_prefill_step(2, 256, 1000);
        gate.remove_prefill(2);
        failures += check(gate.select_prefill_lane(runnable) == 0U, "oldest prefill lost its turn");
        gate.on_prefill_step(0, 2048, 1000);
        failures += check(gate.select_prefill_lane(runnable) == 1U,
                          "second cold prefill did not alternate with the oldest");
        // A lane whose capture is pending is not runnable; the others keep going.
        runnable[1] = false;
        failures += check(gate.select_prefill_lane(runnable) == 0U,
                          "a non-runnable prefill blocked the runnable one");
        runnable[0] = false;
        failures += check(!gate.select_prefill_lane(runnable).has_value(),
                          "a prefill step was selected with no runnable lane");
        // An admitted lane that still reads its fork source steps before any started prefill: a
        // capture reached by the older prompt cannot be reserved while that Fork is open.
        Scheduler forked;
        forked.add_prefill(0, 214000);
        forked.on_prefill_step(0, 213000, 1000);
        forked.add_prefill(1, 150000);
        forked.add_prefill(2, 180000);
        std::array<bool, ninfer::kMaximumConcurrency> all{};
        all[0] = all[1] = all[2] = true;
        failures += check(forked.select_prefill_lane(all) == 0U,
                          "settled forks changed the prefill step order");
        failures += check(forked.select_prefill_lane(all, true) == 1U,
                          "a started prefill ran ahead of an open state fork");
        forked.on_prefill_step(1, 1024, 1000);
        failures += check(forked.select_prefill_lane(all, true) == 2U,
                          "the second open state fork did not step next");
        forked.on_prefill_step(2, 0, 0);
        failures += check(forked.select_prefill_lane(all, true) == 0U,
                          "an open fork with every prefill started blocked the staged prefills");
        all[1] = all[2] = false;
        failures += check(forked.select_prefill_lane(all, true) == 0U,
                          "a non-runnable unstarted prefill blocked the runnable one");
        // No starvation: with a hot prefill always staged, the oldest still runs every other
        // step until it completes.
        Scheduler fair;
        fair.add_prefill(0, 8 * 2048);
        std::array<bool, ninfer::kMaximumConcurrency> both{};
        both[0] = both[1] = true;
        std::uint32_t oldest_steps = 0;
        std::uint32_t total_steps  = 0;
        fair.add_prefill(1, 4096);
        while (fair.is_prefill_lane(0) && total_steps < 64) {
            const auto lane = fair.select_prefill_lane(both);
            if (!lane) { break; }
            ++total_steps;
            fair.on_prefill_step(*lane, 2048, 1000);
            if (*lane == 0) { ++oldest_steps; }
            if (fair.prefill_owner(*lane).remaining_tokens == 0) {
                fair.remove_prefill(*lane);
                if (*lane == 1) { fair.add_prefill(1, 4096); }
            }
        }
        failures += check(!fair.is_prefill_lane(0) && oldest_steps == 8 && total_steps <= 17,
                          "a stream of hot prefills starved the oldest prefill");
        failures += check(throws_logic([&] { fair.add_prefill(1, 1); }) &&
                              throws_logic([&] { fair.remove_prefill(5); }) &&
                              throws_logic([&] { fair.on_prefill_step(5, 1, 1); }),
                          "invalid prefill ownership transitions were accepted");
    }

    {
        // Time-based sharing and step sizing.
        using Sched = Scheduler;
        failures += check(Sched::decode_time_after_prefill(600, 0) == 0 &&
                              Sched::decode_time_after_prefill(600, 50) == 600 &&
                              Sched::decode_time_after_prefill(600, 25) == 200 &&
                              Sched::decode_time_after_prefill(630'000'000ULL, 33) ==
                                  310'298'507ULL &&
                              Sched::decode_time_after_prefill(100, 99) == 900,
                          "decode time owed after a prefill step changed");
        Sched sized;
        sized.add_prefill(3, 214000);
        const std::uint64_t target = 200'000'000ULL;
        failures += check(sized.prefill_step_limit(3, false, 2048, target) == 0 &&
                              sized.prefill_step_limit(3, true, 2048, 0) == 0 &&
                              sized.prefill_step_limit(3, true, 2048, target) == 1024 &&
                              sized.prefill_step_limit(3, true, 1024, target) == 0,
                          "first shared prefill step changed");
        sized.on_prefill_step(3, 2048, 630'000'000ULL); // 256K-deep chunk: 3250 tok/s
        failures += check(sized.prefill_step_limit(3, true, 2048, target) == 640,
                          "prefill step did not follow the measured step time");
        sized.on_prefill_step(3, 2048, 4'200'000'000ULL); // 1M-deep chunk
        failures += check(sized.prefill_step_limit(3, true, 2048, target) == 256,
                          "prefill step went below its minimum");
        sized.on_prefill_step(3, 1024, 100'000'000ULL); // fast: a full chunk fits the target
        failures += check(sized.prefill_step_limit(3, true, 2048, target) == 0 &&
                              sized.prefill_step_limit(3, false, 2048, target) == 0,
                          "a fast prefill was not given a full chunk");
        failures += check(throws_logic([&] { (void)sized.prefill_step_limit(4, true, 2048, 1); }),
                          "step limit was computed for a lane without prefill");
    }

    {
        // Head bypass: a later request may pass the head a bounded number of times; the head
        // keeps its place, and a donor epoch opened for it is dropped.
        using ninfer::runtime::kMaximumHeadBypasses;
        Scheduler bypass;
        failures += check(!bypass.head_bypass_available() &&
                              throws_logic([&] { (void)bypass.grant_bypass(31, 1); }),
                          "bypass was available with no FIFO head");
        bypass.observe_fifo_head(30);
        failures += check(throws_logic([&] { (void)bypass.grant_bypass(30, 1); }) &&
                              throws_logic([&] { (void)bypass.grant_bypass(31, 0); }),
                          "invalid bypass grants were issued");
        failures += check(bypass.protect_blocked_head(30, incumbents, revision(50)) &&
                              bypass.protection_epoch().has_value(),
                          "blocked head did not open a donor epoch");
        for (std::uint32_t pass = 0; pass < kMaximumHeadBypasses; ++pass) {
            auto grant = bypass.grant_bypass(31 + pass, 5);
            failures += check(grant.kind() == Scheduler::GrantKind::Bypass &&
                                  bypass.validate_grant(grant),
                              "bypass grant was not valid for the observed head");
            bypass.commit_admission(std::move(grant));
            failures += check(bypass.head_bypass_count() == pass + 1 &&
                                  !bypass.protection_epoch().has_value(),
                              "bypass did not count against the head or kept a stale epoch");
        }
        failures += check(!bypass.head_bypass_available() &&
                              throws_logic([&] { (void)bypass.grant_bypass(99, 1); }),
                          "the head was passed beyond its bypass budget");
        auto head = bypass.grant_head(30, 1);
        failures += check(head.kind() == Scheduler::GrantKind::Head && bypass.validate_grant(head),
                          "a bypassed head could not be admitted");
        bypass.commit_admission(std::move(head));
        bypass.observe_fifo_head(40);
        failures += check(bypass.head_bypass_available() && bypass.head_bypass_count() == 0,
                          "a new head inherited the previous head's bypass count");
        auto stale_bypass = bypass.grant_bypass(41, 1);
        bypass.observe_fifo_head(42);
        failures += check(!bypass.validate_grant(stale_bypass) &&
                              throws_logic([&] { bypass.commit_admission(std::move(stale_bypass)); }),
                          "a bypass grant survived a FIFO head change");
    }

    std::array<std::shared_ptr<SchedulerRequest>, ninfer::kMaximumConcurrency> slots{};
    slots[0]                      = std::make_shared<SchedulerRequest>();
    slots[0]->id                  = 21;
    slots[0]->budget              = SchedulerRequest::Budget{.tokens = 11};
    slots[0]->sequence            = 23;
    slots[0]->output.model_tokens = 3;
    const auto model_membership   = scheduler.build_round_membership(slots, 1);
    failures += check(model_membership.size == 1 &&
                          model_membership.budgets[0].generated_tokens_remaining == 3,
                      "model-token licensing changed");

    const auto active_set = scheduler.active_admission_set(slots, 1);
    failures += check(active_set.size == 1 && active_set.requests[0].request_id == 21,
                      "active logical admission snapshot lost request identity");

    slots[0]->state          = SchedulerRequest::State::Control;
    slots[0]->output.control = {7, 8, 9};
    const auto control       = scheduler.build_control_membership(slots, 1);
    failures += check(control.size == 1 && control.row_stride == 3 &&
                          control.tokens == slots[0]->output.control && control.sequences[0] == 23,
                      "ControlReady membership changed the exact control span");

    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
