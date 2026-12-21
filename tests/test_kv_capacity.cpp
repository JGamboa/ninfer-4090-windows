#include "runtime/engine/kv_capacity.h"

#include <iostream>
#include <stdexcept>

namespace {

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

} // namespace

int main() {
    int failures = 0;
    const ninfer::runtime::SequenceCapacityCurve curve{
        .main_page_tokens                     = 64,
        .minimum_main_page_groups             = 2,
        .maximum_main_page_groups             = 6,
        .minimum_device_reservation_bytes     = 1000,
        .bytes_per_additional_main_page_group = 128,
    };

    const auto automatic =
        ninfer::runtime::resolve_kv_capacity(ninfer::KvCapacityPolicy::automatic(50), curve, 1360);
    failures +=
        check(automatic.main_page_groups == 4 && automatic.resolved_tokens == 256 &&
                  automatic.runtime_reservation_bytes == 1256 &&
                  automatic.automatic_headroom_bytes == 50 && automatic.planned_slack_bytes == 104,
              "automatic KV capacity did not select the largest fitting page count");

    const auto capped =
        ninfer::runtime::resolve_kv_capacity(ninfer::KvCapacityPolicy::automatic(50), curve, 10000);
    failures += check(capped.main_page_groups == 6 && capped.resolved_tokens == 384,
                      "automatic KV capacity exceeded or missed the target maximum");

    const auto explicit_capacity = ninfer::runtime::resolve_kv_capacity(
        ninfer::KvCapacityPolicy::explicit_capacity(129), curve, 1200);
    failures +=
        check(explicit_capacity.main_page_groups == 3 && explicit_capacity.resolved_tokens == 192 &&
                  explicit_capacity.runtime_reservation_bytes == 1128,
              "explicit KV capacity did not use page-aligned token semantics");

    // The headroom limits growth only; the minimum capacity needs no headroom.
    const auto minimum_without_headroom =
        ninfer::runtime::resolve_kv_capacity(ninfer::KvCapacityPolicy::automatic(50), curve, 1049);
    failures += check(minimum_without_headroom.main_page_groups == 2 &&
                          minimum_without_headroom.runtime_reservation_bytes == 1000 &&
                          minimum_without_headroom.planned_slack_bytes == 49,
                      "automatic KV capacity must keep the minimum when headroom does not fit");

    const auto headroom_limits_growth =
        ninfer::runtime::resolve_kv_capacity(ninfer::KvCapacityPolicy::automatic(50), curve, 1177);
    failures += check(headroom_limits_growth.main_page_groups == 2,
                      "automatic KV capacity grew into the headroom");
    const auto first_growth_step =
        ninfer::runtime::resolve_kv_capacity(ninfer::KvCapacityPolicy::automatic(50), curve, 1178);
    failures += check(first_growth_step.main_page_groups == 3,
                      "automatic KV capacity missed a growth step that leaves the headroom");

    bool insufficient_rejected = false;
    try {
        (void)ninfer::runtime::resolve_kv_capacity(ninfer::KvCapacityPolicy::automatic(50), curve,
                                                   999);
    } catch (const std::invalid_argument&) { insufficient_rejected = true; }
    failures += check(insufficient_rejected,
                      "automatic KV capacity accepted less than the minimum reservation");

    // A costlier plan of the same capacity axis (a wider prefill unit: +100 bytes everywhere) is
    // taken only when it reaches the base capacity out of slack.
    {
        using ninfer::KvCapacityPolicy;
        using ninfer::runtime::resolve_kv_capacity;
        using ninfer::runtime::resolve_without_capacity_loss;
        ninfer::runtime::SequenceCapacityCurve wide = curve;
        wide.minimum_device_reservation_bytes       = 1100;
        const auto policy = KvCapacityPolicy::automatic(50);
        // Base reaches the maximum (6 pages, 1512 bytes); wide needs 1612 + 50 headroom.
        const auto roomy = resolve_kv_capacity(policy, curve, 1662);
        const auto taken = resolve_without_capacity_loss(policy, roomy, wide, 1662);
        failures += check(roomy.main_page_groups == 6 && taken && taken->main_page_groups == 6 &&
                              taken->runtime_reservation_bytes == 1612,
                          "costlier plan was not taken although it keeps capacity and headroom");
        const auto tight = resolve_kv_capacity(policy, curve, 1661);
        failures += check(tight.main_page_groups == 6 &&
                              !resolve_without_capacity_loss(policy, tight, wide, 1661),
                          "costlier plan was taken out of the automatic headroom");
        // Base grows to 4 pages; the wide plan would reach only 3.
        const auto shared = resolve_kv_capacity(policy, curve, 1360);
        failures += check(shared.main_page_groups == 4 &&
                              !resolve_without_capacity_loss(policy, shared, wide, 1360),
                          "costlier plan was taken at the price of KV capacity");
        // Base fits only its minimum; the wide plan does not fit at all and must not throw.
        const auto minimal = resolve_kv_capacity(policy, curve, 1049);
        failures += check(!resolve_without_capacity_loss(policy, minimal, wide, 1049),
                          "costlier plan was taken although it does not fit");
        // Explicit capacity: same pages, taken exactly when the reservation fits.
        const auto fixed_policy = KvCapacityPolicy::explicit_capacity(192);
        const auto fixed        = resolve_kv_capacity(fixed_policy, curve, 1228);
        const auto fixed_wide   = resolve_without_capacity_loss(fixed_policy, fixed, wide, 1228);
        failures += check(fixed.main_page_groups == 3 && fixed_wide &&
                              fixed_wide->main_page_groups == 3 &&
                              fixed_wide->runtime_reservation_bytes == 1228,
                          "explicit capacity did not take a fitting costlier plan");
        failures += check(!resolve_without_capacity_loss(fixed_policy, fixed, wide, 1227),
                          "explicit capacity took a costlier plan that does not fit");
    }

    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
