#pragma once

#include "runtime/contract/resources.h"

#include <cstddef>
#include <optional>

namespace ninfer::runtime {

[[nodiscard]] KvCapacityResolution resolve_kv_capacity(const KvCapacityPolicy& policy,
                                                       const SequenceCapacityCurve& curve,
                                                       std::size_t available_runtime_bytes);

// A target may offer a second startup plan that costs more Device memory at every capacity (a
// wider prefill unit). This resolves `costlier` under the same policy and returns it only when
// its memory comes out of slack: it reaches at least the Main KV capacity of `base`, and under
// an automatic policy it also leaves the sizing headroom. Otherwise (including a plan that does
// not fit at all) it returns nullopt and the caller keeps the base plan.
[[nodiscard]] std::optional<KvCapacityResolution>
resolve_without_capacity_loss(const KvCapacityPolicy& policy, const KvCapacityResolution& base,
                              const SequenceCapacityCurve& costlier,
                              std::size_t available_runtime_bytes);

} // namespace ninfer::runtime
