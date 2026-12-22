#pragma once

#include "models/qwen3_5/model.h"
#include "ninfer/types.h"

#include <string>

namespace ninfer::models::qwen3_5 {

// Measurement applicability, independent of checkpoint names, object IDs, payload values and
// device addresses. This key never selects or admits an execution implementation. Block-sparse
// global attention is a different reconstruction cost curve (almost linear in the context, not
// quadratic), so it has its own signature; its block budgets move the cost by less than the
// calibration tolerance and are not part of the key.
[[nodiscard]] std::string prefill_signature(const Model& model,
                                            const GlobalAttentionOptions& global_attention);

} // namespace ninfer::models::qwen3_5
