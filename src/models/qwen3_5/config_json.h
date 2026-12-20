#pragma once

#include "artifact/schema.h"
#include "models/qwen3_5/config.h"

namespace ninfer::models::qwen3_5 {

// Parses one text component config object (the member `text` of the artifact). Separate from
// config.h so that only users that already have the JSON include path pay for it.
[[nodiscard]] TextConfig parse_text_config(const artifact::Json& value, bool mtp);

} // namespace ninfer::models::qwen3_5
