// ninfer::ops - zero_fill wrapper: validates the public contract and dispatches to the launcher.
// Host-compiled.
#include "ninfer/ops/zero_fill.h"

#include "ops/launcher/zero_fill.h"

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {

void zero_fill(void* data, std::size_t bytes, cudaStream_t stream) {
    if (bytes == 0) { return; }
    if (data == nullptr || bytes % 4 != 0 || reinterpret_cast<std::uintptr_t>(data) % 16 != 0) {
        throw std::invalid_argument(
            "zero_fill: null data, data not 16-byte aligned or bytes not a multiple of 4");
    }
    detail::zero_fill_launch(data, bytes, stream);
}

} // namespace ninfer::ops
