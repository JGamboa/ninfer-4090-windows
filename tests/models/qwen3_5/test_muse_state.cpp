// StateImage of a model without Linear Attention but with Muse sliding-window rings: zero linear
// layers must be legal, the rings must be part of zero/copy/host-transfer exactly like any other
// slot component (this is how sliding-window state joins checkpoints and prefix reuse).
#include "core/device.h"
#include "models/qwen3_5/muse_geometry.h"
#include "models/qwen3_5/state/state_image.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <iostream>
#include <string_view>
#include <vector>

namespace {

namespace q36 = ninfer::models::qwen3_5;

int failures = 0;

void expect(bool condition, std::string_view message) {
    if (condition) { return; }
    ++failures;
    std::cerr << "FAIL: " << message << '\n';
}

constexpr std::int32_t kSlots = 3;

q36::StateImageSpec spec() {
    return {.linear  = {.layers = 0, .slot_count = kSlots},
            .hidden  = 8,
            .sliding = q36::SlidingRingStateSpec{
                .layers = 3, .capacity = 128, .kv_heads = 2, .head_dim = 16}};
}

std::vector<unsigned char> download(const ninfer::Tensor& t) {
    std::vector<unsigned char> out(t.bytes());
    CUDA_CHECK(cudaMemcpy(out.data(), t.data, out.size(), cudaMemcpyDeviceToHost));
    return out;
}

void fill(const ninfer::Tensor& t, unsigned char value) {
    CUDA_CHECK(cudaMemset(t.data, value, t.bytes()));
}

bool all_equal(const ninfer::Tensor& t, unsigned char value) {
    for (unsigned char b : download(t)) {
        if (b != value) { return false; }
    }
    return true;
}

} // namespace

int main() {
    // Layout facts need no device.
    {
        ninfer::LayoutBuilder builder;
        const auto layout = q36::plan_state_image_device_pool(builder, spec());
        const std::uint64_t ring_layer = 16ULL * 128 * 2 * 2; // BF16 [16,128,2]
        expect(layout.host.sliding_layer_bytes == ring_layer, "host ring layer bytes");
        const auto work = q36::state_image_transfer_work(layout.host);
        expect(work.payload_bytes == layout.host.continuation_hidden.bytes + 2 * 3 * ring_layer,
               "transfer payload is hidden + K/V of every ring layer");
        expect(work.copy_operations == 1 + 2 * 3, "transfer copy count");
        expect(layout.host.linear_conv.bytes == 0 && layout.host.linear_recurrent.bytes == 0,
               "no Linear Attention payload");
        expect(layout.sliding && layout.sliding->v[0].dtype == ninfer::DType::BF16,
               "Muse ring V is BF16");
        bool rejected = false;
        try {
            auto bad              = spec();
            bad.sliding->capacity = 0;
            ninfer::LayoutBuilder b2;
            (void)q36::plan_state_image_device_pool(b2, bad);
        } catch (const std::invalid_argument&) { rejected = true; }
        expect(rejected, "zero ring capacity rejected");
    }

    // Ring capacity arithmetic: R >= window + T - 1, rounded to the 128-position padding.
    expect(q36::muse_ring_capacity(2048, 1) == 2048 && q36::muse_ring_capacity(2048, 2) == 2176 &&
               q36::muse_ring_capacity(2048, 512) == 2560 &&
               q36::muse_ring_capacity(2048, 2048) == 4096,
           "muse_ring_capacity");

    int count = 0;
    const cudaError_t count_err = cudaGetDeviceCount(&count);
    if (count_err != cudaSuccess || count == 0) {
        std::cout << "SKIP device part: no usable CUDA device\n";
        return failures == 0 ? 77 : 1;
    }
    try {
        ninfer::DeviceContext device(0);
        ninfer::LayoutBuilder builder;
        const auto layout = q36::plan_state_image_device_pool(builder, spec());
        ninfer::DeviceArena arena(builder.finish(256));
        q36::StateImageDevicePool pool({arena.base(), arena.capacity()}, layout);
        expect(pool.slot_count() == kSlots && pool.linear().layer_count() == 0,
               "zero-layer linear pool keeps the slot count");
        expect(pool.sliding() && pool.sliding()->layer_count() == 3 &&
                   pool.sliding()->lane_capacity() == kSlots,
               "sliding ring geometry");
        const auto view = pool.slot_view(1);
        expect(view.linear.layers == 0 && view.sliding && view.sliding->layers == 3,
               "slot view exposes the rings only");

        pool.zero_all(device.stream);
        device.synchronize();
        const auto ring = [&](std::int32_t slot, std::uint32_t layer, bool k) {
            const auto v = pool.sliding()->layer_view(layer);
            return (k ? v.k : v.v).slice(3, slot, 1);
        };
        for (std::uint32_t layer = 0; layer < 3; ++layer) {
            fill(ring(0, layer, true), static_cast<unsigned char>(0x10 + layer));
            fill(ring(0, layer, false), static_cast<unsigned char>(0x20 + layer));
            fill(ring(2, layer, true), 0x77);
        }
        pool.copy_slot(0, 1, device.stream);
        device.synchronize();
        for (std::uint32_t layer = 0; layer < 3; ++layer) {
            expect(all_equal(ring(1, layer, true), static_cast<unsigned char>(0x10 + layer)) &&
                       all_equal(ring(1, layer, false), static_cast<unsigned char>(0x20 + layer)),
                   "copy_slot moves the ring of every layer");
            expect(all_equal(ring(2, layer, true), 0x77), "copy_slot leaves other slots alone");
        }
        q36::HostStatePool host(layout.host, 1);
        const auto handle = host.allocate();
        pool.copy_to_host(0, host.writable_view(*handle), device.stream);
        device.synchronize();
        pool.zero_slot(2, device.stream);
        pool.copy_from_host(host.view(*handle), 2, device.stream);
        device.synchronize();
        for (std::uint32_t layer = 0; layer < 3; ++layer) {
            expect(all_equal(ring(2, layer, true), static_cast<unsigned char>(0x10 + layer)) &&
                       all_equal(ring(2, layer, false), static_cast<unsigned char>(0x20 + layer)),
                   "host round trip restores the ring");
        }
        pool.zero_slot(0, device.stream);
        device.synchronize();
        expect(all_equal(ring(0, 1, true), 0) && all_equal(ring(1, 1, true), 0x11),
               "zero_slot clears only its slot");
    } catch (const std::exception& error) {
        std::cerr << "exception: " << error.what() << '\n';
        return 1;
    }
    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
