// Qwen4 PLE convolution window as a StateImage component: layout, transfer accounting, slot
// isolation, zero/copy and host roundtrip, and rejection of mismatched host images.
#include "core/device.h"
#include "models/qwen3_5/state/qwen4_state.h"
#include "models/qwen3_5/state/state_image.h"
#include "ninfer/ops/ple.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace q36 = ninfer::models::qwen3_5;

int failures = 0;

void expect(bool condition, std::string_view message) {
    if (condition) { return; }
    ++failures;
    std::cerr << "FAIL: " << message << '\n';
}

bool cuda_unavailable(cudaError_t error) {
    return error == cudaErrorNoDevice || error == cudaErrorInsufficientDriver;
}

// Qwen4 geometry in miniature: S*H = 24 channels, the real 9-column window, two PLE layers so the
// per-layer addressing is exercised (the model has one).
constexpr std::int32_t kChannels = 24;
constexpr std::int32_t kSlots    = 4;

q36::StateImageSpec make_spec(bool ple) {
    q36::StateImageSpec spec{
        .linear =
            {
                .layers         = 2,
                .conv_channels  = 5,
                .conv_width     = 3,
                .value_heads    = 2,
                .value_head_dim = 4,
                .key_head_dim   = 3,
                .slot_count     = kSlots,
                .conv_dtype     = ninfer::DType::BF16,
            },
        .hidden = 96, // carried streams, S*H
    };
    if (ple) {
        spec.ple = q36::PleStateSpec{
            .layers = 2, .channels = kChannels, .window = ninfer::ops::kPleConvState};
    }
    return spec;
}

struct PlannedPool {
    q36::StateImageDeviceLayout layout;
    std::size_t bytes = 0;
};

PlannedPool plan_pool(bool ple) {
    ninfer::LayoutBuilder builder;
    q36::StateImageDeviceLayout layout =
        q36::plan_state_image_device_pool(builder, make_spec(ple));
    return {.layout = std::move(layout), .bytes = builder.finish(256)};
}

// Distinct per (layer, slot, element) so any misaddressed copy shows up.
std::vector<std::uint16_t> pattern(std::size_t elements, std::uint16_t seed) {
    std::vector<std::uint16_t> out(elements);
    for (std::size_t i = 0; i < elements; ++i) {
        out[i] = static_cast<std::uint16_t>(seed * 257U + i * 31U + 7U);
    }
    return out;
}

void upload(const ninfer::Tensor& tensor, const std::vector<std::uint16_t>& host) {
    if (host.size() * sizeof(std::uint16_t) != tensor.bytes()) {
        ++failures;
        std::cerr << "FAIL: test pattern size mismatch\n";
        return;
    }
    CUDA_CHECK(cudaMemcpy(tensor.data, host.data(), tensor.bytes(), cudaMemcpyHostToDevice));
}

void expect_tensor(const ninfer::Tensor& tensor, const std::vector<std::uint16_t>& expected,
                   std::string_view label) {
    std::vector<std::uint16_t> host(tensor.bytes() / sizeof(std::uint16_t));
    CUDA_CHECK(cudaMemcpy(host.data(), tensor.data, tensor.bytes(), cudaMemcpyDeviceToHost));
    if (host != expected) {
        ++failures;
        std::cerr << "FAIL: " << label << " differs\n";
    }
}

std::size_t ple_slot_elements() {
    return static_cast<std::size_t>(kChannels) * ninfer::ops::kPleConvState;
}

std::uint16_t seed_of(std::uint32_t layer, std::int32_t slot) {
    return static_cast<std::uint16_t>(1 + layer * 16 + slot);
}

void fill_ple(q36::StateImageDevicePool& pool, std::int32_t slot) {
    for (std::uint32_t layer = 0; layer < pool.ple_layers(); ++layer) {
        upload(pool.ple_conv_slot(layer, slot), pattern(ple_slot_elements(), seed_of(layer, slot)));
    }
}

void expect_ple(q36::StateImageDevicePool& pool, std::int32_t slot, std::int32_t pattern_slot,
                std::string_view label) {
    for (std::uint32_t layer = 0; layer < pool.ple_layers(); ++layer) {
        expect_tensor(pool.ple_conv_slot(layer, slot),
                      pattern(ple_slot_elements(), seed_of(layer, pattern_slot)), label);
    }
}

void expect_ple_zero(q36::StateImageDevicePool& pool, std::int32_t slot, std::string_view label) {
    for (std::uint32_t layer = 0; layer < pool.ple_layers(); ++layer) {
        expect_tensor(pool.ple_conv_slot(layer, slot),
                      std::vector<std::uint16_t>(ple_slot_elements(), 0), label);
    }
}

void test_layout() {
    const PlannedPool without = plan_pool(false);
    const PlannedPool with    = plan_pool(true);
    expect(!without.layout.ple_conv && !without.layout.host.ple_conv,
           "a model without PLE plans no PLE region");
    expect(with.layout.ple_conv && with.layout.host.ple_conv, "PLE regions are planned");

    const std::size_t layer_bytes = ple_slot_elements() * sizeof(std::uint16_t);
    expect(with.layout.host.ple_conv_layer_bytes == layer_bytes,
           "host PLE layer bytes are one [C,9] BF16 window");
    expect(with.layout.host.ple_conv->bytes == 2 * layer_bytes, "host PLE region covers all layers");
    expect(with.layout.ple_conv->region.bytes ==
               layer_bytes * static_cast<std::size_t>(kSlots) * 2,
           "device PLE pool holds every layer and slot");

    const auto base = q36::state_image_transfer_work(without.layout.host);
    const auto work = q36::state_image_transfer_work(with.layout.host);
    expect(work.payload_bytes == base.payload_bytes + with.layout.host.ple_conv->bytes,
           "transfer payload adds the PLE region");
    expect(work.copy_operations == base.copy_operations + 2,
           "transfer work adds one copy per PLE layer");
    expect(with.layout.host.image_bytes > without.layout.host.image_bytes,
           "host image grows by the PLE region");

    // The model-derived spec matches the geometry the real model uses.
    q36::TextConfig config;
    config.hidden_size      = 2048;
    config.hyper_connection = q36::HyperConnectionConfig{.streams = 4, .lowrank = 256};
    config.ple              = q36::PleConfig{.ngram_size = 3,
                                             .heads_per_ngram = 8,
                                             .embed_dim = 2048,
                                             .conv_kernel = 4,
                                             .eos_token_id = 248044,
                                             .layers = {q36::PleLayerConfig{.layer = 1}}};
    const auto spec = q36::qwen4_ple_state_spec(config);
    expect(spec && spec->layers == 1 && spec->channels == 4 * 2048 && spec->window == 9,
           "Qwen4 PLE state is S*H channels by 9 columns per PLE layer");
    ninfer::LayoutBuilder real_builder;
    const auto real = q36::plan_state_image_device_pool(
        real_builder,
        q36::StateImageSpec{.linear = make_spec(false).linear, .hidden = 4 * 2048, .ple = spec});
    expect(real.host.ple_conv_layer_bytes == 8192U * 9U * 2U,
           "Qwen4 PLE window is 8192 channels x 9 columns of BF16 per slot");
    config.ple.reset();
    expect(!q36::qwen4_ple_state_spec(config), "no PLE, no PLE state");
}

void test_device(ninfer::DeviceContext& device) {
    PlannedPool planned = plan_pool(true);
    ninfer::DeviceArena arena(planned.bytes);
    q36::StateImageDevicePool pool({arena.base(), arena.capacity()}, planned.layout);
    expect(pool.ple_layers() == 2, "pool exposes its PLE layers");
    const ninfer::Tensor window = pool.ple_conv_layer(1);
    expect(window.dtype == ninfer::DType::BF16 && window.ne[0] == kChannels &&
               window.ne[1] == ninfer::ops::kPleConvState && window.ne[2] == kSlots,
           "layer pool is BF16 [C,9,slots], the shape the PLE Ops take");
    expect(pool.ple_conv_slot(1, 2).ne[0] == kChannels && pool.ple_conv_slot(1, 2).ne[1] == 9,
           "slot view is [C,9]");

    bool out_of_range = false;
    try {
        (void)pool.ple_conv_slot(2, 0);
    } catch (const std::out_of_range&) { out_of_range = true; }
    expect(out_of_range, "PLE layer out of range is rejected");

    for (std::int32_t slot = 0; slot < kSlots; ++slot) { fill_ple(pool, slot); }
    pool.copy_slot(0, 2, device.stream);
    device.synchronize();
    expect_ple(pool, 2, 0, "copy_slot moves the window with the slot");
    expect_ple(pool, 0, 0, "copy_slot leaves its source");
    expect_ple(pool, 1, 1, "copy_slot leaves other slots");
    expect_ple(pool, 3, 3, "copy_slot leaves other slots");

    pool.zero_slot(1, device.stream);
    device.synchronize();
    expect_ple_zero(pool, 1, "zero_slot clears the window (a new request starts from zero)");
    expect_ple(pool, 0, 0, "zero_slot leaves neighbouring slots");
    expect_ple(pool, 2, 0, "zero_slot leaves neighbouring slots");

    q36::HostStatePool host(planned.layout.host, 1);
    const auto handle = host.allocate();
    expect(handle.has_value(), "host pool allocates");
    pool.copy_to_host(3, host.writable_view(*handle), device.stream);
    device.synchronize();
    pool.zero_slot(3, device.stream);
    pool.copy_from_host(host.view(*handle), 1, device.stream);
    device.synchronize();
    expect_ple(pool, 1, 3, "host roundtrip restores the window into another slot");
    expect_ple_zero(pool, 3, "host roundtrip source was cleared");

    pool.zero_all(device.stream);
    device.synchronize();
    for (std::int32_t slot = 0; slot < kSlots; ++slot) {
        expect_ple_zero(pool, slot, "zero_all clears every window");
    }

    // A host image planned without PLE cannot be exchanged with a pool that has it.
    PlannedPool plain = plan_pool(false);
    q36::HostStatePool plain_host(plain.layout.host, 1);
    const auto plain_handle = plain_host.allocate();
    bool rejected           = false;
    try {
        pool.copy_to_host(0, plain_host.writable_view(*plain_handle), device.stream);
    } catch (const std::invalid_argument&) { rejected = true; }
    expect(rejected, "mismatched host image layout is rejected");
}

} // namespace

int main() {
    try {
        test_layout();
    } catch (const std::exception& error) {
        ++failures;
        std::cerr << "FAIL: layout test threw: " << error.what() << '\n';
    }

    int count                   = 0;
    const cudaError_t count_err = cudaGetDeviceCount(&count);
    if (cuda_unavailable(count_err) || count == 0) {
        std::cout << (failures == 0 ? "SKIP: no usable CUDA device (layout checks passed)\n"
                                    : "no usable CUDA device\n");
        return failures == 0 ? 77 : 1;
    }
    CUDA_CHECK(count_err);
    try {
        ninfer::DeviceContext device(0);
        test_device(device);
    } catch (const std::exception& error) {
        ++failures;
        std::cerr << "FAIL: device test threw: " << error.what() << '\n';
    }
    return failures == 0 ? 0 : 1;
}
