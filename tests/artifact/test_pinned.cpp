#include "artifact/binder.h"
#include "artifact/fixture.h"
#include "artifact/views.h"
#include "core/device.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <iostream>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::artifact;
using namespace ninfer::test::artifact_fixture;

// "q5" spans the first file and its continuation, so the pinned read crosses a file boundary.
void pinned_placement(DeviceContext& device) {
    Fixture fixture;
    fixture.write(true);
    Reader reader(fixture.entry);
    Binder binder(reader);
    const auto matrix = binder.parameter("matrix", {2, 130}, Residency::Pinned);
    const auto q5     = reader.find("q5");
    auto backing      = materialize(reader, std::move(binder).finish(), device);
    const auto& stats = backing.stats();
    require(stats.pinned_bytes == 528 && stats.device_capacity_bytes == 0 && stats.h2d_bytes == 0 &&
                stats.device_object_count == 0 && !backing.has_device(q5),
            "pinned demand was uploaded to the device or double counted");
    const auto& parent = backing.pinned_parent(q5);
    std::vector<std::byte> bytes(528);
    CUDA_CHECK(cudaMemcpy(bytes.data(), parent.data, bytes.size(), cudaMemcpyDeviceToHost));
    require(std::equal(bytes.begin(), bytes.end(), fixture.payload.begin() + 256),
            "pinned bytes differ from the container payload");
    const auto view = bind_view(matrix, backing);
    require(view.parts.front().parent == &parent && native_weight(view).payload == parent.data,
            "pinned view does not address the pinned parent");
    rejects([&] { (void)backing.device_parent(q5); }, "pinned object also resolved on the device");
    rejects([&] { (void)backing.mapped_parent(q5); }, "pinned object also resolved as mapped");
}

} // namespace

int main() {
    try {
        int count         = 0;
        const auto result = cudaGetDeviceCount(&count);
        if (result == cudaErrorNoDevice || result == cudaErrorInsufficientDriver ||
            (result == cudaSuccess && count == 0)) {
            return 77;
        }
        CUDA_CHECK(result);
        DeviceContext device;
        pinned_placement(device);
        std::cout << "artifact pinned placement checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
