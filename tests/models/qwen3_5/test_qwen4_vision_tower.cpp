// Qwen4 Vision tower on the real model shapes: runs VisionContext::encode on a BF16 patch matrix
// (written by tools/qwen4_ref/vision_reference.py) and writes the merged-token features as raw
// BF16, which `vision_reference.py compare` checks against the FP32 transformers oracle.
//
//   ninfer_qwen4_vision_tower_test --artifact A.ninfer --patches P.bf16 --grid T H W --out OUT.bf16
//
// Skips (77) without NINFER_TEST_ARTIFACT or --artifact, or without a CUDA device.
#include "core/arena.h"
#include "core/device.h"
#include "models/qwen3_5/execution/parameters.h"
#include "models/qwen3_5/execution/vision.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"
#include "models/qwen3_5/load.h"
#include "models/qwen3_5/program/vision_control.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::vector<std::uint16_t> read_u16(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) { throw std::runtime_error("cannot open " + path); }
    std::vector<char> bytes((std::istreambuf_iterator<char>(file)),
                            std::istreambuf_iterator<char>());
    if (bytes.size() % 2 != 0) { throw std::runtime_error(path + ": odd byte count"); }
    std::vector<std::uint16_t> out(bytes.size() / 2);
    std::memcpy(out.data(), bytes.data(), bytes.size());
    return out;
}

} // namespace

int main(int argc, char** argv) {
    namespace qwen = ninfer::models::qwen3_5;
    std::string artifact, patches_path, out_path;
    std::int32_t grid[3] = {0, 0, 0};
    if (const char* env = std::getenv("NINFER_TEST_ARTIFACT")) { artifact = env; }
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto next       = [&]() -> std::string {
            if (++i >= argc) { throw std::invalid_argument(arg + " needs a value"); }
            return argv[i];
        };
        if (arg == "--artifact") {
            artifact = next();
        } else if (arg == "--patches") {
            patches_path = next();
        } else if (arg == "--out") {
            out_path = next();
        } else if (arg == "--grid") {
            for (auto& value : grid) { value = std::stoi(next()); }
        } else {
            std::cerr << "unknown argument " << arg << '\n';
            return 2;
        }
    }
    if (artifact.empty() || patches_path.empty() || out_path.empty() || grid[0] <= 0) {
        return 77;
    }
    try {
        int devices       = 0;
        const auto status = cudaGetDeviceCount(&devices);
        if (status != cudaSuccess || devices == 0) { return 77; }

        ninfer::DeviceContext device;
        ninfer::models::LoadOptions selected;
        selected.vision  = true;
        auto model       = qwen::load_model(artifact, selected, device);
        const qwen::execution::Parameters parameters(*model);
        const auto& config = *model->config().vision;

        const std::size_t patch_count =
            static_cast<std::size_t>(grid[0]) * grid[1] * grid[2];
        const std::size_t merged = patch_count / 4;
        const auto patches       = read_u16(patches_path);
        if (patches.size() != patch_count * config.patch_width()) {
            throw std::runtime_error("patch file does not match the grid");
        }

        qwen::PreparedPromptData prompt;
        prompt.token_ids.assign(merged, 0);
        prompt.token_types.assign(merged, static_cast<std::uint8_t>(qwen::PromptModality::Image));
        qwen::VisionItem item;
        item.modality    = qwen::PromptModality::Image;
        item.grid        = {grid[0], grid[1], grid[2]};
        item.patch_begin = 0;
        item.patch_count = patch_count;
        item.token_spans = {{0, merged}};
        prompt.vision_items.push_back(item);
        prompt.prepare.raw_patches   = patch_count;
        prompt.prepare.vision_tokens = merged;

        const auto plan    = qwen::plan_vision_control(prompt, config);
        const auto control = qwen::build_vision_control(prompt, plan, 0);
        const auto workspace_plan = qwen::execution::VisionContext::plan_workspace(
            config, *parameters.vision, static_cast<std::uint32_t>(merged), 1);
        ninfer::DeviceBuffer backing(workspace_plan.capacity_bytes);
        ninfer::DeviceSpan span{backing.p, workspace_plan.capacity_bytes};
        ninfer::Tensor output = qwen::execution::VisionContext::bind_output(span, workspace_plan, merged);

        const qwen::execution::VisionContext context(device, parameters);
        const qwen::execution::VisionItemView view{patches, &control.items.front()};
        context.encode(view, output, span, workspace_plan);
        device.synchronize();

        std::vector<std::uint16_t> host(output.bytes() / 2);
        CUDA_CHECK(cudaMemcpy(host.data(), output.data, output.bytes(), cudaMemcpyDeviceToHost));
        std::ofstream out(out_path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(host.data()),
                  static_cast<std::streamsize>(host.size() * 2));
        std::cout << "wrote " << merged << " merged tokens x " << output.ne[0] << " to " << out_path
                  << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
