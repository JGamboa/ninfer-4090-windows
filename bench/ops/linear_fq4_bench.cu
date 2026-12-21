// Cold-cache public Op benchmark for the fractional-Q4 x INT8 linear (ninfer/ops/linear_fq4.h).
//
// For each projection shape and token extent it times (a) linear_fq4(Int8Activation, ...) alone,
// reporting the weight-plane bytes read per second, and (b) the BF16-input convenience entry
// (quantize + GEMM). The achievable DRAM read bandwidth is measured with a plain streaming read
// kernel over a buffer of the same size as the largest weight, in the same process.
//
//   ninfer_linear_fq4_bench [--t-sweep 1,2,4,8,...] [--repeat N] [--shape N,K] [--in-graph]

#include "ninfer/ops/linear_fq4.h"

#include "core/device.h"
#include "ninfer_bench_common.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace ninfer;

namespace {

constexpr std::size_t kFlushBytes = 256ULL << 20;

__global__ void stream_read_kernel(const uint4* __restrict__ p, std::size_t count,
                                   unsigned* sink) {
    unsigned acc = 0;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    std::size_t i            = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
    for (; i + 3 * stride < count; i += 4 * stride) {
        const uint4 v0 = p[i];
        const uint4 v1 = p[i + stride];
        const uint4 v2 = p[i + 2 * stride];
        const uint4 v3 = p[i + 3 * stride];
        acc ^= v0.x ^ v0.y ^ v0.z ^ v0.w ^ v1.x ^ v1.y ^ v1.z ^ v1.w ^ v2.x ^ v2.y ^ v2.z ^ v2.w ^
               v3.x ^ v3.y ^ v3.z ^ v3.w;
    }
    for (; i < count; i += stride) {
        const uint4 v = p[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x12345678u) { *sink = acc; }
}

double achievable_read_gbs(cudaStream_t stream) {
    const std::size_t bytes = 1ULL << 30;
    DeviceBuffer buf(bytes);
    buf.fill(1);
    DeviceBuffer sink(4);
    DeviceBuffer flush(kFlushBytes);
    const auto t = bench::measure_cold_launch(
        [&](cudaStream_t s) {
            stream_read_kernel<<<128 * 8, 256, 0, s>>>(static_cast<const uint4*>(buf.p),
                                                       bytes / 16, static_cast<unsigned*>(sink.p));
        },
        flush, stream, 3, 15);
    return static_cast<double>(bytes) / (t.median_us * 1e3);
}

// --in-graph: time the launch as an interior node of a CUDA Graph, the way a decode round runs
// it. An event-timed single-kernel graph also measures the start-up of the replay itself (10 to
// 25 us on this card), which hides the kernel on 14..66 MB weights. `launch(stream, r)` is
// captured `reps` times, each on its own copy of the weight planes (together larger than the L2,
// so every copy is read from DRAM), and the replay time is divided by `reps`.
bool g_in_graph = false;

int in_graph_reps(std::size_t weight_bytes) {
    if (!g_in_graph) { return 1; }
    const std::size_t budget = 2ULL << 30;
    return static_cast<int>(std::clamp<std::size_t>(budget / weight_bytes, 2, 16));
}

template <class Launch>
bench::ColdTiming measure(Launch&& launch, int reps, DeviceBuffer& flush, cudaStream_t stream,
                          int repeat) {
    bench::TimedGraph g;
    g.capture(stream, [&](cudaStream_t s) {
        for (int r = 0; r < reps; ++r) { launch(s, r); }
    });
    bench::ColdTiming t = bench::measure_cold_graph(g, flush, stream, 5, repeat);
    t.median_us /= reps;
    t.min_us /= reps;
    t.p95_us /= reps;
    return t;
}

// Same-payload control: plain streaming read of `bytes` bytes, cold L2, CUDA Graph replay.
double control_read_us(DeviceBuffer& buf, std::size_t bytes, int reps, DeviceBuffer& flush,
                       cudaStream_t stream, int repeat) {
    DeviceBuffer sink(4);
    return measure(
               [&](cudaStream_t s, int r) {
                   stream_read_kernel<<<128 * 8, 256, 0, s>>>(
                       static_cast<const uint4*>(buf.p) + static_cast<std::size_t>(r) * (bytes / 16),
                       bytes / 16, static_cast<unsigned*>(sink.p));
               },
               reps, flush, stream, repeat)
        .median_us;
}

struct Shape {
    const char* name;
    std::int32_t n, k;
};

std::vector<std::int32_t> parse_list(const char* raw) {
    std::vector<std::int32_t> out;
    std::string s(raw);
    std::size_t b = 0;
    while (b < s.size()) {
        const std::size_t e = s.find(',', b);
        out.push_back(std::stoi(s.substr(b, e == std::string::npos ? std::string::npos : e - b)));
        if (e == std::string::npos) break;
        b = e + 1;
    }
    return out;
}

} // namespace

int main(int argc, char** argv) {
    std::vector<std::int32_t> tokens{1, 2, 3, 4, 8, 9, 16, 32, 64, 65, 128, 512, 2048};
    int repeat = 30;
    std::vector<Shape> shapes{
        {"q_proj", 4096, 6656},   {"k_proj", 256, 6656},   {"o_proj", 6656, 4096},
        {"mlp_gate_up", 19968, 6656}, {"mlp_down", 6656, 19968}, {"lm_head", 202048, 6656},
    };
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--t-sweep") && i + 1 < argc) {
            tokens = parse_list(argv[++i]);
        } else if (!std::strcmp(argv[i], "--repeat") && i + 1 < argc) {
            repeat = std::atoi(argv[++i]);
        } else if (!std::strcmp(argv[i], "--shape") && i + 1 < argc) {
            const auto v = parse_list(argv[++i]);
            shapes       = {{"custom", v.at(0), v.at(1)}};
        } else if (!std::strcmp(argv[i], "--in-graph")) {
            g_in_graph = true;
        }
    }
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    DeviceBuffer flush(kFlushBytes);

    const double stream_gbs = achievable_read_gbs(stream);
    std::printf("achievable streaming read: %.1f GB/s (1 GiB, cold L2)\n", stream_gbs);
    std::printf("%-12s %6s %6s %5s | %9s %9s %9s %9s %7s %8s | %9s\n", "shape", "N", "K", "T",
                "gemm_us", "min_us", "ctrl_us", "GB/s", "%ctrl", "TOPS", "e2e_us");

    for (const Shape& sh : shapes) {
        const std::size_t code_bytes = static_cast<std::size_t>(sh.n) * sh.k / 2;
        const std::size_t so_bytes   = static_cast<std::size_t>(sh.n) * (sh.k / 256) * 4;
        // Mildly varied non-zero payloads: exact values do not affect timing.
        const int reps = in_graph_reps(code_bytes + so_bytes);
        DeviceBuffer codes(code_bytes * reps);
        codes.fill(0x5a);
        DeviceBuffer so(so_bytes * reps);
        so.fill(0x3c);
        const auto weight = [&](int r) {
            return ops::Fq4Weight{static_cast<const std::uint8_t*>(codes.p) + code_bytes * r,
                                  static_cast<const std::uint8_t*>(so.p) + so_bytes * r, sh.n, sh.k};
        };
        // The control streams the code plane only; scale it by the scale/offset plane share.
        const double ctrl_us = control_read_us(codes, code_bytes, reps, flush, stream, repeat) *
                               static_cast<double>(code_bytes + so_bytes) /
                               static_cast<double>(code_bytes);

        for (const std::int32_t t : tokens) {
            DeviceBuffer x = bench::make_bf16(static_cast<std::size_t>(sh.k) * t);
            DeviceBuffer out(static_cast<std::size_t>(sh.n) * t * 2);
            DeviceBuffer ws(ops::linear_fq4_workspace_capacity_bytes(sh.k, t));
            DeviceArena arena(DeviceSpan{ws.p, ws.bytes});
            Tensor xt(x.p, DType::BF16, {sh.k, t});
            Tensor ot(out.p, DType::BF16, {sh.n, t});
            const auto act = ops::int8_activation_alloc(arena, sh.k, t);
            ops::quantize_activation_int8(xt, act, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));

            // Cold L2, CUDA Graph replay (removes host launch overhead from the event interval).
            const auto gemm = measure(
                [&](cudaStream_t s, int r) { ops::linear_fq4(act, weight(r), ot, s); }, reps,
                flush, stream, repeat);
            DeviceBuffer ws2(ops::linear_fq4_workspace_capacity_bytes(sh.k, t));
            DeviceArena arena2(DeviceSpan{ws2.p, ws2.bytes});
            const auto e2e = measure(
                [&](cudaStream_t s, int r) { ops::linear_fq4(xt, weight(r), ot, arena2, s); },
                reps, flush, stream, repeat);

            const double gbs  = static_cast<double>(code_bytes + so_bytes) / (gemm.median_us * 1e3);
            const double tops = 2.0 * sh.n * sh.k * t / (gemm.median_us * 1e-6) / 1e12;
            std::printf("%-12s %6d %6d %5d | %9.2f %9.2f %9.2f %9.1f %6.1f%% %8.1f | %9.2f\n", sh.name,
                        sh.n, sh.k, t, gemm.median_us, gemm.min_us, ctrl_us, gbs, 100.0 * ctrl_us / gemm.median_us,
                        tops, e2e.median_us);
        }
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
    return 0;
}
