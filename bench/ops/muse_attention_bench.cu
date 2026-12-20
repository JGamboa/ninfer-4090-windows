// Public-Op benchmark for muse_attention decode/prefill (D128, Hq32, Hkv2).
// Cold L2 (a 256 MiB memset before every timed launch), CUDA-graph replay of the public Op.
//   ninfer_muse_attention_bench [--tokens T] [--batch B] [--contexts a,b,c] [--storage ring|bf16|int4|all]
#include "ninfer/ops/muse_attention.h"

#include "core/arena.h"
#include "core/device.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;

namespace {

constexpr double kNominalGBs = 1008.0; // RTX 4090 GDDR6X

std::uint16_t bf16_bits(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    return static_cast<std::uint16_t>((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

DeviceBuffer random_bf16(std::size_t n, float scale, std::uint32_t seed) {
    std::vector<std::uint16_t> h(n);
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0F, scale);
    for (auto& x : h) x = bf16_bits(nd(rng));
    DeviceBuffer d(n * 2);
    d.copy_from_host(h.data(), d.bytes);
    return d;
}

DeviceBuffer random_bytes(std::size_t n, std::uint32_t seed) {
    std::vector<std::uint8_t> h(n);
    std::mt19937 rng(seed);
    for (auto& x : h) x = static_cast<std::uint8_t>(rng());
    DeviceBuffer d(n);
    d.copy_from_host(h.data(), n);
    return d;
}

DeviceBuffer valid_meta(std::size_t vectors) { // scale 0.25, offset -7.5 per group
    std::vector<std::uint16_t> h(vectors * 8);
    for (std::size_t i = 0; i < h.size(); ++i) h[i] = (i & 1) ? 0xc780 : 0x3400;
    DeviceBuffer d(h.size() * 2);
    d.copy_from_host(h.data(), d.bytes);
    return d;
}

// Cold-cache flush by reading (a memset would leave dirty lines whose write-back competes with
// the measured kernel).
__global__ void flush_read_kernel(const uint4* __restrict__ p, std::size_t n, unsigned* sink) {
    unsigned acc = 0;
    for (std::size_t i = blockIdx.x * 256ull + threadIdx.x; i < n; i += gridDim.x * 256ull) {
        const uint4 v = p[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x12345678u) sink[0] = acc;
}

struct Run {
    double us;
    double bytes;
    double flops; // QK^T + PV, causal / windowed
};

Run bench(MuseKvStorage storage, int context, int T, int B, DeviceBuffer& flush,
          DeviceBuffer& flush_sink) {
    const int total_keys = context + T;
    const bool global    = storage != MuseKvStorage::SlidingRingBF16;
    const int window     = global ? 0 : 2048;
    MuseKvCacheView view;
    view.storage = storage;
    DeviceBuffer k, v, km, vm, tables;
    std::vector<DeviceBuffer> keep;
    int pages = 0, logical = 0;
    if (!global) {
        const std::size_t n = 128ull * 4096 * 2 * B;
        k = random_bf16(n, 1.0F, 1);
        v = random_bf16(n, 0.7F, 2);
        view.k = Tensor(k.p, DType::BF16, {128, 4096, 2, B});
        view.v = Tensor(v.p, DType::BF16, {128, 4096, 2, B});
        view.ring_capacity = 4096;
    } else {
        logical = (total_keys + 63) / 64;
        pages   = logical * B;
        std::vector<int> table(static_cast<std::size_t>(logical) * B);
        std::iota(table.begin(), table.end(), 0);
        std::shuffle(table.begin(), table.end(), std::mt19937(5));
        tables = DeviceBuffer(table.size() * 4);
        tables.copy_from_host(table.data(), tables.bytes);
        view.block_tables = Tensor(tables.p, DType::I32, {logical, B});
        const std::size_t vecs = 64ull * pages * 2;
        if (storage == MuseKvStorage::PagedBF16) {
            k = random_bf16(vecs * 128, 1.0F, 1);
            v = random_bf16(vecs * 128, 0.7F, 2);
            view.k = Tensor(k.p, DType::BF16, {128, 64, pages, 2});
            view.v = Tensor(v.p, DType::BF16, {128, 64, pages, 2});
        } else {
            k  = random_bytes(vecs * 64, 1);
            v  = random_bytes(vecs * 64, 2);
            km = valid_meta(vecs);
            vm = valid_meta(vecs);
            view.k      = Tensor(k.p, DType::U8, {64, 64, pages, 2});
            view.v      = Tensor(v.p, DType::U8, {64, 64, pages, 2});
            view.k_meta = Tensor(km.p, DType::FP16, {8, 64, pages, 2});
            view.v_meta = Tensor(vm.p, DType::FP16, {8, 64, pages, 2});
        }
    }
    const std::size_t qn = static_cast<std::size_t>(T) * B * 4096;
    DeviceBuffer q = random_bf16(qn, 2.0F, 3), gate = random_bf16(qn, 1.0F, 4);
    DeviceBuffer out(qn * 2);
    std::vector<int> pos(static_cast<std::size_t>(T) * B), rows(B);
    for (int b = 0; b < B; ++b) {
        rows[b] = b;
        for (int t = 0; t < T; ++t) pos[t + static_cast<std::size_t>(T) * b] = context + t;
    }
    DeviceBuffer dpos(pos.size() * 4), drows(B * 4);
    dpos.copy_from_host(pos.data(), dpos.bytes);
    drows.copy_from_host(rows.data(), drows.bytes);
    Tensor tq(q.p, DType::BF16, {128, 32, T, B}), tg(gate.p, DType::BF16, {128, 32, T, B});
    Tensor tout(out.p, DType::BF16, {128, 32, T, B});
    Tensor tpos(dpos.p, DType::I32, {T, B}), trows(drows.p, DType::I32, {B});
    MuseAttentionEnvelope env{static_cast<std::uint32_t>(total_keys)};
    const std::size_t cap = muse_attention_workspace_capacity_bytes(window, env, T, T, B);
    DeviceArena arena(std::max<std::size_t>(cap, 256));

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    const auto launch = [&](cudaStream_t s) {
        muse_attention(tq, tg, tpos, trows, view, window, 0.08838834764831845F, env, arena, tout, s);
    };
    launch(stream); // one-time function attributes
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    launch(stream);
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    std::vector<double> samples;
    for (int i = 0; i < 40; ++i) {
        flush_read_kernel<<<1024, 256, 0, stream>>>(static_cast<const uint4*>(flush.p),
                                                    flush.bytes / 16, static_cast<unsigned*>(flush_sink.p));
        CUDA_CHECK(cudaEventRecord(e0, stream));
        CUDA_CHECK(cudaGraphLaunch(exec, stream));
        CUDA_CHECK(cudaEventRecord(e1, stream));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        if (i >= 5) samples.push_back(ms * 1000.0);
    }
    std::sort(samples.begin(), samples.end());
    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaStreamDestroy(stream));
    // Bytes that must stream from DRAM: every visible K/V vector of both KV heads, per row.
    const double keys = global ? total_keys : std::min(total_keys, window + T - 1);
    double per_vec = storage == MuseKvStorage::PagedInt4G32 ? 2 * (64 + 16) : 2 * 256;
    double visible = 0;
    for (int t = 0; t < T; ++t) {
        const double p = context + t;
        visible += global ? p + 1 : std::min<double>(p + 1, window);
    }
    return {samples[samples.size() / 2], keys * 2 * per_vec * B, 4.0 * 128 * 32 * visible * B};
}

} // namespace

int main(int argc, char** argv) {
    int T = 1, B = 1;
    std::vector<int> contexts = {8192, 32768, 131072};
    std::string which         = "all";
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--tokens") T = std::atoi(argv[i + 1]);
        else if (a == "--batch") B = std::atoi(argv[i + 1]);
        else if (a == "--storage") which = argv[i + 1];
        else if (a == "--contexts") {
            contexts.clear();
            std::string s = argv[i + 1];
            for (std::size_t p = 0; p < s.size();) {
                const std::size_t c = s.find(',', p);
                contexts.push_back(std::atoi(s.substr(p, c - p).c_str()));
                p = c == std::string::npos ? s.size() : c + 1;
            }
        }
    }
    DeviceBuffer flush(256u << 20);
    DeviceBuffer flush_sink(256);
    flush.fill(1);
    std::printf("muse_attention decode-style bench: T=%d B=%d, cold L2, graph replay, nominal %.0f GB/s\n",
                T, B, kNominalGBs);
    std::printf("%-12s %9s %10s %10s %9s %9s %9s\n", "storage", "context", "us", "MB read", "GB/s",
                "%nominal", "TFLOP/s");
    struct S {
        const char* name;
        MuseKvStorage st;
    } list[] = {{"ring-bf16", MuseKvStorage::SlidingRingBF16},
                {"paged-bf16", MuseKvStorage::PagedBF16},
                {"paged-int4", MuseKvStorage::PagedInt4G32}};
    for (auto& s : list) {
        if (which != "all" && which != "ring" + std::string() && which != s.name &&
            !(which == "ring" && s.st == MuseKvStorage::SlidingRingBF16) &&
            !(which == "bf16" && s.st == MuseKvStorage::PagedBF16) &&
            !(which == "int4" && s.st == MuseKvStorage::PagedInt4G32))
            continue;
        for (int ctx : contexts) {
            const Run r = bench(s.st, ctx, T, B, flush, flush_sink);
            const double gbs = r.bytes / (r.us * 1e-6) / 1e9;
            std::printf("%-12s %9d %10.1f %10.2f %9.1f %8.1f%% %9.1f\n", s.name, ctx, r.us,
                        r.bytes / 1e6, gbs, 100.0 * gbs / kNominalGBs, r.flops / (r.us * 1e-6) / 1e12);
        }
    }
    return 0;
}
