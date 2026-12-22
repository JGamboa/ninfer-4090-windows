// Public-Op benchmark for muse_sparse_attention prefill chunks and verify blocks on the paged
// INT4 cache (D128, Hq32, Hkv2). CUDA-graph replay of the public Op, cold L2.
//   ninfer_muse_sparse_attention_bench [--tokens T] [--batch B] [--contexts a,b,c]
//       [--top a,b,c] [--local W] [--sink S] [--tile C] [--shortlist M] [--summary G]
// Every (context, top) pair is one line: the time of the whole Op with its attended and scored
// extents, so that a fit over the grid separates the attend cost (per attended key) from the
// scoring cost (per candidate block).
#include "ninfer/ops/muse_sparse_attention.h"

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

// Mean keys: FP16 values of magnitude 1/32..1/4 with random signs.
DeviceBuffer random_summary(std::size_t n, std::uint32_t seed) {
    std::vector<std::uint16_t> h(n);
    std::mt19937 rng(seed);
    const std::uint16_t pool[8] = {0x2c00, 0xac00, 0x3000, 0xb000, 0x2800, 0xa800, 0x3400, 0xb400};
    for (auto& x : h) x = pool[rng() & 7];
    DeviceBuffer d(n * 2);
    d.copy_from_host(h.data(), d.bytes);
    return d;
}

__global__ void flush_read_kernel(const uint4* __restrict__ p, std::size_t n, unsigned* sink) {
    unsigned acc = 0;
    for (std::size_t i = blockIdx.x * 256ull + threadIdx.x; i < n; i += gridDim.x * 256ull) {
        const uint4 v = p[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x12345678u) sink[0] = acc;
}

std::vector<int> int_list(const std::string& s) {
    std::vector<int> out;
    for (std::size_t p = 0; p < s.size();) {
        const std::size_t c = s.find(',', p);
        out.push_back(std::atoi(s.substr(p, c - p).c_str()));
        p = c == std::string::npos ? s.size() : c + 1;
    }
    return out;
}

double bench(int context, int T, int B, int sub, const MuseSparseSelection& sel,
             DeviceBuffer& flush, DeviceBuffer& flush_sink) {
    const int total_keys = context + T;
    const int logical    = (total_keys + 63) / 64;
    const int pages      = logical * B;
    MuseKvCacheView view;
    view.storage = MuseKvStorage::PagedInt4G32;
    std::vector<int> table(static_cast<std::size_t>(logical) * B);
    std::iota(table.begin(), table.end(), 0);
    std::shuffle(table.begin(), table.end(), std::mt19937(5));
    DeviceBuffer tables(table.size() * 4);
    tables.copy_from_host(table.data(), tables.bytes);
    view.block_tables      = Tensor(tables.p, DType::I32, {logical, B});
    const std::size_t vecs = 64ull * pages * 2;
    DeviceBuffer k = random_bytes(vecs * 64, 1), v = random_bytes(vecs * 64, 2);
    DeviceBuffer km = valid_meta(vecs), vm = valid_meta(vecs);
    view.k      = Tensor(k.p, DType::U8, {64, 64, pages, 2});
    view.v      = Tensor(v.p, DType::U8, {64, 64, pages, 2});
    view.k_meta = Tensor(km.p, DType::FP16, {8, 64, pages, 2});
    view.v_meta = Tensor(vm.p, DType::FP16, {8, 64, pages, 2});
    DeviceBuffer summary = random_summary(static_cast<std::size_t>(pages) * 2 * sub * 128, 7);
    Tensor tsum(summary.p, DType::FP16, {128, sub, pages, 2});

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
    const std::size_t cap = muse_sparse_attention_workspace_capacity_bytes(sel, env, T, T, B);
    DeviceArena arena(std::max<std::size_t>(cap, 256));

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    const auto launch = [&](cudaStream_t s) {
        muse_sparse_attention(tq, tg, tpos, trows, view, tsum, sel, 0.08838834764831845F, env, arena,
                              tout, s);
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
    for (int i = 0; i < 16; ++i) {
        flush_read_kernel<<<1024, 256, 0, stream>>>(static_cast<const uint4*>(flush.p),
                                                    flush.bytes / 16, static_cast<unsigned*>(flush_sink.p));
        CUDA_CHECK(cudaEventRecord(e0, stream));
        CUDA_CHECK(cudaGraphLaunch(exec, stream));
        CUDA_CHECK(cudaEventRecord(e1, stream));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        if (i >= 3) samples.push_back(ms * 1000.0);
    }
    std::sort(samples.begin(), samples.end());
    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaStreamDestroy(stream));
    return samples[samples.size() / 2];
}

} // namespace

int main(int argc, char** argv) {
    int T = 1024, B = 1, summary_tokens = 64;
    std::vector<int> contexts = {65536, 262144};
    std::vector<int> tops     = {96, 223};
    MuseSparseSelection sel;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        const char* val     = argv[i + 1];
        if (a == "--tokens") T = std::atoi(val);
        else if (a == "--batch") B = std::atoi(val);
        else if (a == "--contexts") contexts = int_list(val);
        else if (a == "--top") tops = int_list(val);
        else if (a == "--local") sel.local_blocks = static_cast<std::uint32_t>(std::atoi(val));
        else if (a == "--sink") sel.sink_blocks = static_cast<std::uint32_t>(std::atoi(val));
        else if (a == "--tile") sel.tile_columns = static_cast<std::uint32_t>(std::atoi(val));
        else if (a == "--shortlist") sel.shortlist_blocks = static_cast<std::uint32_t>(std::atoi(val));
        else if (a == "--summary") summary_tokens = std::atoi(val);
        else {
            std::fprintf(stderr, "unknown option %s\n", a.c_str());
            return 2;
        }
    }
    DeviceBuffer flush(256u << 20);
    DeviceBuffer flush_sink(256);
    flush.fill(1);
    std::printf("muse_sparse_attention bench: paged-int4, T=%d B=%d sink=%u local=%u tile=%u "
                "shortlist=%u summary=%d, cold L2, graph replay\n",
                T, B, sel.sink_blocks, sel.local_blocks, sel.tile_columns, sel.shortlist_blocks,
                summary_tokens);
    std::printf("%9s %6s %10s %10s %11s %9s %11s\n", "context", "top", "us", "attended", "candidates",
                "us/token", "TFLOP/s(a)");
    for (int ctx : contexts)
        for (int top : tops) {
            sel.top_blocks = static_cast<std::uint32_t>(top);
            const double us = bench(ctx, T, B, 64 / summary_tokens, sel, flush, flush_sink);
            const int lb    = std::max(0, ctx / 64 - static_cast<int>(sel.local_blocks) + 1);
            const int cand  = std::max(0, lb - static_cast<int>(sel.sink_blocks));
            const double attended =
                64.0 * (std::min<int>(static_cast<int>(sel.sink_blocks), lb) + std::min(top, cand) +
                        static_cast<int>(sel.local_blocks));
            // QK^T + PV FLOPs of the attended keys only (the scoring passes are not counted).
            const double flops = 4.0 * 128 * 32 * attended * T * B;
            std::printf("%9d %6d %10.1f %10.0f %11d %9.3f %11.1f\n", ctx, top, us, attended, cand,
                        us / (static_cast<double>(T) * B), flops / (us * 1e-6) / 1e12);
        }
    return 0;
}
