// Feasibility benchmark for a host-resident Qwen4 KV cache: GPU reads of QSA-shaped access patterns
// from pinned, mapped host memory (zero-copy) versus bulk cudaMemcpyAsync. It uses only the CUDA
// runtime; no NInfer Op or Engine code is involved.
//
// Access pattern: one decode step reads, per QSA layer, `records` token records of `rec_bytes`
// (FP8 Row256 K+V for 2 KV heads = 1032 B, padded to 1040 B for 16 B alignment). QSA selects whole
// blocks of 4 tokens, so the realistic run length is >= 4 contiguous tokens. Runs start at random
// token-aligned positions in a per-layer region; every repetition uses fresh random runs.

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define CK(x)                                                                                  \
    do {                                                                                       \
        cudaError_t e_ = (x);                                                                  \
        if (e_ != cudaSuccess) {                                                               \
            std::fprintf(stderr, "%s:%d %s -> %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)

namespace {

// Copies `nseg` segments of `seg_bytes` (multiple of 16) from host `src + seg_off[i]` into the compact
// device buffer `dst`. Each thread issues up to kUnroll independent 16 B loads before storing.
constexpr int kUnroll = 4;

__global__ void gather_kernel(const uint4* __restrict__ src, const uint64_t* __restrict__ seg_off16,
                              uint4* __restrict__ dst, int chunks_per_seg, int total_chunks) {
    const int base   = (blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = gridDim.x * blockDim.x;
    uint4 v[kUnroll];
#pragma unroll
    for (int u = 0; u < kUnroll; ++u) {
        const int c = base + u * stride;
        if (c < total_chunks) {
            const int s = c / chunks_per_seg;
            const int o = c - s * chunks_per_seg;
            v[u]        = src[seg_off16[s] + o];
        }
    }
#pragma unroll
    for (int u = 0; u < kUnroll; ++u) {
        const int c = base + u * stride;
        if (c < total_chunks) dst[c] = v[u];
    }
}

struct Args {
    int rec_bytes    = 1040;
    int layers       = 10;
    int reps         = 50;
    double host_gb   = 8.0;
    int max_records  = 2048;
};

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
    Args a;
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string k = argv[i];
        if (k == "--rec-bytes") a.rec_bytes = std::atoi(argv[i + 1]);
        else if (k == "--reps") a.reps = std::atoi(argv[i + 1]);
        else if (k == "--host-gb") a.host_gb = std::atof(argv[i + 1]);
        else if (k == "--layers") a.layers = std::atoi(argv[i + 1]);
        else { std::fprintf(stderr, "unknown flag %s\n", k.c_str()); return 2; }
    }
    if (a.rec_bytes % 16) { std::fprintf(stderr, "--rec-bytes must be a multiple of 16\n"); return 2; }

    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("device %s, rec_bytes %d, layers %d, host region %.1f GB, reps %d\n", prop.name, a.rec_bytes,
                a.layers, a.host_gb, a.reps);

    const std::size_t host_bytes = static_cast<std::size_t>(a.host_gb * (1ull << 30));
    uint8_t* h_src = nullptr;
    CK(cudaHostAlloc(reinterpret_cast<void**>(&h_src), host_bytes, cudaHostAllocMapped));
    std::memset(h_src, 0x5a, host_bytes);  // touch every page
    void* d_alias = nullptr;
    CK(cudaHostGetDevicePointer(&d_alias, h_src, 0));

    const std::size_t layer_tokens = host_bytes / a.layers / a.rec_bytes;
    uint8_t* d_dst = nullptr;
    CK(cudaMalloc(&d_dst, static_cast<std::size_t>(a.max_records) * a.rec_bytes * a.layers + 4096));
    uint8_t* d_bulk = nullptr;
    const std::size_t bulk_bytes = std::size_t{512} << 20;
    CK(cudaMalloc(&d_bulk, bulk_bytes));

    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));

    // ---- bulk cudaMemcpyAsync (pinned -> device) ----
    std::printf("\nbulk cudaMemcpyAsync H2D (pinned)\n  bytes        GB/s\n");
    for (std::size_t bytes : {std::size_t{2} << 20, std::size_t{16} << 20, std::size_t{128} << 20, bulk_bytes}) {
        std::vector<double> t;
        for (int r = 0; r < a.reps; ++r) {
            CK(cudaEventRecord(e0, st));
            CK(cudaMemcpyAsync(d_bulk, h_src + (r % 4) * bulk_bytes, bytes, cudaMemcpyHostToDevice, st));
            CK(cudaEventRecord(e1, st));
            CK(cudaEventSynchronize(e1));
            float ms;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            t.push_back(ms);
        }
        const double ms = median(t);
        std::printf("  %-12zu %6.2f   (%.3f ms)\n", bytes, bytes / (ms * 1e-3) / 1e9, ms);
    }

    // ---- zero-copy gather ----
    std::mt19937_64 rng(1234);
    std::printf("\nzero-copy gather kernel; per-layer = one launch, step = %d back-to-back launches\n", a.layers);
    std::printf("  records run_tok  seg_bytes | layer_us  GB/s | step_ms (all layers) | single-launch(all layers) ms\n");

    const int record_list[] = {2048, 1024, 205};
    const int run_list[]    = {1, 4, 16, 64};
    for (int records : record_list) {
        for (int run : run_list) {
            const int nseg        = std::max(1, records / run);
            const int seg_bytes   = run * a.rec_bytes;
            const int cps         = seg_bytes / 16;
            const int total_chunks = nseg * cps;
            const double bytes    = double(nseg) * seg_bytes;

            // Fresh random runs for every (rep, layer).
            std::vector<uint64_t> offs(std::size_t(a.reps) * a.layers * nseg);
            const std::size_t runs_per_layer = layer_tokens / run;
            for (int r = 0; r < a.reps; ++r)
                for (int l = 0; l < a.layers; ++l)
                    for (int s = 0; s < nseg; ++s) {
                        const std::size_t tok = (l * runs_per_layer + rng() % runs_per_layer) * run;
                        offs[(std::size_t(r) * a.layers + l) * nseg + s] = tok * a.rec_bytes / 16;
                    }
            uint64_t* d_offs = nullptr;
            CK(cudaMalloc(&d_offs, offs.size() * 8));
            CK(cudaMemcpy(d_offs, offs.data(), offs.size() * 8, cudaMemcpyHostToDevice));

            const int threads = 256;
            auto launch = [&](const uint64_t* o, int nseg_l, int chunks_total, uint8_t* dst) {
                int blocks = (chunks_total + threads * kUnroll - 1) / (threads * kUnroll);
                blocks     = std::max(blocks, 1);
                gather_kernel<<<blocks, threads, 0, st>>>(reinterpret_cast<const uint4*>(d_alias), o,
                                                           reinterpret_cast<uint4*>(dst), cps, chunks_total);
                (void)nseg_l;
            };

            std::vector<double> step_ms;
            for (int r = -3; r < a.reps; ++r) {  // 3 warmups
                const int rr = std::max(r, 0);
                CK(cudaEventRecord(e0, st));
                for (int l = 0; l < a.layers; ++l)
                    launch(d_offs + (std::size_t(rr) * a.layers + l) * nseg, nseg, total_chunks,
                           d_dst + std::size_t(l) * a.max_records * a.rec_bytes);
                CK(cudaEventRecord(e1, st));
                CK(cudaEventSynchronize(e1));
                float ms;
                CK(cudaEventElapsedTime(&ms, e0, e1));
                if (r >= 0) step_ms.push_back(ms);
            }
            CK(cudaGetLastError());
            const double step = median(step_ms);
            const double layer_us = step / a.layers * 1e3;

            // Single launch covering all layers' segments (upper bound for cross-layer prefetch).
            std::vector<double> one_ms;
            for (int r = -3; r < a.reps; ++r) {
                const int rr = std::max(r, 0);
                CK(cudaEventRecord(e0, st));
                launch(d_offs + std::size_t(rr) * a.layers * nseg, nseg * a.layers, total_chunks * a.layers, d_dst);
                CK(cudaEventRecord(e1, st));
                CK(cudaEventSynchronize(e1));
                float ms;
                CK(cudaEventElapsedTime(&ms, e0, e1));
                if (r >= 0) one_ms.push_back(ms);
            }
            CK(cudaGetLastError());

            std::printf("  %7d %7d %10d | %7.1f %5.2f | %7.3f             | %7.3f\n", records, run, seg_bytes,
                        layer_us, bytes / (layer_us * 1e-6) / 1e9, step, median(one_ms));
            CK(cudaFree(d_offs));
        }
    }

    // ---- per-segment cudaMemcpyAsync (what a DMA-based gather would cost) ----
    std::printf("\nper-segment cudaMemcpyAsync gather (one layer, 2048 records)\n  run_tok  calls   ms   GB/s\n");
    for (int run : {4, 16, 64}) {
        const int nseg = 2048 / run, seg_bytes = run * a.rec_bytes;
        const std::size_t runs_per_layer = layer_tokens / run;
        std::vector<double> t;
        for (int r = 0; r < 10; ++r) {
            std::vector<std::size_t> o(nseg);
            for (auto& x : o) x = (rng() % runs_per_layer) * run * std::size_t(a.rec_bytes);
            const auto t0 = std::chrono::steady_clock::now();
            for (int s = 0; s < nseg; ++s)
                CK(cudaMemcpyAsync(d_dst + std::size_t(s) * seg_bytes, h_src + o[s], seg_bytes, cudaMemcpyHostToDevice, st));
            CK(cudaStreamSynchronize(st));
            t.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        const double ms = median(t);
        std::printf("  %7d %6d %6.3f %5.2f\n", run, nseg, ms, double(nseg) * seg_bytes / (ms * 1e-3) / 1e9);
    }

    CK(cudaFree(d_dst));
    CK(cudaFree(d_bulk));
    CK(cudaFreeHost(h_src));
    return 0;
}
