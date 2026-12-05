// Qwen4 QSA index-key planes in the Main paged KV pool: plane inventory, capacity accounting
// (bytes per token and page payload), K/V plane ordinals, and device binding.
#include "core/device.h"
#include "core/paged_kv_cache.h"
#include "models/qwen3_5/state/decoder_state.h"
#include "models/qwen3_5/state/qwen4_state.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string_view>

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

constexpr std::uint32_t kLayers    = 3;
constexpr std::uint32_t kCapacity  = 300; // 5 pages of 64 tokens
constexpr std::uint32_t kPages     = 5;
constexpr std::int32_t kIndexDim   = 128;
constexpr std::size_t kPageTokens  = static_cast<std::size_t>(ninfer::kPagedKVPageSize);

q36::DecoderStateSpec make_spec(ninfer::KvCacheStorage storage, std::int32_t index_dim,
                                bool mtp = false) {
    return q36::DecoderStateSpec{
        .full_attention_layers     = kLayers,
        .mtp_layers                = 1,
        .capacity                  = kCapacity,
        .kv_heads                  = 2,
        .attention_head_dim        = 256,
        .kv_storage               = storage,
        .enable_mtp                = mtp,
        .kv_table_rows             = 2,
        .text_physical_page_groups = kPages,
        .mtp_physical_page_groups  = kPages + 1,
        .index_head_dim            = index_dim,
    };
}

struct Planned {
    q36::DecoderStateLayout layout;
    std::size_t bytes = 0;
};

Planned plan(const q36::DecoderStateSpec& spec) {
    ninfer::LayoutBuilder builder;
    q36::DecoderStateLayout layout = q36::plan_decoder_state(builder, spec);
    return {.layout = std::move(layout), .bytes = builder.finish(256)};
}

void test_accounting() {
    for (const auto storage :
         {ninfer::KvCacheStorage::BFloat16, ninfer::KvCacheStorage::Fp8E4M3Row256}) {
        const bool bf16     = storage == ninfer::KvCacheStorage::BFloat16;
        const Planned plain = plan(make_spec(storage, 0));
        const Planned index = plan(make_spec(storage, kIndexDim));
        const std::string_view name = bf16 ? "bf16" : "fp8";

        // One BF16 [128, 64, 1, pages] raw-key plane and one BF16 [128/4, 64, 1, pages] pooled-key
        // plane (16 pooled vectors per page) per layer, nothing else.
        const std::size_t index_plane = static_cast<std::size_t>(kIndexDim) * kPageTokens * 2 * kPages;
        const std::size_t pooled_plane = index_plane / 4;
        expect(index.layout.text_kv.payload_bytes() ==
                   plain.layout.text_kv.payload_bytes() + kLayers * (index_plane + pooled_plane),
               bf16 ? "bf16 index planes add a raw and a pooled plane per layer"
                    : "fp8 index planes add a raw and a pooled plane per layer");
        expect(index.layout.text_kv.pages.planes.size() ==
                   plain.layout.text_kv.pages.planes.size() + 2 * kLayers,
               "index planes join the plane inventory");
        expect(index.layout.text_kv.index_head_dim == kIndexDim &&
                   plain.layout.text_kv.index_head_dim == 0,
               "layout records the index width");

        // Per token and layer: K/V planes of both KV heads plus the 256-byte index key and its 64
        // bytes of pooled key (one 256-byte pooled vector per 4 tokens).
        const std::size_t kv_token = bf16 ? 2048 : 1032;
        expect(plain.layout.text_kv.bytes_per_token_layer() == kv_token,
               "K/V bytes per token and layer");
        expect(index.layout.text_kv.bytes_per_token_layer() == kv_token + 256 + 64,
               "the index key adds 256 bytes and the pooled plane 64 bytes per token and layer");
        // The per-token figure and the page payload are the same accounting.
        expect(index.layout.text_kv.bytes_per_token_layer() * kPageTokens * kPages * kLayers ==
                   index.layout.text_kv.payload_bytes(),
               "payload equals bytes per token x tokens x layers");

        // Capacity stride: one more physical page costs the same bytes in the whole layout.
        auto grown = make_spec(storage, kIndexDim);
        grown.text_physical_page_groups = kPages + 1;
        const Planned bigger = plan(grown);
        expect(bigger.bytes - index.bytes ==
                   kLayers * (index.layout.text_kv.bytes_per_token_layer() * kPageTokens),
               "layout bytes are affine in the page count with the index plane included");
        (void)name;
    }

    // The MTP cache is a one-layer full-attention cache with its own index plane.
    const Planned with_mtp = plan(make_spec(ninfer::KvCacheStorage::BFloat16, kIndexDim, true));
    expect(with_mtp.layout.mtp_kv && with_mtp.layout.mtp_kv->index_head_dim == kIndexDim,
           "the MTP cache carries an index plane");

    // Real model: 2 KV heads x 256 + 128-wide index over 10 attention layers.
    q36::TextConfig config;
    config.attention = q36::AttentionConfig{.num_attention_heads = 16, .num_key_value_heads = 2,
                                            .head_dim = 256};
    config.qsa       = q36::QsaConfig{.index_heads = 4, .index_head_dim = 128,
                                      .compress_ratio = 4, .budget = 2048};
    expect(q36::qwen4_kv_bytes_per_token_layer(config, ninfer::KvCacheStorage::BFloat16) == 2368,
           "Qwen4 bf16 KV: 2368 bytes per token and layer (23.1 KiB over 10 layers)");
    expect(q36::qwen4_kv_bytes_per_token_layer(config, ninfer::KvCacheStorage::Fp8E4M3Row256) ==
               1352,
           "Qwen4 fp8 KV: 1352 bytes per token and layer (13.2 KiB over 10 layers)");
    config.qsa.reset();
    expect(q36::qwen4_kv_bytes_per_token_layer(config, ninfer::KvCacheStorage::BFloat16) == 2048,
           "without QSA the K/V cost is unchanged");
    expect(config.qsa.has_value() == false, "config without QSA");
    q36::QsaConfig qsa{.index_heads = 4, .index_head_dim = 128, .compress_ratio = 4, .budget = 2048};
    expect(qsa.dense_equivalent_extent() == 2051, "dense-equivalent extent is budget+ratio-1");
}

void test_binding() {
    Planned planned = plan(make_spec(ninfer::KvCacheStorage::BFloat16, kIndexDim));
    ninfer::DeviceArena arena(planned.bytes);
    q36::PagedKVCache cache({arena.base(), arena.capacity()}, planned.layout.text_kv);
    expect(cache.index_head_dim() == kIndexDim, "cache exposes the index width");

    const auto base = static_cast<const unsigned char*>(arena.base());
    for (std::uint32_t layer = 0; layer < kLayers; ++layer) {
        const ninfer::Tensor index = cache.index_pages(layer);
        expect(index.dtype == ninfer::DType::BF16 && index.ne[0] == kIndexDim &&
                   index.ne[1] == static_cast<std::int32_t>(kPageTokens) && index.ne[2] == 1 &&
                   index.ne[3] == static_cast<std::int32_t>(kPages),
               "index plane is BF16 [Di,64,1,pages]");
        const ninfer::PagedKVBatchLayerView view = cache.batch_layer_view(layer);
        // K/V planes keep their per-layer ordinals and are disjoint from the index plane.
        expect(view.k_pages.data == cache.page_pool().plane(2 * layer).data &&
                   view.v_pages.data == cache.page_pool().plane(2 * layer + 1).data,
               "K/V plane ordinals do not depend on the index planes");
        expect(view.k_pages.dtype == ninfer::DType::BF16 && view.v_pages.dtype == ninfer::DType::FP16,
               "K/V storage is unchanged");
        const auto index_begin = static_cast<const unsigned char*>(index.data);
        const auto index_end   = index_begin + index.bytes();
        const auto k_begin     = static_cast<const unsigned char*>(view.k_pages.data);
        const auto v_begin     = static_cast<const unsigned char*>(view.v_pages.data);
        expect(index_begin >= base && index_end <= base + arena.capacity(), "index plane is in the arena");
        expect(index_end <= k_begin || index_begin >= k_begin + view.k_pages.bytes(),
               "index plane does not overlap K");
        expect(index_end <= v_begin || index_begin >= v_begin + view.v_pages.bytes(),
               "index plane does not overlap V");
        if (layer != 0) {
            const auto previous = static_cast<const unsigned char*>(cache.index_pages(layer - 1).data);
            expect(index_begin >= previous + cache.index_pages(layer - 1).bytes() ||
                       index_end <= previous,
                   "index planes of different layers are disjoint");
        }
    }
    expect(cache.block_tables().ne[0] == static_cast<std::int32_t>(kPages) &&
               cache.block_tables().ne[1] == 2,
           "block tables are shared: [logical pages, rows]");

    bool rejected = false;
    try {
        (void)cache.index_pages(kLayers);
    } catch (const std::out_of_range&) { rejected = true; }
    expect(rejected, "index plane of a missing layer is rejected");

    Planned plain = plan(make_spec(ninfer::KvCacheStorage::BFloat16, 0));
    ninfer::DeviceArena plain_arena(plain.bytes);
    q36::PagedKVCache plain_cache({plain_arena.base(), plain_arena.capacity()},
                                  plain.layout.text_kv);
    rejected = false;
    try {
        (void)plain_cache.index_pages(0);
    } catch (const std::out_of_range&) { rejected = true; }
    expect(rejected, "a cache without QSA has no index plane");
}

} // namespace

int main() {
    try {
        test_accounting();
    } catch (const std::exception& error) {
        ++failures;
        std::cerr << "FAIL: accounting test threw: " << error.what() << '\n';
    }
    int count                   = 0;
    const cudaError_t count_err = cudaGetDeviceCount(&count);
    if (cuda_unavailable(count_err) || count == 0) {
        std::cout << (failures == 0 ? "SKIP: no usable CUDA device (accounting checks passed)\n"
                                    : "no usable CUDA device\n");
        return failures == 0 ? 77 : 1;
    }
    CUDA_CHECK(count_err);
    try {
        test_binding();
    } catch (const std::exception& error) {
        ++failures;
        std::cerr << "FAIL: binding test threw: " << error.what() << '\n';
    }
    return failures == 0 ? 0 : 1;
}
