#pragma once

// Qwen4 (qwen4_moe, qwen4_exp) request state and the persistent buffers a Program owns for it.
//
// Ownership of every piece of Qwen4-specific request state:
//
//   PLE convolution window   StateImage component (state_image.h, PleStateSpec): BF16
//                            [S*H, 9] per PLE layer and absolute slot. It lives and dies with the
//                            GDN state of the same slot: zeroed with it at request start (a new
//                            request's history is zero), copied on fork/restore and transferred to
//                            and from host images with it, so checkpoints, prefix reuse and
//                            replica copies carry it without further bookkeeping.
//   PLE token history        none on the device. The n-gram hash of position p reads the tokens
//                            [p-2, p-1], i.e. the sequence ledger, with EOS substituted before
//                            the start of the EOS-delimited segment (a new request therefore
//                            hashes against [EOS, EOS]). The host gathers the FP8 table rows from
//                            the ledger (execution/ple_rows.h), so nothing extra is checkpointed.
//   Hyper-connection streams per-token residual [S*H]: workspace inside a phase, never state;
//                            only the last token's pre-mixer streams survive a phase, as the
//                            carried hidden (StateImageSpec::hidden = carried_hidden_width()).
//   QSA index keys           BF16 plane per attention layer of the paged KV pool
//                            (decoder_state.h): shares the layer's pages and block tables.
//   QSA pooled keys          a second BF16 plane per attention layer, one pooled vector per
//                            compress_ratio tokens, maintained by qsa_index_append as a pure
//                            function of the stored index keys. It shares the pages, so
//                            checkpoints, prefix reuse, replicas and host images carry it, and a
//                            speculative rollback needs no repair beyond the next append.
//
// Qwen4State holds the views and the few small buffers execution reads; nothing is allocated
// lazily and nothing here is replaced after construction, so CUDA Graph captures stay valid.

#include "core/arena.h"
#include "core/layout.h"
#include "core/tensor.h"
#include "models/qwen3_5/config.h"
#include "models/qwen3_5/execution/ple_state.h"
#include "models/qwen3_5/state/decoder_state.h"
#include "models/qwen3_5/state/read_ahead_lanes.h"
#include "models/qwen3_5/state/state_image.h"
#include "ninfer/ops/qsa.h"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace ninfer::models::qwen3_5 {

// Bytes of the slot one decode column carries its gathered PLE n-gram rows in (PleConfig::embed_dim:
// heads * head width; the FP8 table fills it, an IQ4_NL table fills its first 9/16). Fixed so the
// ingress is one stable transfer object; a model with another row width is rejected at planning.
inline constexpr std::uint32_t kPleRowBytes = 2048;

// StateImage PLE component of a text config; nullopt when the model has no PLE.
[[nodiscard]] std::optional<PleStateSpec> qwen4_ple_state_spec(const TextConfig& config);

// Per-token Main KV bytes of one attention layer: K/V planes with scales plus the index key and
// the pooled key plane (128 B / ratio 4 = 64 B). Qwen4 35B-A3B (2 KV heads x 256, 128-wide
// index): BF16 2368 B, FP8 row 1352 B per layer, i.e. 23.1 / 13.2 KiB per token over its 10
// attention layers (BF16 without the index: 20 KiB).
[[nodiscard]] std::size_t qwen4_kv_bytes_per_token_layer(const TextConfig& config,
                                                         KvCacheStorage storage);

// Device block cache of a host-resident Main KV (ops::QsaHotCacheLayer); slots == 0 means none.
struct Qwen4HotCacheSpec {
    std::uint32_t slots         = 0; // 4-token blocks per attention layer
    // Slots of the one prefill staging cache shared by all layers (0 = none): wide calls (prefill
    // chunks) fill it from empty for each layer instead of using the per-layer caches.
    std::uint32_t stage_slots   = 0;
    std::uint32_t layers        = 0;
    std::int32_t kv_heads       = 0;
    std::uint32_t physical_pages = 0; // Main pool page groups
    std::uint32_t miss_capacity = 0;  // distinct blocks one call can list (<= physical_pages * 16)
};

struct Qwen4HotCacheLayerLayout {
    TensorRegion k, v, k_scale, v_scale, slot_of, block_of, stamp;
};

struct Qwen4StateLayout {
    TensorRegion stream_ones; // FP32 [S, ones_columns]
    // I32 [ops::kWeightReadAheadStateWords] turn and sink words of the weight read-ahead lanes.
    TensorRegion read_ahead_state;
    std::vector<Qwen4HotCacheLayerLayout> hot_layers;
    bool hot_stage = false; // the last entry of hot_layers is the shared staging cache
    TensorRegion hot_marker, hot_misses, hot_control;
    // Speculative verify: BF16 [S*H, record_columns] per PLE layer (absent without PLE or
    // speculation); a round of W columns over B lanes uses the first W*B columns.
    std::vector<TensorRegion> ple_records;
    std::int32_t ones_columns     = 0;
    std::size_t ple_staging_bytes = 0;
};

// Plans the persistent buffers. `ones_columns` is the widest column count broadcast into the
// streams in one call: a Prefill chunk or one decode round over all lanes. `record_columns` is
// the widest verify round (lanes x window columns) the PLE records must hold, 0 without
// speculation.
[[nodiscard]] Qwen4StateLayout plan_qwen4_state(LayoutBuilder& builder, const TextConfig& config,
                                                std::uint32_t prefill_chunk,
                                                std::uint32_t ones_columns,
                                                std::uint32_t record_columns,
                                                const Qwen4HotCacheSpec& hot_cache = {});

class Qwen4State {
public:
    // Binds the views and uploads the constant stream-ones tensor on `stream` (synchronizes it).
    // `mtp_kv` is the draft layer's cache, null without MTP.
    Qwen4State(DeviceSpan backing, const Qwen4StateLayout& layout, const TextConfig& config,
               const StateImageDevicePool& states, const PagedKVCache& text_kv,
               const PagedKVCache* mtp_kv, cudaStream_t stream);

    Qwen4State(const Qwen4State&)            = delete;
    Qwen4State& operator=(const Qwen4State&) = delete;

    // Per PLE layer, in PleConfig::layers order: BF16 [S*H, 9, slots] window pool, addressed by
    // the same absolute slot ids as the GDN state.
    [[nodiscard]] const std::vector<Tensor>& ple_conv_states() const noexcept {
        return ple_conv_states_;
    }
    // Per Main attention layer in compact order: BF16 [Di, 64, 1, pages] index-key planes.
    [[nodiscard]] const std::vector<Tensor>& index_pages() const noexcept { return index_pages_; }
    // Per Main attention layer in compact order: BF16 [Di / ratio, 64, 1, pages] pooled-key planes.
    [[nodiscard]] const std::vector<Tensor>& pooled_index_pages() const noexcept {
        return pooled_index_pages_;
    }
    // Per PLE layer: BF16 [S*H, record_columns] verify records (empty without speculation).
    [[nodiscard]] const std::vector<Tensor>& ple_records() const noexcept { return ple_records_; }
    // BF16 [Di, 64, 1, pages] index-key plane of the draft layer; empty without MTP.
    [[nodiscard]] const Tensor& mtp_index_pages() const noexcept { return mtp_index_pages_; }
    // BF16 [Di / ratio, 64, 1, pages] pooled-key plane of the draft layer; empty without MTP.
    [[nodiscard]] const Tensor& mtp_pooled_index_pages() const noexcept {
        return mtp_pooled_index_pages_;
    }
    // FP32 [S, ones_columns] of ones.
    [[nodiscard]] const Tensor& stream_ones() const noexcept { return stream_ones_; }
    // The decode passes' weight read-ahead lanes (read_ahead_lanes.h); inactive on a device whose
    // L2 cache is too small to hold a layer's weights.
    [[nodiscard]] ReadAheadLanes& read_ahead() const noexcept { return *read_ahead_; }
    // Host-resident Main KV: per attention layer in compact order the Device block cache, and the
    // state they share. Empty / null without a hot cache.
    // Per-layer caches followed, when `has_hot_stage()`, by the shared prefill staging cache.
    [[nodiscard]] const std::vector<ops::QsaHotCacheLayer>& hot_layers() const noexcept {
        return hot_layers_;
    }
    [[nodiscard]] bool has_hot_stage() const noexcept { return hot_stage_; }
    [[nodiscard]] const ops::QsaHotCacheScratch* hot_scratch() const noexcept {
        return hot_layers_.empty() ? nullptr : &hot_scratch_;
    }
    // Empties every layer's block cache on `stream` (after a write that bypasses invalidation).
    void flush_hot_cache(cudaStream_t stream) const;
    // Counters accumulated since construction (synchronises `stream`).
    [[nodiscard]] ops::QsaHotCacheStats hot_cache_stats(cudaStream_t stream) const;
    // Pinned host staging for the FP8 rows one Prefill chunk gathers: at least
    // prefill_chunk * PleConfig::embed_dim bytes; null without PLE.
    [[nodiscard]] std::uint8_t* ple_staging() const noexcept { return ple_staging_pointer_; }
    [[nodiscard]] std::size_t ple_staging_bytes() const noexcept { return ple_staging_bytes_; }
    // Host rows of the next Prefill chunk; null without PLE.
    [[nodiscard]] execution::PleLookahead* ple_lookahead() const noexcept {
        return ple_lookahead_.get();
    }

private:
    std::vector<Tensor> ple_conv_states_;
    std::vector<Tensor> index_pages_;
    std::vector<Tensor> pooled_index_pages_;
    std::vector<Tensor> ple_records_;
    Tensor mtp_index_pages_;
    Tensor mtp_pooled_index_pages_;
    Tensor stream_ones_;
    std::unique_ptr<ReadAheadLanes> read_ahead_;
    std::vector<ops::QsaHotCacheLayer> hot_layers_;
    ops::QsaHotCacheScratch hot_scratch_;
    bool hot_stage_ = false;
    std::optional<PinnedHostBuffer> ple_staging_;
    std::uint8_t* ple_staging_pointer_ = nullptr;
    std::size_t ple_staging_bytes_     = 0;
    std::unique_ptr<execution::PleLookahead> ple_lookahead_;
};

} // namespace ninfer::models::qwen3_5
