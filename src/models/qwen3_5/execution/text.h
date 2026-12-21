#pragma once
#include "models/qwen3_5/program/internal.h"


#include "core/arena.h"
#include "core/cyclic_kv_cache.h"
#include "models/qwen3_5/execution/muse_text.h"
#include "core/device.h"
#include "core/gdn_replay_records.h"
#include "core/linear_attention_state.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/softmax_attention.h"
#include "ninfer/ops/sparse_moe.h"
#include "models/qwen3_5/state/decoder_state.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"
#include "models/qwen3_5/program/round_buffers.h"
#include "models/qwen3_5/execution/ple_state.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace ninfer::models::qwen3_5::execution {

using Phase = qwen3_5::TextPhase;

enum class GdnStateAction : std::uint8_t {
    UpdateInPlace,
    RecordForReplay,
};

// The widest decode call of a dense model that reads ahead (dense_read_ahead_columns), in columns.
// One: at the four columns of an MTP verify round the lane measured +1.2% on a chat prompt and
// -1.7% on an edit prompt, and wider calls lose.
inline constexpr int kDenseReadAheadMaxColumns = 1;

// The widest decode call whose layers read their weights ahead on the Program's lanes, 0 for a
// model that does not: the dense layers of ternary (T5) weights, see run_layers.
[[nodiscard]] int dense_read_ahead_columns(const Parameters& parameters);

struct NullTap {
    static constexpr bool enabled = false;
};

struct PrefillChunkResult {
    std::uint32_t processed_tokens = 0;
    bool finalized                 = false;
    runtime::ExecutionTiming timing;
};

struct DFlashFeatureSink {
    static constexpr bool enabled = true;
    using PrefillConsumer         = std::function<void(const Tensor&, const Tensor&, bool)>;

    Tensor* features                  = nullptr;
    Tensor* positions                 = nullptr;
    Tensor* batch_features            = nullptr;
    const Tensor* batch_lanes         = nullptr;
    const Tensor* batch_valid_columns = nullptr;
    std::int32_t batch_width          = 0;
    std::int32_t batch_size           = 0;
    std::span<const std::uint32_t> layers;
    PrefillConsumer consume_prefill;
    std::uint32_t captured_mask = 0;
    std::int32_t active_tokens  = 0;

    void begin(const Tensor& value);
    void capture_layer(int layer, const Tensor& value, cudaStream_t stream);
    void capture_positions(const Tensor& source, cudaStream_t stream);
    void consume_prefill_chunk(std::int32_t tokens, bool rewrite_checkpoint);
};

class VisionPrefillSession;

class TextContext {
public:
    TextContext(DeviceContext& ctx, const execution::Parameters& weights, WorkspaceArena& work,
                qwen3_5::PagedKVCacheView kv, LinearAttentionStatePool& state,
                qwen3_5::RoundState& io, Tensor& prefill_hidden, std::uint32_t prefill_chunk,
                std::uint32_t text_kv_base,
                qwen3_5::PagedKVCacheView mtp_kv           = qwen3_5::PagedKVCacheView(),
                const qwen3_5::PagedKVCache* batch_text_kv = nullptr,
                const qwen3_5::PagedKVCache* batch_mtp_kv  = nullptr);
    ~TextContext();

    TextContext(const TextContext&)            = delete;
    TextContext& operator=(const TextContext&) = delete;

    void set_proposal_head(const LinearParameters* weight, const std::int32_t* ids,
                           int count) noexcept {
        proposal_head_     = weight;
        proposal_head_ids_ = ids;
        proposal_head_n_   = count;
    }

    void set_sampling(const ops::SamplingConfig* config) noexcept { sampling_config_ = config; }

    void set_prefill_split_frontier(std::int64_t position) noexcept {
        prefill_split_frontier_ = position;
    }

    void set_rewrite_checkpoint_hidden_output(Tensor* output) noexcept {
        rewrite_checkpoint_hidden_output_ = output;
    }

    void set_mtp_proposal_extent(std::uint32_t extent) noexcept { mtp_proposal_extent_ = extent; }

    // Qwen4: PLE state/staging/rows, QSA index planes and the stream broadcast operand. Required
    // (and only used) when the model has hyper-connections; borrowed for the context's life.
    void set_qwen4_runtime(const Qwen4Runtime* runtime) noexcept { qwen4_ = runtime; }

    // The decode passes' weight read-ahead lanes of a dense model (Program state, borrowed for
    // the context's life); null where a pass has none. A Qwen4 pass takes its lanes from the
    // Qwen4 runtime.
    void set_read_ahead(ReadAheadLanes* lanes) noexcept { read_ahead_ = lanes; }

    // Muse Glimmer: the sliding-window K/V rings (one slot per StateImage slot, owned by the
    // Program's StateImage pool); required for a Muse model, ignored otherwise.
    void set_muse_rings(CyclicKVCache* rings) noexcept { muse_rings_ = rings; }

    void set_linear_state_slots(std::int32_t source_slot, std::int32_t destination_slot);
    void set_gdn_state_action(GdnStateAction action, const GdnReplayRecords* replay_records);

    [[nodiscard]] const LinearParameters* proposal_head() const noexcept { return proposal_head_; }

    [[nodiscard]] const std::int32_t* proposal_head_ids() const noexcept {
        return proposal_head_ids_;
    }

    [[nodiscard]] int proposal_head_n() const noexcept { return proposal_head_n_; }

    [[nodiscard]] PrefillChunkResult prefill_chunk(std::span<const int> full_ids,
                                                   std::uint32_t begin,
                                                   std::uint32_t nominal_length,
                                                   bool finalize_at_end);
    [[nodiscard]] PrefillChunkResult prefill_chunk(std::span<const int> full_ids,
                                                   std::uint32_t begin,
                                                   std::uint32_t nominal_length,
                                                   bool finalize_at_end, DFlashFeatureSink& sink);
    [[nodiscard]] PrefillChunkResult
    prefill_chunk(const qwen3_5::PreparedPromptData& input, std::uint32_t begin,
                  std::uint32_t nominal_length, VisionPrefillSession& vision, bool finalize_at_end);
    [[nodiscard]] PrefillChunkResult prefill_chunk(const qwen3_5::PreparedPromptData& input,
                                                   std::uint32_t begin,
                                                   std::uint32_t nominal_length,
                                                   VisionPrefillSession& vision,
                                                   bool finalize_at_end, DFlashFeatureSink& sink);
    void ordinary_decode_batch(const Tensor& ids, const Tensor& cache_positions,
                               const Tensor& rope_positions, const Tensor& kv_table_rows,
                               const Tensor& linear_state_source_slots,
                               const Tensor& linear_state_destination_slots,
                               ops::CausalAttentionExecutionEnvelope envelope, Tensor& hidden,
                               Tensor& logits);
    void target_verify_batch(const Tensor& ids, const Tensor& cache_positions,
                             const Tensor& rope_positions, const Tensor& valid_columns,
                             const Tensor& kv_table_rows, const Tensor& linear_state_source_slots,
                             ops::CausalAttentionExecutionEnvelope envelope, Tensor& hidden,
                             Tensor& logits, Tensor& target_tokens);
    void target_verify_batch(const Tensor& ids, const Tensor& cache_positions,
                             const Tensor& rope_positions, const Tensor& valid_columns,
                             const Tensor& kv_table_rows, const Tensor& linear_state_source_slots,
                             ops::CausalAttentionExecutionEnvelope envelope, Tensor& hidden,
                             Tensor& logits, Tensor& target_tokens, DFlashFeatureSink& sink);
    void mtp_forward_decode_batch(const Tensor& ids, const Tensor& hidden,
                                  const Tensor& cache_positions, const Tensor& rope_positions,
                                  const Tensor& valid_columns, const Tensor& kv_table_rows,
                                  ops::CausalAttentionExecutionEnvelope envelope,
                                  Tensor& mtp_hidden);
    void mtp_propose_batch(const Tensor& hidden, Tensor& logits, Tensor& draft_tokens);
    void mtp_forward_batch(const Tensor& ids, const Tensor& hidden, const Tensor& positions,
                           ops::CausalAttentionExecutionEnvelope envelope, Tensor& mtp_hidden,
                           int logits_column, Tensor* logits, Tensor* draft_token,
                           const Tensor* explicit_rope_positions = nullptr,
                           const Tensor* input_embeddings        = nullptr);
    void mtp_forward_ar_step(const Tensor& token, const Tensor& previous_hidden,
                             const Tensor& position, ops::CausalAttentionExecutionEnvelope envelope,
                             Tensor& mtp_hidden, Tensor& logits, Tensor& draft_token);
private:
    [[nodiscard]] bool mtp_enabled() const noexcept {
        return mtp_kv_.valid() || batch_mtp_kv_ != nullptr;
    }

    // Muse Glimmer (muse_context.cpp). Prefill advances one chunk; the ring slot is the
    // destination StateImage slot, the global block-table row is io_.text_kv_table_row.
    [[nodiscard]] MuseLayerGeometry muse_geometry(std::size_t layer) const;
    [[nodiscard]] ops::MuseKvCacheView muse_cache_view(std::size_t layer) const;
    void muse_run_layers(Tensor& x, std::int32_t tokens, std::int32_t batch,
                         const Tensor& positions, const Tensor& ring_rows, const Tensor& kv_rows,
                         std::uint32_t max_keys, const Tensor* valid_columns = nullptr,
                         DFlashFeatureSink* sink = nullptr);
    void muse_embed(const Tensor& ids, Tensor& x);
    void muse_head(const Tensor& normalized, Tensor& logits);
    [[nodiscard]] PrefillChunkResult muse_prefill(std::span<const int> ids, std::uint32_t base,
                                                  bool finalize_at_end,
                                                  DFlashFeatureSink* sink = nullptr);
    // One speculative verify block of W = ids.ne[0] columns per row through the Muse layers:
    // hidden [H,W,B] is the final-norm output, logits [V,W,B] the soft-capped head, target_tokens
    // the per-column argmax. `ring_rows` are the StateImage slots of the rows' sliding rings
    // (already materialized: source == destination). Columns t >= valid_columns[b] do not write any
    // cache. With a sink, the residual stream after every tapped layer is published to it.
    void muse_verify_batch(const Tensor& ids, const Tensor& cache_positions,
                           const Tensor& valid_columns, const Tensor& kv_table_rows,
                           const Tensor& ring_rows, ops::CausalAttentionExecutionEnvelope envelope,
                           Tensor& hidden, Tensor& logits, Tensor& target_tokens,
                           DFlashFeatureSink* sink);
    void muse_decode_batch(const Tensor& ids, const Tensor& cache_positions,
                           const Tensor& kv_table_rows, const Tensor& state_destination_slots,
                           ops::CausalAttentionExecutionEnvelope envelope, Tensor& hidden,
                           Tensor& logits);

    // Causal attention over the dense route (append + attend) for [D,Hq,T] operands.
    void dense_causal_attention(const Tensor& qn, const Tensor& kn, const Tensor& v, Tensor& a,
                                int fidx);
    void attn_mix(const BlockParameters& weights, Tensor& x, int index, Phase phase);
    void gdn_mix(const BlockParameters& weights, Tensor& x, int index, Phase phase);
    // Convolution, recurrence and gated output norm of one GDN layer from its (normalized or
    // mixed) input `h` and gating controls; returns the normalized output [value_width,T].
    [[nodiscard]] Tensor gdn_core(const GdnParameters& p, const Tensor& h, const Tensor& g,
                                  const Tensor& beta, int gidx, Phase phase);
    void mlp_tail(const BlockParameters& weights, Tensor& x, Phase phase,
                  const ops::SparseMoeHints& hints);
    [[nodiscard]] ops::SparseMoeHints next_projection_hints(int layer) const;
    void run_layers(Tensor& x, Phase phase);

    // Qwen4 hyper-connection path (text_hyper.cpp); `x` is the [S*H,T] residual stream state.
    [[nodiscard]] bool hyper() const noexcept { return config_.hyper_connection.has_value(); }
    // Embeds `ids` and starts every stream from the embedding. Vision: `visual_indices` (I32 [V],
    // columns of this call) and `visual_embeddings` ([H,V]) overwrite those embedding columns
    // before the broadcast, so every stream starts from the visual embedding (the PLE still
    // hashes the placeholder id).
    void hyper_embed(const Tensor& ids, Tensor& x, Tensor& embedded,
                     const Tensor* visual_indices = nullptr,
                     const Tensor* visual_embeddings = nullptr);
    void hyper_layers(Tensor& x, Phase phase);
    void hyper_block(const BlockParameters& block, Tensor& x, Phase phase, std::size_t layer,
                     int compact, std::uint32_t& ple_index);
    // Both mixers end with their output projection and the injection of its result into the
    // streams `x` with the weights `inject`; `y` is the projection's scratch.
    void hyper_attention(const AttentionParameters& p, const Tensor& u, Tensor& y, int fidx,
                         const Tensor& inject, Tensor& x);
    void hyper_gdn(const GdnParameters& p, const Tensor& u, Tensor& y, int gidx, Phase phase,
                   const Tensor& inject, Tensor& x);
    void hyper_project_inject(const Tensor& input, const LinearParameters& output, Tensor& y,
                              const Tensor& inject, Tensor& x);
    // Hashes the PLE rows of prompt columns [begin, begin+len) on the host and uploads them to
    // `rows` (FP8 [embed_dim,len]) through the pinned staging buffer.
    void hyper_stage_ple_rows(std::span<const int> prompt, std::uint32_t begin, std::int32_t len,
                              Tensor& rows);
    // Queues the OS page-in of the PLE rows of the prompt columns [begin, begin+len) (the next
    // chunk) so its hyper_stage_ple_rows does not wait on storage; clipped to the prompt.
    void hyper_prefetch_ple_rows(std::span<const int> prompt, std::uint32_t begin,
                                 std::uint32_t len);
    void hyper_ple(const PleParameters& p, std::uint32_t ple_index, Tensor& x, Phase phase);
    // Final stream mixer of the carried streams: mixed [H,T] feeds the output head.
    void hyper_final(const Tensor& streams, Tensor& mixed);
    // Publishes the carried (pre-mixer) streams of x into `destination` [S*H,T].
    void hyper_publish_carried(const Tensor& x, Tensor& destination);
    template <class Tap>
    void run_layers(Tensor& x, Phase phase, Tap& tap);
    template <class Tap>
    void target_verify_batch_impl(const Tensor& ids, const Tensor& cache_positions,
                                  const Tensor& rope_positions, const Tensor& valid_columns,
                                  const Tensor& kv_table_rows,
                                  const Tensor& linear_state_source_slots,
                                  ops::CausalAttentionExecutionEnvelope envelope, Tensor& hidden,
                                  Tensor& logits, Tensor& target_tokens, Tap& tap);

    // Qwen4 draft (text_hyper.cpp): stem over the target's carried streams, then the one hyper
    // block on the MTP cache; `streams` receives the draft's pre-mixer [S*H,T] streams.
    void hyper_mtp_core(const Tensor& ids, const Tensor& hidden, const Tensor* input_embeddings,
                        Tensor& streams);
    [[nodiscard]] PagedKVBatchLayerView attention_cache_view(int fidx) const;

    void mtp_forward_stem(const Tensor& ids, const Tensor& hidden, const Tensor* input_embeddings,
                          Tensor& x, Tensor& ah);
    void mtp_forward_tail(Tensor& x, const Tensor& ah, const Tensor& positions,
                          const Tensor& rope_positions,
                          ops::CausalAttentionExecutionEnvelope envelope, Tensor& mtp_hidden);
    void mtp_forward_core(const Tensor& ids, const Tensor& hidden, const Tensor& positions,
                          const Tensor& rope_positions,
                          ops::CausalAttentionExecutionEnvelope envelope, Tensor& mtp_hidden,
                          const Tensor* input_embeddings);
    void mtp_prefill_chunk(const Tensor& ids, const Tensor& hidden, const Tensor* input_embeddings,
                           const Tensor& positions, const Tensor& rope_positions,
                           ops::CausalAttentionExecutionEnvelope envelope, bool final_chunk,
                           Tensor* final_hidden, Tensor* logits, Tensor* draft_token);
    void proposal_argmax(const Tensor& hidden, Tensor& logits, Tensor& proposal_tokens);

    struct MultimodalPrefill {
        std::span<const int> token_ids;
        std::span<const std::int32_t> positions;
        VisionPrefillSession* vision = nullptr;
        std::uint32_t begin          = 0;
        std::int32_t rope_delta      = 0;
    };

    struct TextPrefill {
        std::span<const int> token_ids;
        std::uint32_t begin = 0;
    };

    template <class Tap>
    [[nodiscard]] PrefillChunkResult
    prefill_impl(std::span<const int> ids, const TextPrefill* text_prefill,
                 const MultimodalPrefill* multimodal, Tap& tap, bool finalize_at_end);
    DeviceContext& ctx_;
    const Parameters& parameters_;
    const TextConfig& config_;
    WorkspaceArena& work_;
    qwen3_5::PagedKVCacheView kv_;
    qwen3_5::PagedKVCacheView mtp_kv_;
    const qwen3_5::PagedKVCache* batch_text_kv_ = nullptr;
    const qwen3_5::PagedKVCache* batch_mtp_kv_  = nullptr;
    LinearAttentionStatePool& state_;
    qwen3_5::RoundState& io_;
    Tensor& prefill_hidden_;
    std::uint32_t prefill_chunk_;
    std::uint32_t text_kv_base_;
    const Tensor* active_cache_positions_                                          = nullptr;
    const Tensor* active_rope_positions_                                           = nullptr;
    const Tensor* active_kv_table_rows_                                            = nullptr;
    const Tensor* active_linear_state_source_slots_                                = nullptr;
    const Tensor* active_linear_state_destination_slots_                           = nullptr;
    const Tensor* active_valid_columns_                                            = nullptr;
    const Tensor* active_backend_kv_table_rows_                                    = nullptr;
    const ops::CausalAttentionExecutionEnvelope* active_causal_attention_envelope_ = nullptr;
    std::int32_t active_sequence_batch_                                            = 0;
    std::int32_t active_sequence_width_                                            = 0;
    std::int32_t rope_delta_                                                       = 0;
    std::int32_t linear_state_source_slot_                                         = 0;
    std::int32_t linear_state_destination_slot_                                    = 0;
    GdnStateAction gdn_state_action_          = GdnStateAction::UpdateInPlace;
    const GdnReplayRecords* replay_records_   = nullptr;
    std::int64_t prefill_split_frontier_      = -1;
    Tensor* rewrite_checkpoint_hidden_output_ = nullptr;
    std::uint32_t mtp_proposal_extent_        = 0;

    const Weight* embed_                        = nullptr;
    const Tensor* final_norm_                   = nullptr;
    const LinearParameters* lm_head_            = nullptr;
    const LinearParameters* proposal_head_      = nullptr;
    const std::int32_t* proposal_head_ids_      = nullptr;
    int proposal_head_n_                        = 0;
    const ops::SamplingConfig* sampling_config_ = nullptr;
    const MtpParameters* mtp_                   = nullptr;
    const Qwen4Runtime* qwen4_                  = nullptr;
    ReadAheadLanes* read_ahead_                 = nullptr;
    const Tensor* active_ple_rows_              = nullptr;
    // True while the draft's hyper block runs: attention then addresses the MTP cache and its
    // index plane instead of the Main layer `fidx`.
    bool mtp_block_ = false;
    CyclicKVCache* muse_rings_ = nullptr;
    std::int64_t muse_probe_position_ = 0;
};

// Transient workspace of a Muse text pass (one layer's scratch at the wider of the two layer
// kinds) for `tokens` columns per row, `batch` rows and at most `max_keys` visible keys.
// `global_attention` is the Program's startup-fixed global-layer attention (exact or block-sparse).
[[nodiscard]] std::size_t muse_text_workspace_bytes(const TextConfig& config, std::int32_t tokens,
                                                    std::int32_t batch, std::uint32_t max_keys,
                                                    const GlobalAttentionOptions& global_attention);

} // namespace ninfer::models::qwen3_5::execution
