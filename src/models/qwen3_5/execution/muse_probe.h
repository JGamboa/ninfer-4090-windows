#pragma once

// Qualification hook of the Muse text execution: a process-wide observer that receives named
// intermediate activations of a Prefill chunk or decode step (embedding output, every layer
// output, the final-norm hidden and the final logits) so a test can compare them with an
// independent oracle through the real Program. Unset (the default) costs one null check per
// layer. The observer runs on the Program's stream thread and may synchronize the stream.

#include "core/tensor.h"
#include "ninfer/ops/muse_attention.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::models::qwen3_5::execution {

struct MuseProbe {
    // `name` is "embedding", "layer" (layer index in `layer`), "final_norm" or "logits".
    // `first_position` is the absolute position of column 0; tensors are BF16 [width, columns].
    void (*observe)(void* user, const char* name, int layer, std::int64_t first_position,
                    const Tensor& value, cudaStream_t stream) = nullptr;
    void* user = nullptr;
    // Step observer for qualification of the decode and verify paths: `kind` is "decode" (one
    // column per lane) or "verify" (`width` = K+1 columns per lane, lane-major). `positions` is
    // I32 [width, lanes] (absolute cache positions; the dead tail of a verify row repeats the last
    // live position) and `logits` BF16 [rows, width*lanes] after the soft cap. Called after the
    // head, on the Program's stream thread; the observer may synchronize the stream, so it must
    // not be set while CUDA Graphs are enabled (a graph capture forbids synchronization).
    void (*observe_step)(void* user, const char* kind, int width, const Tensor& positions,
                         const Tensor& logits, cudaStream_t stream) = nullptr;
    void* step_user = nullptr;
    // Block-sparse global attention only: called after every global layer of a prefill chunk,
    // decode batch or verify batch, once that layer's K/V write, key-summary update and attention
    // are queued. `positions` is I32 [T,B], `rows` I32 [B] (block-table rows), `valid_columns`
    // (optional, I32 [B]) the live column count of a verify row; `cache` and `summary` are the
    // layer's paged KV view and its FP16 [128, R, N, 2] key-summary plane. A test uses it to check
    // that the summaries a later selection reads agree with the stored keys, whatever path
    // (prefill, prefix reuse, host restore, session restore) put them there. Same threading and
    // CUDA Graph restriction as observe_step.
    void (*observe_summary)(void* user, int layer, const Tensor& positions, const Tensor& rows,
                            const Tensor* valid_columns, const ops::MuseKvCacheView& cache,
                            const Tensor& summary, cudaStream_t stream) = nullptr;
    void* summary_user = nullptr;
};

void set_muse_probe(const MuseProbe& probe) noexcept;
[[nodiscard]] const MuseProbe& muse_probe() noexcept;

} // namespace ninfer::models::qwen3_5::execution
