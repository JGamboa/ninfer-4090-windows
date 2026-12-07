#pragma once

// Qwen4 hyper-connection residual streams and the PLE layer (docs: the Qwen4 model reference
// added with the model; Ops: include/ninfer/ops/hyper_connection.h and ple.h). Free functions
// over tensors; TextContext owns the state they are bound to.

#include "core/arena.h"
#include "models/qwen3_5/execution/parameters.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <variant>

namespace ninfer::models::qwen3_5::execution {

/**
 * One gated residual over the [S*H,T] streams `x`:
 *
 *   N = grouped_rmsnorm(x); m = sigmoid(up * silu(down * N / S)); mixed = mean_s(m * N);
 *   inject = 2 * sigmoid(inject_weight * N / S)           (only when `inject` is non-null)
 *
 * `mixed` is the [H,T] block input. Temporaries are freed before returning.
 */
void gated_residual(const TextConfig& config, const GatedResidualParameters& parameters,
                    const Tensor& x, Tensor& mixed, Tensor* inject, WorkspaceArena& workspace,
                    cudaStream_t stream);

/// Largest transient Linear scratch of gated_residual over T in [first,last].
[[nodiscard]] std::size_t gated_residual_scratch_bytes(const GatedResidualParameters& parameters,
                                                       std::int32_t first, std::int32_t last);

/// Convolution window of one PLE call over a single sequence of T columns: the 9-column window
/// read ([S*H,9], zero for a new request) and the window written (may equal `in`).
struct PleSequenceState {
    Tensor in;
    Tensor out;
};

/// Windows of B independent sequences of `width` columns (ple_conv_residual_snapshot): the BF16
/// [S*H,9,slots] pool, valid columns I32 [B] (or empty), initial slots I32 [B] and the base
/// slots I32 [B] the per-column windows are written to.
struct PleSnapshotState {
    Tensor pool;
    Tensor valid_columns;
    Tensor initial_slots;
    Tensor snapshot_base_slots;
    std::int32_t width = 0;
    std::int32_t batch = 0;
};

/// Speculative verify: the pool is read only; `record` is the contiguous BF16 [C,W,B] buffer that
/// receives the normalized columns for the fold (ple_conv_residual_record).
struct PleRecordState {
    Tensor pool;
    Tensor valid_columns;
    Tensor initial_slots;
    Tensor record;
    std::int32_t width = 0;
    std::int32_t batch = 0;
};

/**
 * x += PLE(x, rows): rows are the host-gathered stored n-gram rows (`parameters.format`: FP8 or
 * IQ4_NL bytes) of the T columns of `x`, as U8 column slots [embed_dim,T] (the first
 * ple_column_bytes bytes of a slot are the rows). Updates the convolution window as `state` says.
 */
void ple_layer(const TextConfig& config, const PleParameters& parameters, const Tensor& rows,
               Tensor& x, const std::variant<PleSequenceState, PleSnapshotState, PleRecordState>& state,
               WorkspaceArena& workspace, cudaStream_t stream);

/// Largest transient Linear scratch of ple_layer over T in [first,last].
[[nodiscard]] std::size_t ple_scratch_bytes(const PleParameters& parameters, std::int32_t first,
                                            std::int32_t last);

} // namespace ninfer::models::qwen3_5::execution
