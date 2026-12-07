#include "models/qwen3_5/execution/hyper_connection.h"

#include "models/qwen3_5/execution/linear.h"
#include "models/qwen3_5/execution/workspace.h"
#include "ninfer/ops/hyper_connection.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/ple.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::models::qwen3_5::execution {
namespace {

std::size_t linear_scratch(const LinearParameters& p, std::int32_t first, std::int32_t last) {
    return ops::linear_workspace_capacity_bytes(p.weight.qtype, p.weight.n, p.weight.k, p.policy,
                                                first, last);
}

} // namespace

void gated_residual(const TextConfig& config, const GatedResidualParameters& parameters,
                    const Tensor& x, Tensor& mixed, Tensor* inject, WorkspaceArena& workspace,
                    cudaStream_t stream) {
    if (!config.hyper_connection) { throw std::logic_error("gated residual without hyper-connections"); }
    if ((inject != nullptr) != parameters.inject.has_value()) {
        throw std::logic_error("gated residual inject operand does not match its weights");
    }
    const auto streams = static_cast<std::int32_t>(config.hyper_connection->streams);
    const std::int32_t tokens = x.ne[1];
    auto scope                = workspace.scope();
    auto roots = workspace::gated_residual(workspace, config, tokens, inject != nullptr);
    const Weight* inject_weight = inject != nullptr ? &parameters.inject->weight : nullptr;
    if (ops::hyper_gated_residual_supported(parameters.down.weight, inject_weight,
                                            parameters.up.weight, tokens)) {
        // Narrow calls (decode, verify): three launches, N never materialized.
        Tensor no_inject;
        ops::hyper_gated_residual(x, parameters.norm, parameters.down.weight, inject_weight,
                                  parameters.up.weight, config.rms_norm_eps, roots.hidden,
                                  roots.inv, inject != nullptr ? *inject : no_inject, mixed,
                                  stream);
        return;
    }
    ops::grouped_rmsnorm(x, parameters.norm, streams, config.rms_norm_eps, roots.normalized,
                         stream);
    project(roots.normalized, parameters.down, roots.down, workspace, stream);
    if (inject != nullptr) {
        project(roots.normalized, *parameters.inject, roots.inject_logits, workspace, stream);
    }
    Tensor no_inject;
    ops::hyper_connection_gates(roots.down, roots.inject_logits, streams, roots.hidden,
                                inject != nullptr ? *inject : no_inject, stream);
    project(roots.hidden, parameters.up, roots.logits, workspace, stream);
    ops::hyper_connection_mix(roots.normalized, roots.logits, streams, mixed, stream);
}

std::size_t gated_residual_scratch_bytes(const GatedResidualParameters& parameters,
                                         std::int32_t first, std::int32_t last) {
    std::size_t bytes = std::max(linear_scratch(parameters.down, first, last),
                                 linear_scratch(parameters.up, first, last));
    if (parameters.inject) {
        bytes = std::max(bytes, linear_scratch(*parameters.inject, first, last));
    }
    return bytes;
}

void ple_layer(const TextConfig& config, const PleParameters& parameters, const Tensor& rows,
               Tensor& x, const std::variant<PleSequenceState, PleSnapshotState, PleRecordState>& state,
               WorkspaceArena& workspace, cudaStream_t stream) {
    if (!config.hyper_connection || !config.ple) {
        throw std::logic_error("PLE layer without hyper-connections and PLE configuration");
    }
    const std::int32_t tokens  = x.ne[1];
    const std::int32_t streams = static_cast<std::int32_t>(config.hyper_connection->streams);
    if (rows.dtype != DType::U8 || rows.ne[0] != dimension(config.ple->embed_dim) ||
        rows.ne[1] != tokens) {
        throw std::invalid_argument("PLE rows must be U8 column slots [embed_dim, columns of x]: got dtype " +
                                    std::to_string(static_cast<int>(rows.dtype)) + " [" +
                                    std::to_string(rows.ne[0]) + "," + std::to_string(rows.ne[1]) +
                                    "] for x columns " + std::to_string(tokens));
    }
    auto scope = workspace.scope();
    auto roots = workspace::ple(workspace, config, tokens);
    ops::ple_dequantize(rows, parameters.table_scale, parameters.format, roots.embedding, stream);
    project(roots.embedding, parameters.key_projection, roots.key, workspace, stream);
    ops::grouped_rmsnorm(roots.key, parameters.key_norm, streams, config.rms_norm_eps,
                         roots.key_normalized, stream);
    project(roots.embedding, parameters.value_projection, roots.value, workspace, stream);
    ops::grouped_rmsnorm(x, parameters.query_norm, streams, config.rms_norm_eps, roots.query,
                         stream);
    ops::ple_gate(roots.key_normalized, roots.query, roots.value, streams, roots.gated, stream);
    ops::grouped_rmsnorm(roots.gated, parameters.conv_norm, streams, config.rms_norm_eps,
                         roots.gated_normalized, stream);
    if (const auto* sequence = std::get_if<PleSequenceState>(&state)) {
        Tensor state_out = sequence->out;
        ops::ple_conv_residual(roots.gated, roots.gated_normalized, parameters.convolution,
                               sequence->in, state_out, x, stream);
        return;
    }
    if (const auto* record = std::get_if<PleRecordState>(&state)) {
        if (record->width <= 0 || record->batch <= 0 || record->width * record->batch != tokens) {
            throw std::logic_error("PLE record binding does not match the aggregate columns");
        }
        const std::int32_t channels = x.ne[0];
        Tensor x_batch              = x.view({channels, record->width, record->batch});
        Tensor record_tensor        = record->record;
        ops::ple_conv_residual_record(
            roots.gated.view({channels, record->width, record->batch}),
            roots.gated_normalized.view({channels, record->width, record->batch}),
            parameters.convolution, record->pool, record->valid_columns, record->initial_slots,
            record_tensor, x_batch, stream);
        return;
    }
    const auto& snapshot = std::get<PleSnapshotState>(state);
    if (snapshot.width <= 0 || snapshot.batch <= 0 || snapshot.width * snapshot.batch != tokens) {
        throw std::logic_error("PLE snapshot binding does not match the aggregate columns");
    }
    const std::int32_t channels = x.ne[0];
    Tensor x_batch              = x.view({channels, snapshot.width, snapshot.batch});
    Tensor pool                 = snapshot.pool;
    ops::ple_conv_residual_snapshot(
        roots.gated.view({channels, snapshot.width, snapshot.batch}),
        roots.gated_normalized.view({channels, snapshot.width, snapshot.batch}),
        parameters.convolution, pool, snapshot.valid_columns, snapshot.initial_slots,
        snapshot.snapshot_base_slots, x_batch, stream);
}

std::size_t ple_scratch_bytes(const PleParameters& parameters, std::int32_t first,
                              std::int32_t last) {
    return std::max(linear_scratch(parameters.key_projection, first, last),
                    linear_scratch(parameters.value_projection, first, last));
}

} // namespace ninfer::models::qwen3_5::execution
