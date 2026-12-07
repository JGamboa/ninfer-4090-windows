#pragma once

// Phase allocations shared by actual execution and startup sizing.

#include "core/arena.h"
#include "core/layout.h"
#include "models/qwen3_5/execution/parameters.h"

#include <cstdint>

namespace ninfer::models::qwen3_5::execution::workspace {

template <class Allocator>
Tensor matrix(Allocator& allocator, DType dtype, std::int32_t rows, std::int32_t tokens) {
    return allocator.alloc(dtype, {rows, tokens});
}

template <class Allocator>
Tensor vector(Allocator& allocator, DType dtype, std::int32_t elements) {
    return allocator.alloc(dtype, {elements});
}

struct TextPrefillRoots {
    Tensor ids;
    Tensor positions;
    Tensor rope_positions;
    Tensor residual;
    Tensor scatter_indices;
    // Qwen4 only: the token embedding before its stream broadcast, and the FP8 PLE rows the
    // chunk's host gather uploads.
    Tensor embedded;
    Tensor ple_rows;
};

template <class Allocator>
TextPrefillRoots text_prefill_roots(Allocator& allocator, const TextConfig& config,
                                    std::int32_t tokens, std::int32_t rope_axes,
                                    std::int32_t scatter_tokens) {
    TextPrefillRoots out;
    out.ids       = vector(allocator, DType::I32, tokens);
    out.positions = vector(allocator, DType::I32, tokens);
    if (rope_axes != 0) { out.rope_positions = matrix(allocator, DType::I32, tokens, rope_axes); }
    out.residual = matrix(allocator, DType::BF16, dimension(config.residual_width()), tokens);
    if (scatter_tokens != 0) {
        out.scatter_indices = vector(allocator, DType::I32, scatter_tokens);
    }
    if (config.hyper_connection) {
        out.embedded = matrix(allocator, DType::BF16, dimension(config.hidden_size), tokens);
        if (config.ple) {
            out.ple_rows = matrix(allocator, DType::FP8_E4M3FN, dimension(config.ple->embed_dim),
                                  tokens);
        }
    }
    return out;
}

// Qwen4 ordinary-decode roots: the [S*H,columns] residual streams and the embedding they start
// from (the Program's decode PLE rows are ingress, not workspace).
struct HyperDecodeRoots {
    Tensor streams;
    Tensor embedded;
};

template <class Allocator>
HyperDecodeRoots hyper_decode_roots(Allocator& allocator, const TextConfig& config,
                                    std::int32_t columns) {
    return {matrix(allocator, DType::BF16, dimension(config.residual_width()), columns),
            matrix(allocator, DType::BF16, dimension(config.hidden_size), columns)};
}

// ---- Qwen4 hyper-connection blocks ----------------------------------------------------------
// One block allocates, in order and each stage in its own scope: the PLE stage (when the layer
// has one), then for the mixer and for the FFN: mixed + inject, the gated-residual temporaries
// (freed before the mixer runs), and the branch output y with the branch's own roots.

struct GatedResidualRoots {
    Tensor normalized;
    Tensor down;
    Tensor inject_logits; // absent on the final mixer
    Tensor hidden;
    Tensor logits;
    Tensor inv; // FP32 [S,T] group statistics of the fused narrow-T route
};

template <class Allocator>
GatedResidualRoots gated_residual(Allocator& allocator, const TextConfig& config,
                                  std::int32_t tokens, bool inject) {
    const auto& hc    = *config.hyper_connection;
    const auto width  = dimension(config.residual_width());
    GatedResidualRoots out;
    out.normalized = matrix(allocator, DType::BF16, width, tokens);
    out.down       = matrix(allocator, DType::BF16, dimension(hc.lowrank), tokens);
    if (inject) {
        out.inject_logits = matrix(allocator, DType::BF16, dimension(hc.streams), tokens);
    }
    out.hidden = matrix(allocator, DType::BF16, dimension(hc.lowrank), tokens);
    out.logits = matrix(allocator, DType::BF16, width, tokens);
    out.inv    = matrix(allocator, DType::FP32, dimension(hc.streams), tokens);
    return out;
}

struct HyperBranchRoots {
    Tensor mixed;  // block input u [H,T]
    Tensor inject; // FP32 [S,T]
};

template <class Allocator>
HyperBranchRoots hyper_branch(Allocator& allocator, const TextConfig& config,
                              std::int32_t tokens) {
    return {matrix(allocator, DType::BF16, dimension(config.hidden_size), tokens),
            matrix(allocator, DType::FP32, dimension(config.hyper_connection->streams), tokens)};
}

// Branch output y [H,T].
template <class Allocator>
Tensor hyper_output(Allocator& allocator, const TextConfig& config, std::int32_t tokens) {
    return matrix(allocator, DType::BF16, dimension(config.hidden_size), tokens);
}

struct HyperAttentionRoots {
    Tensor query;
    Tensor gate;
    Tensor key;
    Tensor value;
    Tensor normalized_query;
    Tensor normalized_key;
    Tensor attention;
    Tensor index_key;
};

template <class Allocator>
HyperAttentionRoots hyper_attention(Allocator& allocator, const TextConfig& config,
                                    std::int32_t tokens) {
    const auto& a = *config.attention;
    return {
        matrix(allocator, DType::BF16, dimension(a.query_width()), tokens),
        matrix(allocator, DType::BF16, dimension(a.query_width()), tokens),
        matrix(allocator, DType::BF16, dimension(a.key_width()), tokens),
        matrix(allocator, DType::BF16, dimension(a.key_width()), tokens),
        matrix(allocator, DType::BF16, dimension(a.query_width()), tokens),
        matrix(allocator, DType::BF16, dimension(a.key_width()), tokens),
        matrix(allocator, DType::BF16, dimension(a.query_width()), tokens),
        matrix(allocator, DType::BF16, dimension(config.qsa->index_head_dim), tokens),
    };
}

// Sparse (beyond the dense-equivalent extent) QSA selection operands.
struct QsaSelectionRoots {
    Tensor index_query;
    Tensor prepared_query;
    Tensor selected;
    Tensor counts;
};

template <class Allocator>
QsaSelectionRoots qsa_selection(Allocator& allocator, const TextConfig& config,
                                std::int32_t tokens) {
    const auto& q       = *config.qsa;
    const auto width    = dimension(std::uint64_t(q.index_heads) * q.index_head_dim);
    const auto selected = dimension(std::uint64_t(q.budget / q.compress_ratio) * q.compress_ratio +
                                    q.compress_ratio - 1);
    return {matrix(allocator, DType::BF16, width, tokens),
            matrix(allocator, DType::BF16, width, tokens),
            matrix(allocator, DType::I32, selected, tokens),
            vector(allocator, DType::I32, tokens)};
}

struct HyperGdnRoots {
    Tensor g;
    Tensor beta;
};

template <class Allocator>
HyperGdnRoots hyper_gdn_control(Allocator& allocator, const TextConfig& config,
                                std::int32_t tokens) {
    return {
        matrix(allocator, DType::FP32, dimension(config.gdn->linear_num_value_heads), tokens),
        matrix(allocator, DType::FP32, dimension(config.gdn->linear_num_value_heads), tokens),
    };
}

struct PleRoots {
    Tensor embedding;
    Tensor key;
    Tensor key_normalized;
    Tensor value;
    Tensor query;
    Tensor gated;
    Tensor gated_normalized;
};

template <class Allocator>
PleRoots ple(Allocator& allocator, const TextConfig& config, std::int32_t tokens) {
    const auto width = dimension(config.residual_width());
    return {
        matrix(allocator, DType::BF16, dimension(config.ple->embed_dim), tokens),
        matrix(allocator, DType::BF16, width, tokens),
        matrix(allocator, DType::BF16, width, tokens),
        matrix(allocator, DType::BF16, dimension(config.hidden_size), tokens),
        matrix(allocator, DType::BF16, width, tokens),
        matrix(allocator, DType::BF16, width, tokens),
        matrix(allocator, DType::BF16, width, tokens),
    };
}

template <class Allocator>
Tensor visual_scatter_indices(Allocator& allocator, std::int32_t tokens) {
    return vector(allocator, DType::I32, tokens);
}

struct TextAttentionProjectionRoots {
    Tensor hidden;
    Tensor query;
    Tensor gate;
    Tensor key;
    Tensor value;
};

template <class Allocator>
TextAttentionProjectionRoots
text_attention_projection(Allocator& allocator, const TextConfig& config, std::int32_t tokens) {
    return {
        matrix(allocator, DType::BF16, dimension(config.hidden_size), tokens),
        matrix(allocator, DType::BF16, dimension(config.attention->query_width()), tokens),
        matrix(allocator, DType::BF16, dimension(config.attention->query_width()), tokens),
        matrix(allocator, DType::BF16, dimension(config.attention->key_width()), tokens),
        matrix(allocator, DType::BF16, dimension(config.attention->key_width()), tokens),
    };
}

struct TextAttentionResultRoots {
    Tensor normalized_query;
    Tensor normalized_key;
    Tensor attention;
};

template <class Allocator>
TextAttentionResultRoots text_attention_results(Allocator& allocator, const TextConfig& config,
                                                std::int32_t tokens) {
    return {
        matrix(allocator, DType::BF16, dimension(config.attention->query_width()), tokens),
        matrix(allocator, DType::BF16, dimension(config.attention->key_width()), tokens),
        matrix(allocator, DType::BF16, dimension(config.attention->query_width()), tokens),
    };
}

struct GdnControlRoots {
    Tensor hidden;
    Tensor g;
    Tensor beta;
};

template <class Allocator>
GdnControlRoots gdn_control(Allocator& allocator, const TextConfig& config, std::int32_t tokens) {
    return {
        matrix(allocator, DType::BF16, dimension(config.hidden_size), tokens),
        matrix(allocator, DType::FP32, dimension(config.gdn->linear_num_value_heads), tokens),
        matrix(allocator, DType::FP32, dimension(config.gdn->linear_num_value_heads), tokens),
    };
}

struct GdnProjectionRoots {
    Tensor output_gate;
    Tensor query;
    Tensor key;
    Tensor value;
};

template <class Allocator>
GdnProjectionRoots gdn_projection(Allocator& allocator, const TextConfig& config,
                                  std::int32_t tokens) {
    return {
        matrix(allocator, DType::BF16, dimension(config.gdn->value_width()), tokens),
        matrix(allocator, DType::BF16, dimension(config.gdn->key_width()), tokens),
        matrix(allocator, DType::BF16, dimension(config.gdn->key_width()), tokens),
        matrix(allocator, DType::BF16, dimension(config.gdn->value_width()), tokens),
    };
}

template <class Allocator>
Tensor gdn_prefill_conv(Allocator& allocator, const TextConfig& config, std::int32_t tokens) {
    return matrix(allocator, DType::BF16, dimension(config.gdn->conv_channels()), tokens);
}

template <class Allocator>
Tensor gdn_recurrent_output(Allocator& allocator, const TextConfig& config, std::int32_t tokens) {
    return matrix(allocator, DType::BF16, dimension(config.gdn->value_width()), tokens);
}

template <class Allocator>
Tensor gdn_normalized_output(Allocator& allocator, const TextConfig& config, std::int32_t tokens) {
    return matrix(allocator, DType::BF16, dimension(config.gdn->value_width()), tokens);
}

template <class Allocator>
Tensor post_mixer_hidden(Allocator& allocator, const TextConfig& config, std::int32_t tokens) {
    return matrix(allocator, DType::BF16, dimension(config.hidden_size), tokens);
}

// Qwen4 draft stem: the embedding, its normalized form, the normalized S*H target streams and the
// embedding projection that is broadcast into every stream.
struct HyperMtpStemRoots {
    Tensor embedding;
    Tensor normalized_embedding;
    Tensor normalized_hidden;
    Tensor projected_embedding;
};

template <class Allocator>
HyperMtpStemRoots hyper_mtp_stem(Allocator& allocator, const TextConfig& config,
                                 std::int32_t tokens, bool allocate_embedding) {
    HyperMtpStemRoots out;
    if (allocate_embedding) {
        out.embedding = matrix(allocator, DType::BF16, dimension(config.hidden_size), tokens);
    }
    out.normalized_embedding =
        matrix(allocator, DType::BF16, dimension(config.hidden_size), tokens);
    out.normalized_hidden = matrix(allocator, DType::BF16, dimension(config.residual_width()), tokens);
    out.projected_embedding =
        matrix(allocator, DType::BF16, dimension(config.hidden_size), tokens);
    return out;
}

struct MtpStemRoots {
    Tensor embedding;
    Tensor normalized_embedding;
    Tensor normalized_hidden;
    Tensor packed_input;
    Tensor residual;
    Tensor attention_hidden;
};

template <class Allocator>
MtpStemRoots mtp_stem(Allocator& allocator, const TextConfig& config, std::int32_t tokens,
                      bool allocate_embedding) {
    MtpStemRoots out;
    if (allocate_embedding) {
        out.embedding = matrix(allocator, DType::BF16, dimension(config.hidden_size), tokens);
    }
    out.normalized_embedding =
        matrix(allocator, DType::BF16, dimension(config.hidden_size), tokens);
    out.normalized_hidden = matrix(allocator, DType::BF16, dimension(config.hidden_size), tokens);
    out.packed_input = matrix(allocator, DType::BF16, dimension(2ULL * config.hidden_size), tokens);
    out.residual     = matrix(allocator, DType::BF16, dimension(config.hidden_size), tokens);
    out.attention_hidden = matrix(allocator, DType::BF16, dimension(config.hidden_size), tokens);
    return out;
}

struct MtpAttentionProjectionRoots {
    Tensor query;
    Tensor key;
    Tensor gate;
    Tensor value;
};

template <class Allocator>
MtpAttentionProjectionRoots mtp_attention_projection(Allocator& allocator, const TextConfig& config,
                                                     std::int32_t tokens) {
    return {
        matrix(allocator, DType::BF16, dimension(config.attention->query_width()), tokens),
        matrix(allocator, DType::BF16, dimension(config.attention->key_width()), tokens),
        matrix(allocator, DType::BF16, dimension(config.attention->query_width()), tokens),
        matrix(allocator, DType::BF16, dimension(config.attention->key_width()), tokens),
    };
}

struct MtpAttentionResultRoots {
    Tensor normalized_query;
    Tensor normalized_key;
    Tensor attention;
};

template <class Allocator>
MtpAttentionResultRoots mtp_attention_results(Allocator& allocator, const TextConfig& config,
                                              std::int32_t tokens) {
    return {
        matrix(allocator, DType::BF16, dimension(config.attention->query_width()), tokens),
        matrix(allocator, DType::BF16, dimension(config.attention->key_width()), tokens),
        matrix(allocator, DType::BF16, dimension(config.attention->query_width()), tokens),
    };
}

struct MtpPostAttentionRoots {
    Tensor output;
    Tensor post_mixer_hidden;
};

template <class Allocator>
MtpPostAttentionRoots mtp_post_attention(Allocator& allocator, const TextConfig& config,
                                         std::int32_t tokens) {
    return {
        matrix(allocator, DType::BF16, dimension(config.hidden_size), tokens),
        matrix(allocator, DType::BF16, dimension(config.hidden_size), tokens),
    };
}

struct DFlashContextRoots {
    Tensor projected;
    Tensor normalized;
};

template <class Allocator>
DFlashContextRoots dflash_context(Allocator& allocator, const TextConfig& target,
                                  const DraftConfig& config, std::int32_t tokens) {
    return {
        matrix(allocator, DType::BF16, dimension(target.hidden_size), tokens),
        matrix(allocator, DType::BF16, dimension(target.hidden_size), tokens),
    };
}

struct DFlashContextLayerRoots {
    Tensor key_raw;
    Tensor value;
    Tensor key;
};

template <class Allocator>
DFlashContextLayerRoots dflash_context_layer(Allocator& allocator, const TextConfig& target,
                                             const DraftConfig& config, std::int32_t tokens) {
    return {
        matrix(allocator, DType::BF16, dimension(config.attention.key_width()), tokens),
        matrix(allocator, DType::BF16, dimension(config.attention.key_width()), tokens),
        matrix(allocator, DType::BF16, dimension(config.attention.key_width()), tokens),
    };
}

struct DFlashProposalRoots {
    Tensor ids;
    Tensor positions;
    Tensor residual;
};

template <class Allocator>
DFlashProposalRoots dflash_proposal(Allocator& allocator, const TextConfig& target,
                                    const DraftConfig& config, std::int32_t tokens) {
    return {
        vector(allocator, DType::I32, tokens),
        vector(allocator, DType::I32, tokens),
        matrix(allocator, DType::BF16, dimension(target.hidden_size), tokens),
    };
}

struct DFlashAttentionRoots {
    Tensor hidden;
    Tensor query_raw;
    Tensor key_raw;
    Tensor value;
    Tensor query;
    Tensor key;
    Tensor attention;
};

template <class Allocator>
DFlashAttentionRoots dflash_attention(Allocator& allocator, const TextConfig& target,
                                      const DraftConfig& config, std::int32_t tokens) {
    return {
        matrix(allocator, DType::BF16, dimension(target.hidden_size), tokens),
        matrix(allocator, DType::BF16, dimension(config.attention.query_width()), tokens),
        matrix(allocator, DType::BF16, dimension(config.attention.key_width()), tokens),
        matrix(allocator, DType::BF16, dimension(config.attention.key_width()), tokens),
        matrix(allocator, DType::BF16, dimension(config.attention.query_width()), tokens),
        matrix(allocator, DType::BF16, dimension(config.attention.key_width()), tokens),
        matrix(allocator, DType::BF16, dimension(config.attention.query_width()), tokens),
    };
}

// Dynamic-convolution outputs remain live through the corresponding attention/MLP branch.
struct DFlash2BranchRoots {
    Tensor prepared;
    Tensor finish_delta;
};

template <class Allocator>
DFlash2BranchRoots dflash2_branch(Allocator& allocator, const TextConfig& target,
                                  const DraftConfig& config, std::int32_t width,
                                  std::int32_t batch) {
    return {allocator.alloc(DType::BF16, {dimension(target.hidden_size), width, batch}),
            allocator.alloc(DType::BF16,
                            {dimension(target.hidden_size / config.dflash2->conv_group_size), 2,
                             width, batch})};
}

struct DFlashMlpRoots {
    Tensor hidden;
    Tensor intermediate;
};

template <class Allocator>
DFlashMlpRoots dflash_mlp(Allocator& allocator, const TextConfig& target, const DraftConfig& config,
                          std::int32_t tokens) {
    return {
        matrix(allocator, DType::BF16, dimension(target.hidden_size), tokens),
        matrix(allocator, DType::BF16, dimension(config.intermediate_size), tokens),
    };
}

} // namespace ninfer::models::qwen3_5::execution::workspace
