#include "runtime/engine/context_cache/context_cost.h"

#include <array>
#include <vector>

namespace ninfer::runtime {
namespace {

constexpr ContextPrefillCost kGroupwise27bPrefill{
    .chunk_ns              = 40'813'570,
    .token_ns_q32          = 1'012'273'154'411'951,
    .attention_pair_ns_q32 = 30'497'396'515,
    .vision_item_ns        = 5'986'585,
    .vision_patch_ns_q32   = 23'710'212'854'694,
};
constexpr ContextPrefillCost kNvfp4Fp8Prefill{
    .chunk_ns              = 14'672'989,
    .token_ns_q32          = 375'800'765'711'778,
    .attention_pair_ns_q32 = 8'200'474'657,
    .vision_item_ns        = 5'860'255,
    .vision_patch_ns_q32   = 23'832'529'381'413,
};
// Muse Glimmer 1.5 30B on the RTX 4090 with INT4 global KV, one ninfer_context_cost_bench fit per
// global-attention mode on 2026-12-22 (commands in bench/README.md): chunk 2048, whole roots up to
// 196,608 tokens, held-out p95 error 4.2% (exact) and 7.9% (sparse). Separate ninfer_bench roots of
// 256 to 196,608 tokens stay within 13% at chunk 2048 and 1024 and with DFlash-2. Exact attention
// is quadratic in the context (50.8 s at 196,608 tokens) and sparse is almost linear (28.7 s), so
// one entry cannot price both. Refit after a change to the prefill kernels. The Engine runs no
// Vision for this model; a preset must still price it, so the generic Vision terms stand in.
constexpr ContextPrefillCost kMuseGlimmer4090ExactPrefill{
    .chunk_ns              = 8'316'912,
    .token_ns_q32          = 542'944'638'488'074,
    .attention_pair_ns_q32 = 5'635'493'013,
    .vision_item_ns        = kGroupwise27bPrefill.vision_item_ns,
    .vision_patch_ns_q32   = kGroupwise27bPrefill.vision_patch_ns_q32,
};
constexpr ContextPrefillCost kMuseGlimmer4090SparsePrefill{
    .chunk_ns              = 8'521'163,
    .token_ns_q32          = 560'550'070'966'816,
    .attention_pair_ns_q32 = 962'916'276,
    .vision_item_ns        = kGroupwise27bPrefill.vision_item_ns,
    .vision_patch_ns_q32   = kGroupwise27bPrefill.vision_patch_ns_q32,
};
// Qwen4-35B-A3B (dense Q5/Q6 RCO artifact) on the RTX 4090 with FP8 KV, one
// ninfer_context_cost_bench fit on 2026-12-22 (command in bench/README.md): chunk 1024, whole roots
// up to 65,536 tokens, held-out p95 error 9.0% (training 5.8%).
constexpr ContextPrefillCost kQwen4Moe4090Prefill{
    .chunk_ns              = 32'955'345,
    .token_ns_q32          = 141'321'276'841'671,
    .attention_pair_ns_q32 = 637'195'431,
    .vision_item_ns        = 5'559'037,
    .vision_patch_ns_q32   = 36'070'463'165'376,
};

} // namespace

const std::array<ContextTransferCost, 3>& generic_context_transfer_cost() {
    // Conservative but useful on an unmeasured machine. These values preserve numerical ranking;
    // they are not a switch that disables the cost model.
    static constexpr std::array<ContextTransferCost, 3> value{
        ContextTransferCost{
            .batch_ns = 100'000, .operation_ns = 12'000, .ns_per_byte_q32 = 107'374'182},
        ContextTransferCost{
            .batch_ns = 50'000, .operation_ns = 12'000, .ns_per_byte_q32 = 107'374'182},
        ContextTransferCost{
            .batch_ns = 25'000, .operation_ns = 12'000, .ns_per_byte_q32 = 42'949'673},
    };
    return value;
}

const ContextPrefillCost& generic_context_prefill_cost() {
    // The slower measured 27B configuration is the conservative generic estimate. An unknown model
    // still receives continuous recomputation costs instead of falling back to a discrete tuple.
    return kGroupwise27bPrefill;
}

// Accepted project defaults live only in this table and are compiled into the binary. Runtime JSON
// presets are independent local-machine overrides and never become a build dependency.
const std::vector<ContextCostMachinePreset>& compiled_context_cost_defaults() {
    static const std::vector<ContextCostMachinePreset> defaults{
        ContextCostMachinePreset{
            .hardware_class = "nvidia-geforce-rtx-5090-sm120",
            // Unified from the measured 2026-08-24 transfer corpus. A fresh machine-only transfer
            // calibration can replace this whole array without loading a model.
            .transfer =
                std::array{
                    ContextTransferCost{
                        .batch_ns = 48'655, .operation_ns = 7'433, .ns_per_byte_q32 = 91'692'315},
                    ContextTransferCost{
                        .batch_ns = 0, .operation_ns = 8'457, .ns_per_byte_q32 = 83'354'284},
                    ContextTransferCost{
                        .batch_ns = 3'343, .operation_ns = 9'520, .ns_per_byte_q32 = 2'658'314},
                },
            // Existing measurements apply to these Text bindings with Vision disabled/enabled.
            // The signature excludes trained values and the selected speculative backend; it
            // describes the primary reconstruction work priced by ContextPrefillCost.
            .prefill =
                {
                    {"200f57efee7b0fe1172dfd4a06b1e6e0b2dbc36dfcd6a242fea35338bb5ff0d2",
                     kGroupwise27bPrefill},
                    {"badf2271162e72c8c51a91da02cbb4343d4b7574d037a014ca6862ff2862638b",
                     kGroupwise27bPrefill},
                    {"e6eae48276e11c15c932cb90d258b51b81e144dc13fb461e7ffa202d2caa440a",
                     kNvfp4Fp8Prefill},
                    {"953e22d9b9a6639c09f7389d49084b059dea07720bc0121dfd9c154002459915",
                     kNvfp4Fp8Prefill},
                },
        },
        ContextCostMachinePreset{
            .hardware_class = "nvidia-geforce-rtx-4090-sm89",
            // No transfer corpus was measured on this card; transfers keep the generic estimate.
            .transfer = std::nullopt,
            // Each Muse signature covers the text-only and the DFlash-2 artifacts. The Qwen4 pair
            // is one artifact with Vision enabled and disabled.
            .prefill =
                {
                    {"cd5eb984d7551c4f342ba3fa03bbf69384b63633e15e5d75259d83468b644cf2",
                     kMuseGlimmer4090ExactPrefill},
                    {"1f9e9877ce9eec62aca03c161cb4a255422326a897376045754d1e8c78c88197",
                     kMuseGlimmer4090SparsePrefill},
                    {"abb9768da080960b92710ce1f384189058186ebee023c0c11f70c8e71a420f59",
                     kQwen4Moe4090Prefill},
                    {"33dc4810868a256ee3844c5b9ffb275b68fab245ca6345461dba7c02f5fda7ac",
                     kQwen4Moe4090Prefill},
                },
        },
    };
    return defaults;
}

} // namespace ninfer::runtime
