"""Qwen4-35B-A3B recipe override that stores the PLE n-gram table as IQ4_NL.

The official `qwen4_35b_a3b` recipe stores the [160003584, 128] PLE table as FP8 E4M3FN with one
shared BF16 scale (20.5 GB, memory-mapped at run time). This override re-assigns every table shard
to `iq4_nl_g32_fp16` (llama.cpp's 16 nonlinear levels, 32-value blocks, one FP16 scale per block;
a 128-value row is 4 blocks = 72 bytes, 10.7 GB in all) and sets the layer's `table_scale`
parameter to 1.0, because the blocks carry their own scales. The runtime detects the table format
from the artifact; nothing else changes.

It trades table fidelity for resident memory: the per-row relative RMS error is about 0.076
against 0.026 for the shared-scale FP8 table (docs/maintainer/qwen4-model.md records the
end-to-end effect). Apply with
`--recipe qwen4_35b_a3b --override tools/convert/qwen4_ple_iq4_override.py`.
"""

from tools.convert.methods import bf16_one, iq4_nl_blocks


def configure(model, recipe, sources):
    for layer in model.config["ple_layers"]:
        prefix = f"text/layers/{layer['layer']}/ple/"
        for index in range(layer["table_shards"]):
            recipe.assign(
                f"{prefix}table/{index}", format="iq4_nl_g32_fp16", method=iq4_nl_blocks
            )
        recipe.assign(prefix + "table_scale", format="bf16", method=bf16_one)
