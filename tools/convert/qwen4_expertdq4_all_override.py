"""Qwen4-35B-A3B recipe override: routed expert `down` Q4 in every text layer.

The all-layer variant of `qwen4_expertdq4_override.py`: it also takes the layers 34, 38 and 39,
which the official recipe stores at Q6, to Q4. Apply with `--override
tools/convert/qwen4_expertdq4_all_override.py`.
"""

from tools.convert.qwen4_expertdq4_override import assign_q4_down


def configure(model, recipe, sources):
    assign_q4_down(model, recipe, frozenset())
