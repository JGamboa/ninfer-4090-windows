"""Qwen4-35B-A3B recipe override that keeps the hyper-connection `down` mixers BF16.

The official `qwen4_35b_a3b` recipe stores the `down` [256,8192] and `up` [8192,256] mixers as Q8.
The Q8 `down` route is faster than BF16 up to 8 columns but slower above that (1.5-2.5x per call in
the microbenchmark), so wide verify steps (3 or more MTP lanes, DFlash) may prefer BF16 `down`.
Apply with `--recipe qwen4_35b_a3b --override tools/convert/qwen4_hc_down_bf16_override.py`.
"""

from tools.convert.methods import cast_direct


def configure(model, recipe, sources):
    for name, parameter in model.parameters.items():
        if not parameter.projection or not name.startswith(("text/", "mtp/")):
            continue
        if "_residual/" in name and name.endswith("/down"):
            recipe.assign(name, format="bf16", method=cast_direct)
