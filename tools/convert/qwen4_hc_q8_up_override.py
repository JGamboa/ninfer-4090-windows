"""Qwen4-35B-A3B recipe override that stores only the hyper-connection `up` mixers as Q8.

Variant of `qwen4_hc_q8_override.py` for comparison: the `up` [8192,256] projection of every gated
residual becomes Q8 (its Q8 route is at least as fast as BF16 for every column count), while
`down` [256,8192] stays BF16 (its Q8 route is slower than BF16 above 8 columns) and `inject`
stays BF16. Apply with `--recipe qwen4_35b_a3b --override tools/convert/qwen4_hc_q8_up_override.py`.
"""

from tools.convert.official_recipes import Q8, _assign


def configure(model, recipe, sources):
    for name, parameter in model.parameters.items():
        if not parameter.projection or not name.startswith(("text/", "mtp/")):
            continue
        if "_residual/" in name and name.endswith("/up"):
            _assign(recipe, name, Q8)
