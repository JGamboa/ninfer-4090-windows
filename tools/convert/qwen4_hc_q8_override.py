"""Qwen4-35B-A3B recipe override that stores the hyper-connection mixer projections as Q8.

Applied after the official `qwen4_35b_a3b` recipe (`--recipe qwen4_35b_a3b --override
tools/convert/qwen4_hc_q8_override.py`). The official recipe keeps every `*_residual/` projection
BF16. This override re-assigns the `down` [256,8192] and `up` [8192,256] mixers of every gated
residual (text layers, final residual, MTP layer) to Q8; those two shapes have registered Q8 Linear
routes (`select_q8_n256_k8192`, `select_q8_n8192_k256`) that stream half the bytes of the BF16
GEMVs. The `inject` projection [4,8192] stays BF16: 64 KB per call, and a 4-row output has no Q8
geometry. Every other tensor keeps the official format.
"""

from tools.convert.official_recipes import Q8, _assign


def configure(model, recipe, sources):
    for name, parameter in model.parameters.items():
        if not parameter.projection or not name.startswith(("text/", "mtp/")):
            continue
        if "_residual/" in name and name.endswith(("/down", "/up")):
            _assign(recipe, name, Q8)
