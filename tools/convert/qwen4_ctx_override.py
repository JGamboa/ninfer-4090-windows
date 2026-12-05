"""Qwen4-35B-A3B recipe override that lowers resident VRAM to buy context length.

Applied after the official `qwen4_35b_a3b` recipe (`--recipe qwen4_35b_a3b --override
tools/convert/qwen4_ctx_override.py`); it only re-assigns, so every other tensor keeps the official
format. Every choice below is a (format, shape) pair that the Op dispatch already supports:

* routed expert `down` Q5 in every layer. The sparse-MoE routes accept only the Q4/Q5, Q4/Q6 and
  Q8/Q8 gate-up/down profiles, so Q4 down (or Q3) would need new kernels; the official Q6 in layers
  34, 38 and 39 becomes Q5 (-96 MiB).
* token embedding Q6 (`embed_gather` decodes Q6 rows; -136 MiB). The output head is already Q6.

The dense H=2048 projections only have Q8 and BF16 routes, the hyper-connection mixers, routers
and QSA indexer stay BF16 on purpose, and the routed gate/up are already at the smallest supported
representation (Q4), so nothing else can shrink without new Ops.

The remaining VRAM saving comes from component selection at conversion time, not from this file:
omit `--components mtp` and `--proposal` for a text-only artifact (-0.52 GiB MTP layer, -136 MiB
proposal head), see the Context budget section of docs/maintainer/qwen4-model.md.
"""

from tools.convert.official_recipes import Q5, Q6, _assign


def configure(model, recipe, sources):
    _assign(recipe, "text/token_embedding", Q6)
    for name, parameter in model.parameters.items():
        if not parameter.projection or not name.startswith(("text/layers/", "mtp/")):
            continue
        if "/moe/experts/" in name and name.endswith("/down"):
            _assign(recipe, name, Q5)
