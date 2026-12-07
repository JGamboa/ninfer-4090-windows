"""Qwen4-35B-A3B recipe override that lets the prefill GEMMs run on int8 activations (A8).

Apply with `--recipe qwen4_35b_a3b --override tools/convert/qwen4_a8_override.py`. It only grants
the AllowA8 permission, so every weight keeps the official format:

* the Q8 attention and GDN projections and outputs (activation quantized per token and 32-column
  group, docs/maintainer/op-development.md section 6.5), and
* the routed experts' Q4 gate/up and Q5/Q6 down (per token and 64-column group, section 6.4).

The MoE shared expert and the hyper-connection mixers run A16 regardless. The Ops quantize only
from 129 columns on, so decode and speculative verification are unchanged. With
`--source reference=PATH` (an existing `qwen4_35b_a3b` artifact converted from the same
checkpoint and components) the weights, the proposal head and the resources are copied from its
stored words instead of quantized again, which leaves the A/B comparison bit-identical in weights;
pass `--model` for the configuration and do not pass `--proposal` in that case.
"""

from tools.convert.official_recipes import _import_stored

_A8_PROJECTIONS = (
    "/attention/query",
    "/attention/key",
    "/attention/gate",
    "/attention/value",
    "/attention/output",
    "/gdn/query",
    "/gdn/key",
    "/gdn/value",
    "/gdn/z",
    "/gdn/output",
)


def grants_a8(name: str) -> bool:
    """Whether the override grants AllowA8 to the logical parameter `name`."""
    return name.startswith("text/layers/") and (
        name.endswith(_A8_PROJECTIONS) or "/moe/experts/" in name
    )


def configure(model, recipe, sources):
    if "reference" in sources:
        _import_stored(model, recipe, sources["reference"])
    for name in model.parameters:
        if grants_a8(name):
            recipe.assign(name, activation_policy="AllowA8")
