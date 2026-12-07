"""Qwen4-35B-A3B recipe override that stores the routed expert `down` banks as Q4.

Apply with `--recipe qwen4_35b_a3b --override tools/convert/qwen4_expertdq4_override.py`. The
official recipe stores the routed `down` bank as Q5 (Q6 in layers 34, 38 and 39); the SparseMoe Op
also implements the Q4 gate/up + Q4 down profile (decode, small-T and prefill, A16 and A8), which
stores 34 bytes instead of 42 per 64 weights (-19 %, about -33 MiB per layer for the Q5 layers).

The default selection is the prudent one: Q4 down in every text layer except the three the
official recipe keeps at Q6 (34, 38, 39), so the layers it already treats as sensitive keep more
precision. `qwen4_expertdq4_all_override.py` also takes those three layers to Q4. The MTP layer
keeps the official format. Everything else keeps its official format.

Only the stored format changes; the AllowA8 permission, when wanted, comes from the A8 override.
"""

from tools.convert.official_recipes import Q4, _assign

# Layers whose routed `down` bank keeps the official (higher) format.
PROTECTED_LAYERS = frozenset({34, 38, 39})


def assign_q4_down(model, recipe, protected_layers):
    for name, parameter in model.parameters.items():
        if not parameter.projection or not name.startswith("text/layers/"):
            continue
        if "/moe/experts/" not in name or not name.endswith("/down"):
            continue
        if int(name.split("/")[2]) in protected_layers:
            continue
        _assign(recipe, name, Q4)


def configure(model, recipe, sources):
    assign_q4_down(model, recipe, PROTECTED_LAYERS)
