# Derived from branch `densequant` of this repository (40a1e464..117affe7).
# Changes: the `rco` variant and the selection helpers that `qwen4_dense_update` shares.
"""Qwen4-35B-A3B recipe override that stores the dense projections as Q5 and/or Q6.

The official `qwen4_35b_a3b` recipe keeps every dense H=2048 projection Q8 (8.5 bits per weight).
Those matrices are 7 % of the resident weights but about half of the bytes a decode step reads, so
shrinking them lowers both the per-token bandwidth floor and the VRAM left for context. Apply after
the official recipe and after `qwen4_a8_override.py` when it is used, selecting a variant by
function name:

    --recipe qwen4_35b_a3b --override tools/convert/qwen4_densequant.py:rco
    --recipe qwen4_35b_a3b --override tools/convert/qwen4_densequant.py:q6
    --recipe qwen4_35b_a3b --override tools/convert/qwen4_densequant.py:q5
    --recipe qwen4_35b_a3b --override tools/convert/qwen4_densequant.py:mix

* ``rco``: the text layers' four families Q5, except the output projections the GSQ-RCO
  IQ3_XXS allocation (ISTA-DASLab, Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.rco-allocation.txt) stores
  Q6_K: GDN output of layers 0, 6, 9, 12, 24, 25 and 36 and attention output of layers 15 and 19
  (that file's `blk.N.ssm_out` / `blk.N.attn_output`). Its `attn_qkv_gate` and `attn_q` are never
  Q6_K, and the attention input parent holds query, key, gate and value in one RowSplit object,
  so the input parents are all Q5. The MTP layer keeps Q8. This is the published dense mix
  (docs/maintainer/qwen4-model.md, "Dense Q5/Q6 projections").
* ``q6``: GDN input, GDN output, attention input and attention output Q6 (6.25 bits).
* ``q5``: the same four families Q5 (5.25 bits).
* ``mix``: the families listed in the environment variable ``NINFER_DENSEQUANT``, for example
  ``gdn_in=q6,gdn_out=q5,attn_in=q6,attn_out=q5``; unlisted families stay Q8.

Families (layer and MTP layer alike, except ``rco``): ``gdn_in`` (query/key/value/z),
``gdn_out``, ``attn_in`` (query/key/gate/value) and ``attn_out``. The routed experts, shared
experts (their Op accepts only Q8), hyper-connection mixers, router, QSA indexer and PLE
projections keep the official format. The runtime accepts these four families in Q5, Q6 or Q8
(`gdn_input_proj`, `attn_input_proj` and `linear` dispatch on the stored format).

Activation permissions: a Q5 or Q6 projection keeps the permission the recipe already grants
(`AllowA8` with `qwen4_a8_override.py`, whose prefill widths then run the documented A8 profile of
op-development.md section 6.4).
"""

import os

from tools.convert.official_recipes import Q5, Q6, Q8, _assign

_FORMATS = {"q5": Q5, "q6": Q6, "q8": Q8}
_FAMILIES = ("gdn_in", "gdn_out", "attn_in", "attn_out")

RCO_Q6_GDN_OUTPUT = frozenset({0, 6, 9, 12, 24, 25, 36})
RCO_Q6_ATTENTION_OUTPUT = frozenset({15, 19})


def family(name):
    """The dense family of a logical parameter name, or None."""
    if name.endswith(("/gdn/query", "/gdn/key", "/gdn/value", "/gdn/z")):
        return "gdn_in"
    if name.endswith("/gdn/output"):
        return "gdn_out"
    if name.endswith(
        ("/attention/query", "/attention/key", "/attention/gate", "/attention/value")
    ):
        return "attn_in"
    if name.endswith("/attention/output"):
        return "attn_out"
    return None


def rco_format(name):
    """The `rco` format of a text-layer dense projection, or None for any other parameter."""
    kind = family(name) if name.startswith("text/layers/") else None
    if kind is None:
        return None
    layer = int(name.split("/")[2])
    if (kind == "gdn_out" and layer in RCO_Q6_GDN_OUTPUT) or (
        kind == "attn_out" and layer in RCO_Q6_ATTENTION_OUTPUT
    ):
        return Q6
    return Q5


def _store(recipe, name, format):
    _assign(recipe, name, format)


def apply(model, recipe, formats):
    """Re-assign the families named in ``formats`` ({family: format name})."""
    unknown = set(formats) - set(_FAMILIES)
    if unknown:
        raise ValueError(f"unknown dense families {sorted(unknown)}")
    for name, parameter in model.parameters.items():
        if not parameter.projection or not name.startswith(("text/layers/", "mtp/")):
            continue
        kind = family(name)
        if kind in formats:
            _store(recipe, name, _FORMATS[formats[kind]])


def rco(model, recipe, sources):
    for name, parameter in model.parameters.items():
        format = rco_format(name) if parameter.projection else None
        if format is not None:
            _store(recipe, name, format)


def q6(model, recipe, sources):
    apply(model, recipe, dict.fromkeys(_FAMILIES, "q6"))


def q5(model, recipe, sources):
    apply(model, recipe, dict.fromkeys(_FAMILIES, "q5"))


def mix(model, recipe, sources):
    spec = os.environ.get("NINFER_DENSEQUANT", "")
    formats = {}
    for item in filter(None, (part.strip() for part in spec.split(","))):
        kind, separator, format = item.partition("=")
        if not separator or format not in _FORMATS:
            raise ValueError(f"NINFER_DENSEQUANT entry {item!r}: expected family=q5|q6|q8")
        formats[kind] = format
    apply(model, recipe, formats)
