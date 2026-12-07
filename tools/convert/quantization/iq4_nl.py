"""IQ4_NL quantization: 32-value blocks, 16 nonlinear levels, one binary16 scale per block.

The level table is llama.cpp's ``kvalues_iq4nl`` (ggml-org/llama.cpp, MIT; ggml-common.h) and the
scale search follows the idea of its ``quantize_row_iq4_nl_impl``: start from the scale that maps
the block's largest-magnitude value to the end level -127, then alternate nearest-level assignment
with the least-squares scale ``sum(x q) / sum(q q)``. The code here is written for this tree (a
vectorized torch form, no importance weights), not copied.

The scale is rounded to binary16 and the codes are chosen against the *stored* scale, so the
artifact decodes exactly to what the quantizer scored.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from tools.artifact.formats import IQ4_NL_LEVELS

from .groupwise import pick_device

BLOCK = 32
REFINEMENTS = 3

_LEVELS = torch.tensor(IQ4_NL_LEVELS, dtype=torch.float32)
_MIDPOINTS = (_LEVELS[1:] + _LEVELS[:-1]) / 2.0
_ZERO_CODE = IQ4_NL_LEVELS.index(1)  # level +1: with a zero scale every code decodes to 0


@dataclass(frozen=True, slots=True)
class Iq4NlMatrix:
    """Level indices uint8 [N, K] and binary16 block scales float16 [N, K/32]."""

    codes: torch.Tensor
    scales: torch.Tensor


def _nearest(scaled: torch.Tensor) -> torch.Tensor:
    """Index of the nearest level (ties go to the lower level, as an ordered scan does)."""
    return torch.bucketize(scaled, _MIDPOINTS.to(scaled.device), right=False)


def quantize_iq4_nl(
    values: torch.Tensor, device: str | torch.device | None = None
) -> Iq4NlMatrix:
    """Quantize float values [N, K] (K divisible by 32) block by block."""
    if values.dim() != 2 or values.shape[1] % BLOCK:
        raise ValueError(f"IQ4_NL needs a matrix with K divisible by {BLOCK}")
    rows, k = values.shape
    x = values.detach().to(
        device=pick_device(device) if device is not None else values.device,
        dtype=torch.float32,
    )
    if not bool(torch.isfinite(x).all()):
        raise ValueError("IQ4_NL source contains NaN or infinity")
    blocks = x.reshape(-1, BLOCK)
    levels = _LEVELS.to(blocks.device)
    arg = blocks.abs().argmax(dim=1, keepdim=True)
    largest = blocks.gather(1, arg)  # signed value of largest magnitude
    zero = largest == 0
    d = largest / levels[0]  # maps the largest value onto level -127
    d = torch.where(zero, torch.ones_like(d), d)
    for _ in range(REFINEMENTS):
        q = levels[_nearest(blocks / d)]
        num = (blocks * q).sum(dim=1, keepdim=True)
        den = (q * q).sum(dim=1, keepdim=True)
        d = torch.where(den > 0, num / den, d)
    d = torch.where(zero, torch.zeros_like(d), d)
    stored = d.to(torch.float16)
    # A scale that underflows binary16 would divide by zero below; such blocks decode to zero.
    usable = stored.float() != 0
    safe = torch.where(usable, stored.float(), torch.ones_like(d))
    codes = _nearest(blocks / safe)
    codes = torch.where(usable, codes, torch.full_like(codes, _ZERO_CODE))
    return Iq4NlMatrix(
        codes.to(torch.uint8).reshape(rows, k).cpu(),
        stored.reshape(rows, k // BLOCK).cpu(),
    )
