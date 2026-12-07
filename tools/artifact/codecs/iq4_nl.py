"""Exact IQ4_NL codes and FP16 block scales in iq4_nl_row_v1 layout.

Codes are uint8 level indices in [0, 15] (``formats.IQ4_NL_LEVELS``), one per element; scales are
float16, one per 32-value block. A stored block is ggml's ``block_iq4_nl`` (the byte layout is
`tools/artifact/formats.py` ``Iq4NlFormat``): the scale, then 16 bytes whose low nibbles hold
elements 0..15 and high nibbles elements 16..31. The level table is llama.cpp's ``kvalues_iq4nl``
(ggml-org/llama.cpp, MIT; ggml-common.h).
"""

from __future__ import annotations

from typing import Sequence

import torch

from ..formats import IQ4_NL_LEVELS, Iq4NlFormat, get_format
from ..layouts import iq4_nl_geometry
from ._tensor_bytes import Payload, _payload_length, _payload_tensor

BLOCK = 32
BLOCK_BYTES = 18


def _iq4_nl(format: str | Iq4NlFormat) -> Iq4NlFormat:
    spec = get_format(format) if isinstance(format, str) else format
    if not isinstance(spec, Iq4NlFormat):
        raise ValueError(f"{spec.name} is not an IQ4_NL format")
    return spec


def _exact(tensor: torch.Tensor, dtype: torch.dtype, shape: tuple, label: str):
    if tensor.dtype != dtype or tuple(tensor.shape) != shape:
        raise TypeError(f"{label} must be {dtype} with shape {shape}")
    return tensor.detach().contiguous().cpu()


def validate_iq4_nl_words(codes: torch.Tensor, scales: torch.Tensor) -> None:
    """Reject codes above 15 and non-finite FP16 scales."""
    if bool((codes > 15).any()):
        raise ValueError("IQ4_NL codes must be in [0, 15]")
    if not bool(torch.isfinite(scales.float()).all()):
        raise ValueError("IQ4_NL scales must be finite FP16 values")


def encode_iq4_nl(
    codes: torch.Tensor,
    scales: torch.Tensor,
    shape: Sequence[int],
    format: str | Iq4NlFormat = "iq4_nl_g32_fp16",
) -> bytes:
    """Encode level indices uint8 [N, K] and scales float16 [N, K/32] into row-major blocks."""
    _iq4_nl(format)
    geometry = iq4_nl_geometry(format, shape)
    codes = _exact(codes, torch.uint8, (geometry.n, geometry.k), "IQ4_NL codes")
    scales = _exact(
        scales, torch.float16, (geometry.n, geometry.blocks_per_row), "IQ4_NL scales"
    )
    validate_iq4_nl_words(codes, scales)
    blocks = codes.reshape(geometry.n, geometry.blocks_per_row, 2, 16)
    nibbles = blocks[:, :, 0, :] | (blocks[:, :, 1, :] << 4)
    out = torch.empty(
        (geometry.n, geometry.blocks_per_row, BLOCK_BYTES), dtype=torch.uint8
    )
    out[:, :, :2] = scales.view(torch.uint8).reshape(
        geometry.n, geometry.blocks_per_row, 2
    )
    out[:, :, 2:] = nibbles
    return out.numpy().tobytes()


def decode_iq4_nl_words(
    payload: Payload,
    shape: Sequence[int],
    format: str | Iq4NlFormat = "iq4_nl_g32_fp16",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the exact level indices uint8 [N, K] and scales float16 [N, K/32]."""
    _iq4_nl(format)
    geometry = iq4_nl_geometry(format, shape)
    if _payload_length(payload) != geometry.payload_bytes:
        raise ValueError(
            f"IQ4_NL payload has {_payload_length(payload)} bytes, "
            f"expected {geometry.payload_bytes}"
        )
    raw = _payload_tensor(payload, torch.device("cpu")).reshape(
        geometry.n, geometry.blocks_per_row, BLOCK_BYTES
    )
    scales = (
        raw[:, :, :2].contiguous().view(torch.float16).reshape(
            geometry.n, geometry.blocks_per_row
        )
    )
    qs = raw[:, :, 2:]
    codes = torch.stack((qs & 0x0F, qs >> 4), dim=2).reshape(geometry.n, geometry.k)
    validate_iq4_nl_words(codes, scales)
    return codes.contiguous(), scales


def dequantize_iq4_nl_words(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Reconstruct float32 ``IQ4_NL_LEVELS[code] * scale`` from level indices and block scales."""
    levels = torch.tensor(IQ4_NL_LEVELS, dtype=torch.float32)
    return levels[codes.long()] * scales.float().repeat_interleave(BLOCK, dim=1)


def dequantize_iq4_nl(
    payload: Payload,
    shape: Sequence[int],
    dtype: torch.dtype = torch.float32,
    format: str | Iq4NlFormat = "iq4_nl_g32_fp16",
) -> torch.Tensor:
    codes, scales = decode_iq4_nl_words(payload, shape, format)
    return dequantize_iq4_nl_words(codes, scales).to(dtype)
