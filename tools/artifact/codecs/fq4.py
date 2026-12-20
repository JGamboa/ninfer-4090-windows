"""Exact fractional-Q4 codes and FP16 scale/offset words in fq4_row_k256_v1 layout.

Muse Glimmer's ``fractional_q4``: ``W[n,k] = (q[n,k] + offset[n,g]) * scale[n,g]`` with
``g = k // 256`` and ``q`` in [0, 15]. The stored code plane is the checkpoint's ``weight_packed``
byte for byte (low nibble = even column) and the group plane holds one little-endian uint32 word
per (row, group): ``fp16_bits(scale) | fp16_bits(offset) << 16``. Python tensors use ``uint8``
``[N, K/2]`` for the packed codes and ``int32`` ``[N, K/256]`` for the words (the same 32 bits).
"""

from __future__ import annotations

from typing import Sequence

import torch

from ..formats import Fq4Format, get_format
from ..layouts import fq4_geometry
from ._tensor_bytes import Payload, _payload_length, _payload_tensor

GROUP = 256


def _fq4(format: str | Fq4Format) -> Fq4Format:
    spec = get_format(format) if isinstance(format, str) else format
    if not isinstance(spec, Fq4Format):
        raise ValueError(f"{spec.name} is not an fq4 format")
    return spec


def pack_fq4_words(scale: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
    """Combine float16 scale and offset [N, G] into the int32 group words."""
    if scale.dtype != torch.float16 or offset.dtype != torch.float16:
        raise TypeError("fq4 scale and offset must be float16")
    if scale.shape != offset.shape:
        raise ValueError("fq4 scale and offset shapes differ")
    s = scale.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    o = offset.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    return s | (o << 16)


def split_fq4_words(words: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Inverse of :func:`pack_fq4_words`: float16 (scale, offset) from the int32 words."""
    if words.dtype != torch.int32:
        raise TypeError("fq4 words must be int32")
    scale = (words & 0xFFFF).to(torch.int16)
    offset = ((words >> 16) & 0xFFFF).to(torch.int16)
    return scale.view(torch.float16), offset.view(torch.float16)


def pack_fq4_codes(codes: torch.Tensor) -> torch.Tensor:
    """Pack unsigned 4-bit codes uint8 [N, K] (K even) into bytes [N, K/2]."""
    if codes.dtype != torch.uint8 or codes.dim() != 2 or codes.shape[1] % 2:
        raise TypeError("fq4 element codes must be uint8 [rows, K] with K even")
    if bool((codes > 15).any()):
        raise ValueError("fq4 codes must be in [0, 15]")
    pairs = codes.reshape(codes.shape[0], -1, 2)
    return pairs[..., 0] | (pairs[..., 1] << 4)


def unpack_fq4_codes(packed: torch.Tensor) -> torch.Tensor:
    """Unpack bytes [N, K/2] into element codes uint8 [N, K]."""
    if packed.dtype != torch.uint8 or packed.dim() != 2:
        raise TypeError("fq4 packed codes must be uint8 [rows, K/2]")
    return torch.stack((packed & 0x0F, packed >> 4), dim=-1).reshape(packed.shape[0], -1)


def validate_fq4_words(words: torch.Tensor) -> None:
    """Reject non-finite or non-positive scales and non-finite offsets."""
    scale, offset = split_fq4_words(words)
    if not bool(torch.isfinite(scale.float()).all()) or bool((scale.float() <= 0).any()):
        raise ValueError("fq4 scales must be positive finite FP16 values")
    if not bool(torch.isfinite(offset.float()).all()):
        raise ValueError("fq4 offsets must be finite FP16 values")


def encode_fq4(
    packed: torch.Tensor,
    words: torch.Tensor,
    shape: Sequence[int],
    format: str | Fq4Format = "fq4_g256_fp16",
) -> bytes:
    """Encode packed codes uint8 [N, K/2] and int32 words [N, K/256] as one object payload."""
    _fq4(format)
    g = fq4_geometry(format, shape)
    if packed.dtype != torch.uint8 or tuple(packed.shape) != (g.n, g.k // 2):
        raise TypeError(f"fq4 packed codes must be uint8 with shape {(g.n, g.k // 2)}")
    if words.dtype != torch.int32 or tuple(words.shape) != (g.n, g.groups_per_row):
        raise TypeError(f"fq4 words must be int32 with shape {(g.n, g.groups_per_row)}")
    packed = packed.detach().contiguous().cpu()
    words = words.detach().contiguous().cpu()
    validate_fq4_words(words)
    out = torch.zeros(g.payload_bytes, dtype=torch.uint8)
    out[: g.code_plane_bytes] = packed.reshape(-1)
    out[g.scale_plane_offset :] = words.view(torch.uint8).reshape(-1)
    return out.numpy().tobytes()


def decode_fq4_words(
    payload: Payload,
    shape: Sequence[int],
    format: str | Fq4Format = "fq4_g256_fp16",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the exact packed codes uint8 [N, K/2] and int32 words [N, K/256]."""
    _fq4(format)
    g = fq4_geometry(format, shape)
    if _payload_length(payload) != g.payload_bytes:
        raise ValueError(
            f"fq4 payload has {_payload_length(payload)} bytes, expected {g.payload_bytes}"
        )
    raw = _payload_tensor(payload, torch.device("cpu"))
    packed = raw[: g.code_plane_bytes].reshape(g.n, g.k // 2).contiguous()
    words = (
        raw[g.scale_plane_offset :]
        .contiguous()
        .view(torch.int32)
        .reshape(g.n, g.groups_per_row)
    )
    validate_fq4_words(words)
    return packed, words


def dequantize_fq4_words(packed: torch.Tensor, words: torch.Tensor) -> torch.Tensor:
    """FP32 ``(q + offset) * scale``, the checkpoint's dequantization expression."""
    codes = unpack_fq4_codes(packed).to(torch.float32)
    scale, offset = split_fq4_words(words)
    rows = codes.shape[0]
    grouped = codes.reshape(rows, -1, GROUP)
    return ((grouped + offset.float()[..., None]) * scale.float()[..., None]).reshape(
        rows, -1
    )


def dequantize_fq4(
    payload: Payload,
    shape: Sequence[int],
    dtype: torch.dtype = torch.float32,
    format: str | Fq4Format = "fq4_g256_fp16",
) -> torch.Tensor:
    packed, words = decode_fq4_words(payload, shape, format)
    return dequantize_fq4_words(packed, words).to(dtype)
