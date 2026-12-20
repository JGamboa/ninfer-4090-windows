"""Closed registry of persistent NInfer tensor numeric formats."""

from __future__ import annotations

from dataclasses import dataclass
import math
import struct
from types import MappingProxyType
from typing import TypeAlias


@dataclass(frozen=True, slots=True)
class DirectFormat:
    """One fixed-width word per logical tensor element."""

    name: str
    word_bytes: int


@dataclass(frozen=True, slots=True)
class QuantFormat:
    """Signed grouped codes with one binary16 multiplier per group."""

    name: str
    bits: int
    group_size: int
    qmin: int
    qmax: int


@dataclass(frozen=True, slots=True)
class Nvfp4Format:
    """E2M1 weights with one E4M3FN scale word per K-axis group."""

    name: str
    group_size: int


@dataclass(frozen=True, slots=True)
class Fp8RowFormat:
    """E4M3FN weights with one BF16 multiplier per logical row."""

    name: str


@dataclass(frozen=True, slots=True)
class TernaryFormat:
    """Ternary {-1, 0, +1} weights with one binary16 scale per K group, scaled base 3.

    Code ``c`` in ``{0, 1, 2}`` represents ``c - 1``. A row is 64-column units of 13 bytes
    (TQ1_0-style scaled base 3). Byte ``i < 12`` of unit ``u``, with ``g = i // 4`` and
    ``j = i % 4``, holds the trits ``t_m = c[64 u + 20 g + 4 m + j]`` (m = 0..4); byte 12 holds
    ``t_m = c[64 u + 60 + m]`` for m = 0..3 and ``t_4 = 0``. The byte is
    ``q = (256 v + 242) // 243`` with ``v = sum_m t_m 3^(4 - m)``; decode ``r = q``, then per m:
    ``r *= 3``, ``t_m = r >> 8``, ``r &= 255``. Only the 243 values ``q(v)`` are valid bytes.
    """

    name: str
    group_size: int

    def code_row_bytes(self, k: int) -> int:
        return k // 64 * 13


#: The 16 nonlinear IQ4_NL levels; code ``c`` in ``[0, 15]`` decodes to ``IQ4_NL_LEVELS[c] * scale``.
#: The table is llama.cpp's ``kvalues_iq4nl`` (ggml-org/llama.cpp, MIT; ggml-common.h).
IQ4_NL_LEVELS = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)


@dataclass(frozen=True, slots=True)
class Iq4NlFormat:
    """Nonlinear 4-bit codes in 32-value blocks, one binary16 multiplier per block.

    A block is 18 bytes, ggml's ``block_iq4_nl``: the binary16 scale ``d`` (little endian), then 16
    bytes ``qs`` where the low nibble of ``qs[j]`` is the code of block element ``j`` and the high
    nibble that of element ``j + 16``. A row is its consecutive blocks, so one row is one
    contiguous byte range (``iq4_nl_row_v1``).
    """

    name: str
    group_size: int

    def row_bytes(self, k: int) -> int:
        return k // self.group_size * 18


@dataclass(frozen=True, slots=True)
class Fq4Format:
    """Muse fractional Q4: unsigned 4-bit codes with an FP16 scale and FP16 offset per K group.

    ``W[n,k] = (q[n,k] + offset[n,g]) * scale[n,g]`` with ``g = k // group_size``, ``q`` in
    ``[0, 15]``. The code plane stores ``q[n,2j]`` in the low and ``q[n,2j+1]`` in the high
    nibble of byte ``j`` of row ``n`` (the checkpoint's ``weight_packed``). The group word is the
    uint32 ``fp16_bits(scale) | fp16_bits(offset) << 16``. The format requires INT8 per-token
    dynamic activations, so every Use of a parameter in this format grants at least ``AllowA8``.
    """

    name: str
    group_size: int


NumericFormat: TypeAlias = (
    DirectFormat
    | QuantFormat
    | Nvfp4Format
    | Fp8RowFormat
    | TernaryFormat
    | Iq4NlFormat
    | Fq4Format
)


BF16 = DirectFormat("bf16", 2)
FP32 = DirectFormat("fp32", 4)
INT32 = DirectFormat("int32", 4)
# Raw E4M3FN words; any real-valued multiplier is a separately bound parameter.
FP8_E4M3FN = DirectFormat("fp8_e4m3fn", 1)

Q4_G64_FP16 = QuantFormat("q4_g64_fp16", 4, 64, -8, 7)
Q5_G64_FP16 = QuantFormat("q5_g64_fp16", 5, 64, -16, 15)
Q6_G64_FP16 = QuantFormat("q6_g64_fp16", 6, 64, -32, 31)
Q8_G32_FP16 = QuantFormat("q8_g32_fp16", 8, 32, -127, 127)
NVFP4 = Nvfp4Format("nvfp4", 16)
FP8_E4M3FN_ROW_BF16 = Fp8RowFormat("fp8_e4m3fn_row_bf16")
T5_G128_FP16 = TernaryFormat("t5_g128_fp16", 128)
IQ4_NL_G32_FP16 = Iq4NlFormat("iq4_nl_g32_fp16", 32)
FQ4_G256_FP16 = Fq4Format("fq4_g256_fp16", 256)


DIRECT_FORMATS = MappingProxyType(
    {item.name: item for item in (BF16, FP32, INT32, FP8_E4M3FN)}
)
QUANT_FORMATS = MappingProxyType(
    {item.name: item for item in (Q4_G64_FP16, Q5_G64_FP16, Q6_G64_FP16, Q8_G32_FP16)}
)
NVFP4_FORMATS = MappingProxyType({NVFP4.name: NVFP4})
FP8_ROW_FORMATS = MappingProxyType({FP8_E4M3FN_ROW_BF16.name: FP8_E4M3FN_ROW_BF16})
TERNARY_FORMATS = MappingProxyType(
    {item.name: item for item in (T5_G128_FP16,)}
)
IQ4_NL_FORMATS = MappingProxyType({IQ4_NL_G32_FP16.name: IQ4_NL_G32_FP16})
FQ4_FORMATS = MappingProxyType({FQ4_G256_FP16.name: FQ4_G256_FP16})
NUMERIC_FORMATS = MappingProxyType(
    {
        **DIRECT_FORMATS,
        **QUANT_FORMATS,
        **NVFP4_FORMATS,
        **FP8_ROW_FORMATS,
        **TERNARY_FORMATS,
        **IQ4_NL_FORMATS,
        **FQ4_FORMATS,
    }
)


_E2M1_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def decode_e2m1_word(word: int) -> float:
    """Decode one exact four-bit E2M1 word, including signed zero."""

    if type(word) is not int or not 0 <= word <= 0xF:
        raise ValueError("E2M1 word must be an integer in [0, 15]")
    magnitude = _E2M1_MAGNITUDES[word & 0x7]
    return math.copysign(magnitude, -1.0 if word & 0x8 else 1.0)


def decode_e4m3fn_word(word: int) -> float:
    """Decode one exact eight-bit E4M3FN word."""

    if type(word) is not int or not 0 <= word <= 0xFF:
        raise ValueError("E4M3FN word must be an integer in [0, 255]")
    sign = -1.0 if word & 0x80 else 1.0
    exponent = (word >> 3) & 0xF
    fraction = word & 0x7
    if exponent == 0:
        if fraction == 0:
            return math.copysign(0.0, sign)
        return sign * fraction * (2.0**-9)
    if exponent == 0xF and fraction == 0x7:
        return math.copysign(math.nan, sign)
    return sign * (1.0 + fraction / 8.0) * (2.0 ** (exponent - 7))


def valid_nvfp4_scale_word(word: int) -> bool:
    """Return whether *word* is an admitted nonnegative finite E4M3FN scale."""

    return type(word) is int and 0 <= word <= 0xFF and word & 0x80 == 0 and word != 0x7F


def valid_fp8_weight_word(word: int) -> bool:
    """Return whether *word* is a finite E4M3FN weight code."""

    return type(word) is int and 0 <= word <= 0xFF and (word & 0x7F) != 0x7F


def valid_fp8_row_scale_word(word: int) -> bool:
    """Return whether *word* is a nonnegative finite BF16 multiplier."""

    if type(word) is not int or not 0 <= word <= 0xFFFF or word & 0x8000:
        return False
    value = struct.unpack("<f", struct.pack("<I", word << 16))[0]
    return math.isfinite(value)


def valid_positive_fp32_word(word: int) -> bool:
    """Return whether an IEEE binary32 word represents a finite positive value."""

    if type(word) is not int or not 0 <= word <= 0xFFFFFFFF:
        return False
    value = struct.unpack("<f", struct.pack("<I", word))[0]
    return math.isfinite(value) and value > 0.0


def get_format(name: str) -> NumericFormat:
    """Return the registered format named *name*."""

    try:
        return NUMERIC_FORMATS[name]
    except KeyError:
        raise ValueError(f"unknown numeric format: {name!r}") from None


__all__ = [
    "BF16",
    "FP32",
    "INT32",
    "FP8_E4M3FN",
    "Q4_G64_FP16",
    "Q5_G64_FP16",
    "Q6_G64_FP16",
    "Q8_G32_FP16",
    "NVFP4",
    "FP8_E4M3FN_ROW_BF16",
    "T5_G128_FP16",
    "IQ4_NL_G32_FP16",
    "FQ4_G256_FP16",
    "IQ4_NL_LEVELS",
    "DIRECT_FORMATS",
    "QUANT_FORMATS",
    "NVFP4_FORMATS",
    "FP8_ROW_FORMATS",
    "TERNARY_FORMATS",
    "IQ4_NL_FORMATS",
    "FQ4_FORMATS",
    "NUMERIC_FORMATS",
    "DirectFormat",
    "QuantFormat",
    "Nvfp4Format",
    "Fp8RowFormat",
    "TernaryFormat",
    "Iq4NlFormat",
    "Fq4Format",
    "NumericFormat",
    "get_format",
    "decode_e2m1_word",
    "decode_e4m3fn_word",
    "valid_fp8_row_scale_word",
    "valid_fp8_weight_word",
    "valid_nvfp4_scale_word",
    "valid_positive_fp32_word",
]
