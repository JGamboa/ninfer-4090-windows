from __future__ import annotations

import struct

import pytest
import torch

from tools.artifact.codecs.iq4_nl import (
    decode_iq4_nl_words,
    dequantize_iq4_nl,
    encode_iq4_nl,
)
from tools.artifact.formats import IQ4_NL_LEVELS
from tools.artifact.layouts import encoded_size, iq4_nl_geometry
from tools.convert.quantization.iq4_nl import quantize_iq4_nl

IQ4 = "iq4_nl_g32_fp16"


def _oracle_decode(payload: bytes, rows: int, k: int) -> list[list[float]]:
    """Independent byte-level decode of ggml's block_iq4_nl rows with the stored FP16 scales."""
    out = []
    for r in range(rows):
        row = []
        for b in range(k // 32):
            base = (r * (k // 32) + b) * 18
            (d,) = struct.unpack_from("<e", payload, base)
            qs = payload[base + 2 : base + 18]
            low = [IQ4_NL_LEVELS[q & 15] * d for q in qs]
            high = [IQ4_NL_LEVELS[q >> 4] * d for q in qs]
            row.extend(low + high)
        out.append(row)
    return out


def test_iq4_nl_layout_known_bytes():
    shape = (2, 64)
    geometry = iq4_nl_geometry(IQ4, shape)
    assert (geometry.blocks_per_row, geometry.row_bytes, geometry.payload_bytes) == (2, 36, 72)
    assert encoded_size("iq4_nl_row_v1", IQ4, shape) == 72
    # The PLE row: 128 values are 4 blocks = 72 bytes.
    assert iq4_nl_geometry(IQ4, (5, 128)).row_bytes == 72
    codes = torch.zeros((2, 64), dtype=torch.uint8)
    codes[0, 0], codes[0, 16], codes[0, 31] = 15, 1, 9  # low nibble of byte 0; high nibble of byte 0; high nibble of byte 15
    codes[1, 32] = 3
    scales = torch.tensor([[0.5, -2.0], [1.0, 0.25]], dtype=torch.float16)
    payload = encode_iq4_nl(codes, scales, shape)
    assert len(payload) == 72
    assert payload[0:2] == struct.pack("<e", 0.5)
    assert payload[2] == 15 | (1 << 4)
    assert payload[2 + 15] == 9 << 4
    assert payload[18:20] == struct.pack("<e", -2.0)
    assert payload[36 + 18 + 2] == 3  # row 1, block 1, element 0 (low nibble)
    back_codes, back_scales = decode_iq4_nl_words(payload, shape)
    assert torch.equal(back_codes, codes) and torch.equal(back_scales, scales)


def test_iq4_nl_decode_matches_the_independent_oracle_exactly():
    generator = torch.Generator().manual_seed(11)
    rows, k = 7, 128
    codes = torch.randint(0, 16, (rows, k), generator=generator, dtype=torch.uint8)
    scales = (torch.randn(rows, k // 32, generator=generator) * 3.0).to(torch.float16)
    payload = encode_iq4_nl(codes, scales, (rows, k))
    expected = torch.tensor(_oracle_decode(payload, rows, k), dtype=torch.float32)
    assert torch.equal(dequantize_iq4_nl(payload, (rows, k)), expected)


def test_iq4_nl_rejects_invalid_words():
    codes = torch.zeros((1, 32), dtype=torch.uint8)
    scales = torch.ones((1, 1), dtype=torch.float16)
    bad = codes.clone()
    bad[0, 0] = 16
    with pytest.raises(ValueError, match="codes"):
        encode_iq4_nl(bad, scales, (1, 32))
    with pytest.raises(ValueError, match="finite"):
        encode_iq4_nl(codes, torch.full((1, 1), float("inf"), dtype=torch.float16), (1, 32))
    with pytest.raises(ValueError, match="divisible"):
        iq4_nl_geometry(IQ4, (1, 48))
    with pytest.raises(ValueError, match="payload"):
        decode_iq4_nl_words(bytes(35), (1, 64))


def test_quantizer_picks_the_nearest_level_of_the_stored_scale():
    generator = torch.Generator().manual_seed(5)
    x = torch.randn(64, 128, generator=generator) * torch.tensor(
        [0.01, 1.0, 40.0, 0.3] * 16
    ).reshape(64, 1)
    quantized = quantize_iq4_nl(x)
    assert quantized.codes.dtype == torch.uint8 and quantized.scales.dtype == torch.float16
    levels = torch.tensor(IQ4_NL_LEVELS, dtype=torch.float32)
    blocks = x.reshape(-1, 32)
    scale = quantized.scales.reshape(-1, 1).float()
    # Brute force: the chosen code minimizes |x - level * scale| over all 16 levels.
    errors = (blocks[:, :, None] - scale[:, :, None] * levels).abs()
    best = errors.min(dim=2).values
    chosen = errors.gather(2, quantized.codes.reshape(-1, 32, 1).long())[:, :, 0]
    assert torch.equal(chosen, best)
    # The fitted scale reconstructs Gaussian rows to a relative RMS error well under 0.1.
    decoded = dequantize_iq4_nl(
        encode_iq4_nl(quantized.codes, quantized.scales, tuple(x.shape)), tuple(x.shape)
    )
    relative = (decoded - x).pow(2).mean(dim=1).sqrt() / x.pow(2).mean(dim=1).sqrt()
    assert float(relative.median()) < 0.1
    # The block's largest value is reproduced (to within the level spacing near the end level).
    assert float(((decoded - x).abs().amax(dim=1) / x.abs().amax(dim=1)).max()) < 0.15


def test_quantizer_zero_blocks_and_underflowing_scales_decode_to_zero():
    x = torch.zeros((2, 64))
    x[1, 32:] = torch.randn(32)
    x[1, :32] = 1e-12  # the FP16 scale underflows
    quantized = quantize_iq4_nl(x)
    decoded = dequantize_iq4_nl(
        encode_iq4_nl(quantized.codes, quantized.scales, (2, 64)), (2, 64)
    )
    assert torch.equal(decoded[0], torch.zeros(64))
    assert torch.equal(decoded[1, :32], torch.zeros(32)) or float(decoded[1, :32].abs().max()) < 1e-6
    assert bool(torch.isfinite(decoded).all())
    with pytest.raises(ValueError, match="NaN or infinity"):
        quantize_iq4_nl(torch.full((1, 32), float("nan")))
