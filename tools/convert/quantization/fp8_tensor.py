"""Per-tensor scaled FP8 quantization: raw E4M3FN words plus one BF16 multiplier.

The logical value of a word is ``decode_e4m3fn(word) * scale``. One scale covers every tensor of
a group (for example all row shards of one embedding table), so it is found by a complete
max-abs pass before any word is produced. The pass and the word production both stream bounded
chunks; no tensor is resident in full.
"""

from __future__ import annotations

from math import prod
from typing import Callable, Sequence

import torch

from tools.convert.sources.logical import LogicalSource

E4M3FN_MAX = 448.0
# Elements read per step: 16 Mi BF16 values are 32 MiB on the host and 64 MiB as binary32.
CHUNK_ELEMENTS = 1 << 24


def bf16_ceil_scale(amax: float) -> torch.Tensor:
    """The smallest positive BF16 ``s`` with ``amax / s <= 448``, as a one-element BF16 tensor.

    Rounding the scale up keeps every scaled magnitude inside the finite E4M3FN range, so no
    value saturates. A group with ``amax == 0`` takes scale 1.
    """

    if amax != amax or amax in (float("inf"), float("-inf")) or amax < 0:
        raise ValueError("FP8 tensor scale requires a finite nonnegative max-abs")
    if amax == 0:
        return torch.ones(1, dtype=torch.bfloat16)
    exact = amax / E4M3FN_MAX
    scale = torch.tensor([exact], dtype=torch.float64).to(torch.bfloat16)
    if float(scale.float()[0]) < exact:
        scale = (scale.view(torch.int16) + 1).view(torch.bfloat16)
    if not float(scale.float()[0]) * E4M3FN_MAX >= amax or not torch.isfinite(scale).all():
        raise ValueError("FP8 tensor max-abs does not fit a finite BF16 scale")
    return scale


def quantize_fp8_scaled(
    values: torch.Tensor, scale: torch.Tensor, device: torch.device | str = "cpu"
) -> torch.Tensor:
    """E4M3FN words (round to nearest even) of ``values / scale`` as a ``float8_e4m3fn`` tensor.

    ``scale`` is the BF16 multiplier. The quotient is formed in binary32 and clamped to the
    finite range, which the scale selection already guarantees is not needed for the group's own
    values.
    """

    if scale.dtype != torch.bfloat16 or scale.numel() != 1:
        raise TypeError("FP8 tensor scale must be one BF16 value")
    if not values.dtype.is_floating_point:
        raise TypeError("FP8 quantization source must provide floating-point values")
    target = torch.device(device)
    host = values.to(target, dtype=torch.float32)
    if not bool(torch.isfinite(host).all()):
        raise ValueError("FP8 quantization source contains NaN or infinity")
    quotient = (host / scale.to(target, dtype=torch.float32)).clamp_(
        -E4M3FN_MAX, E4M3FN_MAX
    )
    return quotient.to(torch.float8_e4m3fn).cpu()


class SharedScale:
    """Lazily computed BF16 scale shared by several sources.

    The first call streams every source once to find the group max-abs; the result is cached.
    """

    def __init__(
        self,
        sources: Sequence[LogicalSource],
        *,
        chunk_elements: int | None = None,
        progress: Callable[[str], None] | None = None,
    ) -> None:
        if not sources:
            raise ValueError("a shared FP8 scale needs at least one source")
        self.sources = tuple(sources)
        self.chunk_elements = chunk_elements
        self._progress = progress
        self._value: torch.Tensor | None = None
        self._amax: float | None = None

    @property
    def amax(self) -> float:
        if self._amax is None:
            raise RuntimeError("shared FP8 scale has not been computed")
        return self._amax

    def value(self, device: torch.device | str = "cpu") -> torch.Tensor:
        if self._value is None:
            target = torch.device(device)
            amax = 0.0
            step = self.chunk_elements or CHUNK_ELEMENTS
            for index, source in enumerate(self.sources):
                elements = prod(source.shape)
                for begin in range(0, elements, step):
                    chunk = source.values(begin, min(elements, begin + step)).to(
                        target
                    )
                    if not chunk.dtype.is_floating_point:
                        raise TypeError("FP8 tensor source must be floating point")
                    maximum = float(chunk.abs().max())
                    if maximum != maximum or maximum == float("inf"):
                        raise ValueError(f"{source.label}: source contains NaN or infinity")
                    amax = max(amax, maximum)
                if self._progress is not None:
                    self._progress(
                        f"fp8 scale pass: {index + 1}/{len(self.sources)} sources, max-abs {amax}"
                    )
            self._amax = amax
            self._value = bf16_ceil_scale(amax)
        return self._value
