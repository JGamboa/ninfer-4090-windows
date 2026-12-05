#!/usr/bin/env python3
"""Qwen4 Vision tower oracle (transformers `qwen4_moe` vision tower, CPU torch).

The Qwen4-35B-A3B vision tower (`Qwen4MoeVisionModel`) is evaluated from the REAL BF16 checkpoint's
`model.visual.*` tensors only (about 0.9 GB; the text model is never loaded). Two subcommands:

  tower    Preprocess an image exactly like the checkpoint's image processor, write the BF16 patch
           matrix NInfer's Vision tower consumes, and write the oracle output of the tower:
             <out>/patches.bf16    uint16 row-major [N, 1536] (pixel_values rounded to BF16)
             <out>/grid.json       {"t","h","w","patches","merged"}
             <out>/oracle_fp32.f32 float32 [N/4, 2048]: the tower evaluated in FP32 from the
                                   BF16-rounded weights and the BF16-rounded patches (the oracle)
             <out>/oracle_bf16.f32 float32 [N/4, 2048]: the same tower in BF16 (the checkpoint's
                                   own precision; its distance to the oracle is the noise floor
                                   any BF16 implementation shares)
  compare  Compare an NInfer tower output (raw BF16 uint16 [N/4, 2048], as written by
           ninfer_qwen4_vision_tower_test) against the oracle: relative L2 error, cosine and the
           worst per-token cosine; the BF16 transformers run is reported as the noise floor.

Usage (venv E:\\LLM\\qwen4-ref-venv\\Scripts\\python.exe, cwd the repository):
  python tools\\qwen4_ref\\vision_reference.py tower --ckpt E:\\LLM\\qwen4-bf16 --image img.png --out DIR
  python tools\\qwen4_ref\\vision_reference.py compare --ref DIR --ninfer DIR\\ninfer.bf16 [--max-rel 0.02]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open


def load_vision(ckpt: Path, dtype: torch.dtype):
    from transformers import AutoConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeVisionModel

    config = AutoConfig.from_pretrained(str(ckpt)).vision_config
    config._attn_implementation = "sdpa"
    index = json.loads((ckpt / "model.safetensors.index.json").read_text())["weight_map"]
    prefix = "model.visual."
    state: dict[str, torch.Tensor] = {}
    for shard in sorted({file for name, file in index.items() if name.startswith(prefix)}):
        with safe_open(str(ckpt / shard), framework="pt") as handle:
            for name in handle.keys():
                if name.startswith(prefix):
                    state[name[len(prefix) :]] = handle.get_tensor(name)
    model = Qwen4MoeVisionModel(config)
    result = model.load_state_dict(state, strict=False)
    if result.missing_keys or result.unexpected_keys:
        raise SystemExit(f"vision load mismatch: {result}")
    return model.to(dtype).eval(), config


FAKE_QUANT = (  # (name suffix, bits, group) of the official Vision recipe (official_recipes._optional)
    ("patch_embed.proj.weight", 6, 64),
    ("merger.linear_fc1.weight", 8, 32),
    ("merger.linear_fc2.weight", 8, 32),
    ("attn.qkv.weight", 4, 64),
    ("mlp.linear_fc1.weight", 4, 64),
    ("attn.proj.weight", 5, 64),
    ("mlp.linear_fc2.weight", 5, 64),
)


def fake_quantize(model, groups: dict[str, int] | None = None) -> None:
    """Round the projection weights through symmetric grouped integer codes (max-abs / qmax scale
    rounded to FP16, groups along K), approximating the artifact's Q4/Q5/Q6/Q8 formats. Used only to
    separate quantization error from implementation error; the code range is an approximation."""
    with torch.no_grad():
        for name, param in model.named_parameters():
            for suffix, bits, group in FAKE_QUANT:
                if name.endswith(suffix):
                    w = param.float().reshape(param.shape[0], -1)
                    n, k = w.shape
                    pad = (-k) % group
                    if pad:
                        w = torch.nn.functional.pad(w, (0, pad))
                    g = w.reshape(n, -1, group)
                    qmax = 2 ** (bits - 1) - 1
                    scale = (g.abs().amax(-1, keepdim=True) / qmax).half().float().clamp_min(1e-12)
                    q = torch.round(g / scale).clamp(-qmax - 1, qmax) * scale
                    param.copy_(q.reshape(n, -1)[:, :k].reshape(param.shape).to(param.dtype))


def preprocess(ckpt: Path, image_path: Path):
    from PIL import Image
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor

    processor = Qwen2VLImageProcessor.from_pretrained(str(ckpt))
    image = Image.open(image_path).convert("RGB")
    out = processor(images=[image], return_tensors="pt")
    return out["pixel_values"], out["image_grid_thw"]


def tower(args) -> None:
    ckpt, out = Path(args.ckpt), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pixel_values, grid = preprocess(ckpt, Path(args.image))
    t, h, w = (int(v) for v in grid[0])
    patches = pixel_values.to(torch.bfloat16)
    patches.view(torch.int16).numpy().astype(np.uint16).tofile(out / "patches.bf16")
    (out / "grid.json").write_text(
        json.dumps({"t": t, "h": h, "w": w, "patches": t * h * w, "merged": t * h * w // 4})
    )
    print(f"grid t={t} h={h} w={w}: {t*h*w} patches, {t*h*w//4} merged tokens", flush=True)
    if args.patches_only:
        return
    for dtype, name in ((torch.float32, "oracle_fp32"), (torch.bfloat16, "oracle_bf16"),
                        (torch.float32, "oracle_fakeq")):
        model, _ = load_vision(ckpt, torch.bfloat16)  # weights rounded to BF16 first, then widened
        if name == "oracle_fakeq":
            fake_quantize(model)
        model = model.to(dtype)
        with torch.no_grad():
            result = model(patches.to(dtype), grid_thw=grid)
        merged = result.pooler_output.float().numpy()
        merged.astype(np.float32).tofile(out / f"{name}.f32")
        print(f"{name}: {merged.shape} rms {np.sqrt((merged.astype(np.float64)**2).mean()):.4f}", flush=True)


def _bf16_to_f32(path: Path, rows: int, cols: int) -> np.ndarray:
    raw = np.fromfile(path, dtype=np.uint16)
    if raw.size != rows * cols:
        raise SystemExit(f"{path}: {raw.size} elements, expected {rows}x{cols}")
    return (raw.astype(np.uint32) << 16).view(np.float32).reshape(rows, cols)


def _metrics(a: np.ndarray, b: np.ndarray) -> dict:
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    rel = np.linalg.norm(a64 - b64) / np.linalg.norm(b64)
    num = (a64 * b64).sum(axis=1)
    cos = num / (np.linalg.norm(a64, axis=1) * np.linalg.norm(b64, axis=1))
    return {
        "rel_l2": float(rel),
        "cos_mean": float(cos.mean()),
        "cos_min": float(cos.min()),
        "max_abs_over_rms": float(np.abs(a64 - b64).max() / np.sqrt((b64**2).mean())),
    }


def compare(args) -> int:
    ref = Path(args.ref)
    grid = json.loads((ref / "grid.json").read_text())
    rows, cols = grid["merged"], 2048
    oracle = np.fromfile(ref / "oracle_fp32.f32", dtype=np.float32).reshape(rows, cols)
    floor = np.fromfile(ref / "oracle_bf16.f32", dtype=np.float32).reshape(rows, cols)
    ninfer = _bf16_to_f32(Path(args.ninfer), rows, cols)
    mine, noise = _metrics(ninfer, oracle), _metrics(floor, oracle)
    fakeq = ref / "oracle_fakeq.f32"
    if fakeq.exists():
        quant = np.fromfile(fakeq, dtype=np.float32).reshape(rows, cols)
        print("NInfer vs fake-quantized FP32 oracle:", json.dumps(_metrics(ninfer, quant)))
        print("fake-quantized FP32 oracle vs FP32 oracle (quantization effect):", json.dumps(_metrics(quant, oracle)))
    print("NInfer vs FP32 oracle :", json.dumps(mine))
    print("BF16 transformers vs FP32 oracle (noise floor):", json.dumps(noise))
    ok = mine["rel_l2"] <= args.max_rel and mine["cos_min"] >= args.min_cos
    print("PASS" if ok else "FAIL", f"(rel_l2 <= {args.max_rel}, cos_min >= {args.min_cos})")
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("tower")
    p.add_argument("--ckpt", default=r"E:\LLM\qwen4-bf16")
    p.add_argument("--image", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--patches-only", action="store_true", help="write patches.bf16/grid.json only")
    p.set_defaults(run=tower)
    p = sub.add_parser("compare")
    p.add_argument("--ref", required=True)
    p.add_argument("--ninfer", required=True)
    p.add_argument("--max-rel", type=float, default=0.03)
    p.add_argument("--min-cos", type=float, default=0.99)
    p.set_defaults(run=compare)
    args = parser.parse_args()
    return args.run(args) or 0


if __name__ == "__main__":
    sys.exit(main())
