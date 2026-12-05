#!/usr/bin/env python3
"""Add the REAL Qwen4 vision tower to the synthetic truncated checkpoint (make_synthetic.py).

`--out` (default E:\\LLM\\qwen4-synth-vl) holds hard links to the synthetic text shards, one extra shard
`model-vision.safetensors` with the real BF16 `model.visual.*` tensors of the real checkpoint (`--real`,
read locally; nothing is downloaded), a merged `model.safetensors.index.json`, a `config.json` with
`language_model_only: false`, and the image/video preprocessor files. Both transformers
(`Qwen4MoeForConditionalGeneration`) and NInfer's converter (`--components text,vision`) load it.

Merger gain. The real tower's merged output has RMS ~0.036 while the synthetic text embedding has
standard deviation 1 (make_synthetic.py), so unmodified image tokens would be invisible to the random
text stack and an image comparison would be insensitive. `--merger-gain G` (default 28) multiplies
`model.visual.merger.linear_fc2.{weight,bias}` by G (rounded to BF16 once; transformers and NInfer
read the same file), which brings the visual embeddings to RMS ~1. Everything else is the real tower.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

COPY_FROM_REAL = ("preprocessor_config.json", "video_preprocessor_config.json", "processor_config.json")
SKIP_FROM_SYNTH = {"reference", "_real_layout.json", "config.json", "model.safetensors.index.json"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--synth", default=r"E:\LLM\qwen4-synth")
    parser.add_argument("--real", default=r"E:\LLM\qwen4-bf16")
    parser.add_argument("--out", default=r"E:\LLM\qwen4-synth-vl")
    parser.add_argument("--merger-gain", type=float, default=28.0)
    args = parser.parse_args()
    synth, real, out = Path(args.synth), Path(args.real), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for entry in synth.iterdir():
        if entry.name in SKIP_FROM_SYNTH or not entry.is_file():
            continue
        target = out / entry.name
        if target.exists():
            continue
        try:
            os.link(entry, target)
        except OSError:
            shutil.copy2(entry, target)
    for name in COPY_FROM_REAL:
        shutil.copy2(real / name, out / name)

    real_index = json.loads((real / "model.safetensors.index.json").read_text())["weight_map"]
    prefix = "model.visual."
    tensors: dict[str, torch.Tensor] = {}
    for shard in sorted({file for name, file in real_index.items() if name.startswith(prefix)}):
        with safe_open(str(real / shard), framework="pt") as handle:
            for name in handle.keys():
                if name.startswith(prefix):
                    tensors[name] = handle.get_tensor(name).contiguous()
    for name in ("model.visual.merger.linear_fc2.weight", "model.visual.merger.linear_fc2.bias"):
        tensors[name] = (tensors[name].float() * args.merger_gain).to(torch.bfloat16)
    save_file(tensors, str(out / "model-vision.safetensors"), metadata={"format": "pt"})

    index = json.loads((synth / "model.safetensors.index.json").read_text())
    index["weight_map"].update({name: "model-vision.safetensors" for name in tensors})
    (out / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))

    config = json.loads((synth / "config.json").read_text())
    config["language_model_only"] = False
    (out / "config.json").write_text(json.dumps(config, indent=2))
    (out / "SYNTHETIC_VISION.json").write_text(
        json.dumps({"what": "synthetic text + real vision tower", "merger_gain": args.merger_gain,
                    "vision_tensors": len(tensors)}, indent=2)
    )
    print(f"wrote {out}: {len(tensors)} vision tensors, merger gain {args.merger_gain}")


if __name__ == "__main__":
    main()
