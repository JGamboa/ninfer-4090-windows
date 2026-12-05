#!/usr/bin/env python3
"""Image-prompt reference for the synthetic Qwen4 checkpoint with a vision tower (make_synthetic_vision.py).

Runs transformers `Qwen4MoeForConditionalGeneration` (CPU, BF16 like the checkpoint) on one user turn
`<image> + question`, built exactly like the checkpoint's chat template with thinking off:

  <|im_start|>system\\nReasoning effort is set to off.<|im_end|>\\n<|im_start|>user\\n<|vision_start|><|image_pad|><|vision_end|>QUESTION<|im_end|>\\n<|im_start|>assistant\\n<think></think>

(the single pad expanded to grid.prod()//4 pads in token space, as `Qwen4VLProcessor` does), and writes
`<out>`: {prompt_tokens, grid, top8 (ids and logprobs of the next-token distribution after the prompt),
greedy (the first --new tokens of greedy decoding), mrope_delta}. The NInfer side runs the same
image and question greedily through `ninfer` (`--vision`, `--no-thinking`, `--greedy`) and compares the
token ids; `--compare` does that (first-token argmax must agree, the greedy prefix agreement is reported).

Usage (venv E:\\LLM\\qwen4-ref-venv\\Scripts\\python.exe, cwd the repository):
  python tools\\qwen4_ref\\reference_vision.py run --ckpt E:\\LLM\\qwen4-synth-vl --image img.png \\
      --question "Describe this image." --out ref.json [--dtype bfloat16|float32]
  python tools\\qwen4_ref\\reference_vision.py compare --ref ref.json --ninfer-ids "12,34,..."
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch


def build_text_prompt(ckpt: Path, question: str):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(ckpt / "tokenizer.json"))
    text = (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think></think>"
    )
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    return None, None, torch.tensor([ids]), torch.zeros(1, len(ids), dtype=torch.long)


def build_prompt(ckpt: Path, image_path: Path, question: str):
    if str(image_path) == "none":
        return build_text_prompt(ckpt, question)
    from PIL import Image
    from tokenizers import Tokenizer
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor

    processor = Qwen2VLImageProcessor.from_pretrained(str(ckpt))
    image = Image.open(image_path).convert("RGB")
    batch = processor(images=[image], return_tensors="pt")
    grid = batch["image_grid_thw"]
    merged = int(grid.prod(-1)[0]) // 4
    tokenizer = Tokenizer.from_file(str(ckpt / "tokenizer.json"))
    head = (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        "<|im_start|>user\n<|vision_start|>"
    )
    tail = f"<|vision_end|>{question}<|im_end|>\n<|im_start|>assistant\n<think></think>"
    pad = tokenizer.token_to_id("<|image_pad|>")
    ids = tokenizer.encode(head, add_special_tokens=False).ids + [pad] * merged
    ids += tokenizer.encode(tail, add_special_tokens=False).ids
    types = [1 if token == pad else 0 for token in ids]
    return batch["pixel_values"], grid, torch.tensor([ids]), torch.tensor([types])


def run(args) -> None:
    from transformers import AutoConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForConditionalGeneration

    ckpt = Path(args.ckpt)
    pixel_values, grid, input_ids, mm_types = build_prompt(ckpt, Path(args.image), args.question)
    dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16
    config = AutoConfig.from_pretrained(str(ckpt))
    model = Qwen4MoeForConditionalGeneration.from_pretrained(str(ckpt), config=config, dtype=dtype)
    model.eval()
    kwargs = dict(input_ids=input_ids, attention_mask=torch.ones_like(input_ids))
    if pixel_values is not None and args.visual_embeds:
        # Inject NInfer's own tower output (raw BF16 [merged, 2048]) so the comparison isolates the
        # text integration (scatter, PLE ids, MRoPE, QSA) from the tower's quantization error.
        from transformers.modeling_outputs import BaseModelOutputWithPooling

        raw = np.fromfile(args.visual_embeds, dtype=np.uint16)
        embeds = torch.from_numpy((raw.astype(np.uint32) << 16).view(np.float32)).reshape(-1, 2048).to(dtype)
        kwargs.update(
            mm_encoder_outputs={"image": BaseModelOutputWithPooling(pooler_output=(embeds,))},
            image_grid_thw=grid,
            mm_token_type_ids=mm_types,
        )
    elif pixel_values is not None:
        kwargs.update(pixel_values=pixel_values.to(dtype), image_grid_thw=grid, mm_token_type_ids=mm_types)
    if args.variant == "pads":  # diagnostic: placeholder embeddings, no visual features, plain positions
        kwargs = dict(input_ids=input_ids, attention_mask=torch.ones_like(input_ids))
    elif args.variant == "plainpos":  # diagnostic: visual features but 1-D positions
        kwargs["position_ids"] = torch.arange(input_ids.shape[1])[None, None].expand(3, 1, -1)
    with torch.no_grad():
        logits = model(**kwargs).logits[0, -1].float()
    logprobs = torch.log_softmax(logits, dim=-1)
    top = logprobs.topk(8)
    if args.variant != "normal":
        generated = None
        new_tokens = [int(top.indices[0])]
    else:
      try:
        with torch.no_grad():
            generated = model.generate(**kwargs, do_sample=False, max_new_tokens=args.new)
        new_tokens = generated[0, input_ids.shape[1] :].tolist()
      except Exception as error:  # injected embeddings may not survive generate's input preparation
        print("generate failed:", repr(error)[:200])
        new_tokens = [int(top.indices[0])]
    result = {
        "prompt_tokens": int(input_ids.shape[1]),
        "image_tokens": int(mm_types.sum()),
        "grid": [int(v) for v in grid[0]] if grid is not None else None,
        "dtype": args.dtype,
        "top8": {"ids": top.indices.tolist(), "logprobs": top.values.tolist()},
        "greedy": new_tokens,
        "mrope_delta": int(model.model.rope_deltas.flatten()[0]) if model.model.rope_deltas is not None else None,
    }
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "top8"}))
    print("top8", result["top8"])


def compare(args) -> int:
    ref = json.loads(Path(args.ref).read_text())
    got = [int(v) for v in args.ninfer_ids.split(",") if v.strip()]
    want = ref["greedy"]
    n = min(len(got), len(want))
    prefix = 0
    while prefix < n and got[prefix] == want[prefix]:
        prefix += 1
    gap = ref["top8"]["logprobs"][0] - ref["top8"]["logprobs"][1]
    print(f"first token: ninfer {got[0] if got else None} reference {want[0]} (reference top1-top2 gap {gap:.3f} nats)")
    print(f"greedy agreement: {prefix}/{n} leading tokens")
    ok = bool(got) and (got[0] == want[0] or gap < args.tie_gap) and prefix >= args.min_prefix
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run")
    p.add_argument("--ckpt", default=r"E:\LLM\qwen4-synth-vl")
    p.add_argument("--image", required=True)
    p.add_argument("--question", default="Describe this image.")
    p.add_argument("--out", required=True)
    p.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    p.add_argument("--new", type=int, default=16)
    p.add_argument("--variant", choices=("normal", "pads", "plainpos"), default="normal")
    p.add_argument("--visual-embeds", help="raw BF16 [merged,2048] tower output to inject (NInfer's)")
    p.set_defaults(run=run)
    p = sub.add_parser("compare")
    p.add_argument("--ref", required=True)
    p.add_argument("--ninfer-ids", required=True)
    p.add_argument("--tie-gap", type=float, default=0.15)
    p.add_argument("--min-prefix", type=int, default=4)
    p.set_defaults(run=compare)
    args = parser.parse_args()
    return args.run(args) or 0


if __name__ == "__main__":
    sys.exit(main())
