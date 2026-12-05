#!/usr/bin/env python3
"""FP32 reference of the Qwen4 MTP draft chain, built from the `qwen4_moe` torch modules of transformers.

transformers has no MTP head, so this script assembles it from the checkpoint's `mtp.*` tensors with
the model's own modules (decoder layer, gated residual, RMSNorm) and the stem of the draft:

  e_i        = RMSNorm_pre_fc_embedding(embed(x_{i+1}))
  n_i        = RMSNorm_pre_fc_hidden(S_i)                 # over the whole S*H = 8192 vector
  stream_s   = fc_hidden(n_i[s*H:(s+1)*H]) + fc_embedding(e_i)      for every stream s
  streams'   = decoder_layer(stream)                       # full attention + QSA indexer + MoE, no PLE
  logits     = lm_head(final_mixer(streams'))              # final_mixer = mtp.hyper_connection_mixer

where S_i are the target's pre-final-mixer streams at position i (BF16, the carried hidden of the
Program). Draft step 1 at position i predicts x_{i+2}. Step k+1 feeds the streams' of step k and the
argmax token of step k back through the same stem (column position i+k); the draft layer attends over
its own columns 0..i (built from the verified tokens) plus the chain columns.

Numerics: the target forward runs in BF16 (as reference_logprobs.py); everything from the stem on runs
in FP32 from the BF16 streams. Output `<ckpt>/reference/reference_mtp.json`, per prompt and selected
start position: per-step argmax, top1-top2 margin and logprob of the token the verified sequence holds
at that offset (when it exists).

Usage: python reference_mtp.py --ckpt E:\\LLM\\qwen4-synth --only len17,len300 --positions 8 --depth 3
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import struct
import time

import torch
import torch.nn.functional as F


def read_safetensors(path: str, names: set[str]) -> dict[str, torch.Tensor]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        base = 8 + n
        out = {}
        for name, meta in header.items():
            if name == "__metadata__" or name not in names:
                continue
            begin, end = meta["data_offsets"]
            f.seek(base + begin)
            raw = bytearray(f.read(end - begin))
            dtype = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16}[meta["dtype"]]
            out[name] = torch.frombuffer(raw, dtype=dtype).reshape(meta["shape"]).clone()
        return out


def load_mtp_tensors(ckpt: str) -> dict[str, torch.Tensor]:
    index = json.load(open(os.path.join(ckpt, "model.safetensors.index.json")))["weight_map"]
    by_file: dict[str, set[str]] = {}
    for name, shard in index.items():
        if name.startswith("mtp."):
            by_file.setdefault(shard, set()).add(name)
    tensors: dict[str, torch.Tensor] = {}
    for shard, names in by_file.items():
        tensors.update(read_safetensors(os.path.join(ckpt, shard), names))
    return tensors


class MtpDraft(torch.nn.Module):
    def __init__(self, cfg, layer_idx: int, tensors: dict[str, torch.Tensor]):
        super().__init__()
        from transformers.models.qwen4_moe.modeling_qwen4_moe import (
            Qwen4MoeTextDecoderLayer,
            Qwen4MoeTextGatedResidual,
            Qwen4MoeTextRMSNorm,
        )

        h = cfg.hidden_size
        self.hc = cfg.hc_count
        self.norm_embedding = Qwen4MoeTextRMSNorm(h, eps=cfg.rms_norm_eps)
        self.norm_hidden = Qwen4MoeTextRMSNorm(h * self.hc, eps=cfg.rms_norm_eps)
        self.fc_embedding = torch.nn.Linear(h, h, bias=False)
        self.fc_hidden = torch.nn.Linear(h, h, bias=False)
        self.layer = Qwen4MoeTextDecoderLayer(cfg, layer_idx)
        if self.layer.layer_type != "indexed_attention" or self.layer.ple is not None:
            raise ValueError("the draft layer template must be a full-attention layer without PLE")
        self.final_mixer = Qwen4MoeTextGatedResidual(cfg, use_combine=False)

        def take(prefix: str) -> dict[str, torch.Tensor]:
            return {k[len(prefix):]: v.float() for k, v in tensors.items() if k.startswith(prefix)}

        self.norm_embedding.load_state_dict({"weight": tensors["mtp.pre_fc_norm_embedding.weight"].float()})
        self.norm_hidden.load_state_dict({"weight": tensors["mtp.pre_fc_norm_hidden.weight"].float()})
        self.fc_embedding.load_state_dict({"weight": tensors["mtp.fc_embedding.weight"].float()})
        self.fc_hidden.load_state_dict({"weight": tensors["mtp.fc_hidden.weight"].float()})
        self.layer.load_state_dict(take("mtp.layers.0."), strict=True)
        self.final_mixer.load_state_dict(take("mtp.hyper_connection_mixer."), strict=True)
        self.float().eval()

    def stem(self, streams: torch.Tensor, embedded: torch.Tensor) -> torch.Tensor:
        """streams [T, S*H], embedded [T, H] -> [T, S*H]."""
        h = embedded.shape[-1]
        e = self.norm_embedding(embedded)
        n = self.norm_hidden(streams).reshape(streams.shape[0], self.hc, h)
        out = self.fc_hidden(n) + self.fc_embedding(e).unsqueeze(1)
        return out.reshape(streams.shape[0], self.hc * h)

    def block(self, x: torch.Tensor, position_embeddings, mask) -> torch.Tensor:
        return self.layer(x[None], position_embeddings=position_embeddings, attention_mask=mask,
                          conv_mask=None, cache=None, ple_input_ids=None)[0]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", default=r"E:\LLM\qwen4-synth")
    ap.add_argument("--only", default="")
    ap.add_argument("--positions", type=int, default=8, help="start positions per prompt (evenly spaced)")
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out-name", default="reference_mtp.json")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    from transformers import Qwen4MoeForCausalLM
    from transformers.masking_utils import create_compression_mask

    prompts = json.load(open(os.path.join(args.ckpt, "reference", "prompts.json")))["prompts"]
    only = set(filter(None, args.only.split(",")))
    if only:
        prompts = [p for p in prompts if p["id"] in only]

    t0 = time.time()
    model = Qwen4MoeForCausalLM.from_pretrained(args.ckpt, dtype=torch.bfloat16).eval()
    cfg = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    first_full = next(i for i, t in enumerate(cfg.layer_types) if t == "indexed_attention")
    layer_cfg = copy.deepcopy(cfg)
    layer_cfg.ple_layer_ids = []  # the draft layer has no PLE
    draft = MtpDraft(layer_cfg, first_full, load_mtp_tensors(args.ckpt))
    print(f"loaded in {time.time() - t0:.1f}s", flush=True)

    captured: dict[str, torch.Tensor] = {}
    hook = model.model.hyper_connection_mixer.register_forward_hook(
        lambda module, inputs, output: captured.__setitem__("streams", inputs[0].detach()))
    embed = model.model.embed_tokens
    head = model.lm_head
    result = {"format": "qwen4-ref-mtp-v1", "checkpoint": args.ckpt, "depth": args.depth,
              "stem": "full-vector pre_fc_norm_hidden; fc_hidden per stream + fc_embedding broadcast",
              "prompts": []}
    for prompt in prompts:
        tokens = prompt["tokens"] if "tokens" in prompt else prompt["ids"]
        n = len(tokens)
        ids = torch.tensor([tokens])
        with torch.no_grad():
            model.model(input_ids=ids)
            streams = captured["streams"][0].float()                 # [n, S*H], BF16 values
            embedded = embed(ids)[0].float()                          # [n, H]
            starts = sorted({int(round(i * (n - 3) / max(args.positions - 1, 1))) for i in range(args.positions)}) \
                if n > 3 else []
            # Verified stems: column i pairs S_i with x_{i+1}.
            stems = draft.stem(streams[: n - 1], embedded[1:])
            rows = []
            for i in starts:
                chain_stems = [stems[: i + 1]]
                steps = []
                for k in range(args.depth):
                    seq = torch.cat(chain_stems, dim=0)
                    length = seq.shape[0]
                    position_ids = torch.arange(length)[None].expand(3, 1, -1)
                    dummy = torch.zeros(1, length, cfg.hidden_size)
                    pe = model.model.rotary_emb(dummy, position_ids)
                    mask = create_compression_mask(config=cfg, inputs_embeds=dummy, attention_mask=None,
                                                   cache=None)
                    out = draft.block(seq, pe, mask)                # [length, S*H]
                    last = out[-1:]
                    mixed = draft.final_mixer(last)
                    logits = head(mixed.to(head.weight.dtype)).float()[0]
                    logp = F.log_softmax(logits, dim=-1)
                    top2 = torch.topk(logits, 2)
                    token = int(top2.indices[0])
                    target_index = i + 2 + k
                    steps.append({
                        "argmax": token,
                        "margin": float(top2.values[0] - top2.values[1]),
                        "logprob_of_sequence_token":
                            float(logp[tokens[target_index]]) if target_index < n else None,
                        "sequence_token": tokens[target_index] if target_index < n else None,
                    })
                    chain_embedded = embed(torch.tensor([token])).float()
                    chain_stems.append(draft.stem(last, chain_embedded))
                rows.append({"start": i, "steps": steps})
            result["prompts"].append({"id": prompt["id"], "n_tokens": n, "rows": rows})
            print(prompt["id"], "done", flush=True)
    hook.remove()
    out_path = os.path.join(args.ckpt, "reference", args.out_name)
    with open(out_path, "w") as f:
        json.dump(result, f)
    print("wrote", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
