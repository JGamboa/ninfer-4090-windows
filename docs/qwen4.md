# Qwen4-35B-A3B on the RTX 4090

User guide for the `qwen4_moe` model: how to get it, run it, choose flags, and what it measured.
Architecture, memory budget and every measurement table are in the
[maintainer reference](maintainer/qwen4-model.md); the exact option spelling is in
[CLI](cli.md), [HTTP serving](serving.md) and the executables' `--help`.

## Artifact

[jgamboa/Qwen4-35B-A3B-NInfer-4090](https://huggingface.co/jgamboa/Qwen4-35B-A3B-NInfer-4090):
four variants, each a pair of files (`<name>.ninfer` plus `<name>.ninfer.part-0001`; keep both files of a
pair in the same folder, the first refers to the second by name). Pick one pair, see
[Artifact options](#artifact-options). Each file holds text, the vision tower, the official MTP
layer and an indexed proposal head; the vision tower loads only with `--vision`, the MTP layer and
head only with `--spec mtp`.

Converted by this project from the official BF16 checkpoint
[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0) with the `qwen4_35b_a3b`
recipe; each pair is about 40 GiB (the long-context pair 39 GiB). Download only the pair you want:

```powershell
hf download jgamboa/Qwen4-35B-A3B-NInfer-4090 --local-dir E:\models\qwen4 `
  --include "qwen4_35b_a3b.ninfer*"
```

Replace the pattern with `qwen4_35b_a3b_a8.ninfer*`, `qwen4_35b_a3b_a8_rco.ninfer*` (once uploaded), `qwen4_35b_a3b_longctx.ninfer*` or `qwen4_35b_a3b_lowram.ninfer*` for the other variants.

### Artifact options

All variants are the same model converted from the same checkpoint; they differ only in the
conversion recipe, and each is a separate file pair (the converter writes them with
`tools/convert`, see [weight conversion](weight-conversion.md)).

| Variant | Where | What changes | Measured effect (RTX 4090) |
|---|---|---|---|
| `qwen4_35b_a3b.ninfer` (default) | published | the recipe described above | reference figures in this guide; largest context on the GPU 106,496 tokens with MTP 3 + chain |
| `qwen4_35b_a3b_a8.ninfer` (A8 prefill) | published, same Hugging Face repo | same stored weights; the converter grants the int8-activation route (A8) to the Q8 attention/GDN projections and the routed experts | prefill +9 to +17 % (10K to 70K, device or `--kv-host`, any chunk); decode and memory unchanged; perplexity 5.3423 against 5.3381 (+0.08 %); greedy text can differ after a few tokens on near-ties |
| `qwen4_35b_a3b_lowram.ninfer` (IQ4_NL n-gram table; `tools/convert/qwen4_ple_iq4_override.py`) | published, same Hugging Face repo | the n-gram table is stored in 4-bit blocks instead of FP8; the file goes from 42.9 to 34 GB, with the same drop in host RAM (20.5 to 11.5 GiB) | quick-corpus perplexity 5.3403 against 5.3386 (+0.03 %); decode 292 tok/s chat and 639 tok/s 8K code edit (MTP 3 + chain); 64K needle answered correctly; saves host RAM, not VRAM |
| `qwen4_35b_a3b_longctx.ninfer` (expert down in Q4; `tools/convert/qwen4_expertdq4_override.py`) | published, same Hugging Face repo | the routed experts' down banks in Q4 instead of Q5/Q6, except layers 34, 38 and 39 (-1.16 GiB on the GPU); `qwen4_expertdq4_all_override.py` converts every layer (-1.34 GiB, not published) | largest context on the GPU (MTP 3 + chain, FP8 KV) 106,496 -> 184,320 tokens (MTP 2, no chain: 140,288 -> 203,776, and 231,424 for all layers); perplexity 5.3587 against 5.3386 (+0.38 %; +0.58 % all layers); decode and prefill equal; greedy text differs from the default on near-ties; needle prompt of 159,825 tokens answered correctly |
| `qwen4_35b_a3b_a8_rco.ninfer` (dense Q5/Q6 RCO; `tools/convert/qwen4_densequant.py:rco` or `qwen4_dense_update --variant rco` on the A8 artifact) | to be published in the same Hugging Face repo (not uploaded yet) | the text layers' dense projections in Q5 (191) and Q6 (9) instead of Q8 (19.0 instead of 19.5 GiB of weights on the GPU) | decode +7 to +9 %; MTP 3 + chain -0.3 to +0.2 %; prefill 10K/32K at chunk 1024 and 4096 -1 to +5 % (equal or faster in kernel time); prompts under 129 tokens prefill a few ms slower; perplexity +0.79 % ([details](maintainer/qwen4-model.md#dense-q5q6-projections)) |

**MTP weights of 2026-12-07.** Qwen republished the `mtp.*` weights of Qwen/Qwen4-35B-A3B (commit `e45bb95`,
"Update MTP weights (1207)"); nothing else in the checkpoint changed. All four published pairs carry the
updated layer. Files converted earlier (for example your own) keep the earlier MTP weights;
`tools/convert/qwen4_mtp_update.py` swaps only the 28 MTP objects of an existing
file (default or A8) for the updated layer and leaves the other 1,291 objects identical byte for byte
([weight conversion](weight-conversion.md)); decode without speculation, perplexity (5.3386 quick corpus) and
every non-MTP byte are unchanged. With the updated layer the draft is accepted further
([measurements](maintainer/qwen4-model.md#mtp)) and the draft-token rule below changes; the rule for files with
the earlier MTP weights stays `--draft-tokens 2`.

Pick the A8 file when prompts are long and prefill dominates (document or repository analysis);
for chat and short prompts it makes no difference. Pick the long-context file when you need more than
about 106K tokens on the GPU without `--kv-host` (it costs 0.38 % of perplexity). All published files run with
the same flags and the same binaries; the A8 route only activates with a file converted with the A8 override.

Memory needs:

| Resource | Amount |
|---|---|
| GPU | about 20.1 GiB of weights with MTP (24 GB card) |
| Host RAM | about 21.5 GiB free: the per-layer n-gram embedding table (mapped read-only from the file) plus 0.5 GiB of pinned memory for the token embedding |
| Host RAM with `--kv-host` | plus about 12.6 KiB per context token (12 GiB at 1M tokens) |

The n-gram table is read from the file mapping as text is processed. The first pass over new text
reads from disk (a prefetch hides most of it); a fast NVMe drive or enough free RAM to keep the file
cached avoids the slowdown.

With little free RAM, take the low-RAM file (or convert the table as IQ4_NL yourself) (about half the host RAM: 11.5 GB for the table, a 34 GB
artifact instead of 42.9 GB) using `tools/convert/qwen4_ple_iq4_override.py`, see
[Weight conversion](weight-conversion.md). It costs a little accuracy: quick-corpus perplexity 5.3416 against
5.3385 and a different greedy continuation in free-form chat; speed measured the same
([measurements](maintainer/qwen4-model.md#ple-table-variants)). The default FP8 table is unchanged.

## Quick start

```powershell
.\build\apps\ninfer.exe qwen4_35b_a3b.ninfer --prompt "Explain CUDA graphs." `
  --kv-dtype fp8 --max-context 32768 `
  --spec mtp --draft-tokens 3 --lm-head-draft
```

Image input: add `--vision` and pass `--messages chat.json` (see [CLI](cli.md)). Contexts above
2,051 tokens need `--kv-dtype fp8` or `bf16`: the query-sparse attention accepts no other KV format.

## Choosing flags

| Goal | Flags |
|---|---|
| Plain decode | `--kv-dtype fp8` |
| Chat | `--spec mtp --draft-tokens 3 --lm-head-draft` (2 with the earlier MTP weights) |
| Code edits and long documents | the chat flags plus `--ngram chain --ngram-max 15` |
| Context above ~140K tokens | `--kv-host` (see below) |
| Faster prefill | `--prefill-chunk 2048` (device KV, up to 124K context) or `4096` (with `--kv-host`) |

With the MTP weights of 2026-12-07, `--draft-tokens 3` matches 2 on chat (298 against 302 tok/s) and is
faster on code edits (450 against 387 tok/s alone, 632 against 573 with the chain). With the earlier weights
3 was slower than 2 everywhere (chat 267 against 283), so keep 2 with those files. For edit-only work,
`--draft-tokens 5 --ngram chain` reached 688 tok/s on the 8K edit prompts, but it costs 0.25 GiB more
runtime memory than 3 and chat gets slower (262 tok/s). `--draft-tokens 3` adds about 0.16 GiB to the runtime
reservation over 2 (0.36 GiB with the chain, at `--max-context` 40,960), so the largest context that
starts is lower than the figures in the table below, which were measured with 2. Measured with MTP 3 +
`--ngram chain --ngram-max 15`, chunk 1024, KV fp8, device KV: **106,496 tokens** on the default and A8 files
and **184,320** on the long-context file (`--max-context` 107,520 and 185,344 fail). `--ngram chain` leaves chat
unchanged and costs about 150 MiB of runtime memory, so with MTP 2 and device KV the largest context that
starts drops from 140,288 to 130,048 tokens.

### KV in host RAM (`--kv-host`)

Without it, the KV cache lives on the GPU and the largest `--max-context` that starts is **140,288
tokens** (MTP 2, `--kv-capacity auto`). `--kv-host` keeps the K/V and raw index-key planes of the
ten query-sparse attention layers in pinned host memory that the kernels read over PCIe. Pooled
keys, GDN state and weights stay on the GPU. Results are bit-identical to the device path.

Enable it with `--kv-host --kv-dtype fp8` on `ninfer` or `ninfer-serve` and raise `--max-context`;
automatic capacity growth is not offered. Two tuning options exist, and the defaults are usually
right: `--kv-host-cache-blocks` (device block cache per layer for decode, default 8192) and
`--kv-host-stage-blocks` (device staging for prefill, default 131072, 512 MiB, clamped to what the
context can hold).

The limit becomes device memory (pooled keys, staging, workspace), not RAM. Largest
`--max-context` that starts with MTP 2 + `--lm-head-draft`:

| `--prefill-chunk` | Device KV | `--kv-host` |
|---:|---:|---:|
| 1024 (default) | 140,288 | 448,000 |
| 2048 | 124,928 | 333,824 |
| 4096 | 99,328 | 200,704 |

Needle prompts were answered correctly up to 989,639 tokens (253K to 709K at 118 to 80 tok/s decode;
the million-token prefill took 83 minutes, so that is a demonstration, not a workflow).

## Measurements

One RTX 4090 at stock clocks, PCIe 4.0 x16, Windows 11, CUDA 13.4, KV fp8, greedy, thinking off.
Own prompts, not the standard benchmark protocol of the other models: indicative figures.

| Measurement | Result |
|---|---:|
| Decode, no speculation (short chat / 8K context) | 172 / 160 tok/s |
| Decode at 65K / 98K context, device KV | 150 / 147 tok/s |
| Decode at 65K / 98K context, `--kv-host` | 146 / 140 tok/s |
| MTP 2 + `--lm-head-draft`, chat / code edit after 8K (earlier MTP weights) | 283 / 369 tok/s |
| MTP 3 + `--lm-head-draft`, chat / code edit after 8K (MTP weights of 2026-12-07) | 298 / 450 tok/s |
| MTP 2 + n-gram chain, code edit 8K / 35K / 70K (`--kv-host`), earlier MTP weights | 508 / 493 / 454 tok/s |
| MTP 3 + n-gram chain, code edit 8K (MTP weights of 2026-12-07) | 632 tok/s |
| Prefill, 10K prompt, chunk 1024 / 2048 / 4096, device KV | 8.9k / 10.5k / 10.9k tok/s |
| Prefill at 65K-70K, `--kv-host`, chunk 1024 / 4096 | 6.5k / 8.6k tok/s |
| Perplexity, quick corpus (261,217 tokens, 4096 context, KV fp8) | 5.3385 |

No standard accuracy benchmark was run on this quantization; a 45-task suite through `ninfer-serve`
scored 44/45 on an earlier build. Video input was not tested. MTP above 65K with `--kv-host`,
perplexity with `--kv-host` and the n-gram chain with more than one lane were not measured.

## Launchers

[`scripts/qwen4-serve.bat`](../scripts/qwen4-serve.bat) starts `ninfer-serve` (OpenAI and Anthropic
APIs on `http://localhost:8080/v1`) with MTP 2 and the n-gram chain at a 90K context on the GPU;
[`scripts/qwen4-serve-host-kv.bat`](../scripts/qwen4-serve-host-kv.bat) uses `--kv-host` with a 200K
context and `--prefill-chunk 2048`. Set `MODEL` to the artifact path; both resolve the binaries from
this checkout's `build\` folder.

## Limits

- One lane is the measured configuration; concurrency above one is untested for Qwen4.
- A larger prefill chunk is numerically equivalent to 1024, not bit-identical (a near-tied token can
  change after the first few dozen tokens).
- The file runs only on this fork; it does not load in llama.cpp, vLLM, Transformers or other NInfer
  builds.
