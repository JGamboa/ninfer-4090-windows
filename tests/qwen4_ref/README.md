# Qwen4 end-to-end reference (synthetic real-shape checkpoint)

Verifies the NInfer Qwen4-35B-A3B port against transformers `qwen4_moe` without the real 113 GB model.
A random-weight, real-shape checkpoint truncated to 8 layers (`[GDN,GDN,GDN,full] x 2`, PLE at layer 2,
MTP layer included, n-gram table reduced to base 50000, vision omitted) is evaluated by the PyTorch reference
and by NInfer causal scoring; the logprobs are compared. All tools live in `tools/qwen4_ref/`.

## Regenerate everything

Environment (outside the repo; CPU torch + transformers main + safetensors + numpy only):

```powershell
python3 -m venv E:\LLM\qwen4-ref-venv                      # Python 3.12 (Store)
E:\LLM\qwen4-ref-venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
E:\LLM\qwen4-ref-venv\Scripts\python.exe -m pip install safetensors numpy "git+https://github.com/huggingface/transformers.git"
```

Verified with torch 2.15.0+cpu and transformers 5.27.0.dev0 (the `qwen4_moe` model lives in main; the config of the
real model says 5.26.0.dev0; the modeling file is byte-identical to the copy the port was written against).

```powershell
cd E:\LLM\ninfer-qwen4
$py = "E:\LLM\qwen4-ref-venv\Scripts\python.exe"
& $py tools\qwen4_ref\make_synthetic.py          # -> E:\LLM\qwen4-synth (16.4 GiB, ~3 min; aborts below 60 GB free)
& $py tools\qwen4_ref\reference_logprobs.py --check-real-buffers   # BF16 reference -> E:\LLM\qwen4-synth\reference (~8 min, 16 GB RAM)
& $py tools\qwen4_ref\reference_logprobs.py --dtype float32 --out-name reference_fp32.json   # FP32 oracle (~2 min, ~33 GB RAM)
& $py tools\qwen4_ref\reference_logprobs.py --fake-quant-group 128 --out-name reference_fakeq4.json --no-qsa-dense-check   # optional Q4 noise probe
```

`make_synthetic.py` needs the network once: it reads the real tensor layout from the safetensors headers of
`Qwen/Qwen4-35B-A3B` (HTTP range requests, a few KB per shard; cached in `E:\LLM\qwen4-synth\_real_layout.json`)
and the tokenizer files (about 24 MB, no file near 100 MB). The real weights are never downloaded.

Outputs in `E:\LLM\qwen4-synth\reference\`: `prompts.json` (the token ids NInfer must score),
`reference_logprobs.json` (BF16, the default `--ref` of compare.py), `reference_fp32.json` (FP32 oracle),
`reference_fakeq4.json`, `checks.json` (+ `*_checks.json` of the other runs), `hidden_norms.json`,
`hidden_states.safetensors` (BF16 per-stage tensors of the 17-token prompt, for localising a divergence).
Schemas are in the docstrings of `reference_logprobs.py` and `compare.py`.

## Comparing NInfer

1. Convert `E:\LLM\qwen4-synth` with the Qwen4 recipe (BF16 weights for the exact comparison, the Q4 recipe for
   the quantised one).
2. For every prompt in `prompts.json` call `Engine::score_tokens(tokens + [extra], 1, {.argmax = true})`
   (`apps/score_export` is the template) and write `{"format": "ninfer-score-v1", "prompts": [{"id", "logprobs":
   logprobs[:n-1], "argmax": argmax[:n]}]}`. The extra token makes the prediction after the last token (and
   the 1-token prompt) observable; the first n-1 rows are unaffected by it.
3. `python tools\qwen4_ref\compare.py --ninfer <ninfer.json> --profile bf16|q4` (exit 0 = pass). Add
   `--ref E:\LLM\qwen4-synth\reference\reference_fp32.json` to compare against the FP32 oracle instead of
   transformers' BF16 (preferred by AGENTS.md; NInfer's own noise is then about half of the BF16-vs-BF16 case).
   Optional `"next_logprob"` per prompt (score `tokens + [its own next token]`, take the last logprob) makes the
   check at n=2052 sensitive to QSA: only the prediction after the last token sees the first sparse row there.

## Design of the random weights (why the gains are what they are)

Measured on this machine (transformers 5.27.0.dev0, CPU torch; BF16 = the real checkpoint dtype):

* With "natural" gains (block outputs as large as the residual stream) the random 8-layer network is chaotic:
  transformers BF16 vs transformers FP32 gives mean |dlogprob| ~1.2 nats and top-1 agreement 22 %, almost all of
  it from MoE expert-set flips and their amplification (forcing the FP32 routing into the BF16 run brings it to
  0.11). No BF16 implementation could pass an end-to-end comparison on such weights. Output gains were
  therefore reduced until the noise floor is small while real bugs stay visible: a shifted expert index or a
  skipped GDN block moves the logprobs by 0.3..0.8 nats (8..20x the noise).
* Final checkpoint, transformers BF16 vs FP32: mean 0.043..0.059, p99 0.15..0.30, max 0.25..0.82, top-1
  agreement excluding 0.15-nat ties >= 0.991 (strict 0.95..0.97) on all prompts.
* QSA: lengths 2047 and 2051 are dense-equivalent (sparse == dense logprobs exactly, no sparse row); at 2052 only
  the last query row is sparse (so only the next-token prediction sees it); at 4200 rows 2051..4199 are sparse in
  both full-attention layers (3 and 7). Sparse vs dense on len4200: mean 0.17 nats over all rows (0.34 over the
  sparse rows), max 2.0, 626 argmax changes, i.e. 2-5x the BF16 noise, so a dense stand-in for QSA fails the
  `bf16` profile (sparse-row mean tolerance 0.15, noise 0.07).
* Fake Q4 (RTN int4 group 128) vs BF16: mean 0.47..0.54, p99 1.6..1.7: the `q4` profile is an order-of-magnitude
  bound only.

## What the reference proves, and its limits

* Layout: transformers loads the synthetic checkpoint with the real tensor names, no missing/unexpected keys.
* PLE: an independent implementation of the doc's n-gram hashing equals the ids transformers uses, for every
  prompt (EOS segments included); the checkpoint buffers equal the real checkpoint's (`--check-real-buffers`); the geometry code reproduces the real values for the real base.
* QSA: the sparse path executes for prompts of 2052+ tokens and not below (hook evidence in `checks.json`);
  `qsa_vs_dense` shows the logprob effect of the sparse selection.
* Real-checkpoint facts checked on the way: the PLE hash buffers (`layer_multipliers`, `ngram_heads_vocab_sizes`,
  `ngram_heads_offsets`) at base 10,000,000 equal the real checkpoint's, and the real n-gram shards are
  [1250028, 128] (160,003,584 rows x 128 dims = ple_embed_dim 2048 over 16 heads); `qwen4_exp-model.md` quotes a
  [320001536, 160] table, which belongs to a different checkpoint. Router, GDN `A_log`/`dt_bias` and all norms
  are BF16 on disk; expert tensors are fused 3-D (`experts.gate_up_proj`, `experts.down_proj`, no `.weight`).
* Not covered: the vision tower, the MTP layer's mathematics (loaded by NInfer only; transformers ignores
  `mtp.*`), decode/cache paths of the reference, a trained model's activation statistics, the full 40-layer
  depth, the real 160M-row n-gram table (row addressing at large offsets is not exercised).

Static checks: `python -m py_compile` on the three scripts (run with the Python 3.12 venv; no 3.11 is installed on
this machine).

## Chat frontend against the Hugging Face template and tokenizer

`chat_oracle.py` renders the checkpoint's `tokenizer-compat/chat_template.jinja` with Jinja2 (the way
transformers does) and tokenizes it with the Hugging Face `tokenizers` library on the stock
`tokenizer-compat/tokenizer.json` (`<think>`/`</think>` special, no normalizer). It compares prompt
token ids, `starts_in_reasoning` and the reasoning/content split of generated text with the NInfer
frontend, driven by `ninfer_qwen3_5_frontend_test --chat-dump <resource_dir> <cases.json> <out.json>`
(CPU only, no artifact). Needs `jinja2` and `tokenizers`; no `tiktoken`: the reference
`encoding_qwen4.py` path is not exercised. See the docstring of `chat_oracle.py` for the three steps.
