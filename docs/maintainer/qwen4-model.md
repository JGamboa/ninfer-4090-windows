# Qwen4 model reference

This reference describes the Qwen4 Text mathematics NInfer runs: hyper-connection residual streams,
a per-layer n-gram embedding (PLE), query-sparse attention (QSA), Gated DeltaNet and a routed MoE.
The released instance is `Qwen/Qwen4-35B-A3B` (`Qwen4MoeForConditionalGeneration`, `model_type`
`qwen4_moe`). Its mathematics equal `qwen4_exp` (the 43 modeling classes of transformers'
`modeling_qwen4_moe.py` and `modeling_qwen4_exp.py` are the same), so one execution path serves
both. The authoritative source is transformers' `modeling_qwen4_moe.py`; every formula below was
transcribed from it.

[Qwen3.5 model reference](qwen3_5-model.md) defines the GDN recurrence, gated GQA, interleaved
partial MRoPE and routed-expert SwiGLU that Qwen4 reuses unchanged unless stated here. The model
and the converter are adapted from
[sybrix/qwen3.8-flash-next-ninfer](https://github.com/sybrix/qwen3.8-flash-next-ninfer)@`a2fd69b`
(Apache-2.0); files derived from it carry a provenance line. Vision is not part of this reference:
Qwen4 reuses the Qwen3.5 tower, and the Qwen4 Vision path is not yet qualified.

## Architecture and configuration

| `architectures[0]` (checkpoint) | `model_type` | Artifact `architectures[0]` |
|---|---|---|
| `Qwen4MoeForConditionalGeneration` | `qwen4_moe` (Text: `qwen4_moe_text`) | `Qwen4MoeForCausalLM` (MTP draft: `Qwen4MoeMTP`) |

Qwen4-35B-A3B geometry (equal to Qwen3.6-35B-A3B apart from the additions below):

| Quantity | Value |
|---|---:|
| Hidden width H | 2048 |
| Hyper-connection streams S (`hc_count`) / mixer rank R (`hc_lowrank`) | 4 / 256 |
| Text layers | 40 |
| Full attention (QSA) / GDN layers | 10 / 30, full at indices `3,7,...,39` (`full_attention_interval` 4) |
| Q heads / KV heads / head dimension | 16 / 2 / 256 |
| GDN key heads / value heads / head dimension | 16 / 32 / 128 |
| GDN convolution width | 4 |
| Routed experts / selected per token | 256 / 8 |
| Routed / shared expert width | 512 / 512 |
| QSA indexer heads / KV heads / head dimension | 4 / 1 / 128 |
| QSA compress ratio / token budget | 4 / 2048 |
| PLE layers (`ple_layer_ids`, 1-based) | `[2]`, zero-based block 1 (a GDN block) |
| PLE n-gram order / heads per order / row width | 3 / 8 / 128 (`ple_embed_dim` 2048 = 16 heads x 128) |
| PLE `split_ngram_parts` / table rows | 128 shards / 160,003,584 (padded to a multiple of 512) |
| PLE convolution width / dilation | 4 / 3 |
| Embedding / output matrix rows | 248320, untied |
| `rms_norm_eps`, `rope_theta`, partial rotary, MRoPE sections | 1e-6, 1e7, 0.25, `[11,11,10]` |
| GDN output-gate activation (`output_gate_type`) | sigmoid |
| MTP | 1 hybrid full-attention layer (`mtp_num_hidden_layers` 1) |

## Norm conventions

`RMSNorm(x; w)` over width D is zero-centred: `x / sqrt(mean(x^2) + eps) * (1 + w)`, computed in
FP32 and rounded to the activation dtype. A *grouped* RMSNorm of width `S*H` with group size H
normalizes each of the S contiguous H-wide groups independently, then applies the full `S*H`
weight vector. GDN's output norm is the non-centred gated form `w * RMS(o) * sigmoid(z)`
(Qwen3.5 uses SiLU).

## Residual topology: hyper-connections

The residual stream between blocks is `X in R^{S*H}` per token. There is no per-block input
RMSNorm, no post-attention RMSNorm and no final RMSNorm; hyper-connection mixers replace all
three. Embedding: `X_0 = repeat(E[token], S)`.

A *gated residual* `GR` has weights `(n in R^{SH}, D in R^{RxSH}, U in R^{SHxR}, B in R^{SxSH})`:

```text
N   = GroupedRMSNorm(X; n)
m   = sigmoid( U . silu( (D . N) / S ) )          # R^{SH}
u   = mean_s ( m[s] * N[s] )                      # R^H, the block input
c   = 2 * sigmoid( (B . N) / S )                  # R^S, injection weights (absent on the final mixer)
```

Each block applies two: `(u, c) = GR_mixer(X); y = Mixer(u); X[s] += c[s] * y`, then
`(u, c) = GR_ffn(X); y = MoE(u); X[s] += c[s] * y`. After the last block `u = GR_final(X)` feeds the
output head: `logits = W_out . u`. Parameter names: `text/layers/L/mixer_residual/{norm,down,up,inject}`,
`text/layers/L/ffn_residual/...`, final mixer under `text/`.

The Op is `hyper_connection` (`include/ninfer/ops/hyper_connection.h`). The residual stays BF16 and
the per-token `S*H` stream is workspace inside a phase; only the last token's pre-mixer streams
survive it, as the carried hidden (`TextConfig::carried_hidden_width()`, StateImage `hidden`).
Logits from a carried hidden apply the final mixer first.

## PLE: per-layer n-gram embedding

Block 1 first adds `X <- X + PLE(X, tokens)`, before its mixer gated residual.

**Hashing.** With vocabulary V=248320, order G=3, 8 heads per order, and the integer constants
`multipliers[0..2]`, `head_vocab_sizes[0..15]`, `head_offsets[0..15]` (derived from the config
`seed`, checked by the converter against the checkpoint buffers):

```text
t_j   = token at position p - j, or EOS if p - j precedes the start of the token's EOS-delimited
        segment (EOS = 248044; the EOS position itself starts a new segment after itself)
mix_g = XOR_{j=0}^{g-1} ( t_j * multipliers[j] )          # unsigned 64-bit wrapping multiply, g in {2,3}
id[h] = (mix_g mod head_vocab_sizes[h]) + head_offsets[h]  # heads 0-7 use g=2, heads 8-15 use g=3
```

A new request hashes against `[EOS, EOS]`. Nothing is checkpointed for the token history: the hash
of position p reads the sequence ledger.

**PLE host table.** The table (`[160003584, 128]`) is 20.5 GB of FP8-E4M3 stored as 128 row
shards (`text/layers/1/ple/table/0..127`) with one BF16 `table_scale` per layer. It is bound
`Residency::Mapped`: the loader maps the container file in place and the table is never uploaded
to the GPU. Per token the host hashes the n-gram, copies the 16 head rows (16 x 128 = 2048 FP8 bytes,
`kPleRowBytes`) and ships them: Prefill gathers a chunk into pinned staging
(`Qwen4State::ple_staging`), ordinary decode carries one row set per column in the round ingress,
and speculative verify columns carry theirs in the MTP round ingress. The `ple_dequantize` Op decodes the rows on the
device with `table_scale`. `execution/ple_rows.{h,cpp}` is the host half.

**Gated injection** (device, `ple` Op):

```text
e   = concat_h Table[id[h]]  * table_scale                      # R^{2048}
K   = GroupedRMSNorm(W_k . e; n_k)                              # W_k in R^{SHxH}: S keys of H
v   = W_v . e                                                   # W_v in R^{HxH}
Q   = GroupedRMSNorm(X; n_q)
g_s = <K[s], Q[s]> / sqrt(H);  g_s = sign(g_s) * sqrt(max(|g_s|, 1e-6))
g   = concat_s sigmoid(g_s) * v                                 # R^{SH}
gn  = GroupedRMSNorm(g; n_c)
PLE = g + silu( DepthwiseCausalConv(gn; w_conv, kernel 4, dilation 3) )
```

The convolution reads positions `p, p-3, p-6, p-9`; each request keeps the last 9 `gn` vectors
(BF16 `[S*H, 9]`) as a StateImage component with the GDN state of the same slot, so checkpoints,
prefix reuse and replica copies carry it. Speculative verify records instead of updating the
window (`ple_conv_residual_record` plus the fold), as GDN does.

## Query-sparse attention (QSA)

Each full-attention layer has an indexer on top of the Qwen3.5 gated GQA. From the block input u:

```text
[q_I (4 x 128) | k_I (1 x 128)] = W_I . u            # stored as index_query / index_key
q_I = RoPE(RMSNorm_128(q_I; n_qI))                   # same partial MRoPE as Text
cache k_I per token (raw: pre-norm, pre-RoPE)
```

For query position p with V visible tokens, blocks of 4 consecutive visible tokens (complete
blocks only) are pooled: `kbar_b = RoPE_{pos(first token of b)}(RMSNorm_128(mean(k_I in b); n_kI))`;
`score_b = sum_heads relu(<q_I, kbar_b>) / sqrt(128)`. The top `2048/4 = 512` blocks plus the
`V mod 4` tail tokens form the attended set; attention is then ordinary gated GQA over that set.

When `V <= budget + compress_ratio - 1 = 2051` every complete block is selected and QSA equals
dense causal attention, so layers run the dense path (no indexer work) up to 2051 visible tokens
and switch to `qsa_select` plus `qsa_sparse_attention` beyond it. The switch is per call, so decode
CUDA Graph tiers past the extent form their own topology class. The indexer projections stay BF16:
their scores select tokens. The index keys live in the paged KV pool (see
[Paged KV context store](paged-kv-cache.md), "QSA index-key plane"); `max_context` above 2051 needs
that plane, and requires `--kv-dtype` `bf16` or `fp8` (the Row256 FP8 profile); the other KV profiles
are rejected at startup beyond 2051 tokens.

## Sparse MoE

Identical to Qwen3.5 MoE: softmax over all 256 router logits, top-8, renormalize
(`norm_topk_prob`), SwiGLU experts, sigmoid-gated shared expert.

## MTP

One hybrid full-attention block with its own paged KV (including an index plane) drafts tokens for
`--spec mtp --draft-tokens N` (full output head only). Following the checkpoint's `mtp.*` weights,
each target stream s of the pre-mixer state is fused as
`hidden_projection(hidden_norm(streams))_s + embedding_projection(embedding_norm(e))`, then the
hyper-connection block (QSA indexer, MoE) and the draft's own final stream mixer feed the shared
output head. Chained drafts feed back the draft's pre-mixer streams. Verify records PLE and GDN
state instead of committing it. The stem projections (`mtp/embedding_projection`,
`mtp/hidden_projection`, 2048x2048) are BF16 because the Q8 Linear route has no registered shape
for them.

## Frontend, tokenizer and chat template

The artifact embeds the stock Qwen4 `tokenizer-compat/` resources (`tokenizer.json`,
`tokenizer_config.json`, `chat_template.jinja`). The Qwen4 reference tokenizer
(`tokenization_qwen4.py`, tiktoken) is the authority for chat encoding; the compat template is
"for backward compatibility only" and the frontend executes it through the Jinja engine. Three
properties differ from Qwen3.5 and are handled in `src/models/qwen3_5/frontend/`:

- **Special reasoning markers.** `<think>` (248068) and `</think>` (248069) are `special: true`.
  The tokenizer still encodes them as single tokens, but `decode(skip_special_tokens=true)` drops
  them. The reasoning splitter and the thinking-budget tracker therefore identify the close marker
  by token id, not by decoded text: while the reasoning phase is open the `</think>` token
  is exposed to the splitter, and elsewhere it stays hidden like any special token. The canonical
  thinking-control suffix (`...directly now.\n</think>\n\n`) only has to round-trip exactly through
  the tokenizer and contain the `</think>` token.
- **No normalizer.** `tokenizer.json` declares `"normalizer": null`, so text reaches the BPE
  pre-tokenizer unchanged (decomposed `e` + U+0301 stays three byte tokens). NFC is applied exactly
  when `tokenizer.json` declares the NFC normalizer (Qwen3.5 does); malformed UTF-8 is rejected
  either way. `ignore_merges: true` is honored.
- **Template protocol.** The system turn is always present and reads `Reasoning effort is set to
  <effort>.`; assistant turns serialize as `<think>REASONING</think>CONTENT` with no newline after
  either tag; `<think>` appearing in user text is ordinary text (the frontend's literal spans keep
  it out of the control-token path). The template accepts `reasoning_effort` `xhigh`, `high`,
  `low`, `off`, and `enable_thinking` true/false/none. `none` (API) renders as `off`; the API
  values `minimal`, `medium` and `max` have no Qwen4 meaning and the template rejects them. Tool
  calls use the Qwen3.5 `<tool_call><function=...>` XML, so the tool-call parser is shared.

## State per request (35B-A3B)

| State | Shape | Notes |
|---|---|---|
| GDN recurrent / convolution | as Qwen3.6-35B-A3B (30 layers) | |
| PLE convolution window | BF16 `[8192, 9]` | StateImage component, same slot as GDN |
| PLE token history | none | read from the sequence ledger |
| Main KV | 10 layers x 2 heads x 256 (K and V) per token | |
| QSA index keys | 10 layers x 128 BF16 per token | plane of the KV page, see below |
| Carried hidden | `[S*H] = [8192]` pre-mixer streams | |

Main KV bytes per token and layer including the index key: BF16 2304 B, FP8 row 1288 B
(22.5 / 12.6 KiB per token over the 10 attention layers; BF16 without the index key: 20 KiB).

## Artifact layout and recipe

Recipe `qwen4_35b_a3b` (`tools/convert/official_recipes.py`, adapter `tools/convert/qwen4.py`;
command in [Weight conversion](../weight-conversion.md#qwen4-35b-a3b)):

| Parameters | Format |
|---|---|
| `text/token_embedding` | Q8 |
| `text/output_head` | Q6 |
| Routed experts gate/up | Q4 |
| Routed experts down | Q5 (Q6 in layers 34, 38, 39) |
| Attention, GDN projections (except `a`/`b`), shared expert | Q8 |
| Router, shared-expert score, GDN `a`/`b`, QSA `index_query`/`index_key`, hyper-connection mixers, PLE projections, norms, convolutions | BF16 |
| PLE table shards | FP8-E4M3FN, one BF16 `table_scale` per layer, flagged `mapped` |
| MTP layer (`--components text,mtp`) | same assignments, BF16 stem projections |

The PLE table is quantized in two streaming passes over the BF16 shards: the first finds the table
max-abs, the scale is the smallest BF16 with `max_abs / scale <= 448`, the second encodes the
words. The table shards are written first so the runtime can map them from the first container
file. A converted text+MTP artifact is about 42.8 GB, of which 20.5 GB is the host-resident PLE
table; the GPU holds the remainder.

## Verification so far

All on an RTX 4090 with the locally converted `qwen4_35b_a3b` text+MTP artifact
(`--kv-dtype fp8`, no speculation) unless stated:

- Frontend against Hugging Face: 17 chats rendered by the checkpoint's compat template (Jinja2) and
  tokenized by the `tokenizers` library on the stock tokenizer produce identical prompt ids in the
  NInfer frontend, including combining accents (no normalizer), CJK/emoji, history with reasoning,
  every effort the template accepts, and the template's own errors for `medium`. The reasoning/content
  split of generated text and the thinking budget match the reference rules
  (`tests/qwen4_ref/README.md`). The `encoding_qwen4.py` reference path (needs `tiktoken`) was not run.
- Real-model chats: a short question with thinking, with `--no-thinking`, and with
  `--thinking-budget 48` (48 model tokens, 25 control tokens injected, then the answer). These ran on
  the artifact's embedded tokenizer, which carries `special: false` markers; the stock `special: true`
  tokenizer is verified by the frontend tests and the oracle above, not by a second model run (the
  token ids are identical, only the flag differs).
- `tools/eval` through `ninfer-serve` (thinking off, greedy, `--max-context 36000`): 44/45. The one
  failure is the 32K-token needle task, whose prompt exceeds that context; the other 44 tasks pass
  (tool calling 9/9, code 7/7, math 8/8, JSON 5/5, instructions 7/7, Spanish 6/6, 4K and 16K
  needles). With thinking on, `math.*` passes 8/8 and no reasoning text reaches `content`. The
  server's mean decode rate over the suite is about 141 tok/s on these short answers; that is a
  task-suite mean, not a decode benchmark.

## Not yet qualified

Vision for Qwen4, DFlash/DFlash2 (rejected for this architecture), prefill speed, long-context
speed and speculative decode speed: the README model table states what has been measured.
