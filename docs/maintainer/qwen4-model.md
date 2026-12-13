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
(Apache-2.0); files derived from it carry a provenance line. Vision input reuses the Qwen3.5 tower; the
Vision section below records what differs and how it was qualified.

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

### Fused gated residual for narrow calls

Decode and verify rounds (T <= 8 columns) run each `GR` through `hyper_gated_residual`
(`src/ops/launcher/hyper_gated_residual.cu`) instead of the composed route (grouped RMSNorm, Q8
down, SiLU gate, Q8 up, BF16 inject, sigmoid, mix: seven launches, all latency-bound at 5-6 us for
about 2 us of DRAM time). Three launches replace them and `N` is never materialized:

1. statistics, one CTA per token: `inv[t,g] = rsqrt(mean(x_g^2) + eps)`;
2. down: 256 CTAs for the Q8 down rows with the SiLU gate in the epilogue, plus one BF16 inject CTA
   per token with the `2*sigmoid` epilogue; `N = bf16(x * inv * (1 + n))` is computed on load;
3. up and mix: one warp per output column, the four stream rows of the Q8 up mixer, then the
   sigmoid-weighted stream mean with `N` recomputed from the state.

Every kernel keeps the FP32 summation order and BF16 rounding points of the composed kernels, so the
result is bitwise equal to the composed route for T <= 4. For T = 5..8 the composed up mixer is a
tensor-core MMA with a different summation order; there the fused route is qualified against the FP64
oracle (`ninfer_qwen4_hyper_connection_test`: T = 1, 2, 3, 4, 5, 8, 9, 48, 64). T > 8 (prefill
chunks) keeps the composed route.

Measured on the RTX 4090 (median of the runs, new-text prompts, KV fp8, greedy, no thinking, composed
vs fused binary in the same session; the host was shared, so wall-clock noise is a few percent):

| Workload | Composed | Fused |
|---|---|---|
| Decode, short chat (3 prompts, 300 tokens) | 155.4 tok/s (149-165) | 188.4 tok/s (188-189) |
| Decode after an 8K prompt (2 prompts) | 154.7 / 155.2 tok/s | 174.5 / 174.5 tok/s |
| Decode after a 10K prompt (2 prompts) | 153.5 / 156.3 tok/s | 173.7 / 173.3 tok/s |
| MTP 2 + `--lm-head-draft`, chat (2 prompts, same acceptance) | 175.0 / 239.2 tok/s | 200.5 / 269.0 tok/s |
| nsys GPU span per decode step, short chat | 6082 us, 1112 kernels | 5353 us, 792 kernels |

Prefill speed is not a signal of this change: prefill chunks use the composed route in both
binaries (the 6-7k versus 10-11k tok/s spread in the 10K runs is load from other processes).

Rejected: merging down and up with a grid barrier (co-residency deadlock risk for about 3 %),
L2 prefetch of the next kernel's weights (slowed the issuing kernel, no net gain; PDL needs sm_90),
and a second CTA wave for the inject block (ncu shows a single wave with
`__launch_bounds__(256, 3)`). Remaining per-GR cost (nsys, inflated about 8 %): stats 1.4 us, down
8.4 us, up and mix 7.5 us, inject 1.2 us. Unclaimed ideas of about 2 % each: fold the statistics
into the preceding inject kernel, and drop the memsets before the MoE.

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

Every row is a 128-byte random read of a table that is never cached up front, so on unseen text each
row is a storage page fault (about 135 us). A gather therefore hashes all its rows first and queues
them with one `artifact::prefetch_pages` call (`PrefetchVirtualMemory` / `MADV_WILLNEED`), so a decode
step or MTP round pays one storage round trip instead of 16 or 48 serial ones; the prefill chunk
loop gathers the next chunk's rows on the host (`PleLookahead`, see below) while the GPU runs the current one. On the
RTX 4090 with never-seen text this took decode from 129-131 to 166 tok/s (172 on a cached table),
MTP 2 from 131-159 to 211-231 tok/s (224-252 cached) and a 10K-token prefill from 4.3-4.9k to
7.9-8.2k tok/s (8.9k cached). Benchmarks that repeat a prompt see none of it.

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
their scores select tokens. The raw index keys and their pooled blocks live in the paged KV pool
(see [Paged KV context store](paged-kv-cache.md), "QSA index-key and pooled-key planes"):
`qsa_index_append` stores the raw keys and re-pools each block a live column completes, so
`qsa_select` scores cached pooled keys instead of re-pooling the context every step; `max_context` above 2051 needs those planes, and requires `--kv-dtype` `bf16` or `fp8` (the Row256 FP8 profile); the other KV profiles
are rejected at startup beyond 2051 tokens.

### Select score on tensor cores

`score_b` of every visible block of every column is a BF16 `m16n8k16` GEMM with FP32 accumulation
(`score_kernel` in `src/ops/launcher/qsa.cu`): the prepared query is a row-major
`[column * 4 + head, 128]` matrix (A, held in registers per warp), the cached pooled keys are B
(staged 64 blocks at a time by `cp.async` and read with `ldmatrix`), and the epilogue applies the ReLU,
sums the four head rows with shuffles and writes the FP32 score of the blocks the column sees (nothing
else; the radix select reads nothing else). Products are exact in FP32, so the score differs from a
sequential FP32 sum only by accumulation order. `qsa_select` requires `Di % 32 == 0` (128 here) and
heads in {1, 2, 4}; the same kernel serves prefill (wide columns per CTA) and decode/verify (one or a
few columns, key walk spread over all warps).

Why it was done (nsys, RTX 4090, KV fp8, MTP off, `--max-new 1`, share of summed GPU kernel time of the
old SIMT kernel): 8.7 % at 35K chunk 1024 and 10.5 % at 35K chunk 2048 (351 and 359 ms), 21.2 % at 98K chunk
1024 (2.65 s of 12.5 s) and 24.4 % at 98K chunk 2048 (2.70 s of 11.0 s); the radix `select_kernel` was
1.2-1.4 % (avg 159 us per call at chunk 1024, 98K). `qsa_sparse_attention` is 8.6-10.5 %.

Selection exactness. The selected set must equal the one of an FP32/FP64 evaluation of the same
stored BF16 operands except for blocks tied with the 512th score within rounding.
`ninfer_qsa_test` checks it at real shapes (4 index heads, `Di` 128, ratio 4, budget 512) against a
naive FP64 oracle on N(0,1) BF16 operands: widths 1, 3, 64, 1024 and 2048 at 98K visible tokens and
2048 at 262K, `--quality-scale 16` samples 2.5K columns: 0 differing blocks, although 73 of them had a
512th/513th score gap under 1e-5 (smallest 3.7e-8 relative). On the real model (a debug build that ran
the old SIMT kernel and the new one on every prefill call and compared the sets, 10 QSA layers, KV
fp8, greedy; the oracle for a differing pair is FP64 on the stored BF16 query and pooled keys):

| Prompt (chunk) | Column-layers compared | Differing sets | Blocks differing | FP64 prefers TC / SIMT | FP64 gap of the swapped pair |
|---|---:|---:|---:|---|---|
| 10K word salad (1024) | 82,520 | 19 (0.023 %) | 19 | 8 / 11 | all < 1e-6 relative |
| 35K code edit (1024) | 334,020 | 53 (0.016 %) | 53 | 23 / 30 | all < 1e-6 |
| 35K code edit (2048) | 334,020 | 58 (0.017 %) | 58 | 25 / 33 | all < 1e-6 |
| 65K needle (2048) | 628,290 | 90 (0.014 %) | 90 | 44 / 46 | all < 1e-6 |
| 98K needle (1024) | 962,180 | 152 (0.016 %) | 152 | 74 / 77 (1 equal) | all < 1e-6, 95 % of pairs in 1e-8 to 1e-6 |

Every difference is one swapped block at the cut (score gap 1e-8 to 1e-6, FP32 resolution), and the
FP64 oracle prefers the new and the old kernel about equally often, so neither is more exact. Scores
far from the cut differ by up to 5e-4 relative on small values (accumulation order of terms of
mixed sign); they do not reach the selection.

Measured (`ninfer_qsa_test --bench`, one layer, FP32 scores written for every column, random data,
every column sees all visible tokens, so prefill figures are the worst case of a chunk at the end of
the context): select (score plus radix) 34.9 to 28.3 us at 32K, 111.8 to 83.6 us at 128K and 215.5 to
154.0 us at 256K for one column; for a 1024-column chunk 3.79 ms to 0.44 ms at 64K and 5.75 ms to 0.63 ms
at 98K; 2048 columns 11.41 ms to 1.15 ms at 98K and 30.64 ms to 3.15 ms at 262K.

End to end (RTX 4090, KV fp8, greedy, MTP off, no thinking, 64 new tokens, runs 2-3 of 3 averaged; the
old SIMT kernel and the new one alternate run by run; prompts: 10K word salad, 35K code edit, 65K and
98K needle ledgers; `--kv-host` with its default staging). Prefill tok/s base to tensor-core score
(gain), and decode tok/s of the same runs:

| Prompt tokens | Chunk | Device prefill | Device decode | `--kv-host` prefill | `--kv-host` decode |
|---:|---:|---|---|---|---|
| 10,303 | 1024 | 8.38k to 8.49k (+1 %, noise) | 158.8 to 161.6 | 7.36k to 7.33k (0 %) | 156.1 to 158.9 |
| 10,303 | 2048 | 10.27k to 10.50k (+2 %) | 158.5 to 161.3 | 8.21k to 8.43k (+3 %) | 156.0 to 158.9 |
| 35,453 | 1024 | 8.85k to 9.68k (+9.4 %) | 154.6 to 159.3 | 7.27k to 7.76k (+6.7 %) | 150.5 to 155.1 |
| 35,453 | 2048 | 10.15k to 11.45k (+12.8 %) | 154.2 to 159.2 | 8.68k to 9.51k (+9.6 %) | 150.1 to 154.6 |
| 64,880 | 1024 | 8.26k to 9.63k (+16.6 %) | 148.6 to 153.4 | 6.39k to 7.14k (+11.8 %) | 137.8 to 142.4 |
| 64,880 | 2048 | 9.60k to 11.45k (+19.3 %) | 148.2 to 152.6 | 7.91k to 9.11k (+15.2 %) | 137.9 to 142.1 |
| 98,269 | 1024 | 7.67k to 9.52k (+24.2 %) | 144.6 to 151.7 | 5.55k to 6.46k (+16.5 %) | 135.6 to 141.3 |
| 98,269 | 2048 | 8.73k to 11.20k (+28.2 %) | 144.1 to 150.1 | 7.00k to 8.54k (+22.0 %) | 135.1 to 140.8 |

The 35K, 65K and 98K runs generate the same 64 tokens as the old kernel in every run, device and
`--kv-host`, and the 65K and 98K needle prompts answer correctly in both. The 10K word-salad text
differs from the old kernel (deterministic per binary): that prompt already differs between chunk
sizes (see "Prefill chunk size"), so one swapped near-tie block at the cut moves its greedy path. With `--spec mtp --draft-tokens 2 --lm-head-draft` (verify width 3, 200 new tokens, chunk 1024, run 2
of 2) the text and the acceptance rate are identical to the old kernel and decode tok/s moves from 323.2
to 334.3 (35K device), 313.0 to 322.8 (35K `--kv-host`), 253.8 to 266.0 (98K device) and 223.3 to 232.8
(98K `--kv-host`); prefill +9.4 %, +7.6 %, +26.7 % and +18.4 %. Quick-corpus perplexity
(`ninfer-perplexity --quick --kv-dtype fp8`, context 4096, stride 2048, 261,217 tokens): 5.338486 with
the old kernel, 5.338581 with the new one (+0.002 %; the four domains move by at most 0.003 relative).
After the change an nsys of the 98K prompt shows the score at 1.5 % of GPU kernel time (153 ms, 160 us per
call at chunk 1024; 145 ms, 296 us at chunk 2048) and the radix select at 1.5-1.8 %, against 21-24 %
for the old score: the indexer is no longer a long-context cost, `qsa_sparse_attention` (10.8-12.5 %)
is the largest remaining context-linear kernel. Gains
track the score share measured above (the context-linear cost left is `qsa_sparse_attention`, the MoE
and projections). Decode gains come from the faster select at long contexts.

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

**MTP weights of 2026-12-07.** Qwen/Qwen4-35B-A3B commit `e45bb95` ("Update MTP weights (1207)") replaced the
shards 31-33. Those shards hold the 31 `mtp.*` tensors and also the small tensors of every text block, the
embedding, `lm_head`, the hyper-connection mixers and the vision tower (the fused routed experts and the PLE
tables are in shards 1-30, which the commit did not touch). Check, RTX 4090 and CUDA conversion: the 1,048
non-MTP objects that the three shards fully provide (3.56 GB: all Q8 projections, the embedding, the output head,
BF16 and FP32 tensors, the vision tower, two sampled Q4/Q6 expert banks) requantize byte-identically to the stored
objects of the earlier artifact, on CUDA and on the CPU; 26 small non-MTP parameters and the routed experts live
in shards that were not downloaded and are covered by the commit not touching them. Every MTP tensor changed,
including the norms (relative RMS of the difference to the stored values, per tensor family: median 4 % for the norms to 37 % for the stem projections, maximum 68 %).
`tools/convert/qwen4_mtp_update.py` (guide in [Weight conversion](../weight-conversion.md)) rebuilds
only those 28 objects (527.7 MB) with `qwen4_35b_a3b_mtp`, the same assignments as the full recipe, and writes the
rest from the reference artifact: `tools.artifact.compare` finds exactly 28 differing objects of 1,319, identical
directory records, bindings and Use records; the A8 variant differs from the default one only in the Use
records (30,920 `AllowA8`). A test (`tests/convert/test_qwen4_mtp_update.py`) proves the update equals converting
the updated checkpoint and the A8 rewrite equals the A8 override on a small checkpoint.

Measured with both artifacts (RTX 4090, KV fp8, greedy, thinking off, 400 new tokens, `--max-context` 40,960;
three chat prompts and three 8.9K-token code-edit prompts with fresh identifiers, median of 3; chat repeated
9 times per cell). The greedy text without `--spec` is identical across the earlier, updated and A8 artifacts
(three prompts, md5 equal) and the quick-corpus perplexity is 5.3386 for both.
Per-position acceptance with `--lm-head-draft`, draft 3 (fraction of rounds):

| Prompt | Earlier MTP: draft 1 / 2 / 3 | Updated MTP: draft 1 / 2 / 3 |
|---|---|---|
| chat | 0.70 / 0.29 / 0.09 | 0.62 / 0.39 / 0.21 |
| code edit 8.9K | 0.99 / 0.77 / 0.39 | 0.99 / 0.95 / 0.93 |

Decode tok/s (tok/round), earlier -> updated, `--lm-head-draft` unless stated:

| Config | chat | code edit |
|---|---|---|
| draft 2 | 283 (2.01) -> 303 (2.18) | 369 (2.81) -> 387 (2.95) |
| draft 3 | 267 (2.18) -> 298 (2.44) | 362 (3.14) -> 450 (3.87) |
| draft 2, no `--lm-head-draft` | 259 -> 278 | 342 -> 359 |
| draft 3, no `--lm-head-draft` | 241 -> 266 | 340 -> 419 |
| draft 2 + chain 15 | 285 -> 297 | 550 -> 573 |
| draft 3 + chain 15 | 262 -> 302 | 487 -> 632 |
| draft 4 + chain 15 (updated only) | 240 (n=2) | 642 |
| draft 5 + chain 15 (updated only) | 262 | 688 |

Chat figures vary by about +-10 % between runs on this shared machine (other jobs ran on the CPU between
runs; per-cell quartile ranges are in the 9-run repeat: updated draft 3 223-303), so chat differences below
5 % are not resolved. Decision: with the updated weights `--draft-tokens 3` replaces 2 as the general rule
(chat equal, code edit +16 % alone and +10 % with the chain over the best earlier configuration
with the same flags), at a runtime reservation of 1.05 GiB (1.40 GiB with the chain) against 0.89
(1.04); draft 5 with the chain is the best code-edit setting (688 tok/s) but reserves 1.65 GiB and lowers chat.
Files that keep the earlier MTP weights stay on draft 2: with them 3 loses on chat (267 against 283) and
with the chain on code edits (487 against 550). Not measured: updated MTP above 8K prompts, `--kv-host`,
and the largest `--max-context` with draft 3 (the reservation delta above implies roughly 12K fewer tokens
without the chain and 27K fewer with it, an estimate).

**N-gram chain.** `--ngram chain --ngram-max 15` works with Qwen4 and never changes the text: on
every prompt below the output equals the run without it at the same `--draft-tokens` (the one
different pair, chat at `--draft-tokens 3` against `--draft-tokens 2`, differs from the ordinary
decode as well, from near-tie verify-shape numerics). RTX 4090, greedy, KV fp8, MTP + `--lm-head-draft`,
thinking off, 400 new tokens, mean of 3 warm runs (a fourth, discarded run warmed the file cache):

| Prompt | MTP 2 | MTP 2 + chain 15 | MTP 3 + chain 15 |
|---|---|---|---|
| chat, 44 tokens | 285 tok/s, 2.17 tok/round | 285, 2.17 | 264, 2.27 |
| code edit, 8.9K tokens | 340, 2.81 | 508, 4.99 | 433, 4.64 |
| code edit, 35K tokens | 326, 2.77 | 493, 4.93 | 434, 4.69 |
| code edit, 35K, `--kv-host` | 318, 2.77 | 473, 4.93 | not run |
| code edit, 70K, `--kv-host` | 306, 2.79 | 454, 4.99 | not run |
| code edit, 70K, device KV | 318, 2.79 | 478, 4.99 | not run |

With the earlier MTP weights `--draft-tokens 3` loses to 2 with the chain (its proposal head runs one more column on every
round, and the chain already supplies the long accepted runs); with the updated weights it wins (above). The chain costs workspace for the
16-wide verify: the runtime reservation grows by about 130-150 MiB at `--max-context` 40,960
(1.04 against 0.91 GiB) and the largest `--max-context` that starts with device KV on the 24 GiB
card falls from 140,288 to 130,048 tokens (`--prefill-chunk` 1024; 106,496 to 96,256 before the
embedding moved to host memory), so the chain does not fit at a 140,288 context without `--kv-host`.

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
| QSA pooled keys | 10 layers x 32 BF16 per token (128 per block of 4) | plane of the KV page |
| Carried hidden | `[S*H] = [8192]` pre-mixer streams | |

Main KV bytes per token and layer including the index key and pooled keys: BF16 2368 B, FP8 row
1352 B (23.1 / 13.2 KiB per token over the 10 attention layers; BF16 without the index planes:
20 KiB).

## Artifact layout and recipe

Recipe `qwen4_35b_a3b` (`tools/convert/official_recipes.py`, adapter `tools/convert/qwen4.py`;
command in [Weight conversion](../weight-conversion.md#qwen4-35b-a3b)):

| Parameters | Format |
|---|---|
| `text/token_embedding` | Q8 (pinned host memory at run time) |
| `text/output_head` | Q6 |
| Routed experts gate/up | Q4 |
| Routed experts down | Q5 (Q6 in layers 34, 38, 39) |
| Attention, GDN projections (except `a`/`b`), shared expert | Q8 |
| Router, shared-expert score, GDN `a`/`b`, QSA `index_query`/`index_key`, hyper-connection mixers, PLE projections, norms, convolutions | BF16 |
| PLE table shards | FP8-E4M3FN, one BF16 `table_scale` per layer, flagged `mapped` (optional `iq4_nl_g32_fp16`, see PLE table variants) |
| MTP layer (`--components text,mtp`) | same assignments, BF16 stem projections |

The PLE table is quantized in two streaming passes over the BF16 shards: the first finds the table
max-abs, the scale is the smallest BF16 with `max_abs / scale <= 448`, the second encodes the
words. The table shards are written first so the runtime can map them from the first container
file. A converted text+MTP artifact is about 42.8 GB, of which 20.5 GB is the host-resident PLE
table; the GPU holds the remainder.

## PLE table variants

The row words the host gathers have two stored formats; the bound shard geometry selects the format and the
row width (`PleParameters::format`, `row_bytes`), and `ple_dequantize(rows, scale, PleTable, out)` decodes
either on the device. Decode-ingress arrays and prefill staging keep fixed 2048-byte column slots
(`kPleRowBytes`), so an IQ4_NL column uses the first 1152 bytes of its slot and the tail is never read.

| Variant | Row (128 values) | Table | Median per-row relative RMS |
|---|---|---|---|
| FP8-E4M3FN + one BF16 scale (default) | 128 B | 20.5 GB | 0.0264 |
| `iq4_nl_g32_fp16` (`iq4_nl_row_v1`) | 72 B (4 blocks of 18 B) | 11.5 GB (10.7 GiB) | 0.0761 |

IQ4_NL is the llama.cpp `block_iq4_nl` layout (binary16 `d`, 16 code bytes, low nibble = element j, high
nibble = element j+16; levels `-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113`). It is selected
only by the converter override `tools/convert/qwen4_ple_iq4_override.py` (the recipe default is unchanged);
see [Weight conversion](../weight-conversion.md). The artifact is 34.0 GB instead of 42.9 GB.

Qualification: the codec has an exact byte-level oracle (`tests/artifact/test_iq4_nl.py`), the Op is compared
with an independent decode of the raw bytes at T = 1/7/64/4096 and both scales (`tests/ops/test_ple.cpp`), and
a deliberate nibble swap in the kernel makes that test fail. Measurements (RTX 4090, Windows, FP8 KV, greedy,
no thinking, other agents sharing CPU and GPU, so timings carry contention noise):

| Check | FP8 table (v2) | IQ4_NL table |
|---|---|---|
| Quick-corpus PPL, 4096 context (overall) | 5.3385 | 5.3416 (+0.06 %) |
| zh / long en / ref en / code PPL | 6.2198 / 10.2090 / 6.7626 / 1.8748 | 6.2228 / 10.2067 / 6.7819 / 1.8733 |
| Greedy 200 tokens, four chat prompts | reference | diverge at token 2, 7, 22, 53; texts coherent |
| Greedy 200 tokens, two edit prompts (1360 and 2157 prompt tokens, MTP 2, `--lm-head-draft`) | reference | identical |
| Startup (`engine ready`, warm file cache) | 16.1 to 16.8 s | 16.0 to 16.5 s |
| Chat decode (45 to 80 token prompts) | 167.1 to 168.7 tok/s | 166.0 to 168.1 tok/s |
| MTP 2 edit decode | 347.0 and 325.9 tok/s | 348.5 and 325.3 tok/s |
| 29.6k tokens of unseen text, prefill (median of 3) | 8.08k tok/s | 8.10k tok/s |
| Same prompts, MTP 2 decode (median of 3) | 230.1 tok/s (224.5 to 278.3) | 222.4 tok/s (216.7 to 224.2) |

The speed rows show no difference outside the run-to-run spread. Rows are random, so each unseen row is still
about one page fault whichever format holds it (a 4 KB page holds 32 FP8 or 56 IQ4_NL rows); the benefit is the size of the file
the page cache must hold to avoid reading storage (11.5 GB instead of 20.5 GB), which was not measured
cold here (the Windows standby list could not be dropped with 43 GB free RAM and a shared disk). Perplexity
and the edit prompts show a small loss; free-form greedy chat takes a different but equally valid path.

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

## Vision

Qwen4 images and video use the Qwen3.5 Vision route unchanged; no Vision Op, kernel or parameter
name is Qwen4-specific. Source of truth: `Qwen4MoeVisionModel` in transformers
`modeling_qwen4_moe.py` and the checkpoint's `config.json`, `preprocessor_config.json`,
`video_preprocessor_config.json` and `processing_qwen4.py`.

| Item | Qwen4-35B-A3B checkpoint | Difference from the NInfer Qwen3.5 tower |
|---|---|---|
| Depth / width / heads / MLP | 27 / 1152 / 16 (head 72) / 4304, `gelu_pytorch_tanh`, LayerNorm eps 1e-6 | none |
| Patch embedding | Conv3d `[1152, 3, 2, 16, 16]` + bias (patch 16, temporal 2) | none (stored as `[1152, 1536]`) |
| Position embedding | learned 48x48 table, bilinear with `align_corners=True`, added after patch embedding | none |
| Rotary | `axial` 2-D, theta 10000 (default of `rope_parameters`), the h and w angles (18 each) repeated over the whole 72-wide head, split-half rotation | none |
| Attention | bidirectional, one segment per frame (`h*w` patches), packed QKV with bias | none |
| Merger | LayerNorm(1152), 2x2 merge to 4608, fc1 + exact GELU, fc2 to 2048 (`out_hidden_size` = text H) | none |
| Deepstack | `deepstack_visual_indexes: []` (none) | none |
| Config `model_type` | `qwen4_moe_vision` | the converter writes `qwen3_5_moe_vision` |
| Preprocessing | resize to multiples of 32 (images: 65,536..16,777,216 px; video: 4,096..25,165,824), bicubic, mean/std 0.5 | none; read from the artifact resources |
| Video | `<t seconds><|vision_start|>pads<|vision_end|>` per frame pair, midpoint timestamps | none |

Integration with the text stack (the only Qwen4-specific part):

- **Embedding.** The merged visual embedding replaces the token embedding at each placeholder column
  before the hyper-connection broadcast, so all S streams start from the visual embedding
  (transformers builds `inputs_embeds` and `hidden_states.repeat(1, 1, S)`).
  `TextContext::hyper_embed` scatters into the `[H,T]` embedding, then broadcasts.
- **PLE.** The n-gram hash reads token ids, and image columns keep their placeholder ids
  (`<|image_pad|>` 248056, `<|video_pad|>` 248057), as transformers' `ple_input_ids`. The prompt
  ledger therefore already contains the right ids for prefill and decode.
- **MRoPE.** Text positions are `(p,p,p)`, an image takes `T=start`, `H=start+row`, `W=start+col`,
  the next text token starts at `start + max(h,w)/2`; decode adds the stored `rope_delta`. This is
  the frontend's existing Qwen3.5 construction and transformers' `get_rope_index`.
- **Attention RoPE** uses the 3-axis positions (interleaved sections `[11,11,10]`, rotary 0.25).
  Up to 2051 visible tokens QSA is dense and exact.
- **QSA beyond 2051 tokens.** transformers rotates the index query with the token's MRoPE position
  and each pooled key with the MRoPE position of its first token. NInfer stores no RoPE-position
  plane, so both use the sequence position: exact for prompts without media and for pairs inside
  one media-free span, different from transformers only for query/key pairs on opposite sides of
  an image (by the image's position shrink). This changes which blocks the indexer selects, not the
  attention mathematics over the selected tokens. Exactness needs a position plane in the KV page.
- **MTP.** The draft stem takes the same visual embedding for image columns (existing
  shifted-window scatter).

`--components text,vision[,mtp]` converts the tower with the official Vision formats (patch
embedding Q6, q/k/v and fc1 Q4, projection and fc2 Q5, merger Q8). Load with `--vision`.

## Context budget

RTX 4090 (24564 MiB), Qwen4-35B-A3B text+MTP artifact, `--kv-dtype fp8`. Weights are resident
on the GPU except the PLE table (host-mapped from the file) and the token embedding (pinned host
memory, see "Embedding in pinned host memory"). Sizes below are computed from the recipe formats
(Q4 4.25, Q5 5.25, Q6 6.25, Q8 8.5 bits/weight) and agree with the loader's 20.1 GiB (19.5 GiB
without the MTP layer and proposal head, which load only when selected; 515 MiB more with the
embedding on the device).

| Resident weights | MiB |
|---|---:|
| Routed experts gate+up Q4 (40 layers) | 10880 |
| Routed experts down Q5 (37) + Q6 (3) | 6216 + 600 |
| GDN projections Q8 (30 layers) | 1020 |
| Attention projections Q8 (10 layers) | 276 |
| Shared experts Q8 | 128 |
| Output head Q6 (the Q8 embedding, 515 MiB, is host-resident) | 379 |
| Hyper-connection mixers Q8 `down`/`up` + BF16 `inject` (all mixers, final and MTP included; conversion report) | 366 |
| Router, GDN a/b, PLE projections, index q/k BF16 | 113 |
| MTP layer / proposal head (only with `--spec mtp`) | 520 / 136 |

Routed experts are 85 % of the weights. Runtime reservation measured at `--max-context 16384`
(MTP 3): 711 MiB = KV 221.5 + GDN state 61.4 + replay records 3.3 + workspace 126 + CUDA Graph
allowance 278 + ~20 other; free after weights 1.70 GiB. The only part that grows with context is
KV: about 12.6 KiB/token (FP8, index plane included) plus 1.3 KiB/token for the MTP layer; the
QSA pooled-key plane adds 64 B per layer and token (1352 B FP8 per layer, 13.2 KiB/token).
Fixed overhead is therefore about 0.5 GiB and a 4090 leaves about 2.4 GiB after the MTP weights
(1.9 GiB with the embedding on the device, as measured by the engine at startup: 2,545,942,528 and
2,004,877,312 bytes). Measured on the RTX 4090 (FP8 KV, MTP 2, `--lm-head-draft`,
`--kv-capacity auto`, QSA pooled plane included; reservation fits 307 MiB + 15.5 KiB per token):
the largest `--max-context` that starts with the current release artifact (text+vision+MTP, Q8
hyper-connection mixers) is 140,288 tokens with the embedding in pinned host memory (141,312
fails) and was 106,496 with it on the device (107,520 fails), +33,792 tokens (+32 %); a 135,668-token
prompt then prefilled and decoded at that context. History: with the earlier BF16-mixer
artifact the limits were 86,016 tokens (official) and 101,376 with `tools/convert/qwen4_ctx_override.py`
(232 MiB less on the GPU; perplexity on the quick corpus 5.33814 vs 5.33853), and needle prompts of
85K and 98K tokens were answered correctly; the override was not re-measured on the Q8-mixer
artifact. Without MTP and the proposal head the limit is higher (about 130-150K, estimated, not
measured). 262144 tokens does not fit (about 3.5 GiB of KV alone against 1.6-1.8 GiB free).

Supported ways to spend less, from the Op dispatch tables:

- The routed MoE routes accept gate-up/down Q4/Q4, Q4/Q5, Q4/Q6 and Q8/Q8 (decode, small-T and
  prefill, A16 and A8), and the dense H=2048 projections Q8, Q6, Q5 and BF16 (Q5/Q6: "Dense Q5/Q6
  projections" below).
- `tools/convert/qwen4_expertdq4_override.py` (`--override`): routed expert down Q4 in every text
  layer except the three the official recipe keeps at Q6 (34, 38, 39), about -1.16 GiB of device
  memory (37 layers x 32 MiB = 1184 MiB; the estimate is computed from the formats, not measured);
  `qwen4_expertdq4_all_override.py` also takes layers 34/38/39 to Q4 (-1376 MiB, 1.34 GiB,
  in total). Op microbenchmark (`ninfer_sparse_moe_bench`, RTX 4090, graph replay, cold, trace-like):
  Q4+Q4 is 2-5 % faster than Q4+Q5 (T=1 46.1 vs 48.1 us; T=47..1024 A16 about -4 %; A8 -3 to -4 %).
  End-to-end results: "Expert down in Q4" below.
- `tools/convert/qwen4_ctx_override.py` (`--override`): expert down Q5 everywhere (-96 MiB) and
  Q6 embedding (-136 MiB, no GPU effect since the embedding is host-resident), so only the expert
  part still saves device memory, about +6K tokens. Not measured for quality or maximum context.
- Do not select `mtp`/`--proposal` (text-only artifact, or no `--spec mtp`): +0.66 GiB.
- `--no-cuda-graph`: +278 MiB, at a decode-speed cost.
- `--kv-capacity auto` keeps the 1 GiB headroom only for growth beyond the one `max_context`
  sequence; the minimum capacity needs no headroom (see `resolve_kv_capacity`).
- Done: the Q8 embedding lives in pinned host memory (-515 MiB, +33,792 tokens; next section).
- Not done: FP8 index plane or an index plane reduced to the pooled keys (QSA Ops and state
  layout); moving the output head (Q6, 379 MiB; it is a GEMM over the whole vocabulary, not a
  row gather, so a host copy would stream 379 MiB over PCIe every decode step).

### Expert down in Q4

The SparseMoe Op implements the Q4 gate/up + Q4 down profile next to Q4/Q5, Q4/Q6 and Q8/Q8 (decode, small-T,
prefill, A16 and A8; adaptive window 47..51 and the small-T down crossover are Q5's, not retuned). Converted from
the official BF16 checkpoint (text+mtp+vision, `--proposal`, current MTP) with the two overrides; "base" is the
official recipe from the same checkpoint. RTX 4090, `--kv-dtype fp8`, greedy, no thinking, `ninfer` from the
`expertdq4` branch for every artifact; a run is discarded when another `ninfer` process was alive during it.

| Artifact | Experts down | Quick PPL (4096/2048, 261,217 tokens) | zh / en long / en ref / code |
|---|---|---:|---|
| base (official) | Q5 (37) + Q6 (3) | 5.338581 | 6.2195 / 10.2104 / 6.7634 / 1.8745 |
| `qwen4_expertdq4_override.py` | Q4 except layers 34, 38, 39 | 5.358690 (+0.38 %) | 6.2545 / 10.2294 / 6.8080 / 1.8764 |
| `qwen4_expertdq4_all_override.py` | Q4 in every text layer | 5.369627 (+0.58 %) | 6.2527 / 10.2482 / 6.8124 / 1.8877 |

| Artifact | Largest `--max-context` that starts (MTP 2, `--lm-head-draft`, chunk 1024, `--kv-capacity auto`) | Decode tok/s (3 runs, median) | MTP 2 decode tok/s (median; tokens/round) | Prefill 10K tok/s (median) |
|---|---:|---:|---:|---:|
| base | 140,288 (141,312 fails) | 183.6 | 236.1 (1.75) | 7.72K |
| prudent | 203,776 (204,800 fails), +63,488 (+45 %) | 183.7 | 235.5 (1.72) | 6.94K; 9.3K vs 9.3K in an alternating A/B |
| all layers | 231,424 (232,448 fails), +91,136 (+65 %) | 185.2 | 250.0 (1.82) | 7.98K |

Decode is within 0 to +1 % of base. The MTP and prefill medians move by more than the Op can explain
(prompt-dependent acceptance, 7-9K tok/s spread between identical prefill runs depending on GPU state); no
regression is measurable, no gain is claimed. The limits fluctuate by about 0.2 GiB of ambient VRAM
(the base limit measured 139,264 once). Greedy text differs from base (quantization) and stays coherent in the
three prompts tried (English, Python, Spanish). Needle prompts answered correctly: 98K and 128K tokens on base
and prudent, 186K tokens (context 196,608) on prudent, 213K tokens (context 229,376) on all layers. Full suite
(`ctest -j 1 --timeout 600 -E "interop|py|real"`): 138 pass, 9 skipped by design. Cost: roughly 0.4 % perplexity
for 1.16 GiB (prudent) and 0.6 % for 1.34 GiB (all layers) of device memory; the three official Q6 layers
account for about 0.2 % of the 0.6 %.

The prudent variant is published as `qwen4_35b_a3b_longctx.ninfer` (converted from the BF16 checkpoint of
2026-12-07 with `qwen4_expertdq4_override.py`; SHA-256 of the two files in the Hugging Face card). Checked
before publishing with the `main` binary after the embedding, A8, tile and MTP merges: quick perplexity
5.358690 (identical to the table above), a chat run at 299.6 tok/s with MTP 3 + chain, a needle prompt of
159,825 tokens answered correctly at `--max-context` 160,000, and the largest `--max-context` that starts with
MTP 3 + `--ngram chain --ngram-max 15`, `--lm-head-draft`, chunk 1024, KV fp8 on the device: 184,320 tokens
(185,344 fails) against 106,496 for the default artifact (107,520 fails). With MTP 2 and no chain the
measured limit is 203,776 (140,288 for the default), so the MTP 3 + chain configuration recommended for
edits gives up about 19K to 34K tokens of context.

### Embedding in pinned host memory

`text/token_embedding` (Q8 `[248320, 2048]`: 508 MiB of codes plus 32 MiB of FP16 group scales,
515 MiB on the GPU before) is bound `Residency::Pinned`. At load the materializer reads the object
once into a page-locked, device-mapped host buffer (`MappedHostBuffer`, `cudaHostAllocMapped`) and
binds the `Weight` to its device alias; nothing is uploaded and nothing is mapped from the file.
`ops::embedding` is unchanged: its Q8 kernels read one 2 KiB code row plus 64 scales per token, so
the gather reads from host memory over PCIe wherever it already ran, inside CUDA Graphs
(ordinary decode, MTP draft and verify) and in prefill. A host-side gather like the PLE rows
could not serve these routes: the MTP draft embeds tokens that exist only on the device (argmax of
the previous draft column), so an extra host round trip would sit inside every draft chain. The
embedding is the only weight bound this way: `text/output_head` is a separate Q6 object that the
final-logits GEMM and the `--lm-head-draft` proposal head (`proposal/head`) read on the device;
vision, MTP and the DFlash drafts take the embedding Weight from the text model, so they all use the
pinned table. Other models keep it on the device (`config.ple` selects the binding).

Qualification: the gather decodes the same bytes, so a host-resident table must equal the
device-resident one bit for bit. `ninfer_embedding_test` runs Q8 `[248320, 2048]` from a
`MappedHostBuffer` at T = 1, 2, 6, 16 and 1024, eagerly and under CUDA Graph replay, requiring
equality with the device-table result and the FP64 oracle; `ninfer_artifact_pinned_test` checks the
materializer (file-boundary crossing read, no device copy, no double backing). Measurements (RTX 4090,
PCIe 4.0 x16, Windows 11, CUDA 13.4, KV fp8, greedy, no thinking, `--max-context 16384`, other agents
sharing CPU and, outside our runs, GPU; A and B run from the same binary, one discarded warm-up so both
see a warm PLE page cache, same text for both, alternating order, median of 3 texts, 200 new tokens
for decode):

| Check | Embedding on device | Embedding pinned |
|---|---:|---:|
| Decode T=1, 80-token chat prompts | 189.1 tok/s | 189.4 tok/s (+0.2 %) |
| MTP 2 + `--lm-head-draft`, same prompts | 246.6 tok/s | 249.4 tok/s (+1.1 %) |
| Prefill, 10K word salad, chunk 1024 (3 texts; 8 more alternating runs on one text) | 9.17k tok/s (9.06k) | 9.27k tok/s (9.24k) |
| Greedy text, 9 prompt pairs (decode, MTP, prefill) | reference | identical |
| `gpu weights used` (MTP + `--lm-head-draft`) | 20.6 GiB | 20.1 GiB |
| Peak working set of the process, 10K prompt with MTP 2 | 2.6 GiB | 3.1 GiB (+0.46 GiB) |

Differences are inside run-to-run noise (the 3-run spread is about 3 tok/s decode and 0.4k prefill; one
pinned prefill run read 7.66k, which did not reproduce in the 8 repeats), so the placement costs nothing
measurable. With new text on every run (cold PLE page cache, no
pairing) decode was 183.3 and 182.8 tok/s, and the MTP round rate equalled 134.7 and 134.8 rounds/s
(tok/s depends on each text's acceptance). The cost is 515 MiB of pinned host memory, held for the
life of the model; if it cannot be pinned the model fails to load.

### Prefill chunk size

`--prefill-chunk` is a global option (default 1024) and a larger chunk gives each routed expert
more tokens, so Qwen4 prefill speeds up; the chunk workspace (about 155 MiB per 1024 tokens) is
taken from the same memory as the KV pool. Prefill tok/s, RTX 4090, greedy, KV fp8, no speculation,
mean of 3 warm runs (10K prompt is word salad, 35K and 70K are code-edit prompts). These tables were
measured with the SIMT select score; "Select score on tensor cores" above has the current prefill figures
at 10K to 98K:

| Chunk | 10K device | 35K device | 70K device | 10K `--kv-host` | 35K `--kv-host` | 70K `--kv-host` |
|---|---|---|---|---|---|---|
| 1024 | 8.9k | 8.9k | 8.2k | 7.4k | 7.4k | 6.5k |
| 2048 | 10.5k (+18 %) | 10.4k (+17 %) | 9.3k (+13 %) | 8.3k (+12 %) | 8.9k (+21 %) | 7.9k (+22 %) |
| 3072 | 10.6k (+19 %) | 10.5k (+18 %) | 9.6k (+16 %) | 9.3k (+25 %) | 9.5k (+29 %) | 8.4k (+29 %) |
| 4096 | 10.9k (+23 %) | 10.6k (+19 %) | 9.6k (+16 %) | 9.4k (+27 %) | 9.7k (+31 %) | 8.6k (+32 %) |

Largest `--max-context` (multiples of 1024) that starts with `--spec mtp --draft-tokens 2
--lm-head-draft`, with the embedding in pinned host memory (device KV with `--kv-capacity auto`;
`--kv-host`; the second figure adds `--ngram chain --ngram-max 15`; same binary and bisection for
every figure; `--kv-host` with the chain was not re-measured):

| Chunk | Device KV | `--kv-host` |
|---|---|---|
| 1024 | 140,288 / 130,048 | 448,000 |
| 2048 | 124,928 / 108,544 | 333,824 |
| 4096 | 99,328 / 89,088 | 200,704 |

Before the embedding moved to the host (same method) the device figures were 106,496 / 96,256 at 1024,
93,184 at 2048 and 71,680 at 4096, and `--kv-host` at 1024 started up to 333,824. Earlier measurements
at 256-token granularity gave 106,752 / 96,768, 93,440 / 84,224, 81,920 / 72,960 (3072) and
71,680 / 63,232 for device KV (without / with the chain), and 331,776 / 294,912, 241,664 / 212,992,
184,320 / 155,648 and 139,264 / 118,784 for `--kv-host`; the 3072 row and the chain figures of
`--kv-host` were not repeated. At `--kv-host` and chunk 1024, 448,512 started in one run and failed in
another (free memory after startup is within a few MiB of the limit), so 448,000 is the safe figure.

Greedy text over the first 64 tokens equals chunk 1024 on the two code-edit prompts at every
chunk and mode. On the free-form 10K prompt it diverges from about the 11th token at every chunk
larger than 1024 (a synonym; the chunked GDN state passing and the verify of near-tied tokens sum in a
different order), so a larger chunk is numerically equivalent, not bit-identical. A 98K-token
needle prompt with `--kv-host` answers correctly at 1024 and 4096 and prefills at 5.5k and 7.6k tok/s.
The default stays 1024: it starts the largest device context (140,288 tokens), and
the choice between prefill speed and context is the user's, not the model's. With device KV use
`--prefill-chunk 2048` when the context is 124K or less; with `--kv-host` use 4096 up to 200K tokens
(2048 up to 333K).

### Int8-activation prefill (A8)

The Q8 attention/GDN projections and the routed Q4/Q5/Q6 expert banks can run their prefill widths
(129 tokens or more) as int8 tensor-core GEMMs when the artifact grants `AllowA8` to their inputs
(per-input permission; [Op development](op-development.md) sections 6.4 and 6.5). The official
artifact does not: `tools/convert/qwen4_a8_override.py` (`--override`) grants it without changing
any stored word. The router, shared expert, hyper-connection mixers, embedding and head stay A16,
and decode and MTP/n-gram verification (fewer than 129 columns) are unchanged. Weights are not
requantized, so only the activation is quantized (dense Q8: per token and 32 columns; MoE: per
token and 64 columns, the SwiGLU output re-quantized once for the down bank).

Measured on the RTX 4090 (Windows, CUDA 13.4), base binary on the official artifact against the new
binary on the A8 artifact (the official words copied byte for byte, only the policies differ),
KV fp8, greedy, no speculation, 64 new tokens, median of 3 alternating runs, prefill tok/s:

| Prompt | Chunk | Device KV | `--kv-host` |
|---|---|---|---|
| 10K | 1024 / 2048 | 8.33k to 9.71k (+17 %) / 10.30k to 11.50k (+12 %) | not run |
| 35K | 1024 / 2048 | 8.91k to 9.68k (+9 %) / 10.40k to 11.70k (+13 %) | 7.20k to 7.80k (+8 %) / 8.75k to 9.69k (+11 %) |
| 70K | 1024 / 2048 | 8.16k to 8.97k (+10 %) / 9.40k to 10.60k (+13 %) | 6.29k to 6.72k (+7 %) / 7.76k to 8.51k (+10 %) |

Decode is unchanged (median within 0.3 % at every point: 159.1 to 158.8, 155.0 to 155.0, 149.7 to
149.8 tok/s; an earlier single-run -2.8 % was noise). The 10K chunk-1024 base median includes one
cold-cache run. Where the time goes: at chunk 1024 a routed expert sees only about 32 tokens, so the
MoE route is bounded by weight decode and latency, not by tensor cores, and the Op gain there is
5-6 % (trace-like cold, Q4+Q5, 1024 to 2048 tokens); the dense Q8 projections gain about 25 %
(Linear [2048, 4096], T=1024: 137 to 102 us including quantization). That is why a larger chunk
benefits more.

Quality (same artifacts): quick perplexity corpus, KV fp8, 5.338140 official against 5.342319 A8
(+0.08 %). Greedy text: the short chat answer is identical; the 8.9K code-edit and the 10K
free-form prompt differ after a few tokens (near-tied tokens; both answers are coherent). Needle
prompts of 42K and 98K tokens (the 98K one at `--max-context 106496`, device KV) answer correctly with
both artifacts; at 98K prefill is 7.66k against 8.31k tok/s (+8 %).

Not recovered by A8, from the 35K whole-inference nsys profile of the base binary (about 3.8 s busy):
the hyper-connection `down` mixer ([256, 8192], 421 ms) ran on only 32 CTAs and was the largest
single dense item (fixed below, not an A8 route). MoE gate/up Q4 is 796 ms and down 311 ms of the
same profile. The A8 artifact is opt-in because it changes prefill numerics.

#### Routed MoE prefill tile (A16)

The routed gate/up and down GEMMs take a 32-column route tile (4 warps) below
`kSparseMoePrefillWideMinA16` slice tokens and a 64-column tile (8 warps) from there up; with an `AllowA8`
permission the bound is `kSparseMoePrefillWideMinA8` (768). A routed expert sees about T / 32 columns, so
at chunk 1024 the 64-column tile is half empty. Op bench on the RTX 4090 (`ninfer_sparse_moe_bench`, Q4+Q5,
A16, trace-like, cold, graph replay, full Op, median us, wide / narrow): T = 1024 1383 / 1192, 1280 1499 /
1288, 1536 1525 / 1444, 1792 1624 / 1552, 2048 1694 / 1681, 2304 1802 / 1799, 3072 2169 / 2243, 4096 2826 /
2891 (independent routing: 1024 1379 / 1082, 1536 1508 / 1373, 2048 1647 / 1561); A8: wide wins at 768 and
1024 (1315 / 1389). The A16 bound is therefore 2048. End to end (official artifact, KV fp8, greedy, 64 new
tokens, alternating runs, prefill tok/s medians, before / after, artifact with the MTP weights of 2026-12-07,
chunk 1024): 10K prompt 9.76k / 10.05k (+3.0 %, 8 pairs, run-to-run spread about 5 %); 8K edit prompt 9.93k /
10.15k (+2.2 %, 4 pairs); 32K edit prompt 10.20k / 10.25k (+0.5 %, 4 pairs); chunk 2048 and 4096 are
unchanged by construction. The prefill kernels are latency bound at chunk 1024 (ncu: tensor pipe 19 %, DRAM
29-37 %, barrier stalls dominant), not tensor or bandwidth bound.

#### Hyper-connection `down` mixer tile (prefill)

The base `select_q8_n256_k8192` used the 32-row tile `r32_c128` below T = 896 and the 64-row tile
`r64_c128` from 896 up, so a 1024-token chunk launched 4 x 8 = 32 CTAs on 128 SMs: 10K nsys
(chunk 1024, base binary) 169 us per launch, 122 ms of 1058 ms kernel time (11.5 %). The time is not
tensor-core bound (25 TFLOP/s of 165): the 128-iteration K loop of a few CTAs, whose dequantize,
load and MMA phases are serialized inside a CTA, is the critical path, so the call costs 110-175 us
for any T from 129 to 2048. Finer tiles help: the selector now uses the 16-row tile `r16_c64`
(16 x ceil(T/64) CTAs, two per SM at T = 1024) for T of 65 to 1280 and `r32_c64` above. Cold-cache
`ninfer_linear_bench --qtype q8 --n 256 --k 8192` (median us, base / new): T = 129 112.6 / 92.2,
512 113.7 / 93.2, 896 170.0 / 98.4, 1024 171.0 / 102.4, 1536 174.1 / 117.8, 2048 175.1 / 123.9
(`r16_c64` at T of 1536 and 2048 costs 122.9 and 150.5 us, hence the crossover). The route keeps the
tile's K order (BK = 64 steps of m16n8k16, FP32 accumulation, one BF16 rounding), only the tile
shape changes; `ninfer_linear_q8_a16_test` qualifies it against the FP64 oracle at T = 129..4096
including the 1280/1281 and 895/896/897 route boundaries. Weights and activations are untouched.
10K nsys with the new binary: 84 us per launch, 61 ms for the same 720 launches (-61 ms).

End to end (RTX 4090, Windows, CUDA 13.4, official v2 artifact, KV fp8, greedy, no thinking, new-text
word-salad prompts of 10K and 35K tokens, 64 new tokens, base and new binary alternating, median of 3
pairs after a discarded warm-up run; the host was shared with other jobs, so runs that failed or
fell to 0.6 to 4.5k tok/s because of VRAM contention were discarded and repeated), prefill tok/s:

| Prompt | Chunk | Base | New |
|---|---|---|---|
| 10K | 1024 / 2048 | 9.01k / 10.8k | 9.75k (+8 %) / 11.4k (+5 %) |
| 35K | 1024 / 2048 | 9.14k / 10.6k | 9.58k (+5 %) / 11.0k (+4 %) |

The gain is about 4 to 8 %, not the 11 % that the 421 ms profile share suggested: the new route
still costs 85-100 us per call (the K-loop latency floor), so it removes roughly half of that
share. Greedy text is identical in every pair (64 tokens) and decode is unchanged (170-177 tok/s in
both binaries). A further step would split K across CTAs, which needs a cross-CTA reduction and
changes the FP32 summation order; it was not attempted.

### Host-resident KV: PCIe measurement

`bench/host_kv/host_kv_read_bench.cu` (CUDA runtime only; RTX 4090, PCIe 4.0 x16, Windows,
`cudaHostAllocMapped` 8 GB) measures GPU reads of the QSA decode pattern: 2048 selected tokens per
layer, 10 layers, 1040 B per token (FP8 Row256 K+V, padded), random run starts; QSA selects blocks of
4 tokens, so 4-token runs are the realistic minimum. Bulk `cudaMemcpyAsync` reaches 21.5 GB/s.
Zero-copy kernel reads plateau at 12-13 GB/s for every run length (1 to 64 tokens), 0.17 ms per layer
and 1.7 ms per step at 0 % hot-cache hits (0.82 ms at 50 %, 0.16 ms at 90 %). One `cudaMemcpyAsync`
per run is far slower (1.1 GB/s at 4-token runs). Serial on top of a 5.9 ms step (170 tok/s) this
gives about 132, 149 and 166 tok/s at 0, 50 and 90 % hits.

Real selection overlap (exact QSA selection dumped per decode step and layer; KV fp8, MTP off, greedy,
255 steps per run; chat, code and needle-ledger prompts of 7K to 72K tokens). Median share of a step's
512 selected blocks already selected before, at contexts of 27K to 72K: 0.60-0.68 versus the previous
step (about 152-155 tok/s by the model above), 0.79-0.84 versus the union of the last 4 steps (38-43 MB
for 10 layers), 0.85-0.89 for the last 8. A per-layer block LRU of 2048 blocks (85 MB) reaches 0.89-0.94
(165-167 tok/s); 4096 blocks (170 MB) 0.95-0.975. Selected blocks are sticky, not recent: only 6-8 % fall
in the last 2048 tokens beyond 27K, so a local-window cache adds 1-2 points. The tok/s figures use the
linear miss-cost model and ignore cache lookup and update cost. Not measured at that stage: MTP and
real multi-turn sessions.

### Host-resident KV: implementation and measurements

`--kv-host` places the K, V, scale and raw index-key planes of the 10 QSA layers in pinned mapped
host memory (about 12.6 KiB per token); the pooled keys, MTP pool, GDN state and weights stay on the
GPU. Decode and verify (up to 64 columns) go through a per-layer device block cache
(`--kv-host-cache-blocks`, default 8192 blocks of 4 tokens): exact selection, GPU-side lookup,
zero-copy fetch of misses, attention reading cached blocks; all kernels are static-shape and
CUDA-Graph capturable. Wider calls (prefill) use one shared staging cache (`--kv-host-stage-blocks`,
default 131072 blocks) filled per layer, because the union of blocks a 1024-column chunk selects is
about 60 % of the context at 65K and overflows a per-layer cache: with 8192 slots per layer prefill
collapsed to 1.44k tok/s at 65K and 0.78k at 98K (device 8.3k and 7.7k). Staging costs 4 KiB of device memory per slot (default 131072 slots: 512 MiB; measured as the
difference in `gpu sequence used` between 131072 and 4096 slots at `--max-context 524288`: 504 MiB) and
is clamped to the number of 4-token blocks the context can hold, so contexts up to 524,288 tokens pay
about `max-context / 1024` MiB and a short `--max-context` almost nothing. Without `--kv-host` the
staging default is not read: `--max-context 106,496` started and 114,688 failed exactly as before (measured when the
embedding was still on the device), and with `--kv-host` at 106,496 the device had 968 MiB free after startup. The result is bit-identical
to the paged GPU path (`ninfer_qsa_hot_test`: cold, warm and mixed caches, cache smaller than the
working set, rewrite plus invalidation, block and page edges).

RTX 4090, PCIe 4.0 x16, KV fp8, greedy, MTP off, median of warm runs (runs 2-3 of 3; run 1 is
warm-up), tok/s (decode / prefill), measured with the SIMT select score (chunk 1024; the tensor-core
score raises 98K to 9.5k device and 6.5k `--kv-host` prefill, see "Select score on tensor cores"). `--kv-host` rows at 65K and 98K use the default staging of 131072
blocks; the 31.5K row is the same setting:

| Prompt tokens | Device | `--kv-host` |
|---:|---|---|
| 10K | 157.5 / 8.1k | 156.1 / 6.7k |
| 31.5K | 157.9 / 9.0k | 151.1 / 7.44k |
| 65K | 150.5 / 8.35k | 145.9 / 6.48k |
| 98K | 147.4 / 7.7k | 139.8 / 5.71k |

Decode hit rate is 73 % at 10K, 87.5 % at 31K and 95.7 % in a 1024-token generation at 65K.
Needle prompts answered correctly with `--kv-host` (decode / prefill): 253,529 tokens 117.8 / 3.77k,
350,933 tokens 103.5 / 3.19k, 708,477 tokens 79.7 / 2.10k, 989,639 tokens (staging 65536 to leave
device memory) 66.7 / 0.196k with an 83-minute prefill. The limit is device memory (pooled keys 640 B
per token, staging, workspace), not RAM (12 GiB of KV at 1M tokens). MTP (`--draft-tokens 2`) gives
identical output and acceptance statistics at 21K and 65K; MTP above 65K, other prefill chunk sizes
and contexts beyond 1M were not measured.

### Weight read-ahead (L2) in decode

A decode step streams each layer's dense weights from DRAM once, and between the kernels that do it the
memory sits idle (most kernels are latency-bound). `ops::weight_read_ahead` (`include/ninfer/ops/
weight_read_ahead.h`) reads device spans into the L2 cache and discards the values: no tensor, weight or
state value changes, so the output is bit-identical with and without it. At the start of layer `i` the
decode pass launches one such kernel on a lane beside its stream with the spans layer `i`'s kernels reach
after the mixer's input projections (mixer output projection, MoE gated residual `down`/`inject`/`up`,
router, shared expert) and then layer `i+1`'s first ones (mixer gated residual, the QSA indexer key, the
attention Q/K/gate/V or the GDN `a`/`b` and `qkv`/`z` projections), in the order the kernels use them, as far
as the L2 cache holds them. The routed experts are chosen on the device and are not read ahead. One launch
carries 20 spans and 41-47 MiB of the card's 72 MiB. A kernel of 36 blocks (nine per 32 SMs; 32 until
the L2 eviction policy below) reads one line per thread at a time; two lanes alternate, and a launch that runs late stops when the next one starts (a turn word,
zeroed at the start of every pass).

Ownership: the lanes (two streams, two events, the 8-byte turn state in the Program's persistent layout) are
`Qwen4State::read_ahead()`, created at planning, never in the hot path. `hyper_layers` calls `begin()`, one
`launch()` per layer and `join()`; inside a CUDA Graph capture the lanes fork from the pass's stream and join
back before the capture ends, so every decode Graph family (including the MTP rounds' target pass) captures,
updates and replays with them. Cost: 256 B of persistent device memory and two non-blocking streams (the
startup summary's "free after startup" moves by at most 0.01 GiB; the planned total and KV capacity are
unchanged). Derived from iamwavecut/ninfer-all@dab19476 (Apache-2.0), see the provenance lines.

Where it applies is decided by measurement. RTX 4090, `qwen4_35b_a3b.ninfer`, greedy, `--kv-dtype fp8`, no
thinking, one binary with the read-ahead switched on and off (alternating order, median of three decode speeds):

| Workload | Off | On (every call of up to 8 columns) |
|---|---|---|
| Decode, short chat, 256 tokens, context 8192 | 189.5 tok/s (189.4-189.6) | 199.4 (198.6-201.0), +5.2 % |
| Decode after the 8K edit prompt, context 12288 | 178.2 (178.2-178.2) | 187.2 (186.6-187.3), +5.0 % |
| MTP 2, `--lm-head-draft`, chat (verify of 3 columns) | 288.0 | 274.3 (264.4-276.5), -4.8 % |
| MTP 2, `--lm-head-draft`, 8K edit | 373.2 | 344.7 (343.5-346.5), -7.6 % |
| MTP 1 (verify of 2 columns), chat | 247.9 | 229.2 (221.3-232.2), -7.5 % |

Calls of two or more columns read their own weights with less spare bandwidth and the lane takes it from them,
so only a call of one column (`kReadAheadMaxColumns = 1`) launches; MTP verify rounds, batched decode and
prefill run as before and their output and speed are unchanged. Generated text was byte-identical with and
without the read-ahead in every run above (decode, MTP, prefill 8K). Grid size (blocks of the read kernel,
decode tok/s): 64 blocks 146.5, 43 blocks 198.3, 32 blocks 200.4 (kept), 26 blocks 191, 22 blocks 183, 16
blocks 147-165; a half-cache budget 194.5 and reading two layers ahead 157 (both worse than one layer).
Not read ahead: the draft block of an MTP round (one token through one layer) and the output head (379 MiB).
Not measured: other cards, batched decode with several requests, a conversion with other weight formats.

#### Memset nodes stall the main branch (zero_fill)

A `cudaMemsetAsync` in a captured graph that has a concurrent branch does not start until that branch's
running kernels finish. With the read-ahead lanes forked, the memset that zeroes the FFN branch output (before
`sparse_moe_d1`, every layer) held the main branch back until the lane's read kernel ended: nsys showed
`sparse_moe_d1` starting 6.4-7.6 µs after the read kernel ended in 92 % of the layers, with an idle gap of
about 28 µs a layer (4.9 µs without the read-ahead). The decode memsets (embedding stream, FFN branch output,
the lane state) are now `ops::zero_fill`, a kernel node. RTX 4090, same binary and prompt as above, no other
GPU client, decode tok/s: 196.6-196.8 (five runs) before, 215-226 after (about +11 %, run-to-run spread
larger than before); greedy text unchanged over 16 tokens. nsys kernel-time sum per step, read kernels
excluded: 4.3 ms with the read-ahead against 4.6 ms for iamwavecut/ninfer-all@dab19476 on the same prompt,
whose step is 4.2 ms because it overlaps the MoE's shared and routed expert kernels on side streams; here the
shared expert is already fused into the routed kernels. Other graph memsets on the step path (sampling counts
and similar) remain.

#### Serial kernels of the one-column step on sm_89

sm_89 has no programmatic dependent launch (`core/pdl.cuh` launches plainly there), so the kernels of a decode
step run one after another on the pass's stream and every kernel's own time is step time. Measured without a
profiler, the graph launch call returns in 8 µs and the host spends about 50 µs between steps: the step is the
sum of its kernels (4.36 ms of a 4.38 ms period at 228 tok/s). An nsys node trace
(`--cuda-graph-trace=node`) reports 0.8 ms inside `cudaGraphLaunch` and as much idle device time before the
first kernel; both are the tracer's.

Two kernels stood out in the per-family sum against iamwavecut/ninfer-all@dab19476 (RTX 4090, same prompt, µs a
step, read kernels excluded):

| Family | Before | Now | ninfer-all (overlapped streams) |
|---|---|---|---|
| Mixer output projection `[2048,4096]` Q8 | 629 | 216 | 221 |
| Mixer input projections (with GDN gating) | 729 | 673 | 545 |
| Sparse MoE (router, top-8, gate/up, down) | 1238 | 1281 | 2061 kernel time, about 1120 wall |
| Hyper-connection gated residuals | 812 | 795 | 700 |
| Output head | 424 | 424 | 445 |
| GDN core / attention core | 230 / 201 | 229 / 201 | 249 / 246 |
| Sum of kernel time | 4360 | 3921 | 4644 (union 3851) |

- The mixer output projection ran one column through the K-split tensor-core tile (15.7 µs a layer, 10 µs with
  no read kernel beside it). `ops::linear` now takes a Q8 `[2048,4096]` call of one column on sm_89 with
  `q8_decode_kernel` (`src/ops/linear/q8/q8_decode.cuh`, the kernel of the mixers' input projections with K as
  a parameter): one warp a row, 16 rows a CTA, 5.4 µs. Decode tok/s 228.2 (220.0-228.7) to 246.4 (245.7-247.1),
  five alternated runs. The route changes the accumulation order of that projection, so greedy text is not
  byte-identical to the build before it (on the short chat prompt the two texts part in the first paragraph and
  both stay coherent); `ninfer_linear_q8_a16_test` qualifies the route against its FP64 oracle. The K-split tile stays for 2-4
  columns: the SIMT row-split route there changed an MTP round by less than the run-to-run spread (7.0-7.2 ms
  against 7.1 ms a round).
- The top-8 selection (`sparse_moe_d2`) was one warp merging sorted runs, 7.4 µs a layer in which the rest of
  the device idles; with PDL the gate/up kernel starts beside it, without PDL it does not. On sm_89 one CTA of
  256 threads ranks every score by counting (same total order, same ids, order and weights; output
  byte-identical), 3.4 µs. Decode tok/s 246.1 (238.3-246.7) to 250.5 (250.2-251.2), three alternated runs.

Both together, same session, no other GPU client: 228.1 tok/s (217.1-228.5) to 251.4 (244.9-251.6), five
alternated runs; decode after the 8K edit prompt (context 12288) 206.0-208.2 to 227.5-227.6 with identical
text; ninfer-all 249.9-252.2. MTP 2 with `--lm-head-draft` keeps its text and its round time (the verify
rounds have three columns and keep the K-split tile), and prefill is unchanged.
Not measured: sm_120a (both changes are compiled for sm_89 only), several requests, a Qwen3.5 MoE artifact,
which reaches the same two kernels.

What the faster step shows: the 4 µs taken from the selection returned 1.7 µs a layer, because the gate/up and
down kernels grew (12.0 to 15.4 µs and 8.8 to 10.3 µs). They stream the routed experts (13.6 MB a layer, not
read ahead) from DRAM while the read kernel streams the next layer's input projection, and the read kernel
(88 µs for 41-47 MiB) now takes as long as the layer. The read-ahead grid is still best at 32 blocks with the
faster step (tok/s with 24 / 28 / 32 / 36 / 40 / 44 / 52 blocks: 249 / 251 / 250.5 / 249 / 243 / 237 / 216).
A layer reads about 61 MB in 88 µs, 0.69 TB/s against the 0.94 TB/s the output head sustains. A read
kernel that pauses while the gate/up and down kernels run (a third state word the top-8 kernel sets and the
down kernel clears) gave 251.1-251.5 to 250.6-251.4 at 32 blocks and 252.3-253.3 at 36, and lost at 48 and
more (234, 213, 163 at 48, 56, 64): not kept.

#### Host gaps and launches the step still paid (PLE lookahead, stats in the down kernel, MoE Store)

An nsys trace of the stationary one-column step (405 steps) showed 835 kernels in one serial chain with 0.03-0.05 µs
between them and a host gap of about 55 µs (1.4 %) between a sync and the next graph launch: no launch dead time
inside the step. What was left was individual kernels and one host gap in prefill:

- **PLE rows gathered ahead.** The `gather_ple_rows` of the next prefill chunk (16,384 random rows of the mapped
  table at chunk 1024) ran after the chunk's sync, so the device idled 5.2-6.9 ms between chunks of a 10K prompt
  (4.9 % of the time). The chunk loop now gathers the next chunk's rows into `PleLookahead` (Program state, owned by
  `Qwen4State`) while the device runs the current one; the next chunk copies them into the pinned staging when its
  window begins at the same position and its token window equals the one the rows were hashed from, and gathers
  itself otherwise (another request, a changed prompt). Rows are bit-identical either way.
- **Group statistics inside `hyper_gr_down` (one column).** Every CTA of the down kernel computes the four
  `inv` values itself, in the order of `hyper_gr_stats_kernel`, and CTA 0 publishes them for the up-and-mix kernel:
  one launch less per gated residual, 80 per step. Wider columns keep the statistics kernel.
- **`SparseMoeEpilogue::Store`.** The FFN branch output no longer needs a `zero_fill` before the sparse MoE: with
  Store the one-column D4 kernel writes its sum instead of reading the destination, and the wide routes zero the
  destination inside the Op. `ninfer_sparse_moe_test` checks that Store over a destination holding other values
  equals AddResidual over zeros, bit for bit, in every profile and token case.

RTX 4090, no other GPU client, 256 new tokens, four alternated runs of the build before and after, same prompts:

| | Before | After |
|---|---|---|
| Decode, short chat (tok/s) | 251.6-252.4 | 255.5-257.0 |
| Decode after the 10K prompt (tok/s) | 226.1-226.2 | 229.7-230.0 |
| Prefill, 10,303-token prompt (tok/s) | 9.56-9.61k | 10.0-10.1k |

Greedy text of every run is byte-identical to the build before (md5 of all eight outputs per prompt).
`ninfer_hyper_connection_test`, `ninfer_qwen4_hyper_connection_test` (fused against composed, bit for bit) and
`ninfer_sparse_moe_test` pass. Not measured: sm_120a, several requests, a Qwen3.5 MoE artifact, the 32K prompt
(the gap vanishes in nsys there, 2.5 % of the prefill, without a resolvable tok/s change).

#### Priming layer 0, PLE-aware read-ahead order and a four-CTA top-8 (sm_89)

A per-kernel attribution of the stationary one-column step (nsys, 250 steps; ncu `dram__bytes` on the first 100
kernels, cold cache) corrected the byte count: a step reads about 3.0-3.06 GB (the output head 397 MB, 14.4 MB a
layer of routed experts, 15.5 MB on layers 34, 38 and 39), so the DRAM floor at 0.94 TB/s is about 3.26 ms and the
step was already at about 83 %. Layers 0-2 cost 111 / 117 (with PLE) / 101 us against about 82 in steady state: no
lane read layer 0's head, and the PLE projections (42 MB, direct) pushed the lane's lines out of L2. Three
changes, all scheduling of reads or of equal arithmetic:

- **`ReadAheadLanes::prime`**: after a one-column pass a stream of its own reads layer 0's head (gated residual
  and input projections, 32 blocks) while the host turns the token around.
- **PLE-aware lists**: on a layer whose own PLE projections stream 42 MB before its mixer, the launch before it
  reads those, and the launch on that layer reads the layer's head first.
- **`sparse_moe_d2_rank4_kernel`** replaces the one-CTA rank counting (which is removed): four CTAs rank the
  ids, the selected logits go to `alpha` and CTA 0 of the gate/up kernel turns them into the weights before the
  down kernel reads them. Same total order, ids and arithmetic.

RTX 4090, A8 artifact (decode is the same on the A16 one), KV fp8, greedy, five alternated runs of the build
before and after (MTP rows: three), median decode tok/s, text md5 identical in every run:

| | Before | After |
|---|---|---|
| Decode, short chat | 256.1 | 264.9 (+3.4 %) |
| Decode after the 10K prompt | 229.9 | 237.4 (+3.3 %) |
| MTP 3 + chain, chat_long | 277.3 | 277.1 |
| MTP 3 + chain, edit_8k | 634.1 | 633.9 |

The prime covers only one-column passes (`reads(1)`), so the speculative rounds keep their schedule.
`ninfer_sparse_moe_test` (FP64 oracle, T = 1 included), `ninfer_weight_read_ahead_test` and
`ninfer_qwen3_5_read_ahead_lanes_test` (a case for `prime`) pass. Measured but not kept: reading a row's Q4 scales
with one instruction in the gate/up kernel (0 %), the down kernel with two rows per CTA (-0.3 %), priming the
routed `down` weights while gate/up runs (the DRAM is already saturated there: gate/up goes from 11.7 us with the
lane idle to about 16 us with it).
Per-kernel attribution (us a step, short chat, before): sparse MoE 1243, hyper gated residuals 748, mixer input
projections 701, output head 424 (937 GB/s), mixer output projection 219, GDN core 173, attention core 171, PLE 66.
The routed gate/up streams at 712 GB/s (0.78-0.80 TB/s with the lane idle) and the Q5 down at 650; 115 kernels
with direct DRAM cost 431 us over the 0.94 TB/s bound, and 331 kernels of 2.5 us or less add up to 540 us of
latency-bound time.

Not done, ranked by what the attribution suggests (inferred): the GDN `a`/`b` gating (4 us a layer for 0.29 MB,
about 1.5-1.8 % if split or fused with the `qkvz` projection), `hyper_gr_down` (5.7 us a call with its weights in
L2), the PLE grouped RMSNorm and the layer-0 `down` (20.8 us, competes with the lane), fusing `inject` with the next
stats and `rmsnorm_d128` with `gate_mul` (30-40 us in all), and the gating on a side stream (+1 % as a prototype,
needs workspace lifetimes held across streams). The estimated ceiling with those is about 275-280 tok/s.

#### Injection in the producing kernel and two rows a CTA in the `down` mixer (sm_89)

The list above was measured one item at a time (RTX 4090, same command and artifact, switches in one binary, one
or two runs each, so only differences over about 0.5 % count). The result corrects the estimate: removing
latency-bound kernel time returns a fraction of it, because the step is paced by the DRAM and by the read-ahead
lane, not by the serial chain. Two changes are kept, both with the arithmetic and the summation order of the
composed route (bitwise equal, text md5 identical):

- **Injection in the producing kernel.** In a one-column call of the main stack the kernel that produces a
  branch output writes it straight into the four streams (`state[s] += inject[s] * bf16(y)`, the arithmetic of
  `hyper_connection_inject`): `ops::hyper_linear_inject` for the Q8 [2048,4096] output projection of attention
  and GDN, `ops::sparse_moe_inject` for the MoE's last kernel. 80 launches a step go away and `y` is not
  materialized. The draft block and calls of two or more columns keep the two launches.
- **`hyper_gr_down_kernel` with two rows a CTA** in the one-column schedule (128 CTAs): the rows share the loads of
  the state and its normalization; four rows a CTA measured no better than one.

Five alternated runs of the build before and after (MTP rows: three), median decode tok/s, text md5 identical in
every run:

| | Before | After |
|---|---|---|
| Decode, short chat | 264.4 | 267.5 (+1.2 %) |
| Decode after the 10K prompt | 237.0 | 239.1 (+0.9 %) |
| MTP 3 + chain, chat_long | 266.5 | 268.7 |
| MTP 3 + chain, edit_8k | 639.1 | 639.2 |

`ninfer_sparse_moe_test` (the injecting call against Store followed by `hyper_connection_inject`, bit for bit, on
every route pattern) and `ninfer_qwen4_hyper_connection_test` (`hyper_linear_inject` against the composed route
bit for bit and against FP64; the fused gated residual against the composed one bit for bit) pass.

Measured and not kept:

- **GDN `a`/`b` gating as a SIMT GEMV** for one column (one row a warp, and 64 CTAs of one row each): 264.5 and
  about 268 against 265; it changes the summation order (the text changes) for a gain inside the spread.
- **Read-ahead lane geometry** (blocks x threads, tok/s; 32 x 128 was the shipped one at 264.9 before the eviction hints below, which moved it to 36 x 128): 16 x 256 255.2,
  32 x 96 260.6, 32 x 192 237.0, 32 x 256 193.5, 64 x 64 162.9, 64 x 96 169.1, 128 x 24 158.5, 128 x 32 162.2,
  128 x 48 165.1. Spreading the lane over more SMs, or giving it more threads, slows the main chain far more than
  the extra reads return.
- **A lane that claims its lines in order from a cursor word** (`atomicAdd`, 8 lines a claim), so that extra
  threads can join while the main chain is latency-bound and pause (a hold word set by the MoE's rank kernel and
  cleared by its last one) while it streams: 256.5 with no extra threads (the claims alone cost 3 %), 247-248
  with 64 extra a block, 215.7 with 128.
- Four rows a CTA in `hyper_gr_down_kernel` (264.4-265.5).

Not tried: fusing `rmsnorm_d128` with `gate_mul`, the PLE grouped RMSNorm and the layer-0 `down`. By the result
above they are worth well under 0.5 % each (inferred). The step is at about 3.74 ms against a DRAM floor of
3.26 ms; what is left is the rate at which the lane and the main chain share the DRAM, and no static or
cooperative schedule tried here improves on the shipped one.

#### L2 eviction policy of the step's weight loads (sm_89)

The L2 cache honours PTX eviction policies on an RTX 4090, and a decode step reads every weight once, so its own
loads can say so. A probe (a throwaway kernel, not kept in the tree: a 32-block lane reads 44 MiB, a second kernel streams B
bytes, a third reads the 44 MiB again; the fraction of that third read served from L2) measured:

| Stream B | plain load | `evict_first` on B |
|---|---|---|
| 14.4 MB | 1.00 | 1.00 |
| 42 MB | 0.14 | 1.00 |
| 100 MB, 397 MB | 0.00 | 1.00 |

A hit with `evict_first` also demotes a line that was loaded normally (two 30 MiB spans in L2, the first read
again, then 20-30 MB streamed: the second span survives 1.00 when that re-read is `evict_first`, 0.30-0.00 when
it is plain). On sm_89 the qualifier `ld.global.L2::evict_first` assembles only for 256-bit loads, so the policy
is an operand: `createpolicy.fractional.L2::evict_first` and `ld.global.L2::cache_hint` (`load_vec_l2`,
`ops/common/memory.cuh`); the load's L1 behaviour and its value are unchanged.

Kept, all hints and one constant:

- The routed-expert loads of the one-column sparse MoE kernels (gate/up and down; 14.4 MB a layer that no lane
  reads ahead) are `evict_first`.
- The last-use loads of read-ahead data are `evict_first`: `q8_decode_kernel` (mixer input and output
  projections) and the gated residual `down` and `up` kernels.
- With consumed and streamed lines leaving first, the read kernel can run faster without losing its lines:
  36 blocks (nine per 32 SMs) instead of 32. Without the policy 40 blocks lost 2.6 %.

RTX 4090, A8 artifact, KV fp8, greedy, alternated runs against the build before, median decode tok/s (range), text
md5 identical in every run:

| | Before | After |
|---|---|---|
| Decode, short chat (5 runs) | 264.9 (264.4-265.8) | 269.4 (268.9-270.2), +1.7 % |
| Decode after the 10K prompt (5 runs) | 237.0 (236.9-237.3) | 248.6 (248.4-248.9), +4.9 % |
| MTP 3 + chain, chat_long (3 runs) | 269.2 | 269.6 |
| MTP 3 + chain, edit_8k (3 runs) | 639.7 | 640.4 |

By part, short chat, four alternated runs (before 264.2): experts only 268.5; with the last-use loads 268.2 at 32
blocks, 270.1 (269.8-270.1) at 36, 270.7 (270.1-271.2) at 40, 268.0 (264.9-269.4) at 44; experts only at 36 / 40
blocks 269.0 / 267.1 (261.4-267.7). 36 is kept: 40 is as fast and one step from where the spread opens. After the
10K prompt the experts alone give 245.2 and the whole change 248.4. An nsys node trace of the stationary step
(250 steps, short chat) has the kernel-time sum at 3691 us before and 3626 us after: sparse MoE 1210 to 1169 (the
Q5 down 10.6 to 9.7 us a layer), mixer input projections 638 to 612, output projection 216 to 206; the output head
424 to 434.

Measured and not kept (short chat, switches in one prototype binary, two or three runs): `evict_last` on the
lane's own loads, 262.0 against 264.8 (in the probe it keeps 0.46-0.49 of the span without a set-aside);
`evict_last` with `cudaLimitPersistingL2CacheSize` at 48 MiB (the device's maximum is 49.5 of 72 MiB), 252-264
alone and 267.4 against 266.4 with the hints above, inside the spread. Persisting lines are honoured and sticky:
in the probe they survive a 512 MB plain stream and are only replaced by other persisting loads, and the rest of
the step is left with 22.5 MiB. The access policy window (`cudaStreamAttributeAccessPolicyWindow`, streaming
property, no set-aside) protects against a 42 MB stream and not a 397 MB one: a window is at most 128 MiB, less
than the routed bank or the head. Not done: a persisting set for per-layer state (inferred: the step reads
3.06 GB of distinct bytes and 49.5 MiB is 1.6 % of them, paid with the read-ahead's room); the output head, the
PLE projections and the GDN state with the policy (nothing the lane holds is live while the head streams; the
other two are 4.2 MB a layer and one layer of 42 MB that the launch order already handles).
Not measured: sm_120a (the policy and the grid apply there too), several requests, a Qwen3.5 MoE artifact, and
the consumers' L2 hit rate inside the step: Nsight Compute replays a kernel three times for the `lts` counters
and serializes the lane, so its in-step hit rates are not the step's (the attempt also ended in `LaunchFailed`).

### Routed gate/up in prefill: line read-ahead and the direct-decode kernel (sm_89)

A Q4 row is 32 bytes per 64-column group, so a k tile of the routed gate/up stages one 32-byte sector per row.
On an RTX 4090 a miss is answered per 128-byte line and one sector costs about what the line costs
(`moeprefill2/proto/memtest.cu`, cold 290 MB bank): a kernel that asks for the four sectors of a line a k tile
apart streams at 290-300 GB/s whatever its pipeline depth, block count or barriers; one that asks for the four
sectors from one warp instruction streams at 926-940 GB/s. `prefill_line_read_ahead`
(`sparse_moe_prefill_gate_up_direct.cuh`) does that: four-byte `cp.async` copies, four adjacent lanes a line,
into a 64-byte pad nobody reads, two k tiles ahead of the staging, and only for an expert's first column tile
(the later ones find the codes in L2, where the extra requests cost at T = 4096). Not equivalent, measured: a
16-byte `cg` copy to the pad, `ca` for the staging itself, two of the four sectors (397 GB/s).

With the stream fixed the old decoded-tile kernel was bound by its barriers (two a k tile: decode into shared
memory, then MMA). `sparse_moe_prefill_q4_gate_up_direct_kernel` replaces it for every A16 slice: a warp owns one
m16 tile (8 gate rows and their 8 up rows) by 32 columns, builds its A fragments in registers from the staged
codes, and the CTA has one barrier a k tile. Same MMAs per (row, column) in the same order, so the output is
bitwise the old one. The A8 gate/up keeps its kernel and gains the read-ahead. The routed down has its own
kernels, see "Routed down in prefill" below.

Measured, Qwen4-35B-A3B (`qwen4_35b_a3b_mtp1207`), RTX 4090, greedy, `--kv-dtype fp8`, base `cca6660b`:

| | base | now |
|---|---|---|
| gate/up kernel in the model, chunk 1024 (ncu, us a layer) | 513-645 | 348-364 |
| same, chunk 4096 | not profiled | 1080-1140 |
| stalls per issue slot, chunk 1024: barrier / long scoreboard / math pipe | 8.3 / 3.0 / 2.0 | 0.9 / 0.35 / 2.75 |
| Op, q4+q5 A16, trace-like, cold, T = 47 / 512 / 1024 / 2048 / 4096 (us) | 625 / 1053 / 1384 / 1694 / 2824 | 410 / 713 / 873 / 1386 / 2613 |
| Op, q4+q5 A8, T = 129 / 1024 / 4096 (us) | 1070 / 1319 / 2333 | 573 / 845 / 2288 |
| prefill tok/s, p10k, chunk 1024 (median of 5 alternated) | 10.0k | 10.6k |
| prefill tok/s, edit_32k, chunk 1024 | 10.3k | 11.2k |
| prefill tok/s, p10k, chunk 4096 | 11.4k | 12.0k |

Where it stands against the two floors (tensor pipe 169 TFLOP/s of bf16 m16n8k16 measured by
`moeprefill2/proto/mmatest.cu`; DRAM 940 GB/s): at chunk 1024 the kernel reads about 190 MB in 356 us, 57 % of
the DRAM rate, and does 34 GFLOP, 57 % of the tensor rate, at once; at chunk 4096 it is 73 % of the tensor rate
and 20 % of DRAM. Neither reaches 90 %. What is left is not a wait on memory or on a barrier: the dominant stall
is the tensor pipe's throttle with 16 warps resident, and the register decode of the codes takes issue slots
between MMAs. Tried and slower or equal: three stages with three CTAs an SM (10.2-10.7k), scales read from
global instead of staged, 64-column warps, a grid of exactly the resident block count, read-ahead for the
non-first column tiles. The other 64-k-tile Q4/Q5 GEMMs (dense prefill linears) stage sectors the same way and
have not been measured for it.

### Sparse attention and hyper-connection kernels in prefill (sm_89)

`sparse_attention_kernel` (`src/ops/launcher/qsa.cu`) no longer stages K or V in shared memory. Row r of
O^T tile mt is d = 32 (r & 7) + 2 mt + (r >> 3), so the 32 values a lane needs of a V row are contiguous: each
lane loads them itself (FP8: two 16-byte loads per token, `__byte_perm` pairs the codes of two tokens, the row
scale is applied with `__hmul2`, which equals the FP32 product rounded to FP16) and builds the V^T fragments in
registers. FP8 loads run two halves ahead of their use (K steps 0-3, K steps 4-7, V tiles 0-7, V tiles 8-15).
The warps combine through a `[head][d]` FP32 plane in warp order. Every sum has the same terms in the same
order as before: `ninfer_qsa_test --bench-attn` output hashes are identical to the previous kernel at every
shape, and the greedy text of the end-to-end runs is unchanged.

Measured, RTX 4090, KV fp8, one layer (`ninfer_qsa_test --bench-attn`; ncu for the counters, 1024 columns at
10K visible):

| | before | after |
|---|---:|---:|
| 1024 columns, 6K-32K visible | 1170 us | 556 us |
| 1024 columns, 98K visible | 1230 us | 589 us |
| 4096 columns, 10K visible | 4546 us | 2139 us |
| 1 column (decode) | 18.1 us | 18.1 us |
| 3 columns | 19.7 us | 20.7 us |
| BF16 KV, 1024 columns | 1153 us | 1092 us |
| static shared memory per CTA | 39.8 KB | 14.2 KB |
| tensor pipe (hmma, FP16-accumulate scale) | 9.1 % | 18.7 % |
| L2 throughput | 42 % | 77 % |
| long-scoreboard stall per issue | 2.43 | 1.04 |

The call does 34.4 GFLOP (floor 204 us at 169 TFLOP/s) and moves 2.2 GB through L2 with no DRAM traffic (the
selected rows are L2-resident), so the nearer bound is L2 at about 430 us; the kernel is at 77 % of it. Tried
and slower: three or four CTAs per SM (168 or 128 registers force local-memory spills: 800 and 1160 us), K and
V rows staged by `cp.async` (48 KB of shared memory takes the L1: 2x slower), E4M3 pairs converted through
`__nv_fp8x2_e4m3` for K (613 us). Not done because they change the arithmetic: native E4M3 MMA for QK (the
query would be quantized), FP16 accumulation.

`grouped_rmsnorm`, `hyper_connection_mix` and `hyper_connection_inject` (`hyper_connection.cu`) read and write
8 BF16 values per 16-byte access when the row is a multiple of 8 values and the pointers are 16-byte aligned
(the scalar kernels remain for other shapes); the arithmetic per value and the sum order of the norm are
unchanged (`ninfer_hyper_connection_test --bench` hashes identical). Per call at 4 streams x 2048: 1024 tokens
17.9 -> 12.6, 18.9 -> 10.5, 26.2 -> 11.5 us; 4096 tokens 148 -> 146, 170 -> 166, 214 -> 160 us (67 MB arrays,
DRAM-bound).

Summed GPU kernel time of the prefill (nsys, A8 artifact, 10K prompt): 881 -> 718 ms at chunk 1024 and
815 -> 649 ms at chunk 4096; sparse attention 90.6 -> 43.3 ms and 105.5 -> 47.3 ms.

### Routed down in prefill: per-warp weight pipeline and row slabs (sm_89)

The routed down is K = 512 (eight 64-wide groups) by 2048 rows per expert, 176 MB of Q5 a layer (codes 256
bytes a row, high plane 64, scales 16), and writes a BF16 `[8 T, 2048]` grouped output that a second kernel
reduces per token in rank order. Profiled in the model before this change (ncu, `qwen4_35b_a3b_mtp1207`,
RTX 4090, per layer): A8 chunk 1024 down 215 us reading 122 MB and writing back 47 MB of dirty lines, 83 % of
the 940 GB/s DRAM rate when the write-back is counted (61 % by reads alone), int8 tensor pipe 13 %, barrier the
largest stall (3.4 warps an issue slot); A16 chunk 1024 251 us, 74 %, tensor 22 %; chunk 4096 down 549 (A8) and
674 us (A16) at 59 % and 50 % of DRAM, plus a reduce of 201 us that reads the 134 MB grouped output back from
DRAM at 97 % of the rate. So the down is bound by DRAM once the grouped output is counted, and at chunk 4096 a
quarter of the pair is the reduce.

`sparse_moe_prefill_down_direct.cuh` replaces both decoded-tile kernels. A CTA is 128 rows (8 warps of one m16
tile) by one 32- or 64-column token tile. The whole token tile (all eight k groups) is staged once; each warp
then streams the codes, high bits and scales of its own 16 rows through a private `cp.async` pipeline and builds
the A fragments in registers, so the k loop has no CTA barrier (two per work item against three per k tile).
With the line read-ahead (`prefill_line_read_ahead`'s finding) a warp asks for both 128-byte lines of its rows
from adjacent lanes ahead of the staging. A8: int8 m16n8k32, integer partials, one FMA per group in K order,
bitwise the old kernel. A16: the BF16 MMA runs on the integer codes (exact in BF16) and the group scale is
applied to the FP32 partial with one FMA per group, instead of multiplying BF16-rounded `q * scale` weights; not
bitwise the old kernel and closer to the FP64 oracle (relative RMS 1.66e-3 against 2.36e-3 at T = 1024).
Static shared memory (48 KB, two CTAs an SM) fixes the shapes: A8 Q4/Q5 64 columns with two weight stages or 32
columns with four; A8 Q6 and A16 32 columns (a wide job is two tiles), A16 with two stages.

The launch walks the hidden rows in 1, 2 or 4 slabs (`sparse_moe_prefill_down_slabs`), each reduced by
`sparse_moe_prefill_reduce_slab_kernel` before the next; with more than one slab the FP32 sums live in the upper
half of the grouped buffer, because the routed activation the next slab reads shares its storage with
`routed_sum`. Same adds in the same order, so the slabs do not change the result.

Measured, RTX 4090, base `95668879`:

| | base | now |
|---|---|---|
| down + reduce in the model, A8, chunk 1024 (ncu, us a layer, same 12 layers) | 215 + 19 | 203 + 19 |
| DRAM read + write-back as a share of 940 GB/s, same kernels | 83 % | 89 % |
| stalls per issue slot, same: barrier / long scoreboard | 3.4 / 1.2 | 0.85 / 3.5 |
| down + reduce in the model, A16, chunk 1024 (one slab when profiled) | 251 + 19 | 233 + 19 |
| Op, q4+q5 A16, trace-like, cold, T = 47 / 129 / 300 / 768 / 1024 / 2048 / 4096 (us) | 414 / 582 / 675 / 819 / 894 / 1388 / 2608 | 402 / 568 / 658 / 810 / 865 / 1371 / 2506 |
| Op, q4+q5 A8, same T | 409 / 573 / 671 / 794 / 843 / 1211 / 2281 | 402 / 562 / 654 / 786 / 831 / 1158 / 2073 |
| Op, q4+q6 A16 / A8, T = 300 / 1024 / 4096 | 733 / 948 / 2620, 733 / 897 / 2302 | 688 / 931 / 2534, 694 / 879 / 2251 |
| Op, q4+q4 A16 / A8, T = 300 / 1024 / 4096 | 631 / 849 / 2561, 623 / 798 / 2196 | 615 / 834 / 2428, 610 / 792 / 2025 |
| prefill, A8 artifact, p10k chunk 1024 (median of 6 alternated, ms) | 834 | 822 |
| prefill, A8 artifact, edit_32k chunk 1024 (tok/s) | 12.6k | 12.6-12.7k |
| prefill, A8 artifact, p10k chunk 4096 (ms) | 749 | 734 |
| prefill, A16 artifact, p10k chunk 1024 (ms) | 957 (best 928) | 920 (best 915) |
| prefill, A16 artifact, edit_32k chunk 1024 (tok/s) | 11.2k | 11.3k |
| prefill, A16 artifact, p10k chunk 4096 (ms) | 870 (best 856) | 862 (best 848) |

Greedy text (16 tokens, md5): identical on both artifacts for edit_32k and for p10k at chunk 4096; p10k at
chunk 1024 on the A8 artifact differs because its last slice has 63 tokens, below the A8 threshold, and takes
the A16 route; p10k at chunk 1024 on the A16 artifact differs for the same reason (the A16 arithmetic above).
`ninfer_sparse_moe_test` passes (q4+q5, q4+q6, q4+q4, q8+q8, A16 and A8).

Where it stands: at chunk 1024 the A8 down moves 89 % of what DRAM sustains, most of the rest being the int8
tensor pipe (15 %); the A16 down is at 77 % with the FP32-accumulate tensor pipe at 25 %. At chunk 4096 ncu
replays each launch and does not keep the L2 contents the slabs rely on, so its per-launch times there are not
comparable (A8 4 x (115 + 53) us, A16 4 x (175 + 53) us with the reduce reading its slab back from DRAM); the Op
bench and the end-to-end runs above are the measure. What bounds the pair there is the grouped output: 134 MB
written and read once per layer beside 176 MB of weights. Tried and rejected: accumulating into the FP32 sums
from the down CTAs (atomics, and an order of adds that depends on scheduling), row-lane partitions that keep one
token's rows in one CTA (more L2 traffic than they save), eight or sixteen slabs (launch cost and one more pass
over the activation each), three A16 stages (over the 48 KB of static shared memory), the read-ahead for A16
from T = 1024 (272 against 262 us).

### Dense Q5/Q6 projections

The text layers' dense H=2048 projections (GDN Q/K/V/Z input parent `[12288, 2048]`, attention Q/gate/K/V
parent `[9216, 2048]`, GDN and attention outputs `[2048, 4096]`) can be stored `Q5_G64_FP16` or `Q6_G64_FP16`
instead of Q8. `tools/convert/qwen4_densequant.py:rco` (override) and `tools/convert/qwen4_dense_update.py
--variant rco` (rewrite of an existing artifact) use the GSQ-RCO allocation: Q6 for the GDN outputs of layers
0, 6, 9, 12, 24, 25 and 36 and the attention outputs of layers 15 and 19, Q5 for the other 191 projections
(80 stored objects). The shared expert, the hyper-connection mixers, the MTP layer and the embedding keep the
reference's formats.

Kernels and activation routes:

- One column (decode step): `qdense_decode_kernel`, one warp per output row, for Q5 and Q6, with the same
  epilogues as the Q8 route (GDN conv store, segmented attention store, fused hyper-connection inject). The
  fused inject is bitwise equal to the Linear plus `hyper_connection_inject` pair
  (`ninfer_qwen4_hyper_connection_test`).
- 2 to 6 columns (speculative verification): the existing Q5/Q6 split-K SIMT kernels.
- Prefill from 129 columns: Q5 and Q6 under `AllowA8` or `AllowA4` take the A8 G64 profile
  ([Op development](op-development.md) section 6.4) through `rowsplit_tall_a8`, which decodes the Q6 codes
  (four low bits plus two high-plane bits, `[-32, 31]`) exactly into int8 MMA operands as it does the Q5 ones.
  The Linear A8 route needs a workspace (the prepared envelope accounts for it). Narrower calls (T < 129)
  project one row segment at a time with the Q5/Q6 A16 tensor-core tiles.

Measured on the RTX 4090 against the `36b374c9` binary with `qwen4_35b_a3b_mtp1207_a8.ninfer`; the candidate
is the patched binary with `qwen4_35b_a3b_a8_rco.ninfer` (Q5 and Q6 `AllowA8`). `--greedy
--no-thinking --kv-dtype fp8`, alternated runs, median (10 runs for prefill and decode rows, 5 for MTP), 256
generated tokens for decode rows, 400 for MTP rows, 16 for prefill rows (max context 40960).

| Workload | Q8 (A8) | Q5/Q6 RCO | Change |
|---|---:|---:|---:|
| decode, chat (44-token prompt) | 273.5 tok/s | 297.4 tok/s | +8.7 % |
| decode after a 10K prompt | 253.3 tok/s | 271.6 tok/s | +7.2 % |
| MTP 3 + chain, chat long | 304.2 tok/s (2.43 tok/round) | 303.2 tok/s (2.24) | -0.3 % |
| MTP 3 + chain, 8K code edit | 640.5 tok/s (6.76 tok/round) | 641.9 tok/s (6.65) | +0.2 % |
| prefill 10K, chunk 1024 | 13.65K tok/s | 13.5K tok/s | -1.1 % (fast runs: 13.8K both) |
| prefill 10K, chunk 4096 | 15.05K tok/s | 15.5K tok/s | +3.0 % |
| prefill 32K edit, chunk 1024 | 14.2K tok/s | 14.8K tok/s | +4.2 % |
| prefill 32K edit, chunk 4096 | 15.75K tok/s | 16.6K tok/s | +5.4 % |

Prefill wall clock on this Windows/WDDM machine is multimodal per process, whatever the binary or artifact:
in 30 to 40 % of the runs the same binary on the same artifact is 10 to 30 % slower, and nsys shows every
kernel slower, the activation-streaming ones (hyper-connection mix/inject, grouped RMSNorm, GDN) up to 2x,
sometimes with idle gaps of up to 1 s inside the prefill (10K prompt, chunk 4096: 630 ms of kernel time in
the fast state, 840 ms in the slow one, for the base binary). Compare kernel time in the fast state, or many
alternated runs. In the fast state (nsys, chunk 4096) the dense projections take 120.0 ms on Q8 A8 against
92.2 ms on Q5/Q6 A8 and the whole prefill 630 against 600 ms; per launch at 4096 columns the Q5 A8 GEMM is
24 to 28 % faster than the Q8 A8 one (GDN input 0.64 against 0.85 ms, attention input 0.48 against 0.63 ms,
output 0.20 against 0.28 ms); the Q6 output projections took 0.53 ms a launch on the A16 route before they
had the A8 profile. At chunk 1024 the dense projections save about 30 ms of 750. Prompts shorter than 129
tokens still take the A16 route: the 44-token chat prompt prefills in about 50 ms against 45 ms with eager
module loading, and the first request of a process pays the lazy loading of the Q5/Q6 kernels (median 107
against 53 ms).

Quick perplexity (4096/2048, 261,217 tokens): 5.341478 -> 5.383442 (+0.79 %); Chinese 6.2257 -> 6.2637,
English long form 10.2081 -> 10.3917, English reference 6.7726 -> 6.8122, code 1.8746 -> 1.8774 (Q6
`A16Only` gave 5.381672). Greedy text departs from the Q8 artifact within the first words of most prompts and
stays coherent; the 8K code edit is identical. The MTP rows follow the acceptance of the changed text.
Weights on the GPU: 19.0 GiB against 19.5 GiB.

### MTP rounds with the dense projections (tensor-core small-T kernel, not integrated)

The dense artifact does not speed up MTP: chat 303.7 -> 303.8 tok/s, 8K code edit 641.6 -> 642.0 (same text),
because the one-column decode kernel serves only T = 1 and an MTP round (draft 3) verifies T = 2..4 columns
through the split-K SIMT kernels. Dense Q5/Q6 projections are about 1.6 ms of a ~7.4 ms round.

Measured on the 4090 (nsys with CUDA graph nodes, ncu with a cold L2): at T = 2..4 the SIMT kernels with a
plain store already read the weights at 92-100 % of a 16-byte streaming read of the same bytes (~870 GB/s,
86 % of peak), so one FMA stream per column is not the limit. The cost is the fused GDN conv epilogue
(`QDenseGdnConvStore`): its single epilogue thread issues the conv-state and conv-weight loads only after the
reduction, which sits at the end of every one of the 12,288 CTAs (Q5 T = 4: 24.9 us against 19.9 us for the
bare projection). The nsys mean of 32 us for that launch was inflated by ~120 start-up launches near 280 us;
the median is 24.0 us.

A kernel that fixes it (one m16 tensor-core tile per CTA, K split over 16 warps, exact bf16 decode of Q5 and
Q6 codes, the epilogue operands read while the weights stream) takes the GDN input projection from 24.0 to
20.8 us in a round (30 launches, ~95 us). End to end it does not pay: MTP round time -0.8 % on a chat prompt
and -0.1 % on the 8K edit, below the 2 % bar. The tok/s differences (+4.8 % chat, +1.8 % edit) come from the
changed greedy text and acceptance (three kernel variants gave 310-325 tok/s on the same chat prompt; the edit
text is identical and finished one round earlier). Plain decode and prefill did not move. The tensor-core
variants of the output projections and the attention input were even or slower in situ. The rest of an MTP
round is the routed-expert kernels (~37 % of kernel time) and the hyper-connection kernels (~12 %).

## Not yet qualified

DFlash/DFlash2 (rejected for this architecture), video input, multimodal QSA exactness beyond 2,051
visible tokens (the indexer uses sequence positions, see Vision), and quality of any recipe beyond
the perplexity and needle checks above: the README model table states what has been measured.
