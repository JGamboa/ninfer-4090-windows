# Muse Glimmer 1.5 (INT4) model family

Meta's Muse Glimmer 1.5 30B is a dense 52-layer text decoder (hidden 6656, 32 query heads, 2 KV
heads, head dim 128, MLP 19968, vocabulary 202048) with sandwich RMSNorms, 39 sliding-window
(2048) layers with RoPE and 13 global NoPE layers (every fourth layer), a sigmoid attention gate,
a final-logit soft cap and an output multiplier. The INT4 checkpoint is quantization-aware trained:
weights are `fractional_q4` (group 256, FP16 scale and offset) and every projection input is a
dynamic per-token symmetric INT8 activation.

This note is owned by two parties. The sections **Artifact layout** and **Bound parameters** are the
contract of the converter and loader (artifact side). The mathematics, execution and program
sections are owned by the model implementation and are added below them.

## 1. Artifact layout

### 1.1 Producing the artifact

```text
python3 -m tools.convert --model <Muse INT4 checkpoint dir> --recipe muse_glimmer_1_5_int4 \
    --name muse-glimmer-1.5-30b-int4-text --device cpu --out <out>.ninfer
```

`--model` is the Hugging Face export directory (`model-0000N-of-00004.safetensors`, the
`Muse-Glimmer-1.5-30B-INT4__{config,model.safetensors.index,chat_template}` files, `tokenizer*.json`,
`generation_config.json`). The converter ([`tools/convert/muse_glimmer.py`](../../tools/convert/muse_glimmer.py))
reads shards 1 to 3 (language model). Shard 4 (vision encoder, adapter, projection) is not read:
`--components text` is the only accepted value; vision will be a second component record and
`vision/...` parameters without changing any text parameter. Nothing is requantized: the
conversion is a byte copy of `weight_packed` plus the packing of scale and offset into one word, so
it needs no GPU (`--device cpu`; 14.4 GB written in about 40 s from a local SSD).

### 1.2 Components, config, resources

One component, `text`. Its `config` is the validated text config with the runtime identity
`architectures = ["MuseGlimmerForCausalLM"]`, `model_type = "muse_glimmer_text"` (resolved by
`src/models/registry.cpp`) and the fields: `hidden_size`, `intermediate_size`,
`num_hidden_layers`, `num_attention_heads`, `num_key_value_heads`, `head_dim`, `vocab_size`,
`max_position_embeddings`, `layer_types` (`sliding_attention` | `full_attention`),
`layer_rope_theta` (per layer; `0` marks a NoPE global layer), `sliding_window`, `rms_norm_eps`
(1e-5), `post_norm_eps` (1e-8), `qk_scale_factor` (3.87), `output_multiplier`,
`final_logit_softcapping`, `hidden_activation` (`silu`), `attention_bias` (false),
`tie_word_embeddings` (false), `bos/eos/pad_token_id`, and two informative records of the trained
recipe: `activation_quantization` (INT8, dynamic per token, symmetric, FP16 scale) and
`global_kv_cache` (fractional Q4, group 32 along head_dim, global layers only). Resources
(`resource/text/...`): `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja` (the
prefixed `Muse-Glimmer-1.5-30B-INT4__chat_template.jinja`) and `generation_config.json`.

### 1.3 Objects

| Object kind | Format / layout | Content |
|---|---|---|
| per layer, attention input parent | `fq4_g256_fp16` / `fq4_row_k256_v1`, `[8704, 6656]` | rows `[0,4096)` q, `[4096,4352)` k, `[4352,4608)` v, `[4608,8704)` attention gate |
| per layer, `o_proj` | same, `[6656, 4096]` | |
| per layer, MLP gate/up parent | same, `[39936, 6656]` | rows `[0,19968)` gate, `[19968,39936)` up |
| per layer, `down_proj` | same, `[6656, 19968]` | |
| `embed_tokens`, `lm_head` | same, `[202048, 6656]` each | separate parents (the model is untied) |
| every norm (4 per layer + final) | `bf16` / `contiguous_le_v1`, `[6656]` | source BF16 words unchanged |

Stored planes are specified in [`storage-layouts.md`](storage-layouts.md) section 5.2 and
[`muse-int4-linear.md`](muse-int4-linear.md): the code plane is the checkpoint's `weight_packed`
(uint8 `[N,K/2]`, low nibble = even column), the group plane is uint32 `[N,K/256]` =
`fp16(weight_scale) | fp16(weight_offset) << 16`, 256-byte aligned after the code plane, zero
padding between. The q_proj and k_proj rows stay in the checkpoint's Hugging Face half-split
(`rotate_half`) order. 210 fq4 parents (2 + 52 x 4) and 209 BF16 objects; the full artifact is
about 14.39 GB in one file (`--max-file-bytes` defaults to 32 GB).

The concatenation order and the parent grouping are a converter decision (fewer, larger GEMMs: the
Op only sees N). A model may use a sub-range of a parent as an independent Weight (every
projection starts on an even row, so each plane pointer is 16-byte aligned) or consume the whole
parent as one fused projection and split the output rows.

## 2. Bound parameters

All logical names are under `text/`. `L` is the layer index `0..51`. The loader declares them with
[`src/models/muse_glimmer/binding.h`](../../src/models/muse_glimmer/binding.h)
(`parse_dims(text_config)`, `bind_text(binder, dims)`), which checks the exact stored format of
each parameter, the shape, and that every projection Use allows A8. It returns
`artifact::ParameterReference`s; after the Binder's plan is materialized the model resolves each
with `artifact::bind_view(reference, materialized)` and `native_weight(view)` (an fq4 Weight:
`qtype = FQ4_G256_FP16`, `layout = Fq4RowK256`, `qdata` = code plane of the selected rows,
`scales` = group words of the selected rows, `scale_dtype = I32`).

| Logical parameter | Shape | Stored as | Use `input` (Use name) | Permission |
|---|---|---|---|---|
| `text/token_embedding` | `[202048, 6656]` | fq4 | none (gathered) | no Use |
| `text/output_head` | `[202048, 6656]` | fq4 | `text/final_hidden` | AllowA8 |
| `text/final_norm` | `[6656]` | BF16 | | |
| `text/layers/L/input_norm` | `[6656]` | BF16 | | |
| `text/layers/L/attention/query` | `[4096, 6656]` | fq4 (rows of the attention parent) | `text/layers/L/mixer_input` | AllowA8 |
| `text/layers/L/attention/key` | `[256, 6656]` | fq4 | `text/layers/L/mixer_input` | AllowA8 |
| `text/layers/L/attention/value` | `[256, 6656]` | fq4 | `text/layers/L/mixer_input` | AllowA8 |
| `text/layers/L/attention/gate` | `[4096, 6656]` | fq4 | `text/layers/L/mixer_input` | AllowA8 |
| `text/layers/L/attention/output` | `[6656, 4096]` | fq4 | `text/layers/L/attention/gated_output` | AllowA8 |
| `text/layers/L/post_attention_norm` | `[6656]` | BF16 | | |
| `text/layers/L/pre_feedforward_norm` | `[6656]` | BF16 | | |
| `text/layers/L/mlp/gate` | `[19968, 6656]` | fq4 (rows of the MLP parent) | `text/layers/L/ffn_input` | AllowA8 |
| `text/layers/L/mlp/up` | `[19968, 6656]` | fq4 | `text/layers/L/ffn_input` | AllowA8 |
| `text/layers/L/mlp/down` | `[6656, 19968]` | fq4 | `text/layers/L/mlp/product` | AllowA8 |
| `text/layers/L/post_feedforward_norm` | `[6656]` | BF16 | | |

Checkpoint names: `input_layernorm`, `post_attention_layernorm`, `pre_feedforward_layernorm`,
`post_feedforward_layernorm`, `self_attn.{q,k,v,gate,o}_proj`, `mlp.{gate,up,down}_proj`,
`model.language_model.{embed_tokens,norm}`, `lm_head`. `self_attn.gate_proj` is the attention
output gate (`sigmoid(gate) * attention_out` feeds `o_proj`); it is not an MLP weight. There are no
per-head norm weights: the query/key norm is weightless (`ops::rmsnorm_noweight`).

Rules:

* fq4 requires INT8 activations. `A16Only` is rejected by the converter
  ([`recipe.py`](../../tools/convert/recipe.py)), by `bind_text` and by `ops::linear`. The Uses are
  named after the *input value* (the INT8-quantized activation), so the model quantizes
  `mixer_input` once and applies `query`, `key`, `value` and `gate` to the shared
  `ops::Int8Activation` (`quantize_activation_int8` then `linear_fq4(act, fq4_weight(weight), out)`),
  and likewise `ffn_input` for gate/up. `ops::linear(x, weight, out, policy, workspace, stream)`
  accepts an fq4 Weight directly (it quantizes per call) for the single-consumer inputs
  (`gated_output`, `product`, `final_hidden`).
* The head input Use is `text/final_hidden`: the INT8 quantization applies to the final-norm
  output, before `output_multiplier` (see `qat_quantization_spec.json`).
* Norm Ops: `ops::rmsnorm(x, weight, eps, unit_offset, out)` covers the centered `(1 + w)` form
  (`unit_offset = true`) and the plain-weight form (final norm) for any eps (1e-5 and 1e-8 are both
  valid); `ops::rmsnorm_noweight(x, eps, out)` is the weightless `x * rsqrt(mean(x^2) + eps)`. Which
  norm uses which form and eps belongs to the model section.
* Embedding: `ops::embedding(ids, token_embedding_weight, out)` gathers and dequantizes fq4 rows to
  BF16 (`bf16((q + offset) * scale)` in FP32, exact against the checkpoint's expression).
* Qualification of the format/Op glue: `tests/ops/test_muse_artifact_ops.cpp`
  (`ninfer_muse_artifact_ops_test`), converter and codec: `tests/convert/test_muse_glimmer.py`,
  real-artifact byte contract against the source shards: `tests/artifact/test_muse_artifact.cpp`
  (`ninfer_muse_artifact_test <artifact> <checkpoint dir>`) and the opt-in pytest
  `test_real_artifact_matches_source_shards` (`MUSE_SOURCE`, `MUSE_ARTIFACT`).

## 3. Model mathematics and execution

Owned by the model implementation (to be added).

<!-- Sections owned by the "program" worktree: "Config and registry", "Program and state",
"Execution", "Logits". The "convert" worktree owns "Artifact layout" and "Bound parameters";
the parent merges the files. -->

## Model overview (program side)

Muse Glimmer is a dense, attention-only text model: 52 layers, hidden 6656, FFN 19968, vocab
202048, Hq 32 / Hkv 2 / D 128. 39 layers are sliding-window (window 2048, RoPE theta 5e5) and 13
(indices 3, 7, ..., 51) are global NoPE layers. There is no GDN, MoE, MTP or MRoPE. It runs inside
the existing `src/models/qwen3_5` package as `Architecture::MuseGlimmer`, exactly as Qwen4 was
added: the Program, paged KV, StateImage, checkpoint/replica and scheduling machinery are shared.
Mathematics of the attention block and the INT4 projections is specified by
[muse-attention.md](muse-attention.md) and [muse-int4-linear.md](muse-int4-linear.md).

## Config and registry

`resolve_architecture("MuseGlimmerForConditionalGeneration" | "MuseGlimmerForCausalLM",
"muse_glimmer" | "muse_glimmer_text")` returns `Architecture::MuseGlimmer` (the converter writes the
CausalLM/`muse_glimmer_text` pair for the text-only artifact). The artifact's `text` component config is the checkpoint's
`text_config` copied verbatim (`parse_text_config`, strict member set):

| key | meaning / validation |
|---|---|
| `hidden_size`, `intermediate_size` | multiples of 256 (fractional-Q4 group) |
| `num_attention_heads`, `num_key_value_heads`, `head_dim` | must be 32, 2, 128 (the Op geometry) |
| `layer_types` | `sliding_attention` or `full_attention`; at least one global layer |
| `layer_rope_theta` (optional) | when present must be `rope_theta` on sliding and 0 on global layers |
| `rope_parameters.rope_theta` (optional) | RoPE base of the sliding layers; when absent (the converter does not write it) the base is the positive value of `layer_rope_theta` on the sliding layers |
| `activation_quantization`, `global_kv_cache` | informative records of the trained recipe; accepted and ignored |
| `sliding_window` | 2048 for the real model |
| `rms_norm_eps` | input / pre-FFN / QK-norm eps (1e-5) |
| `post_norm_eps` | eps of the two post norms (1e-8) |
| `qk_scale_factor` | multiplies the normalized query only (3.87) |
| `output_multiplier`, `final_logit_softcapping` | logit transform (0.19611613513818404, 20) |
| `tie_word_embeddings` | must be false (embedding is a gather table, head is a projection) |
| `hidden_activation`, `attention_bias` | must be `silu`, false when present |

`TextConfig` gains `MixerKind::SlidingAttention`, `sliding_attention_layers`, and
`std::optional<MuseConfig> muse`. `compact_layer_indices[l]` is the ordinal of layer `l` within its
own kind: for a global layer the index of its paged-pool layer, for a sliding layer the index of its
ring layer. `rope_parameters` stays empty (Qwen's MRoPE description does not apply) and `gdn` is
empty. `parse_config` rejects MTP, DFlash, n-gram, the optimized proposal head and Vision options for
Muse; DFlash2 over the full output head is supported (section "DFlash2 drafter").

## Program and state

### Zero-GDN spike (assessment)

The risk R1 of the study (a Program that has never run with `linear_attention_layers == 0`) was
checked by reading and then by tests. Findings:

- `startup.cpp` already guards every `config.gdn` use with `config.gdn ? ... : 0`, so planning
  tolerates a missing GDN config.
- `plan_linear_attention_state_pool`, `LinearAttentionStatePool` and `plan_host_state_image`
  rejected `layers == 0`. They now accept it: a zero-layer pool owns no conv/recurrent planes but
  keeps `slot_count`, which is the slot space shared by the continuation hidden, DFlash-local, PLE
  and Muse ring components. `slot_view` returns an empty linear view. Qwen paths are unchanged
  (the non-zero branch is the old code).
- The GDN replay records (`plan_gdn_replay_records`) and the GDN workspace helpers are only
  planned for speculative backends or inside GDN layers, which Muse never selects.
- Not exercised here (needs the real Program wired to a Muse text context, see "What is not done"):
  `build_workspace_plan`, the graph profiles and the Program prefill/decode paths, which all call
  `execution::TextContext`, a Qwen-only class.

### Two KV kinds

| kind | layers | storage | owner |
|---|---|---|---|
| global | 13 | paged pool, 64-token pages, shared across lanes and prefix reuse | `DecoderState::text_kv` |
| sliding | 39 | BF16 ring `[128, R, 2]` per layer and per lane | `StateImageDevicePool::sliding()` |

**Global layers.** `KvCacheStorage` gains `MuseBFloat16` (K and V both BF16; the generic
`BFloat16` profile keeps V as FP16) and `Int4Group32` (`--kv-dtype int4`). Their plane schema is in
`paged_kv_storage_layout` for `head_dim == 128`: INT4 = per K or V vector 64 code bytes (`U8`) plus
8 FP16 scale/offset values, i.e. the order K codes, V codes, K meta, V meta that
`PagedKVCache::layer_view` already produces; `MuseKvCacheView` is built from the
`PagedKVBatchLayerView` of the layer (k_pages, v_pages, k_scale_pages, v_scale_pages, block
tables). `muse_global_kv_storage()` resolves the user's choice: `bf16` becomes `MuseBFloat16`,
`int4` stays, everything else is rejected in `validate_target_options`. The default for Muse
artifacts (the model was trained with INT4 global KV) is a launcher decision; the engine does not
distinguish "default bf16" from "explicit bf16".

**Block-sparse global attention (opt-in).** `EngineOptions::global_attention`
(`--global-attention sparse`) makes `muse_run_layers` call `muse_key_summary_update` and
`muse_sparse_attention` in the global layers instead of `muse_attention`; the default `exact`
leaves every route as it was. It is a training-free approximation of the model: selection rule,
kernels, measured quality and speed are in [muse-attention.md](muse-attention.md), section 9.
`DecoderStateSpec::global_attention` adds one FP16 key-summary plane per global layer to the Main
pool, after every other plane (`PagedKVCache::summary_pages`), so summaries share the pages,
frontier, replicas, prefix reuse and slot snapshots of the K/V they describe; a snapshot written
in one mode is rejected in the other by the plane-count check. `validate_target_options` rejects
`sparse` for non-Muse artifacts and out-of-range budgets.

Bytes per token across the 13 global layers: 13312 (BF16), 4160 (INT4); sparse global attention
adds 104, 208 or 416 (`summary_tokens` 64, 32, 16). Page-group bytes and the
capacity curve come from the layout planners, so `resolve_kv_capacity` needs no Muse-specific code
(tested through the real planners in `test_muse_config.cpp`).

**Sliding layers.** The ring is per-sequence continuation state, like Gated DeltaNet state, so it
is a new StateImage component (`SlidingRingStateSpec`, next to `dflash_local` and `ple`), backed
by `CyclicKVCache` (which now takes a V dtype; Muse uses BF16, the draft ring keeps FP16). Ring
slot = StateImage slot = the `rows` value passed to `muse_qk_prepare`/`muse_attention`.
Capacity `R = round_up(window + widest_call_columns - 1, 128)` (`muse_ring_capacity`); with the
Program's prefill chunk of 512 that is 2560 positions, 102 MB per slot (39 layers); at chunk 2048
it is 4096 and 164 MB.

### Checkpoints, replicas and prefix reuse of the ring (decision)

The simplest correct rule is the one hybrid Qwen models already follow, and the ring needs no new
machinery: a reusable frontier is a StateImage checkpoint, and the ring is part of the StateImage.
`zero_slot`, `copy_slot` (fork/restore), `copy_to_host`/`copy_from_host` (host spill and restore)
and `state_image_transfer_work` (cost accounting of transfers and pressure planning) include the
ring. Consequences:

- A checkpoint at frontier P holds the K/V of the last `R` positions of every sliding layer; a
  continuation from P reads only the last 2048 of them, so it is exact. The global pool pages are
  shared by page identity as before.
- Reuse is possible only at checkpoint frontiers, not at every page boundary (identical to what
  GDN models do). The cost of a checkpoint is ring bytes (102 MB at chunk 512) instead of GDN's
  ~50 MB; the pressure planner already prices StateImage slots through `TransferWork`.
- Speculative rollback needs no restore (muse-attention.md section 3.1): the ring capacity is
  `muse_ring_capacity(window, max(prefill chunk, draft_window + 1))`, so a rejected draft only
  overwrites positions older than the window and every round rewrites before it reads.
- Rejected alternative: rebuilding the ring from the global/paged history. The sliding layers'
  K/V are not stored anywhere else, so that would mean recomputing the last 2048 tokens through the
  sliding layers; it is a possible later optimization that would allow reuse at every frontier.

`persistent_layout()` (startup.cpp) builds the decoder state with the 13 global layers and
`muse_global_kv_storage(kv_storage)`, and the StateImage with `linear.layers = 0` and the sliding
spec; `validate_target_options` rejects host-resident KV and every speculative backend except
DFlash2 over the full head for Muse.

### Verified here

`ninfer_muse_state_test` (GPU): zero-layer pool, ring zero/copy/host round trip, transfer work.
`ninfer_muse_config_test` (host): config, registry, layout-planner page-group bytes, capacity on a
24 GB card. Measured through the real layout planners and `resolve_kv_capacity` (24564 MiB card,
14.4 GB weights, 1.5 GiB assumed context/workspace allowance, 1 lane + 1 checkpoint slot, chunk
512): BF16 global KV 716,800 tokens (8.9 GiB), INT4 global KV 2,293,760 tokens, i.e. both exceed
the 1M-token model limit region only for INT4; with 8 lanes + 4 checkpoint slots INT4 still holds
2.0M tokens. The rings cost 97.5 MiB per slot at chunk 512. The vision tower (1.65 GB) and the
DFlash2 drafter (1.75 GB) are not included.

## Execution

`execution/muse_text.{h,cpp}` composes the Ops; it depends on Core and Ops only so that it is
qualified without a Program or artifact. Per layer (`muse_layer`), hidden state `x` BF16
`[6656, C]`, `C = tokens * batch`, column `b * tokens + t` (the `[hidden, T, B]` order of the Ops):

1. `n = rmsnorm(x, input_norm, eps = 1e-5, unit_offset)`; one `quantize_activation_int8(n)` shared
   by the four projections.
2. `q, k, v, gate = linear_fq4_split(act, qkvg)`: one GEMM over the attention parent (rows `[q; k;
   v; gate]`) that delivers each row range into its own contiguous `[128, heads, T, B]` buffer,
   which is what `muse_qk_prepare`/`muse_attention` consume (no de-interleaving copy). The four
   unfused weights are also accepted. `MuseLayerWeights` is the only place that decides it.
3. `muse_qk_prepare` (weightless QK norm, q * 3.87, RoPE on sliding layers only, cache write), then
   `muse_attention` (window 2048 / global, gate fused in the epilogue).
4. `y = linear_fq4(attention_out, o)`, `rmsnorm(y, post_attention_norm, eps = 1e-8, unit_offset)`,
   `residual_add`.
5. `rmsnorm(x, pre_feedforward_norm, 1e-5)`, quantize, `gate_up` (fused weight with rows `[gate;
   up]`; the unfused pair is also accepted), `silu_mul` through strided views of the fused output,
   `down` projection, `rmsnorm(post_feedforward_norm, 1e-8)`, `residual_add`.

`muse_embed_norm`: weightless RMSNorm (eps 1e-5, no sqrt(d) scale) of the gathered embedding rows,
implemented with `rmsnorm` and an all-zero BF16 weight in `unit_offset` mode. The gather itself
(INT4 embedding table) is the convert agent's op and is not part of this file.

`muse_output_head`: final `rmsnorm` with the plain weight (no `1 + w`), `linear_fq4(lm_head)`,
then `logit_softcap` in place. `muse_layer_workspace_bytes` / `muse_head_workspace_bytes` size the
transient workspace for planning.

Qualification: `ninfer_muse_layers_test` runs a 4-layer, hidden-256 synthetic Muse (3 sliding + 1
global; real D/Hq/Hkv; window 48 on a 128-slot ring so the ring wraps; prefill chunks 64/80/80
then single-token decode; two ring lanes so a non-zero lane is used; shuffled global pages) with
random fractional-Q4 weights, against a test-owned FP64 evaluation of the model mathematics, for
the paged BF16 and paged INT4-G32 global profiles. The criterion is one-layer
rel-L2 <= 3e-2 under teacher forcing (each layer consumes the oracle's input; the head consumes the
oracle's final hidden). Measured worst one-layer rel-L2: sliding 1.3e-2..2.0e-2, global 1.0e-2
(BF16) / 1.3e-2 (INT4); the head with softcap is bit-exact against the oracle. The error floor is
the attention Op's accepted 8e-3 plus INT8 activation re-quantization flips; free-running 4 layers
of a random model amplify it to 12-15 % (a property of the random model, not a defect), hence
teacher forcing. A negative control (oracle window 47 instead of 48) fails at 3.5e-1.

## Program wiring and end-to-end qualification (RTX 4090)

Muse runs inside the shared Qwen3.5 Program (`TextContext`); there is no separate package.

- Loading: `bind_muse_text` (`load/text.cpp`) binds `text/token_embedding`, `text/output_head`
  (use `text/final_hidden`), `text/final_norm` and per layer the four norms, q/k/v/gate (use
  `mixer_input`), o (use `attention/gated_output`), mlp gate/up (use `ffn_input`) and down (use
  `mlp/product`), every projection as `FQ4_G256_FP16` (exact format). `Parameters` fills
  `TextParameters::muse_layers` (`MuseLayerWeights`); the fused `gate_up` and `qkvg` weights are prepared
  when their rows are adjacent in one parent object, otherwise the unfused weights run.
- Planning (`planning/startup.cpp`): the Muse workspace is the embedding gather matrix, the
  layer scratch (`muse_text_workspace_bytes`: max of the sliding and global layer need at the
  chunk width and the envelope's `max_visible_keys`) and the final hidden plus the head scratch.
- Execution (`execution/muse_context.cpp`): `muse_prefill` replicates one `prefill_impl` chunk
  (frontier split, token upload, positions, ring slot rows from the StateImage destination slot,
  global KV table row, final norm into the prefill hidden window, last-column head, sampling);
  `muse_decode_batch` is the ordinary decode round body that CUDA Graph profiles capture.
  Embedding is the table gather followed by the weightless RMSNorm (`muse_embed`); the head is
  `project(lm_head)` followed by `logit_softcap` (`muse_head`), also in CausalScoring
  (`program_impl.cpp`, so perplexity includes the cap).
- Rings: the ring of a slot is part of the StateImage. A request that forks from a checkpoint or
  a shared prefix gets `ProgramImpl::materialize_ring_fork`, a host-ordered `copy_slot` from the
  source slot to the destination slot before the first chunk (prefill, forced-token prefill and
  decode ingress), after which source = destination.
- Global KV planes are head-major (`PagedKVPlaneOrder::HeadMajor`, `[X, 64, N, H]`) because the
  Muse attention Ops address them that way (`decoder_state.cpp`).
- CLI: `--kv-dtype bf16|int4` (`int4` = `KvCacheStorage::Int4Group32`; `bf16` resolves to
  `MuseBFloat16`); also `ninfer-perplexity` and `ninfer_bench`. The default stays `bf16`; INT4
  is the trained profile (`global_kv_cache`) and costs 4160 B/token versus 13312 B/token.

### Qualification

`ninfer_muse_oracle_test <artifact> <oracle ref dir> [bf16|int4] [w|q]` (skips without
arguments) prefills the oracle's 24-token and 2300-token prompts through the public Engine and
compares, through the execution probe (`execution/muse_probe.h`), the embedding output, layer 0
and layer 3 outputs, the final-norm hidden and the last-position logits with the PyTorch
oracle in `E:\LLM\muse-oracle` (independent of NInfer). RTX 4090, artifact
`muse_glimmer_1_5_int4_text.ninfer`, relative RMS over the whole tensor:

| prompt | oracle mode | KV | embedding | L0 out | L3 out | final norm | logits (rel / abs RMS) | top-1 |
|---|---|---|---|---|---|---|---|---|
| 24 tok | q | int4 | 0 | 0.0174 | 0.0431 | 0.282 | 0.080 / 0.56 | 21456 = ref |
| 24 tok | q | bf16 | 0 | 0.0174 | 0.0445 | 0.275 | 0.118 / 0.83 | 21456 = ref |
| 24 tok | w | bf16 | 0 | 0.0468 | 0.0969 | 0.225 | 0.087 / 0.59 | 21456 = ref |
| 2300 tok | q | int4 | 0 | 0.0193 | 0.0580 | 0.401 | 0.054 / 0.53 | 21 = ref |
| 2300 tok | q | bf16 | 0 | 0.0193 | 0.0591 | 0.399 | 0.055 / 0.53 | 21 = ref |
| 2300 tok | w | bf16 | 0 | 0.0515 | 0.1279 | 0.314 | 0.051 / 0.52 | 21 = ref |

Reading: the embedding is exact. Layers 0 and 3 sit at 2-6 % of the `q` oracle and at 5-13 % of
the `w` oracle, i.e. the kernels replicate the INT8-activation fake-quant (the oracle README puts
the `q`-versus-`w` gap at 5 % (L0) and 10-13 % (L3)). The final-norm and logit differences are the
same size as the oracle's own `w`-versus-`q` difference (logit RMS 0.5 at 12 tokens, final norm
0.23-0.32), the chaotic amplification of INT8 rounding flips through 52 layers, so they are not a
discriminating criterion (the 24-token logits figure moved between 0.059 and 0.118 across kernel
revisions and KV dtypes while the layer 0 and 3 errors stayed within 0.0004); top-1 and the
oracle's top-1 inside our top-5 agree on both prompts.

Ring wrap and chunk invariance (`ninfer_muse_oracle_test <artifact> chunks:<text file>`): 6421
tokens (rings of 3072/2560/2304 slots wrap) prefilled with chunk 1024/512/256 give last-position
logits within rel RMS 0.065-0.080 of each other (bound 0.05 is too tight for this noise floor;
a wrong ring gives O(1)). Needle retrieval at 111,558 tokens (below) crosses the ring wrap
hundreds of times.

Generation (CLI `ninfer`, `--greedy`): `The capital of France is` is continued coherently; the
chat route splits reasoning (stderr) and content; `reasoning_effort` none/low/high render the
template's strength line; the server (`ninfer-serve`, `--max-concurrency 8`, INT4 KV) round-trips
a tool call (`get_weather`), reuses the prefix of turn 2 (`cached_tokens` 159 of 176 and 885 of
920), and runs 1/2/4/8 concurrent requests at 49/102/195/359 tok/s aggregate decode. Greedy
outputs of the same prompt solo and inside a batch of eight share a long common prefix and diverge
only at near-ties (batch versus single GEMM rounding). `ninfer-perplexity` (CausalScoring with
the soft cap) scores a 2291-token C++ file at PPL 1.82.

Long context: a 111,558-token prompt (3600 distinct records, question about record 500) answered
`3963` correctly with INT4 global KV (`--max-context 131072`), prefill 3.08k tok/s, decode 50.7
tok/s; planned device total 14.3 GiB (weights 13.4 GiB, sequence state 651.6 MiB, KV payload 520
MiB, workspace 236 MiB).

### Performance (RTX 4090 shared with ~5 GB of other software, no profilers)

| workload (`ninfer_bench`, INT4 KV unless noted) | result |
|---|---|
| decode B=1, context ~0 | 52.3 tok/s (BF16 KV 52.0) |
| decode B=1 after 65,000-token prompt | 51.2 tok/s |
| decode aggregate B=2 / 4 / 8 (server) | 102 / 195 / 359 tok/s |
| prefill 512 / 2048 / 8192 tokens (chunk 1024) | 4.9k / 5.1k / 4.7k tok/s |
| prefill 32,768 / 65,000 tokens | 4.2k / 3.6k tok/s |
| prefill 4096 tokens, chunk 512 / 2048 | 4.6k / 5.1k tok/s (workspace 134 / 440 MiB) |

The B=1 decode ceiling from weight bytes (13.4 GiB at 1008 GB/s) is about 63-75 tok/s; the
measured 52.3 tok/s is 83 % of the 63 tok/s figure. Prefill is bound by the INT8 fq4 GEMMs.
With the elementwise fusions and the fused q/k/v/gate projection the same run decodes at 59.8
tok/s. A kernel trace of a decode round shows no idle time between the kernels of a layer, so
PDL has nothing to recover.

### Not verified (program)

- BF16 or INT4 global KV beyond 111,558 tokens; 1M-token capacity is planned (see above) but was
  not run.
- Checkpoint/ring fork under memory pressure (host spill and restore of ring-carrying slots) was
  exercised only through the unit test of the StateImage and the server prefix reuse above.
- The Muse chat route through the Anthropic endpoint.

## Logits

`logits = cap * tanh(multiplier * head_output / cap)`, `cap = 20`, `multiplier = 0.19611613513818404`.

Decision: one in-place elementwise Op, `ops::logit_softcap` (BF16 `[V, columns]`), applied inside
`muse_output_head` directly after the head projection, before any consumer. Everything downstream
(`argmax`, `sample`, `linear_topk`-free top-k/top-p, `target_logprobs`, CausalScoring) therefore
reads the final logits and needs no change or flag. The reference model rounds to BF16 after the
multiplier, after the division and after the tanh; the Op rounds once, FP32 inside (a few BF16 ulps
of difference at most).

Why not skip it for greedy: the transform is strictly increasing, so argmax over raw logits equals
argmax over softcapped ones except where the BF16 rounding of the capped value creates a tie;
the reference breaks such ties (in BF16) the same way as an argmax over capped values, and requests
asking for logprobs need the capped values anyway. The pass costs one read and write of
`202048 * 2` B per column (about 2 us per decode step at 1 TB/s), negligible against the head
projection (`202048 x 6656` at INT4 is ~670 MB of weights). A fused epilogue in the head GEMM or in
the argmax/top-k kernels is possible later, but would put Muse constants into those Ops.

This document is the maintainer reference for Meta's Muse Glimmer 1.5 30B. The converter,
artifact and Program sections are owned by their own authors; this worktree contributes the
Frontend section only.

## Frontend

The Muse frontend is text only. It reuses the shared frontend machinery in
`src/models/qwen3_5/frontend/` (tokenizer, Jinja renderer, prompt-cache boundaries, stop
policy) and replaces the pieces that are Qwen-specific. Family selection is one switch:
`Architecture::MuseGlimmer` maps to `ChatTemplateFamily::Muse` in `frontend.cpp`.

### Tokenizer

`tokenizer.json` of Muse differs from Qwen's in three ways, all handled by `Tokenizer`:

- The pre-tokenizer `Split` regex is o200k style (`SplitKind::O200k`). It is a hand-written
  splitter, not a regex engine, like the Qwen one: alternatives `P?[Lu Lt Lm Lo M]*[Ll Lm Lo M]+`
  with an optional case-insensitive contraction, the mirrored upper-case form, `\p{N}{1,3}`,
  punctuation runs absorbing trailing newlines and slashes, and the three whitespace
  alternatives. Letter and number classes come from `text::general_category` (utf8proc).
- The post-processor is `TemplateProcessing` (prepends `<|begin_of_text|>`, id 200000).
  `EncodeOptions::add_special_tokens` applies it. Chat encoding does not, because the chat
  template emits the BOS itself.
- `tokenizer_config.json` has no `added_tokens_decoder`; the added tokens come from
  `tokenizer.json` alone. Stop tokens come from `generation_config.json`: 200001
  (`<|end_of_text|>`) and 200008 (`<|eot|>`). `<|eom|>` (200007) is not a stop token.

Unicode drift: the reference library (HF `tokenizers` 0.22) carries Unicode tables older than
utf8proc's. 4699 code points assigned in Unicode 15.1 to 17 are therefore classified as "Other"
(`kReferenceUnassigned` in `tokenizer.cpp`) so that splitting matches the reference exactly.
When the reference library's tables advance, regenerate that table; the exhaustive comparison
below detects the drift.

Evidence: `tests/fixtures/muse/tokenizer_goldens.json` (280 strings, ids from HF `tokenizers`,
every 9th with post-processed ids) is checked by `ninfer_muse_tokenizer_test`. An exhaustive
ad hoc run compared 1,563,648 strings (every code point below U+40000 plus U+E0000..U+E01FF in
six contexts) against HF with zero differences; it is not committed. The Qwen path is
unchanged: a 280-string comparison on the Qwen tokenizer shows zero differences and the Qwen
frontend test passes.

### Chat template

The checkpoint's `chat_template.jinja` renders through the existing Jinja engine
(`third_party/llama-jinja`). Constructs added to the fork, each with a unit test in
`tests/text/test_jinja.cpp`:

- `unique(case_sensitive=, attribute=)` (strings compare case-insensitively by default; the
  `attribute` form is rejected as unsupported).
- the `sameas` test, and unparenthesized single-argument tests (`x is sameas false`).

`tests/fixtures/muse/template_goldens.json` holds 68 conversations rendered by real HF `jinja2`
(`tools/frontend_goldens/generate_template_goldens.py`; sandboxed environment with
`trim_blocks`, `lstrip_blocks`, `loopcontrols`, `json.dumps` for `tojson`). 64 are renders that
are compared byte for byte, 4 are error cases (`reasoning_effort` outside the set, non-mapping
tool arguments, a tool message without a name). `ninfer_muse_chat_template_test` compares the
raw Jinja engine on every case and the frontend renderer on the 34 cases that are expressible
through the public `PromptInput`.

`tojson` limitation: integers outside int64 are rejected by the engine ("Template integer
exceeds int64"). Tool arguments and schemas that carry such integers cannot be rendered.

#### Reasoning effort

The template accepts exactly `low`, `medium`, `high`, `xhigh` (default `xhigh`) and renders
them as `Reasoning strength: 8 | 32 | 256 | 512.` unless the system text already contains the
phrase. It has no thinking switch. The engine's `ReasoningEffort` and `enable_thinking` map as:

| Engine input | Rendered effort |
|---|---|
| unset, `enable_thinking=true` | template default (`xhigh`) |
| `low`, `medium`, `high`, `xhigh` | itself |
| `minimal` | `low` |
| `max` | `xhigh` |
| `none`, `enable_thinking=false` | `low` |

Muse always produces a reasoning message first, so a disabled thinking request means the
shallowest trained strength, not no reasoning. Conflicting explicit flags are rejected as for
Qwen. `preserve_thinking` and `add_vision_id` have no meaning in this template and are dropped.

### Prompt layout

`inspect_muse_prompt_layout` (`muse_prompt_layout.cpp`) reads
`<|start|>role[ to=X]<|message|> ... <|eot|>|<|eom|>`. One input assistant message renders as
several blocks (reasoning, commentary, one per tool call, answer); consecutive assistant blocks
up to the one that ends with `<|eot|>` form one logical message. Execution boundaries are empty
and `starts_in_reasoning` is always false: the model chooses its first message. Media
placeholders are `<|patch|>` (image) and `<|video|>` in non-literal bytes; they are matched in
input order against the attached media. Unlike Qwen, no suffix follows the placeholder and every
tool message has its own block.

### Output semantics

`MuseOutputBackend` (`muse_output_session.cpp`) is a token-driven state machine behind
`OutputSession`; text is never scanned for structure. The first `<|start|>assistant` belongs to
the prompt, so generation starts inside a header. After `<|message|>` the recipient selects the
channel:

| Recipient | Public channel |
|---|---|
| `self` | Reasoning |
| `user`, `commentary`, none | Content |
| any other, with a tool contract | held; parsed as a tool call at message end |
| any other, without a tool contract | Content |

Rules:

- `<|eom|>` and `<|eot|>` end a message; `<|start|>` also ends an open one. `<|eot|>` and
  `<|end_of_text|>` are stop tokens (`StopToken`); structural tokens are never published.
- Commentary is published as Content. The public API has two channels and commentary is
  user-visible by the template's own definition. It re-renders as commentary when tool calls
  accompany it (the template's choice), so a round trip through a client that stores it as
  content is stable. HF's `response_template` does not map commentary at all.
- Two messages of one channel are separated by `"\n\n"`; nothing is stripped.
- Messages are published in generation order and the model may address itself again after a
  user-visible message, so Reasoning deltas can follow Content deltas. The protocol adapters carry
  that order (see [HTTP serving](../serving.md)); `GenerationResult` keeps one text per channel.
- A tool body that does not parse (malformed, duplicate parameter, trailing text, undeclared
  tool) is restored verbatim as Content, with the fallback reason in the diagnostics, as for
  Qwen. A body cut off by a limit or stop string is not executed.
- Raw mode publishes every byte of every token, specials included, to Content.
- `PublishedOutput` holds 16 deltas per commit (Qwen needs two) because one round can cross
  several messages.
- The thinking-budget stop is described below.

#### Tool-call syntax

`<atem:function_calls>` wrapper (optional), one or more `<atem:invoke name="NAME">`, each with
`<atem:parameter name="K">VALUE</atem:parameter>` elements. Differences from the Qwen parser:

- Values are verbatim: spaces and newlines are kept, only attribute names are entity decoded
  (`&amp; &quot; &#39; &lt; &gt;`). There is no framing-newline stripping.
- A parameter whose declared type admits `string` is a JSON string. Otherwise a valid JSON value
  is kept as JSON, anything else is a string (schema mismatch counted). Undeclared parameters of
  a declared tool use the JSON-else-string rule and count as mismatches.
- Names may contain `.`: a function in a `namespace` tool is `namespace.function`, in the
  declaration and in the call. The contract builder expands namespace tools accordingly.
- Parallel calls are separate messages (as the template renders them) or several invokes in one
  message; both give an ordered call list.
- Calls are exposed with `take_tool_calls()` once the session is terminal.

Tests: `ninfer_muse_output_session_test` replays synthetic token streams at round sizes 1, 2,
3, 7 and all-at-once and requires identical output (reasoning, content, calls, diagnostics),
covering reasoning plus answer, commentary, single/parallel/multi-invoke calls, namespaced
names, typed and verbatim values, every fallback reason, limits inside a tool body, stop
strings, UTF-8, implicit message ends, raw mode and the budget. `ninfer_muse_frontend_test`
goes through `Frontend` (prompt tokens against the encoded reference render, effort policy,
media rejection, a tool call, the budget).

#### Thinking budget

The budget counts model tokens from the first generated token until a reasoning message ends or a
non-reasoning message begins. At exhaustion inside a reasoning body the frontend injects
`<|eom|><|start|>assistant to=user<|message|>` (tokenized from the header text; verified to
decode exactly). If the budget runs out inside a header, the cap drops to one token per round
until the body is reached, so a header is never cut. `validate_generation_capacity` requires
room for the control suffix, one answer token and an eight-token header allowance.

### Wiring

- `Architecture::MuseGlimmer`, resolved from architecture
  `MuseGlimmerForConditionalGeneration` or `MuseGlimmerForCausalLM` and model type `muse_glimmer`
  or `muse_glimmer_text` (`src/models/registry.{h,cpp}`).
- `make_frontend` forces `vision_enabled = false` for Muse. Media input is rejected until
  placeholder expansion exists.
- Sampling defaults (`generation_config.json`): temperature 1.0, top_p 0.95, top_k 64, no
  penalties, identical for both sampling modes. The sampler's candidate domain is exactly top-20
  (`runtime/contract/sampling.cpp`), so the model default top_k 64 is resolved to 20 (with top_p
  0.95 the mass beyond the 20 best candidates is negligible).
- `tokenizer_config.json` validation for Muse requires pad token `<|finetune_right_pad|>`.
- The session-snapshot ledger validates token ids against `resources().public_token_count`
  (Muse: 202048); the former Qwen constant `kTokenDomain` no longer exists.

### Not verified (frontend)

- Behaviour of the real model under a forced reasoning close (the control suffix is derived from
  the template and the format, not observed).
- Commentary mapping against any Meta runtime; only the checkpoint's template and HF
  `response_template` were consulted.
- Media placeholder expansion (`<|patch|>` count per image) and the `<|image_start|>` family;
  the layout inspector already locates the placeholders.
- `tojson` of integers beyond int64, and Unicode versions newer than the reference tables.

## DFlash2 drafter

The Muse Glimmer 1.5 30B assistant (`Muse-Glimmer-1.5-30B-INT4-assistant`) is a DFlash2 drafter in
the sense of [DFlash](dflash.md): five non-causal sliding-window layers over the target's tapped
features, a block of one anchor plus K mask tokens (K <= 15, W = K + 1 <= 16), dynamic grouped
convolutions and the top-16 conditional candidate selector. Implementation:
`src/models/muse_glimmer/dflash2/` (`config.*` binder, `drafter.*` execution), Ops in
[`dflash2_dense.h`](../../include/ninfer/ops/dflash2_dense.h) plus the existing generic Ops.

### Inventory and weight format

| Item | Value |
|---|---|
| Hidden / FFN / layers | 6656 / 19968 / 5 (all sliding window 2048) |
| Heads / KV heads / head dim | 32 / 8 / 128 |
| Norm eps / RoPE theta | `1e-5` / `5e5` |
| Target taps (zero-based blocks of 52) | 1, 13, 25, 37, 49 (`fc` input 33280 = 5 x 6656) |
| Mask token / vocabulary | 201818 / 202048 |
| Dynamic convolution | kernel 2, group 16 (G = 416), projection rows 4G = 1664 |
| Selector | rank 256, top-16, predecessor and successor codebooks `[202048,256]` |
| Logical parameters | 91: 46 fq4 (36 matrices + 10 shared `context_key/value` aliases), 45 BF16 |
| Stored size | 1.75 GB (fq4 planes 1.318 GB, BF16 0.4325 GB); largest: `fc` 110.8 MB, codebooks 103.4 MB each |

Decision: keep the checkpoint's fractional-Q4 (`fq4_g256_fp16`) representation and reuse
`ops::linear_fq4`; do not requantize to Q8. Q8 would be about 3.1 GB (+1.35 GB resident) and about
1.7x the bytes read per proposal (the drafter is memory-bound: roughly 2 ms vs 3.4 ms per block of
16 at about 1 TB/s). The cost is that `linear_fq4` consumes dynamic per-token INT8 activations,
whereas the drafter was trained W4A16; the INT8 activation is an approximation of the trained
numerics. End to end the acceptance is good (code-edit prompts accept 99.8-100% of drafts at
K=15, see "Program wiring and measurements"), so no W4A16 kernel was built; the 33280-wide `fc`
input (tapped residual streams may have outlier channels) is the place to look first if a future
checkpoint accepts poorly. This was not isolated with a BF16-activation `fc` experiment. The BF16 tensors (norms, convolution bases and projections,
selector projection, codebooks) are stored as is. Routing a BF16 `[1664,6656]` / `[256,6656]`
projection uses `ops::linear_bf16_dense` (any K, N multiples of 16), because `ops::linear` BF16
registers fixed shapes only.

### Artifact placement

The drafter is the component `dflash2` (`"target": "text"`) of the same `.ninfer`, as for Qwen,
selected with `--components text,dflash2 --source dflash2=<assistant dir>`: the Engine loads exactly
one artifact, shared parameters (`embed_tokens`, `output_head`) are referenced through the target,
and `text/output_head` gains the Use `dflash2/final_hidden`. The `context_key/value` parameters
share bytes with `key/value` (`recipe.share`). Component config: `dflash_config` (geometry above)
plus `embedding_norm` (false) and `embedding_norm_eps`. Byte contract:
`tests/convert/test_muse_dflash2.py` (synthetic checkpoint; the real assistant header was checked
against the inventory above; no full real conversion was run).

### Semantics

* **Embedding of the mask block.** The target's `embed_tokens` applies a weightless RMSNorm on top
  of the gathered row; the HF reference comments that this norm is not merged into the matrix
  because the DFlash implementation embeds without it. The drafter therefore gathers the **raw**
  fq4 embedding row. This is inferred from that comment only; it is the switch
  `dflash_config.embedding_norm` (true applies `rmsnorm_noweight` with `embedding_norm_eps`).
  Verify against real acceptance before relying on it.
* **Proposal logits.** Raw target-head logits of the drafter's final-norm hidden state: no
  `output_multiplier` (0.196) and no soft cap (`packed_quant_config`: multiplier 1.0, no softcap).
  Both are monotone, so ranking and top-16 are unchanged; the stored `proposal_q` are
  unnormalized scores of those raw logits. The head is the target's fq4 `output_head`
  (`linear_fq4` on the INT8-quantized final-norm output, columns of the mask positions only), then
  `topk16_logits` (stable, lower id wins ties) and `candidate_selector_path` (accepts codebooks of
  248320 or 202048 rows).
* Context path: `fc` over the concatenated taps, `context_norm`, K/V projections with the same
  weights as the block (separate Uses only), key RMSNorm, RoPE, append to the cyclic ring.

### Interface the target must provide

1. **Taps.** After blocks 1, 13, 25, 37, 49 (zero-based) capture the residual-stream output, i.e.
   after both the mixer residual add and the FFN residual add (post-`post_feedforward_layernorm`
   add), BF16, concatenated in tap order into `[33280, W, B]` per append, for every committed row
   (prefill chunks and accepted verify rows). `append_context(config, weights, ContextAppend{features,
   positions, counts, lanes, ...}, rings, work)` writes them to the rings.
2. **Rings.** Five layers x 2048 slots x 8 KV heads x 128; K BF16, V FP16, slot = position mod 2048,
   one lane per request: 40 MiB per request image (5 x 2048 x 8 x 128 x 4 B). Lanes equal the
   startup concurrency. Lane contents are positions `[frontier-2048, frontier)`; a context append
   wider than 2048 requires B = 1 and a full commit (`full_window_count`).
3. **Shared weights.** `TargetOperands{token_embedding, output_head, public_token_count}`: the
   target's fq4 `embed_tokens` and `output_head` weights (the head Use `dflash2/final_hidden` must
   allow A8).
4. **Per round.** `Proposal{anchors, frontiers, valid_columns, lanes, sampling, envelope, drafts,
   candidate_ids, proposal_q}`: anchor is the last committed token, frontier its position + 1.
   `propose_workspace_bytes` sizes the arena (the workspace is reused per layer, so it does not
   grow with layer count; measured 26.0 MiB at K=15, B=4).
5. Positions are absolute; RoPE theta 5e5 is applied by the drafter (the target's own RoPE form is
   independent).

### Verification and limits

* `ninfer_dflash2_dense_test`: independent FP32/FP64 oracles for the new Ops at Muse shapes.
* `ninfer_muse_dflash2_drafter_test`: synthetic weights at real dimensions (2 layers, vocab 202048)
  against a host FP64 reference with BF16 stage rounding, A8 quantization and FP16 cached V:
  context append (ring K/V, wrap, oversized-width differential), full propose at K=3 B=2,
  K=15 B=1 and K=15 B=4 (per-half-layer residual, mask hidden, top-16 candidates, greedy selector
  path). The reference is teacher-forced per half-layer, because INT8 activation quantization
  amplifies BF16 rounding noise across branches. Measured rel-L2 per stage 0.1-0.4%.
  Indicative time of the 2-layer fixture on a shared 4090: 1.8-2.5 ms per proposal without CUDA
  Graph (5 layers not measured).
* The Qwen drafter code and Ops are unchanged except the selector wrapper's codebook-height check
  and the sparse speculative-accept wrapper, which now takes any token domain in `[16, logit rows]`
  (it was fixed to Qwen's 248077; `test_speculative_round.cpp` runs the whole sparse suite for
  Qwen rows 248320/domain 248077 and Muse rows 202048/domain 201000).

### Program wiring and measurements

Wiring (the Qwen masked-draft machinery is reused, nothing is forked):

- Config: `parse_config` builds the `DraftConfig` of a Muse target with
  `muse_glimmer::dflash2::parse_config`; `DraftConfig::muse` carries the validated drafter config
  and the generic fields (window, taps, layer count) feed the existing planners.
- Binding: `bind_draft` passes `QType::FQ4_G256_FP16` for the drafter matrices;
  `bind_muse_text` adds the Use `dflash2/final_hidden` to `text/output_head`.
- Parameters: `Parameters::muse_draft` holds the drafter `Weights` and the target's embedding and
  output head (`TargetOperands`); `Parameters::draft` stays empty for Muse.
- State: the drafter rings are the StateImage `dflash_local` component (5 x 2048 x 8 x 128, K BF16,
  V FP16, 40 MiB per slot), so checkpoint, prefix reuse, fork and host spill carry them exactly as
  for Qwen. The target sliding ring capacity is `muse_ring_capacity(window, max(chunk, K+1))`
  (rounded to 128). There is no ReplaySSM record or fold (zero GDN layers).
- Taps: `DFlashFeatureSink` captures the residual stream after layers 1, 13, 25, 37, 49 in
  `muse_run_layers`, in prefill chunks (`muse_prefill`) and in verify rounds (`muse_verify_batch`).
- Verify: `TextContext::muse_verify_batch` runs the K+1 columns of every row through the Muse
  layers, applies the soft-capped head and takes the per-column argmax; the dead tail of a row
  (positions repeat the last live position) is masked with `muse_qk_prepare` `valid_columns`.
  A pending ring fork is materialized before the round (`materialize_ring_fork`), then the
  accepted prefix is committed by the generic transaction; a rejected draft needs no ring restore.
- Proposal logits are the raw target-head logits (no multiplier or soft cap), as specified above;
  verification and acceptance use the soft-capped logits.

Measured (RTX 4090, Windows, CUDA 13.4, `muse_glimmer_1_5_int4_dflash2.ninfer`, INT4 KV, greedy,
512 new tokens, decode tok/s and mean tokens per round; baseline 53 tok/s at B=1):

| Prompt (reasoning default) | K=3 | K=7 | K=15 |
|---|---|---|---|
| chat (explanation, 173 tokens) | 111 / 2.43 | 139 / 3.06 | 148 / 3.36 |
| code edit (2017-token source file, copy-heavy) | 180 / 3.99 | 348 / 7.98 | 651 / 15.94 |
| long context (6970-token document summary) | 125 / 2.79 | 156 / 3.60 | 129 / 3.13 |

| Prompt (`--reasoning-effort low`) | K=3 | K=7 | K=15 |
|---|---|---|---|
| chat | 124 / 2.70 | 133 / 2.95 | 148 / 3.38 |
| code edit | 155 / 3.45 | 242 / 5.55 | 371 / 8.81 |
| long context | 119 / 2.66 | 137 / 3.19 | 145 / 3.48 |

Four lanes through `ninfer-serve` (`--max-concurrency 4`, INT4 KV, `--max-context 32768`,
`--kv-capacity 49152`, `--device-state-slots 0`, four simultaneous 512-token requests, three
repetitions on a 4090 that also holds about 5 GB of other software). Aggregate end-to-end tok/s,
mean of three runs with min-max, accepted tokens per round, mean time to first token:

| workload (4 requests) | no spec | K=3 | K=7 | K=15 |
|---|---|---|---|---|
| code edit (four different files) | 175 (174-176) | 355 (341-381), 3.4 tok/round | 425 (382-501), 5.5 | 417 (360-494), 7.3 |
| chat, default reasoning | 198 (198-198) | 369 (332-402), 2.5 | 397 (359-434), 3.0 | 319 (314-322), 3.2 |
| mixed (2 code + 2 chat) | 185 (185-185) | 351 (342-361), 3.1 | 413 (392-427), 4.7 | 374 (352-391), 5.7 |
| long context (4 x ~8k prompt tokens) | 120 (119-121) | 162 (158-165), 2.5 | 167 (162-169), 2.8 | 149 (147-153), 3.0 |

Time to first token (mean over the four requests): 0.3 s chat, 0.6-1.1 s code edit and mixed,
4.2-4.4 s for four 8k-token prompts, the same for every K. The implied round time of a four-lane
round (tokens per round divided by the per-request decode rate) is 19-20 ms without speculation,
24 / 25 / 33 ms at K=3 / 7 / 15 on chat, 27 / 30 / 33 ms on code edit: K=15 verifies 64 columns per
round and pays about 1.3x the round time of K=7, which only the copy-heavy lanes win back. K=7 is the
best default for four lanes (best or within noise of the best on every workload, 1.3x-2.3x the
no-speculation aggregate); K=15 is only ahead per request on copy-heavy output. VRAM: planning four
lanes with the dflash2 artifact (weights 15.0 GiB) needs a runtime reservation of 2.64 GiB at
`--max-context 32768` (K=15 2837 MB, K=7 2822 MB; the CUDA Graph allowance is 1.5 GiB of it), which
fits next to 5 GB of other software only with `--device-state-slots 0` and an explicit
`--kv-capacity` (49152 tokens, 200 MiB of INT4 KV); with the default four extra checkpoint slots,
or `--device-state-slots 1`, or `--max-context` 40960 and above (3.24 GB), startup fails with
"runtime reservation ... bytes available". On an otherwise idle 24 GB card there is ample room for
`--max-context 65536` (3.31 GB at K=15) with four lanes.

The tables above predate the wide-decode work of 2026-12-20 (32-token fq4 GEMM tiles for 33..255
columns, one GEMM for q/k/v/gate, one attention CTA per SM for verify blocks, vectorized drafter
top-16, the 6656-wide RMSNorm route) and were not re-measured. Measured for that work on an idle
4090 through `ninfer-serve` (`--max-context 16384`, INT4 KV, `--device-state-slots 0`, eight
different chat and code-writing prompts, 768 new tokens each, medians; before = the same tree
without those five changes):

| lanes x K (verify columns) | round time before -> after | aggregate decode tok/s before -> after |
|---|---|---|
| 4 x K=7 (32) | 22.6 -> 21.4 ms | 432 -> 464 |
| 3 x K=15 (48) | 28.2 -> 23.7 ms | 358 -> 468 |
| 4 x K=15 (64) | 30.3 -> 23.9 ms | 390 -> 447 |
| 8 x K=7 (64) | 30.3 -> 24.1 ms | 669 -> 772 |

Round time is tokens per round divided by the per-request decode rate and does not depend on the
generated text; the aggregate does (the changes reorder FP32 sums, so greedy outputs diverge at
near ties and the accepted length of a given prompt moves by up to 20 % in either direction; on
the fixed token sequences of `ninfer_muse_spec_equivalence_test` the accepted length and the
verify-versus-reference logit error are unchanged). A 64-column round now costs 1.12x a 32-column
one instead of 1.34x, so K=15 no longer pays 1.3x the round time of K=7 with four lanes. One lane
(`ninfer`, 3.9k- and 15k-token prompts, 256 new tokens, round time): K=7 21.2 -> 20.5 ms and
21.8 -> 20.4 ms, K=15 22.1 -> 20.9 ms and 22.7 -> 21.4 ms; plain decode 58.7 -> 59.7 tok/s. A
DFlash2 round at K=7 is now 15.0 ms of target fq4 weight stream (at 915 GB/s), 2.5 ms of drafter
weight stream (its second `lm_head` pass is 0.73 ms of it), about 1.1 ms of fused norm / quantize
/ SwiGLU kernels, 0.9 ms of attention and 0.3 ms of everything else.

Draft width by recent acceptance (`--draft-tokens 15 --draft-tokens-min 7`; policy in
[dflash.md](dflash.md#two-round-widths)). A round is mostly one pass over the weights, so its time
hardly depends on K: 19.5 / 20.0 ms at K=7 / 15 with one lane, 20.1 / 21.0 ms with two, 21.0 / 23.9 ms
with four. K=3 saves 0.9 % of a K=7 round with one lane and 2.4 % with four, but loses 3-7 % of the
tokens per round on seven of the eight prose prompts below and 31 % on the other, so a shorter draft
does not pay even on prose; what pays is a longer one where drafts are accepted. Measured 2026-12-22 (RTX 4090, `ninfer-serve`,
`--max-context 32768 --max-concurrency 4`, INT4 KV, greedy, 768 new tokens per request, 8 code,
8 prose and 8 reasoning prompts; "mixed" interleaves the 24), aggregate decode tok/s of the rounds
with every lane busy:

| lanes, text | K=7 | K=15 | 7 or 15 by acceptance | rounds at 15 |
|---|---|---|---|---|
| 1, code | 264 | 326 | 333 (+26 %) | 84 % |
| 1, prose | 101 | 100 | 102 (+0.5 %) | 10 % |
| 1, reasoning | 201 | 225 | 222 (+10 %) | 76 % |
| 2, mixed | 305 | 322 | 328 (+7 %) | 55 % |
| 2, code | 486 | 589 | 576 (+19 %) | 88 % |
| 2, prose | 196 | 185 | 195 (0 %) | 10 % |
| 2, reasoning | 398 | 420 | 413 (+4 %) | 82 % |
| 4, mixed | 587 (583-589) | 562 (555-574) | 584 (570-594) (0 %) | 37 % |
| 4, code | 756 (699-803) | 741 (685-832) | 831 (736-1074) (+10 %) | 71 % |
| 4, prose | 398 (390-408) | 354 (342-378) | 399 (392-403) (0 %) | 8 % |
| 4, reasoning | 747 (696-788) | 745 (706-821) | 799 (742-940) (+7 %) | 56 % |

One run at one lane (greedy trajectories repeat), two at two lanes, three or four at four, where the
code and reasoning rows are within their run-to-run spread. K=15 alone is the better fixed width with
one or two lanes and the worse one with four; the pair follows the better of the two in every row
(within about 2 %) because the choice weighs the lanes that are active. With four mixed lanes it
gains nothing: every row pays the wide columns that one row uses, and a replay of the recorded
acceptance that knows the outcome of each round in advance gains only 3 %. On the long-context agent
workload of [serving.md](../serving.md) (two or three lanes on a 191,000-token prefix, one run each)
the three settings do not differ beyond the spread between runs. The second graph family reserves 12 MiB more per topology
class and lane count: 288 MiB with four lanes of 262144 tokens, which took no KV capacity there
(1,048,576 tokens, 1.3 GB of planned slack left). Greedy text can differ between widths only at near
ties, as it already does between K=7 and K=15.

Decisions: `embedding_norm=false` (raw gathered embedding) is the default and was confirmed by an
A/B on the three prompts at K=7 (raw vs normed acceptance length 2.95 vs 2.78 chat, 7.98 vs 7.82
code edit, 3.35 vs 2.93 long), in line with the reference model's comment that the DFlash path
embeds without the norm.

Correctness evidence. Speculative greedy output is compared token by token with non-speculative
greedy output (`--print-token-ids`): the code-edit prompt (2017-token prompt, 1200 generated tokens,
so the ring wraps) is identical for K=3, 7, 15; chat and long-context prompts diverge at near ties.

#### Speculative equivalence (cause of the divergences)

The 1-column decode and the K+1-column verify use different kernel shapes, and INT8 activation
quantization amplifies accumulation-order rounding flips through 52 layers, so two correct paths
differ by a relative error of 5-10 % on the leading logits (up to 35 % on copy-heavy text). This was
measured against the independent PyTorch oracle (`E:\LLM\muse-oracle`, mode `q`, teacher forced over
the same 2751-6500-token contexts plus 160-260 generated tokens, logits of the oracle's 32 best
candidates per position, relative RMS error): the decode path is 0.075 / 0.094 / 0.373 off the oracle
and the verify columns 0.078 / 0.096 / 0.349 (long-prefix prose, ring-wrap prose, copy-heavy text),
and per column group (0, 1-3, 4-7, 8-11, 12-15) verify and decode have the same error at the same
positions (e.g. prose 0.078 / 0.091 / 0.117 / 0.193 versus decode 0.075 / 0.087 / 0.126 / 0.179). There
is no growth of the verify error with the column index, the ring wrap, or the prefix length that the
decode path does not share; the apparent growth of verify-versus-decode differences with the column
is the composition of positions (late columns occur only in copy runs, which are noisier). The
oracle's own top-1 disagrees with NInfer's decode on 1-8 % of positions, the same rate as the
speculative-versus-plain divergences (0.4-7 %). Single logit differences of up to 8-9 occur between
NInfer and the oracle, so the earlier unexplained 1.0-logit divergence is inside the noise floor of
this model and not a defect of the verify path. A deliberate defect (query scale 10 % off in verify
only) shifts the mean error from 0.055 to 0.064, so the regression test below catches gross faults
(wrong ring slot, mask, position, KV address) but not few-percent systematic biases.

Regression test: `ninfer_muse_spec_equivalence_test` (NINFER_MUSE_DFLASH2_ARTIFACT or first
argument; skips without the artifact or GPU memory; about 140 s) decodes three prompts of this
document's text (a 6500-token prefix, a prompt that makes the verify rounds cross the 3072-slot ring
wrap, and a copy-heavy prompt) once without speculation, once with K=15 and once with rounds of 7 or
15 drafts (both widths must occur), re-prefilling after every divergence from the reference token so
every position is compared on identical context. It asserts that each
divergence is a near tie (both rows within 0.35 x the top-1 logit), that at most 12 % of the
positions diverge, and that the relative candidate error of verify versus decode stays at most 0.15
(prose) / 0.5 (copy-heavy) in the mean and 2.0 at any position. Observed: mean 0.055 / 0.078 / 0.259,
worst 0.43 / 0.54 / 1.49, divergence gaps at most 1.0 (prose) and 1.8 (copy-heavy). The execution
probe (`muse_probe.h`) gained `observe_step` (decode and verify logits); it must not be set while CUDA
Graphs are enabled.

VRAM (max-context 131072, INT4 KV, one lane, planned by the Engine): 14.3 GiB without speculation
(weights 13.4 GiB), 16.5 GiB with `--spec dflash2 --draft-tokens 15` (weights 15.0 GiB, sequence
763.6 MiB of which 112 MiB more than without speculation, runtime reservation 1.44 GiB including
480 MiB of CUDA Graph allowance). Four lanes at 12288 tokens plan 2.83 GiB of runtime reservation.

CUDA Graph allowance (calibrated 2026-12-21; the figures above and in the DFlash-2 section predate
it). The allowance is a planning constant that sizes the KV pool before the graphs exist, so the
Program now measures what preparing them takes (`cuda_graph_measured_bytes`: free device memory
before, lowest reading after each family; reported next to `cuda_graph_allowance_bytes` in the
startup log, `server_start` and the CLI summary). With DFlash-2 every execution profile is its own
topology class per batch size, and Muse measured 6.2-6.4 MiB per class regardless of context
capacity (32K to 1M) and draft window (7, 15): 38 / 76 / 152 / 188 / 300 MiB at 1 / 2 / 4 / 5 / 8
lanes with six classes. `--draft-tokens-min` doubles the classes (262 MiB measured, 576 MiB reserved
at four lanes of 128K). The Qwen-sized 64/96 MiB per class reserved 480 MiB per lane (3.84 GiB at
eight lanes); Muse with DFlash-2 now reserves 12 MiB per class (72 MiB per lane, 1.9x the
measurement). `ninfer_muse_spec_equivalence_test` fails if the measurement exceeds the allowance at
one or four lanes with every class of a 128K context, and startup warns on any overrun.

What that returns to the KV pool on a 24564 MiB card with the DFlash-2 artifact (15.0 GiB of
weights, INT4 KV at about 4.16 KiB per token, K=7, chunk 1024, default checkpoint slots; "full"
is `--kv-capacity` = lanes x `--max-context`, i.e. every lane at its limit with nothing shared;
the "after" column is measured at startup, the "before" column is the same plan with the old
allowance added back):

| Plan | Before | After |
|---|---|---|
| 4 x 256K full (1,048,576 tokens) | fits with 30 MiB to spare | fits, 1.66 GiB planned slack |
| 5 x 256K full (1,310,720) | 1.8 GiB short | fits, 231 MiB slack |
| 6 x 256K, `--kv-capacity auto` | about 0.4M shared tokens | 1,012,416 shared tokens |
| 8 x 128K full (1,048,576) | 3.2 GiB short | fits, 100 MiB slack |
| 8 x 256K, `--kv-capacity auto` | below one context | 815,552 shared tokens |
| 3 x 512K full (1,572,864) | 1.2 GiB short | fits with `--device-state-slots 2` (129 MiB slack); 29 MiB short with the default 3 |
| 3 x 512K, `--kv-capacity auto` | about 1.0M shared tokens | 1,307,712 shared tokens |
| 2 x 1M, `--kv-capacity auto` | about 1.2M shared tokens | 1,406,144 shared tokens |
| 1 x 1M | fits | fits, 2.83 GiB slack |

Eight lanes each holding a private 256K context need 12.3 GiB of runtime reservation against
8.0 GiB available, so 8 x 256K exists only as a shared pool (the lanes fork a common prefix, whose
pages are stored once). The text-only artifact (13.4 GiB) reaches 1,541,888 shared tokens at eight
lanes (192K per lane unshared); 8 x 256K full still needs 11.0 GiB against 9.8 GiB.

Not done or not verified: a BF16-activation `fc` experiment; temperature > 0 was run (no crash,
sensible acceptance, K=7 length 2.5-3.1) but its output distribution was not compared with
non-speculative sampling; BF16 global KV with DFlash2; contexts beyond 16384 tokens with
speculation were planned (above) but not generated.
