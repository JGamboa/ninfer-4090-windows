# Muse Glimmer attention block Ops

Scope: the attention block of Muse Glimmer 1.5 30B (dense, 52 layers, hidden 6656): per-head QK
normalization, optional RoPE, KV-cache write, sliding-window and global NoPE attention, INT4 global
KV cache, sigmoid output gate. The model, converter, INT4 weight Linear (`q_proj`, `k_proj`,
`v_proj`, `gate_proj`, `o_proj`) and the Program/KV-pool integration are not part of this document's
implementation; section 8 lists what the integration still has to do. Section 9 is the opt-in
block-sparse approximation of the global layers (`muse_sparse_attention`), with its measured
quality.

Contracts: [`include/ninfer/ops/muse_attention.h`](../../include/ninfer/ops/muse_attention.h).
Implementation: `src/ops/muse_attention/`. Qualification: `tests/ops/test_muse_attention.cpp`.
Benchmark: `bench/ops/muse_attention_bench.cu`. Target: sm_89 (RTX 4090), CUDA 13.4, MSVC.

## 1. Mathematics (checked against `MuseGlimmerTextAttention`)

Per layer, from the layer-normed input `x`:

```text
q = q_proj(x)  [32 heads x 128]      gate = gate_proj(x) [32 x 128]
k = k_proj(x)  [ 2 heads x 128]      v    = v_proj(x)    [ 2 x 128]      (GQA 16:1)
q = RMSNorm_noweight(q, eps=1e-5) * 3.87        k = RMSNorm_noweight(k, eps=1e-5)
sliding layers (39): q, k = RoPE(theta=500000, rotate_half layout, full 128 dims, position p)
global  layers (13: 3,7,...,51): NoPE, no rotation
out = softmax(scale * q.K^T) V,  scale = 128^-0.5, causal; sliding window 2048 on 39 layers
out = out * sigmoid(gate)  ->  o_proj
```

- Mask semantics: HF `create_sliding_window_causal_mask` admits key `j` for query `i` when
  `j <= i` and `j > i - 2048`. The window therefore contains 2048 keys *including the query itself*;
  distance 2047 is visible, 2048 is not. The Op and its test oracle use exactly this
  (`p - j < window`). The qualification suite has a dedicated boundary test (section 6) because a
  one-key error is nearly invisible with random data: far keys have small softmax weight.
- The weightless norm uses `x * pow(mean(x^2) + eps, -0.5)` in FP32. 3.87 scales only `q`; K stored
  in the cache is the post-norm (and, for sliding layers, post-RoPE) value, matching the QAT spec
  ("post qk_norm for K").
- Differences from the HF BF16 path that are intentional: the Op does not materialize BF16 after the
  norm, after the 3.87 multiply and after RoPE separately (one FP32 pipeline, one BF16 rounding);
  RoPE angles are evaluated in FP64 (`position * theta^(-2i/128)`), whereas HF forms them in FP32,
  which is imprecise at large positions (FP32 angle error is about 1e-3 rad at position 4e4 for the
  fastest frequency).

## 2. What can be reused and what had to be new

| Existing component | Why it is not reusable here |
|---|---|
| `rmsnorm_rope` | Fixed D128/Hq32/**Hkv8** pair with learned weights, eps 1e-6, theta 1e7, W<=16; no weightless mode, no q scale, no NoPE mode, no cache write. |
| `rope` | D128 geometry registered for 32/8 heads; a 32/2 geometry, the fused norm and the KV write would still be missing. |
| `sliding_window_attention` | Q32/**KV8**, cyclic cache with BF16 K and **FP16** V, "symmetric non-causal" speculative-block semantics (query K/V as a separate segment), T<=16, window 2048/4096 only. Muse needs causal, KV2, BF16 V and prefill chunks. |
| `context_softmax_attention` | Q32/KV8, non-causal, paged BF16-K/FP16-V only, T<=16. |
| `causal_softmax_attention` | D256 geometries only (24/4, 16/2). |
| `kv_cache_append` | D256 and D128/KV8 only; INT8/FP8/NVFP4/K8V4 codecs, no INT4-G32 asymmetric. |
| `sigmoid_mul` | Reusable as is (`x *= sigmoid(gate)`), but `muse_attention` fuses it into its epilogue/merge to save one pass over `[128,32,T]`. |
| `CyclicKVCache` | Fixed FP16-V/8-head layout; the Muse ring has BF16 V, 2 KV heads and `ring_capacity >= window + T - 1`. See section 8. |
| `PagedKV*` page pool | Reusable unchanged for global layers: the head-major plane order `[X,P,N,H]`, block tables and page-group lifetime are used as they are; only new planes (INT4 code/meta) are declared. |

New Ops (family `muse_attention`):

1. `muse_qk_prepare` - weightless QK norm, q scale, optional RoPE, KV write for all three cache
   forms (including INT4 quantization).
2. `muse_attention` - causal attention over the ring (sliding) or paged (global BF16/INT4) cache
   with split-KV and the sigmoid gate fused.

The two are split at the cache boundary, mirroring the engine's append-then-consume contract. A
fused "norm + rope + write + attend" kernel was not chosen: global-layer prefill chunks need the whole
chunk's K/V visible to every query, which requires a grid-wide ordering the Op layer does not have.

## 3. KV storage layouts

All K/V planes hold `H=2` KV heads of `D=128`. Positions are absolute cache ordinals.

### 3.1 Sliding layers: BF16 ring

```text
k, v : BF16 [128, R, 2, lanes]   element (d, slot, h, lane), slot = position mod R
```

Only the last 2048 positions are ever read. The ring holds `R` slots per lane and the Op writes a
chunk *before* attending, so `R >= window + T - 1` (T is the largest chunk or speculative block).
`R = 4096` supports 2048-token prefill chunks (limit 2049) and, since a rejected speculative suffix
only overwrites positions older than `window`, rollback needs no restore. Cost: `39 layers * 4096 *
2 heads * 128 * 2 B * 2 (K,V) = 164 MB` per lane (1.3 GB at 8 lanes). A ring needs no page table;
prefix sharing across requests needs a lane snapshot (the existing `CyclicKVCache::copy_slot_from`
pattern), not page sharing.

### 3.2 Global layers, BF16 profile (paged)

```text
k, v : BF16 [128, 64, N, 2]   (d, offset, page, h); page = block_tables[position/64, row]
```

13312 B/token for 13 layers (K+V, 2 heads): 2.7 GB at 200K tokens, 13.3 GB at 1M.

### 3.3 Global layers, INT4-G32 profile (paged)

Per token and KV head, K and V each use:

```text
codes : U8   [64, 64, N, 2]  64 B = 128 nibbles; byte c = dim 2c (low nibble) | dim 2c+1 (high)
meta  : FP16 [ 8, 64, N, 2]  16 B = {scale_g, offset_g} for g = 0..3 (dims 32g..32g+31)
```

Encode (from the QAT spec; FP32 arithmetic, tested exactly): `span = hi-lo>0 ? hi-lo : |hi|`,
`scale = fp16(max(span/15, 2^-24))`, `offset = fp16(lo/scale)`,
`code = clamp(rne(x/scale - offset), 0, 15)`, decode `(code + offset) * scale`. The quantizer
input is the BF16 value that the BF16 profile would store (K post-norm; V the raw BF16 `v_proj`
output).

80 B per vector, 160 B per token-head for K+V, i.e. 4160 B/token across the 13 global layers
(3.2x smaller than BF16): 832 MB at 200K tokens, 4.2 GB at 1M. These four planes plus the block table
form one page group in a `DeviceKVPagePoolSpec` (planes: K codes, K meta, V codes, V meta;
`KVPlaneGeometry{U8,64,2}`, `{FP16,8,2}`; `PagedKVPlaneOrder::HeadMajor`, `page_tokens=64`).

Known property of the spec's formula: `offset = lo/scale` can exceed the FP16 range when a group's
span is tiny relative to `|lo|` (|lo|/span > ~4000). The Op follows the spec and does not clamp
(overflow yields inf and then NaN on decode). Post-RMSNorm K and `v_proj` output do not do this in
practice, but a real-model run must confirm it.

## 4. Op contracts as implemented

Complete contracts are in the header; the load-bearing decisions are:

- Batched form `[128,H,T,B]` with `positions I32 [T,B]` and `rows I32 [B]`; `rows[b]` is the ring lane
  or block-table row. All columns are live (no masked tail). `T` is any positive extent.
- `muse_qk_prepare(positions, rows, q (in place), k, v, params, cache)`. `params.rope=false` is the
  NoPE layer; `q_scale`, `eps`, `rope_theta` are explicit so the Op has no Muse constants.
- `muse_attention(q, gate, positions, rows, cache, window, scale, envelope, workspace, out)`.
  `window=0` is global, otherwise sliding; the storage and window must agree (ring <-> window>0).
  The `envelope.max_keys` promise sizes the split-KV workspace
  (`muse_attention_workspace_capacity_bytes`).
- Numerics, generic kernel (BF16 caches; INT4 profile with 1-4 query columns per CTA): Q/K/V and
  P enter the tensor cores as BF16 (BF16 caches) or FP16 (INT4 profile: dequantized K/V and P in
  FP16, Q converted BF16->FP16), always with FP32 accumulation and FP32 online softmax; output
  rounded once to BF16 after the gate. FP16 was chosen for the INT4 profile because it keeps 3 more
  mantissa bits than BF16 and dequantizes with packed `hfma2` (`fma(code, scale, offset*scale)`:
  two FP16 roundings of the product terms, below the INT4 grid's own error unless `|offset*scale|`
  is more than ~2^10 grid steps).
- Numerics, integer-code kernel (INT4 profile, 8 query columns per CTA: prefill chunks and
  speculative verify blocks; section 5.1): K is never dequantized. Q is a 16-bit integer per
  element with one FP32 scale per query row (`amax/32767`), the dot products with the 4-bit codes
  are exact in INT32, and `scale`/`offset` of each 32-dim group are applied in FP32, so the logit
  differs from the exact product of the stored operands only by the Q quantization: at most
  `2^-16 * max|q_row| * sum_d |k_d| * scale` (about 1e-4 nat for RMS-normalized operands, below
  the FP16 conversion error of the generic INT4 route). V is dequantized to FP16 as before; P is
  normalized to the stage maximum of its row and `P V` is accumulated in FP16 over one 64-key stage,
  then folded into the FP32 accumulator with the stage weight. The FP16 stage sum is the only
  operand-range restriction: `sum over one stage of |P' V| < 65504`, guaranteed for `|V| < 1023`
  (`v_proj` outputs are 2-3 orders of magnitude below it). Both kernels evaluate the softmax in the
  log2 domain with the hardware `ex2.approx` (2 ulp).
  Measured against the FP64 oracle (section 6, relative L2 of the BF16 output over the INT4 cases
  with 8-column tiles): 1.6e-3..1.8e-3, against 1.9e-3..2.4e-3 for the generic FP16 route on the
  same cases; the BF16 output rounding alone is about 1.7e-3. An 8-bit Q was measured at +3%
  throughput and not pursued, so there is no approximate route.

## 5. Kernel plan (as built)

`muse_attention` is one tensor-core kernel family, `mma.sync.m16n8k16`, FP32 accumulate.

- **GQA maps onto the MMA tile.** The 16 query heads of one KV head form the 16 rows of one m-tile,
  so one query column = one m-tile (`rows = 16 * columns`). A CTA handles 1/2/4/8 query columns
  (private `QT`, chosen from T) of one KV head; T>8 loops column tiles over the grid.
  Warps: 1 (T=1), 2 (T=2..4), 4 (T=5..8 and prefill); each warp owns 1-2 m-tiles.
- **Streaming.** Keys are consumed in 16-key tiles through a double-buffered shared-memory stage.
  BF16 tiles use `cp.async` (zero-fill past the range); INT4 tiles are register-staged, dequantized
  to FP16 in shared memory while the next tile's loads are in flight. S = Q K^T reads K B-fragments
  directly from the padded (stride 136) tile; P stays in registers as the A operand of O += P V;
  V B-fragments come from `ldmatrix.trans`.
- **Split-KV.** The KV head count is only 2, so a decode kernel without key splitting would run 2
  CTAs. `nsplit` is chosen from `(tiles * 2 * batch)` to reach about 512 CTAs, capped at 512 splits and
  at one split per 32 visible keys (window span for sliding layers). Each CTA writes
  `(m, l, acc)` for its rows to the workspace; a second kernel merges the splits per row (one
  block per row, 256 threads), applies the gate and writes BF16. `nsplit==1` (typical for prefill
  tiles) writes the final result directly with no workspace. A speculative verify block (5..16
  columns per row, at most 64) runs the 8-warp tile, and its target is 128 CTAs, one per SM:
  every further split adds a 64 KB partial per CTA for the reduce kernel without adding
  throughput. In a DFlash2 round at a 4k-token context (nsys, per layer, attention + reduce, us):
  K=7 sliding 9.5 + 5.6 -> 9.5 + 4.1 and global INT4 20.9 + 5.6 -> 9.5 + 4.1; K=15 sliding
  13.0 + 8.3 -> 12.4 + 5.2 and global 23.9 + 8.3 -> 12.4 + 5.2; at 15k tokens the K=7 global layer
  goes 33.9 + 5.7 -> 12.6 + 4.3. 64 or 256 CTAs are slower in total at every one of these points,
  and the single-warp `T=1` tile keeps the 512-CTA target (128 CTAs: 6.3 against 6.0 us).
- **Sliding vs global** differ only in the key range of a tile, `[max(0,p_first-window+1), p_last]`,
  the per-key mask, and the address function (`slot = p mod R` vs block-table page).
- Chosen by measurement (T=1 decode, 128K context): 16-key tiles (32-key tiles were 25% slower on
  INT4 and equal on BF16), a ~512-CTA target (256: INT4 90 us vs 59 us; 1024: 61 us), and 2 warps
  with one m-tile each for T=2 (one warp with two m-tiles was 1.75x slower on INT4).

Alternative considered and not built: SIMT FMA kernels (a complete one was built first as a
correctness baseline: 5-10x slower and compute-bound even at T=1, because 16 query rows x 128 dims
is 16 FLOP/byte at BF16 and 51 FLOP/byte at INT4).

### 5.1 Integer-code INT4 kernel (`attention_int4_kernel.cuh`)

The 8-column tile of the INT4 profile (prefill chunks, speculative verify blocks) runs a separate
kernel with the same grid, split-KV and epilogue as the generic one:

- **S = Q K^T on the codes.** One quantization group (32 dims) is exactly the K extent of one
  `mma.sync.m16n8k32` INT8 MMA: `q.k = sum_g scale_g * (sum_d q_d code_d + offset_g * sum_d q_d)`.
  Q is held as two INT8 planes (high byte signed, low byte unsigned); per (m-tile, n-tile, group)
  the kernel issues `s8.u8`, shifts the INT32 accumulator by 8, issues `u8.u8`, and applies
  `offset * qsum` and `scale` with two FP32 FMAs. The MMA k index is permuted (`k = 4 tig + j` is
  dim `8 tig + 2j`, `k = 16 + 4 tig + j` is dim `8 tig + 2j + 1`) so that one 32-bit word of the
  stored code bytes splits into both B registers with a mask and a shift; the stored byte order is
  unchanged. K codes are staged with `cp.async` (80 B key stride, conflict-free word reads), K
  meta is register-staged and widened to FP32.
- **O += P V in FP16.** V is register-staged and dequantized to FP16 as in the generic kernel;
  `mma.sync.m16n8k16` with FP16 accumulate runs at twice the FP32-accumulate rate. P is `2^(s - mx)`
  with `mx` the stage maximum of the row, so its largest element is 1 and the stage sum carries
  full FP16 precision; the stage result is folded with `2^(mx - m_run)`.
- **Stage** = 64 keys, double-buffered, one barrier per stage, 8 warps x 2 m-tiles, one CTA per SM
  (240 registers per thread).

Measured alternatives (T=2048 chunk at 63488 / 260096 context, TFLOP/s; adopted: 192 / 181):
32-key stage 180 / 171; 128-key stage 209 / 189 in one run but with mixed results over the
other shapes and twice the shared memory, not adopted; `offset * qsum` as a third integer MMA
instead of an FMA: equal; an 8-bit Q (no low plane, which would need its own numerical criterion):
+3%, so the exact 16-bit route is the only one; FP32-accumulate `P V`: 155; half of the warps
running S/P/F one stage behind so that tensor-core and ALU phases of the two warps of a scheduler
alternate: 176 / 164 (255 registers and spills); Q MMAs interleaved with the previous stage's
`P V` MMAs inside each warp: 156 / 151. The kernel is limited by the tensor pipe (ncu: 46% of the
samples on the MMA instructions with `math` stall, 3% barrier), not by memory: removing every load
after the first stage gains 12-17%. For 1-4 query columns the integer route is not used: at T=1
it equals the generic kernel (both DRAM-bound) and at T=4 it is 25-65% slower (16/32-key stages).

## 6. Qualification (`ninfer_muse_attention_test`, all cases pass)

Oracle: test-owned FP64 evaluation of the full formulas; cache bytes are decoded by a test-owned
INT4/FP16/BF16 decoder; cache memory is initialized to NaN patterns so any read outside the
populated key set fails; the output buffer is guarded and checked finite everywhere.

- `muse_qk_prepare`: ring/paged-BF16/paged-INT4 x T = 1, 3, 8, 65, 2048 (positions 0 and 40000),
  B=3 with positions {0, 2045, 100000}, RoPE on and off. Criterion (pointwise, BF16 output):
  `|e| <= 2e-3 + 8e-3 |ref|` for q and K; V is bit-exact; INT4 V codes+meta are bit-exact against the
  spec quantizer; INT4 K codes+meta are bit-exact against the quantizer applied to the BF16
  profile's stored K (same input), and that BF16 K meets the criterion.
- `muse_attention` decode: storage {ring, paged BF16, paged INT4} x context {1, 100, 2047, 2048,
  2049, 5000, 40000} x T = 1..8 (T in {1,3,8} for 40000), every column and (for <=2100 keys) all 32
  heads, otherwise heads {0,15,16,31} (both KV heads, group edges). Criterion (reduction): relative
  L2 <= 8e-3, gross error <= 0.02 + 0.03 max|ref|.
- Sliding boundary: q=0 (uniform softmax) with |V| ~ 1000 at the window edge; contexts 2048, 2049,
  2050, 2055, 5000, 40000 x T = 1, 2, 3, 8. Verified sensitive: an oracle shifted by one key fails
  all of them (random-data cases caught it only in 2 of 21 sliding cases).
- Batched rows: B=3 with contexts {5, 2048, 3000}, T=2, distinct lanes/table rows, shuffled pages.
- Prefill chunks (T x ctx): ring and paged: (1,0), (9,0), (100,0), (2048,0), (17,1), (5,2047),
  (129,2048), (2048,2040), (1000,5000), (2048,5000), plus (300,40000) for global; 13 sampled
  columns incl. 8/16-column tile edges plus 12 random ones, heads {0,15,16,31}.
- Operand-range edges (all three storages; they target the integer-code route): K groups that
  are constant, that have a large offset over a tiny span, and that are exactly zero; V scaled by
  300; query rows peaked on one key, dominated by one dimension, tiny (4e-3), exactly zero and
  ordinary. T x ctx: (1,0), (8,0), (8,31), (16,33), (3,700), (16,3000), (300,0), (600,5000),
  (2048,40000), and B=4 x T=16 with contexts {5, 2048, 3000, 7000}. Global prefill also runs
  (2048,100000).
- Workspace capacity over an interval bounds every exact-T capacity.

Not run: Compute Sanitizer; CUDA-Graph capture of the Ops other than through the benchmark (the
benchmark replays `muse_attention` from a Graph); B>3 and T>8 with B>1 combinations; contexts
beyond 1046528 (benchmark) / 100000 (oracle); contexts needing positions > 2^24.

## 7. Performance (RTX 4090, cold L2, Graph replay of the public Op)

`ninfer_muse_attention_bench`; bound = visible K+V bytes / 1008 GB/s nominal (a measured bandwidth
would be 5-10% lower, so "%" slightly understates). One layer, B=1, T = query columns.

Decode, BF16 global (`paged-bf16`) and INT4 global (`paged-int4`), us (GB/s of visible KV):

| context | T | BF16 us (% nominal) | INT4 us (% nominal) |
|---:|---:|---|---|
| 8192 | 1 | 19.5 (43%) | 14.3 (18%) |
| 32768 | 1 | 47.1 (71%) | 23.6 (44%) |
| 131072 | 1 | 153.6 (87%) | 59.4 (70%) |
| 131072 | 2 | 160.8 (83%) | 75.8 (55%) |
| 131072 | 4 | 167.9 (79%) | 116.7 (36%) |
| 131072 | 8 | 238.6 (56%) | 207.9 (20%) |

At small contexts the 12-19 us floor is launch plus two-kernel latency (partial + merge), not
bandwidth. T>=4 INT4 and T=8 BF16 are bound by the tensor cores, not DRAM: T=8 reaches 72 (BF16) and
83 (INT4) TFLOP/s against the 4090's ~83 TFLOP/s dense BF16/FP16 with FP32 accumulate, i.e. the
arithmetic intensity (128 FLOP/B at BF16, 410 at INT4) is above the roofline ridge, so extra speed
there requires fewer FLOPs (not possible for exact attention), not a better kernel. Decode batches:
B=4/8 at T=1 reach 88%/91% (BF16, 32K) and 73%/80% (INT4, 32K). Sliding ring (window 2048, any
context): 12.3 us at T=1 (B=1), 18.4 us at B=4, 27.6 us at B=8; with 39 sliding layers this is
~0.5 ms/token at B=1.

Prefill (T=2048 chunk, B=1), TFLOP/s of causal attention FLOPs (ms per layer):

| context | ring | global BF16 | global INT4 |
|---:|---|---|---|
| 0 | 79 | 83 | 127 |
| 14336 | 103 (0.67) | 116 (4.4) | 194 (2.7) |
| 63488 | 103 (0.67) | 125 (17.3) | 183 (11.8) |
| 260096 | 103 (0.67) | 122 (71.8) | 181 (48.3) |
| 1046528 | 103 (0.67) | 123 (286) | 182 (194) |

The INT4 column is the integer-code kernel of section 5.1; the generic FP16 route it replaces
measured 115 / 124 / 123 / 122 TFLOP/s at 14336 / 63488 / 260096 / 1046528 (288 ms per layer at
1M). Speculative verify blocks on the INT4 profile (B=4, us per layer, generic -> integer-code):
T=8 at 4096 / 16384 / 131072 context 36.9 / 91.1 / 590 -> 30.7 / 63.5 / 364; T=16 60.4 / 161 /
1117 -> 46.1 / 112 / 676. The decode table above is unchanged by it (T=1 at 1046528: 375 us).

## 8. Integration notes and what is not done

Not implemented here (out of the requested scope or not verified):

1. **Model, converter, INT4 Linear**: not part of this work. `muse_qk_prepare` takes the already
   projected BF16 `q/k/v` and `muse_attention` takes the BF16 `gate`; o_proj consumes `out`.
2. **Program/KV-pool integration**: global layers need an INT4 (and BF16) `KvCacheStorage` plus a
   `DeviceKVPagePoolSpec` with the four planes of section 3.3; the sliding ring needs a Muse-shaped
   `CyclicKVCache` (BF16 V, 2 heads, `R>=window+T-1`, lane snapshots for prefix reuse). Neither the
   storage enum, `paged_kv_storage`, the capacity calculator nor the context cache were changed.
3. **Integer-code INT4 path (done for the 8-column tile)**: section 5.1. It needed no change of
   the on-cache byte order.
4. **Masked tails (done)**: a speculative verify block whose tail is not live repeats the last live
   position, so `muse_qk_prepare` takes an optional `params.valid_columns` (I32 [B]) and skips the
   cache write of columns `t >= valid_columns[b]` (q is still normalized; attention is unchanged
   because the duplicate columns only attend causally to positions <= their own). Qualified in
   `test_muse_attention.cpp` ("muse_qk_prepare valid_columns": masked 6-column call equals the
   5-column call on ring, paged BF16 and paged INT4 at several ring offsets, plus a control showing
   the unmasked duplicate overwrites the live column) and T = 12, 16 attention cases.
5. **Prefill speed**: the BF16 routes (sliding ring, paged BF16) are at 105-115 TFLOP/s with FP32
   accumulation. An FP16-accumulate `P V` for the sliding ring (stage-normalized `P`, V converted
   BF16 to FP16 in registers, section 5.1 style) was built, passed the FP64 oracle and was
   discarded: the Op went from 667 to 613 us per 2048-token call (496 to 464 us at 1024), which is
   about 1 us/token over the 39 sliding layers, and three interleaved end-to-end A/B runs of
   `ninfer_bench` (3584, 15872 and 32768 tokens, 4 repetitions each) moved by +0.1 %, +0.5 % and
   +0.6 %, inside the run-to-run spread.
6. Contexts above 2^24 positions are rejected; 1M-token (model limit) paged addressing uses 32-bit
   `position>>6` and 64-bit element offsets; benchmarked to 1046528, oracle-qualified to 100000.

## 9. Block-sparse global attention (opt-in approximation)

`--global-attention sparse` (`EngineOptions::global_attention`) replaces `muse_attention` in the 13
global layers by `muse_sparse_attention`. It is a **training-free approximation**: the model was
trained with exact global attention, the sparse route changes its outputs, and section 9.4 is the
measured cost. Exact attention stays the default and its route, kernels and contracts are unchanged.
The idea is the block selection of NSA, MoBA, Quest and InfLLM (references only; no code was taken
from them): score blocks of keys from a small summary, attend only the best ones plus fixed anchors.

Contracts: [`include/ninfer/ops/muse_sparse_attention.h`](../../include/ninfer/ops/muse_sparse_attention.h).
Implementation: `src/ops/muse_attention/sparse_kernels.cuh`, `sparse_int4_kernel.cuh`,
`sparse_attention.cu`, `muse_sparse_attention.cpp`. Qualification:
`tests/ops/test_muse_sparse_attention.cpp`; Op timing: `bench/ops/muse_sparse_attention_bench.cu`.

### 9.1 Selection rule

Blocks are the 64-token KV pages. Each page and KV head has `R = 64 / summary_tokens` mean-key
summaries (`R` in 1, 2, 4), stored FP16 `[128, R, N, 2]` in one extra pool plane per global layer:
`summary[d] = mean_j K[j][d]` over the keys written so far in that sub-block (decoded cache values,
so INT4 pages are summarised from what the kernels will read). `muse_key_summary_update` runs after
every `muse_qk_prepare` and recomputes the sub-blocks the call touched, so a partial page is always
current and `valid_columns` (masked verify tails) is honoured.

The `T` columns of a call are split into tiles of `w = min(tile_columns, natural(T))` columns
(`natural` = 1, 2, 4, 8 for `T` = 1, 2, 3-4, more). For a tile with first/last positions
`pfirst`/`plast`, KV head `h`, `S` sink blocks, `W` local blocks and budget `K`:

```
L          = max(0, block(pfirst) - W + 1)
sink       = blocks [0, min(S, L))
local      = blocks [L, block(plast)]
candidates = blocks [S, L)
u[r,c,s]   = scale * q[r] . mean[c,s]              r: the 16*w (column, query head) rows of h
score[c]   = sum_r sum_s exp(u[r,c,s]) / Z[r],   Z[r] = sum over every candidate sub-block of exp(u)
selected   = the min(K, |candidates|) candidates of largest score; ties go to the lower block
```

Every query of the tile attends, causally, the keys of sink + selected + local, with the arithmetic
of the exact kernel (same INT4 decode, FP32 accumulate, online softmax, gate). `score` is the
attention mass the tile's rows would put on a block if each sub-block were one key at its mean, so
a block wins by being relevant to some row, not by a large norm. If `|candidates| <= K` nothing is
dropped: contexts up to `(S + K + W) * 64` tokens are exact attention.

The selection is per KV head (the 16 query heads that share its keys share the blocks) and per
tile. Sharing a tile is not only cheaper: at 64K it scored better than per-column selection
(section 9.4), because the sum over 128 rows averages the noise of a single query. A consequence
is that the result depends on the call shape: a prefill chunk, a decode step and a DFlash2 verify
block of the same positions tile differently and may select different blocks. In sparse mode
speculative decoding is therefore not token-equivalent to plain decoding (in exact mode it is,
up to the documented divergences), and the scoring route is not bit-comparable to decode.

### 9.2 Kernels

`sp_score_kernel<NW, Pass>` (one CTA per tile and KV head, one warp per query column, the query
A fragments held in registers, FP16 MMA over 16 summaries per step, candidates split over CTAs
only when there are few tiles) runs twice: pass 1 leaves per-row `(max, sum)` partials for `Z`,
pass 2 recomputes `u` and writes the block scores. `sp_select_kernel` finds the K-th score by
bisection on the float bits (up to 2048 candidates held in registers) and compacts the winners in
ascending block order with block-wide prefix sums (ties to the lower index, deterministically).
The attend kernel depends on the storage: INT4 pages with an 8-column tile use
`sp_attend_int4_kernel` (`sparse_int4_kernel.cuh`), the integer-code kernel of section 5.1 with
one 64-token listed block per stage (its stage body is a copy, because the exact header is not
parametrized on key addressing); every other case uses `sp_attend_kernel<QT, Storage, Direct>`,
the generic exact kernel reading keys through the block list. Split partials are merged by the
exact `muse_attention_reduce_kernel`. Grids depend only on the envelope, so the sequence is CUDA
Graph capturable. Calls with `T <= 16` (decode, verify) always launch this sequence, also when
the envelope is inside the budget (the list is then every block), because the decode graph
profiles of one shape must share a topology; wider calls inside the budget run `muse_attention`.

**Call shortlist** (`shortlist=M`, the contract's "Call shortlist"). Without it scoring is the
part that grows with the context: each tile's two passes read `R * L` mean keys, so the pair costs
roughly `R / 64` of the exact quadratic work, and at 256K it cost as much as attending 8K keys.
With it, a call wider than 16 columns first scores the candidates of its first position with 16
evenly spaced columns of the call (the same kernels, launched with one "tile" spanning the call)
and keeps the best `M` blocks; each tile then scores only those `M` plus the blocks that left the
local window since the call's first position (at most 17 for a 1024-token chunk). Per-tile
scoring becomes independent of the context; the one call-level pass reads `L` summaries per KV
head. Decode and verify calls never use it.

### 9.3 Memory

One FP16 plane of `128 * R` values per page and KV head and layer: `summary_tokens` 64 / 32 / 16
adds 104 / 208 / 416 bytes per token over the 13 global layers (INT4 KV is 4160), and it is part of
`bytes_per_token_layer`, the capacity curve and replicas like the Qwen4 index planes. The scoring
workspace is `max_context / 64` floats per tile and KV head, or with a shortlist
`shortlist + chunk / 64 + 1` per tile and KV head plus `max_context / 64` per call and KV head.

### 9.4 Quality (measured, RTX 4090, INT4 global KV, prefill chunk 1024)

Harness: `ninfer_muse_sparse_eval` (public Engine) driven by `tools/muse_sparse_eval/`
(`gen_data.py`, `run_eval.py`, `cmp_score.py`, `summarize.py`; their docstrings are the usage).
Artifacts: `muse_glimmer_1_5_int4_text.ninfer`, and the `_dflash2` one for speculative runs.
Budget names (tables up to the shortlist paragraph): `8K` = `top=96`, `16K` = `top=223`,
`32K` = `top=479` (all `sink=1,local=32`, i.e. the attended tokens), `g64/g32/g16` =
`summary_tokens`.

**Perplexity of real text** (CausalScoring of one 262144-token stream of this repository's docs
and sources; `d NLL` is nats per token against exact, speed is the scoring route):

| context | exact NLL, tok/s | 8K g64 | 8K g16 | 16K g64 (old default) | 16K g16 | 32K g16 |
|---:|---|---|---|---|---|---|
| 65536 | 1.4171, 4392 | +0.0113, 5393 | +0.0069, 5285 | +0.0042, 5031 | +0.0021, 4870 | - |
| 131072 | 1.4776, 3540 | +0.0185, 5499 | +0.0130, 5271 | +0.0081, 5144 | +0.0050, 4937 | +0.0024, 4440 |
| 262144 | 1.5370, 2517 | +0.0258, 5471 | +0.0188, 5028 | +0.0145, 5094 | +0.0065, 4705 | +0.0029, 4203 |

That table predates the integer-code INT4 attend and the call shortlist (its 16K g64 column was
the default then). With both (`g64`, `sl` = `shortlist`; `top=128` is a 10304-token budget):

| context | top=223 | top=96 | top=96 sl=1024 | top=128 sl=1024 (default) | top=160 sl=1024 | top=223 sl=512 |
|---:|---|---|---|---|---|---|
| 65536 | - | - | +0.0111 | +0.0062 | - | - |
| 131072 | - | - | +0.0194 | +0.0123 | - | - |
| 262144 | +0.0127 | +0.0243 | +0.0278 | +0.0211 | +0.0211 | +0.0227 |

At 262144 the shortlist size matters more than the budget below it: `top=96` with `sl` = 256 /
512 / 1024 / 2048 / off gives +0.0617 / +0.0324 / +0.0278 / +0.0252 / +0.0243 (`sl=512` scored
with 8 instead of 16 call columns: +0.0357; at `sl=1024` 8 or 16 columns are equal), `top=112
sl=1024` +0.0244, `top=128 sl=512` +0.0309 (8 call columns). The argmax agrees with exact on
89.3 / 89.7 / 90.6 % of positions (`top=96 sl=1024` / default / `top=223`).

Other points: 4K g64 +0.030 (64K) and +0.043 (128K); at 262144, 8K g32 +0.0220 (5317 tok/s),
16K g32 +0.0117 (4949), 32K g64 +0.0041 (4497). The loss grows with the context at a fixed budget
and falls roughly by half for each doubling of the budget. Per token at 262144: the argmax agrees
with exact on 89.6 / 91.0 / 91.5 % of positions (8K g64 / 16K g64 / 16K g16) and the mean
|d logp| is 0.22 / 0.18 / 0.17, while top-1 accuracy against the text moves from 64.19 % to
63.86 / 63.97 / 64.12 %: individual predictions do change, mostly between near-ties.

**What the selection is worth** (65536 tokens, 8K attended, d NLL): sink + 8K window without
top-K +0.116; mean-key top-K +0.011; per-column selection (`tile=1`) +0.015 and 10 % slower;
`local=8` with the freed budget given to top-K +0.013. A first version scored blocks with
per-dimension key bounds (the Quest upper bound) instead of the mean key: +0.036 at 8K, +0.126 at
4K, and it missed the needle at 128K below, so the bound summaries were removed. The 65536-token
16K rows of the table and this paragraph were measured with that first binary at `shrink = 0`,
which is the same mathematics as the final mean summaries (8K g64 re-measured: 1.42842 vs 1.42846).

**KL to exact** (continuations sampled from the exact model at temperature 1 after a real-text
prefix, 256 tokens per sample, scored by both; mean of `logp_exact - logp_sparse`):

| prefix | config | samples x tokens | KL (nats), standard error | top-1 agreement |
|---:|---|---|---|---:|
| 65536 | 8K g64 | 4 x 256 | 0.020, 0.008 | 92.0 % |
| 65536 | 16K g64 | 4 x 256 | 0.022, 0.008 | 91.9 % |
| 65536 | 16K g16 | 4 x 256 | 0.011, 0.007 | 92.2 % |
| 65536 | 32K g16 | 4 x 256 | 0.014, 0.007 | 92.7 % |
| 262144 | 8K g16 | 2 x 256 | 0.019, 0.022 | 93.4 % |
| 262144 | 16K g16 | 2 x 256 | 0.030, 0.018 | 95.7 % |

The KL is a few hundredths of a nat and the sample is too small to rank the configurations.
Greedy continuations are not token-identical to exact: after a 65536-token prefix they share
39-51 tokens and then diverge, after 262144 they diverge at the second token.

**Retrieval** (chat prompt: N shipment records, one question; `HIT` = the answer appears in the
256 generated tokens; needle at depth 10 / 50 / 90 %; `kv` asks for a field of an ordinary-looking
record, `hop` needs two records, `multi` has two distractor codes; those three at depth 30 %):

| prompt tokens | exact | 8K g64 | 8K g16 | 16K g64 (old default) | 16K g16 |
|---:|---|---|---|---|---|
| 31.8K needle | 3/3 | 3/3 (4K g64 also 3/3) | 3/3 | - | - |
| 127K needle | 1/1 (d50) | 3/3 | 3/3 | - | - |
| 127K multi, kv, hop | 3/3 | - | 3/3 | - | 3/3 |
| 253K needle | 1/1 (d50) | 3/3 | 3/3 | 3/3 | 3/3 |
| 253K multi, kv, hop | - | - | 3/3 | 3/3 | 3/3 |
| 641K needle (d10, d50) | - | - | 2/2, kv 1/1 | 2/2 | 1/1 (d50) |
| 1.02M needle (d10, d50) | - | 1/1 (d10) | 2/2 | 1/1 (d50) | 1/1 (d50) |

No sparse mean-key run missed. With 1500 output tokens at 253K (needle d50 and `hop`) exact, 8K
g64 and 16K g64 all end their reasoning with the right final answer. This is a lexical lookup, the easy case for a mean summary: the
question's tokens also occur in the fact. It does not show that diffuse, long-range dependencies
survive; the perplexity table is the evidence for those, and it is not zero.

**DFlash2** (K = 7, greedy, 256 tokens after a real-text prefix; one sample each, the texts
diverge, so differences of a few points are noise):

| prefix | config | acceptance | tokens/round | ms/round |
|---:|---|---:|---:|---:|
| 65536 | exact | 32.8 % | 3.28 | 20.61 |
| 65536 | 8K g16 / 16K g16 / 32K g16 | 29.3 / 28.6 / 28.9 % | 3.05 / 3.01 / 3.01 | 20.67 / 20.76 / 20.98 |
| 262144 | exact | 44.5 % | 4.13 | 23.29 |
| 262144 | 8K g64 / 8K g16 / 16K g16 / 32K g16 | 42.1 / 46.2 / 39.0 / 41.3 % | 3.94 / 4.27 / 3.71 / 3.88 | 20.50 / 20.86 / 20.94 / 21.17 |

**Shortlist configurations** (same harness, INT4 attend; `run_eval.py` batches `sl_retr`, `sl_kl`,
`sl_dec`): the default `top=128 sl=1024` found the answer in all 9 runs at 253K (needle d10 / d50
/ d90, `multi`, `kv`, `hop`) and both 1.02M needles (d10, d50); `top=96 sl=1024` missed the 253K
needle at d50 by one digit (`7399-QX-4408`) and hit the other 5. KL to exact (same samples as
above): default 0.021 (se 0.007, 91.9 % top-1) at 65536 and 0.035 (se 0.016, 93.0 %) at 262144;
`top=96 sl=1024` 0.024 and 0.051. DFlash2 at 262144 (one sample): default 39.0 % acceptance,
3.71 tokens and 20.42 ms per round; `top=96 sl=1024` 45.6 %, 4.20, 20.41 ms.

### 9.5 Speed (generation route, one lane, INT4, chunk 1024)

`ninfer_bench --kv-dtype int4 --prefill-chunk 1024 -r 1 --warmup 1 --global-attention sparse`
on the 1.1M-token corpus, RTX 4090 headless, prefill tok/s; "before" is the previous default
(`top=223`, generic attend kernel, no shortlist) built from the same base. Repeated runs of one
binary differ by up to 1.7 %.

| prompt tokens | before | `top=223` | `top=96` | default `top=128 sl=1024` | `top=96 sl=1024` |
|---:|---:|---:|---:|---:|---:|
| 65536 | 5864 | 6115 | 6432 | 6365-6477 | 6448 |
| 262144 | 5586 | 5906 | 6265 | 6265-6372 | 6351 |
| 655360 | 5343 | - | - | 6305 | - |
| 1040384 | 5121 | - | - | 6267 | - |

With the shortlist the curve is flat from 64K to 1M: the default loses 2 % between 64K and 1.04M,
the previous default 13 %. Op cost (`ninfer_muse_sparse_attention_bench --tokens 1024`, us per
1024-token chunk and global layer, cold L2; x13/1024 gives us per token):

| config | 65536 | 262144 | 1048576 |
|---|---:|---:|---:|
| `top=223`, INT4 attend, no shortlist | 1615 | 2148 | 4324 |
| `top=96`, no shortlist | 922 | 1456 | 3604 |
| `top=96 sl=1024` | 923 | 991 | 1062 |
| `top=128 sl=1024` (default) | 1095 | 1163 | 1234 |

The INT4 attend runs at about 0.084 us per attended key and chunk-layer (about 190 TFLOP/s of
QK+PV work) plus about 66 us; at the default, sparse attention is about 15 us of the about
158 us per token at 256K-1M. The rest (the other 39 layers, projections, MLPs, about 143 us)
alone allows at most about 7.0k tok/s, so 7k needs a faster base, not sparser attention.

Earlier measurements (generic attend kernel, no shortlist, GPU shared with other work), kept for
the exact and `g16` columns:

| prompt tokens | exact prefill tok/s | 8K g64 | 16K g64 (old default) | 8K g16 | 16K g16 |
|---:|---:|---:|---:|---:|---:|
| 31.8K | 5700 | 6210 | - | 6080 | - |
| 65.5K | 4780 | 6070 | 5690 | 5920 | 5550 |
| 127K | 3780 | 5940 | - | 5720 | 5320 |
| 253-262K | 2590-2660 | 5860 | 5430 | 5370 | 5000 |
| 641K | 1130 (earlier session) | - | 5190 | 4570 | 4300 |
| 1.02M | 921 (planning baseline, not re-measured) | 5360 | 4990 | 3990 | 3780 |

With the old default, prefill was 1.2x exact at 64K, 2.1x at 256K, 4.6x at 641K and 5.4x at
1.02M; per-tile scoring bent the curve down towards 1M (four times more with `g16`), which the
shortlist removes.

Plain decode barely changes: 16.5 / 16.7 / 17.0 / 17.7 ms per round at 32K / 64K / 127K / 256K
exact against 17.0 / 16.9 / 17.1 / 17.1 with `g64` (0.2-0.4 ms more with `g16`): the scoring
launches cost about what the shorter key read saves. At 1.02M a sparse round is 17.9 ms (`g64`). DFlash2 verify rounds (8 columns) gain about 10 % at 262144
(23.3 to 20.5-21.2 ms) and nothing at 65536.

### 9.6 Configurations

- Default `top=128,sink=1,local=32,tile=8,summary=64,shortlist=1024` (10304 attended tokens,
  +2.5 % KV memory): +0.006 / +0.012 / +0.021 nats per token at 64K / 128K / 256K, about 6.3k
  tok/s prefill from 256K to 1.04M (1.2x the previous default at 1.04M, 2.4x exact at 256K).
- Fastest within +0.03 at 256K: `top=96,shortlist=1024` (+0.028, 1-1.5 % faster than the
  default), with almost no margin and one wrong digit in a 253K needle run, so not the default.
- More accurate: `top=223` without shortlist (+0.013 at 256K, 6 % slower there, and its scoring
  grows with the context again) or the `g16` / `top=479` points of the older table.
- `shortlist` must be 0 or larger than `top`; with the default shortlist, `top` stays below 1024.
- Tried and dropped: scoring each tile with a subset of its columns (2 of 8: +0.033 at `top=96`,
  1 of 8: +0.052 at 256K, for at most 6 % of Op time); the shortlist gives the same saving at a
  smaller quality cost.
- Below `(sink + top + local) * 64` tokens the mode is exact attention and costs only the summary
  update (and 0.5 ms per decode round); it pays from about 64K tokens up.

### 9.7 Not verified

- No task-level benchmark (long-document QA, code-repository tasks, multi-turn agents) was run;
  perplexity, KL and synthetic retrieval are the whole evidence. Summarisation-like uses that need
  mass spread over the whole context are the expected weak point.
- Exact prefill at 1.02M was not re-run (18 min of a shared GPU); exact retrieval at 641K-1M comes
  from the earlier dense run of the same needle prompt.
- `ninfer_muse_spec_equivalence_test` runs in exact mode only (sparse mode is not expected to pass
  it, section 9.1); the serving paths of sparse mode are qualified in section 9.8. The Op itself
  costs the same per token with two lanes (`--batch 2` at 262144 is 2262 us for the default against
  1163 us with one).
- Vision inputs were not tried.

### 9.8 Serving qualification

`ninfer_muse_sparse_reuse_test <text artifact> [<dflash2 artifact>]` drives the public Engine in
sparse mode with a reduced selection (`top=8,sink=1,local=4`, active above 832 tokens) and audits
the key-summary plane through the `MuseProbe::observe_summary` hook: after every audited global
layer call it downloads the lane's block table, its stored keys and the summary plane, and requires
every summary sub-block at or below the row's last written position to equal the FP64 mean of the
independently decoded keys (INT4 codes with their stored group scales, or BF16). All prefill calls
and a sample of decode and verify calls are audited (worst observed 0.44 of the tolerance). The
scenarios, each for INT4 with 16- and 64-token summaries and for BF16 global KV:

- cold prefill and decode; a turn continuation on the retained prefix; a branch on a shared system
  prompt; slot save, erase, restore and a continuation on the restored session;
- two lanes under KV pressure: a 7.6K-token session spilled to the Host by two 3K-token sessions
  (89 pages out, 88 back) and resumed;
- DFlash-2 K=7 verify blocks on two lanes that share a prefix, and a continuation;
- session files across configurations: an exact server rejects sparse files and the reverse, a
  different summary width or KV dtype is rejected, the same configuration loads in a new Engine.
  Files that differ only in `top`, `sink`, `local` or `tile` load, as intended: those change the
  selection, not the stored state. A file saved under another prefill unit is rejected (the
  sliding rings are sized by it).

What is not equivalent in sparse mode, by construction (section 9.1):

- a prefill that resumes from a reused prefix is not bit-equal to the cold prefill of the same
  prompt unless the reuse frontier is a multiple of the tile width: tiles are counted from the
  first column of each call. The stored summaries are identical; only the selection differs.
  Measured on a 3.6K-token prompt: first-token candidate error 0.15-0.18 against the cold run, and
  8 to 24 of the next 24 greedy tokens equal;
- decode (one column), speculative verify (K+1 columns sharing a selection) and prefill select
  blocks for different column groups, so accepted speculative tokens are those of the verify-block
  selection, not of a one-column decode. Acceptance is unaffected in practice (below).

Serving runs (`tools/bench/run_serve_multi_agent.py`, RTX 4090, INT4, DFlash-2 K=7,
`--kv-capacity auto`, `--host-kv-mib 4096`, GPU shared with other work), all without errors:

| Run | Prefill of the shared prefix | Reused requests, TTFT | Decode per lane | Tokens per round |
|---|---|---|---|---|
| exact, 4 lanes x 262144, 190.7K-token prefix | 49.4 s (3.86K tok/s, unit 2048) | 0.42-0.56 s | 84-130 tok/s | 2.79 |
| sparse, 4 lanes x 262144, same prompts | 33.3 s (5.73K tok/s, unit 1024) | 0.39-0.50 s | 96-155 tok/s | 2.78 |
| sparse, 4 lanes, default explicit 262144-token KV | 32.3 s | 0.25-8.3 s (Host spill between lanes) | 107-180 tok/s | 2.88 |
| sparse, 8 lanes x 131072, 123.6K-token prefix | 22.0 s (5.63K tok/s) | 0.46-1.06 s | 90-156 tok/s | 3.09 |
| sparse, BF16 global KV, 2 lanes x 65536, 59.8K prefix | 10.0 s (5.97K tok/s) | 0.20-0.24 s | 108-184 tok/s | 3.00 |

The `mixed` scenario (two 2500-token decodes on the reused prefix, a cold 44.8K-token request and
a returning request) also completed in sparse mode at 4 x 262144 and 8 x 131072.

Slot save/restore through the HTTP route (`--slot-save-path`, 4 lanes x 262144, INT4, DFlash-2 K=7):
a 123,736-token sparse session saves in 0.82 s (1,026 MB); a restarted exact server refuses the file
with 400 `slot_restore_failed` ("session snapshot KV configuration does not match the server"); a
restarted sparse server restores it in 0.79 s, and the next turn reuses 123,734 of 123,754 prompt
tokens and returns the same greedy answer as the same turn on the original server.

Shared prefixes across restarts (`--prefix-save-path`), `run_serve_multi_agent.py --scenario shared`
with 4 agents, 64 output tokens and a 191,278-token prefix, server flags `--max-context 262144
--max-concurrency 4 --kv-dtype int4 --spec dflash2 --draft-tokens 7 --host-kv-mib 4096 --kv-capacity
auto --global-attention sparse` (automatic unit 1024). Every row is one new server process:

| Start | TTFT of the 4 agents | Prefix file |
|---|---|---|
| without the option | 29.55-29.97 s | - |
| first start with the option | 29.97-30.39 s | saved: 941 MiB, Device copy 0.295 s, write 0.58 s |
| restart, file dropped from the OS cache | 0.84-1.28 s | restored: read 0.50 s, upload 0.099 s |
| restart, file in the OS cache | 0.63-1.07 s | restored: read 0.30 s, upload 0.091 s |

`ninfer_saved_prefix_test` compares greedy tokens: a restored prefix gives the output of the resident
one. A cold prefill is not the reference, because sparse selections depend on where the prefill
starts.

Not covered: `--auto-save-evicted` in sparse mode.
