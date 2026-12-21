# Muse Glimmer attention block Ops

Scope: the attention block of Muse Glimmer 1.5 30B (dense, 52 layers, hidden 6656): per-head QK
normalization, optional RoPE, KV-cache write, sliding-window and global NoPE attention, INT4 global
KV cache, sigmoid output gate. The model, converter, INT4 weight Linear (`q_proj`, `k_proj`,
`v_proj`, `gate_proj`, `o_proj`) and the Program/KV-pool integration are not part of this document's
implementation; section 8 lists what the integration still has to do.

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
   accumulation; an FP16-accumulate `P V` for them was not built.
6. Contexts above 2^24 positions are rejected; 1M-token (model limit) paged addressing uses 32-bit
   `position>>6` and 64-bit element offsets; benchmarked to 1046528, oracle-qualified to 100000.
