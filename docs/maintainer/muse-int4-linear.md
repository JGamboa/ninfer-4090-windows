# Fractional-Q4 x INT8 linear (Muse Glimmer INT4)

Authority for the Op contract is `include/ninfer/ops/linear_fq4.h`. This note records the stored
weight layout (the contract a converter must produce), the algorithm, and the qualification and
performance evidence for the sm_89 implementation in `src/ops/linear_fq4/`.

## Format

Meta's `fractional_q4` weights: `W[N,K]`, group size 256 along K,
`W[n,k] = (q[n,k] + offset[n,g]) * scale[n,g]`, `q` in 0..15, `g = k / 256`, FP16 `scale` and
FP16 fractional `offset`. Activations are dynamic per-token symmetric INT8
(`scale = fp16(max(amax/127, 2^-24))`, `q = clamp(rtne(x/scale), -127, 127)`). Output is BF16.

Requirements: `K % 256 == 0`, `N % 16 == 0` (all Muse shapes satisfy this).

### Stored planes (`ops::Fq4Weight`)

| plane | dtype / shape | content |
|---|---|---|
| `codes` | uint8 `[N, K/2]`, row-major | byte `j` of row `n`: low nibble = `q[n,2j]`, high nibble = `q[n,2j+1]` |
| `scale_offset` | uint32 `[N, K/256]`, row-major | bits 15:0 = binary16 bits of `scale[n,g]`, bits 31:16 = binary16 bits of `offset[n,g]` |

`codes` is byte-identical to the checkpoint `weight_packed`. `scale_offset` is the only
conversion: for every `(n,g)` pack `weight_scale[n,g]` and `weight_offset[n,g]` as
`uint32(scale_bits) | uint32(offset_bits) << 16`. Both planes are dense, unpadded and must be
16-byte aligned; no runtime repacking happens. Row order is whatever the model chooses (the
checkpoint's half-split q/k row order is a model concern). Concatenating several projections along
`N` (for example gate and up, or q/k/v/gate) is allowed: the Op only sees `N`, and one launch
keeps every SM on the weight stream where a 256-row projection alone occupies 16 of them.
`linear_fq4_split` runs such a parent as one GEMM and writes consecutive row ranges (multiples of
128 rows, at most four) into separate dense `[N_p,T]` outputs; a CTA's row tile never straddles a
range, so the kernel only selects the output base per 16-row tile.

### INT8 activation (`ops::Int8Activation`)

Produced by `quantize_activation_int8` and consumed by `linear_fq4`: `q` I8 `[K,T]`, `scale` FP16
`[T]`, `group_sum` I32 `[K/256,T]` (exact integer sum of each token's 256 quantized values). Inside
each aligned run of 8 consecutive elements `e0..e7` the bytes are stored `e0,e2,e4,e6,e1,e3,e5,e7`
so that the two 32-bit words of a unit are the B operand registers of the INT8 MMA. The permuted
layout is part of this struct's contract; callers that need the logical order must undo it.

## Math and exactness

Per output element, per 256-group, with `acc = sum_k q_w * a` (exact INT32, at most
15*127*256 < 2^20) and `S = sum_k a` (exact, `group_sum`):

    out[n,t] = bf16( scale_a[t] * sum_g scale_w[n,g] * (acc_g + offset_w[n,g] * S_g) )

The fractional zero point is folded through the activation group sum, so the integer MMA only
sees the unsigned codes 0..15. The group combination is FP32; the output is rounded to BF16 once.
The INT8 quantization of the activation is the model recipe and is the only approximation relative
to `sum_k W[n,k] x[k,t]`.

## Kernels

* `fq4_quantize.cu`: one CTA per token; one warp owns one 256-group (lane = 8-element unit), so the
  group sum is one warp reduction. Bit exact with the contract formula (IEEE `x/scale`, `rintf`).
  The fused producers in the same file write the same `Int8Activation` without materializing the
  BF16 intermediate: `rmsnorm_quantize_activation_int8` (pre-norm -> q/k/v/gate input),
  `silu_mul_quantize_activation_int8` (SwiGLU of the gate/up rows -> down input),
  `rmsnorm_residual_add` (`x += bf16(norm(y))`) and
  `rmsnorm_residual_add_quantize_activation_int8` (the residual update chained into the next
  pre-norm and its quantization). One CTA per token; warp `w` owns groups `w, w+W, ...` and keeps
  its units in registers between the reduction pass (sum of squares / amax) and the store pass
  (8 warps x 4 groups up to K=8192, 32 warps x 3 groups up to `kFusedQuantizeMaxK` = 24576). The
  BF16 intermediate is rounded in registers exactly where the unfused Ops store it, and the
  quantization tail is the shared exact routine, so the INT8 result is the contract formula applied
  to that BF16 value. They serve every `T` (decode included); all are memory bound at prefill
  (about 1 TB/s of operand traffic).
* `fq4_gemm.cu`: one templated kernel on `mma.sync.m16n8k32.s8` (sm_89). Weight rows are the MMA M
  axis, tokens the N axis, K order is permuted identically in A and B (dot products are order
  independent). Thread `(g,t)` of a quad loads one 16-byte vector (32 weights) of rows `g` and
  `g+8` per 128-weight chunk straight from global memory (`ld.global.nc.L1::no_allocate`), splits
  the nibbles with two AND/shift ops (`lo` -> a0/a1, `hi` -> a2/a3) and feeds four MMAs; the
  matching activation words come from the permuted INT8 layout. No dequantization to FP16. Per
  group the INT32 accumulator is zeroed and folded into FP32 as above. The decode routes read
  their fragments straight from global memory (no shared memory staging) and double buffer the
  group fragments in registers.
* Routes (private, by `T` and `N`): `T<=8`, `<=16`, `<=32` use 16 rows x 8*NT tokens per
  CTA with 8, 8, 4 warps splitting K (reduced through shared memory). `33<=T<256` (wide decode:
  several lanes of a DFlash2 verify round, and prefill tails) uses 32-token tiles: 128 rows x 32
  tokens per CTA, 8 warps of 16 rows x 32 tokens over the whole K, group fragments double
  buffered in registers; the token tiles of one row tile are adjacent in the grid, so the weight
  rows come from DRAM once and from L2 for the other token tiles. With fewer than 2048 rows a
  128-row tile leaves most SMs without a CTA: `T<=64` then keeps 16 rows x 64 tokens with 4 warps
  splitting K, and `65<=T<256` uses 64 rows x 32 tokens.
* Prefill route (`fq4_gemm_tiled_kernel`, `T>=256`): 128 rows x 128 tokens per CTA, 8 warps
  (2 x 4, each 64 rows x 32 tokens), full K per CTA. A double-buffered cp.async pipeline stages one
  256-weight group per stage in shared memory: 128 bytes of A per row and 256 bytes of B per token
  (A unit index XOR 4 on odd rows, B unit index XOR 1 on odd rows, so the LDS.128 fragment reads
  are bank-conflict free), plus the group's scale/offset words and group sums (4-byte cp.async,
  two slots). The INT32 group accumulators restart from zero and the fold is
  `f += scale * (float(acc) + offset * group_sum)`: one I2FP (exact, the sum is below 2^24) and two
  FFMA per accumulator. On sm_89 every FMA-pipe instruction (FFMA, FADD, FMUL, IMAD) takes issue
  time from the INT8 MMAs while I2FP and the integer ALU (LOP3, IADD3) barely do (see the
  instruction-cost table below), so this replaced the former bias seed `0x4B400000` (accumulator
  read as the FP32 `1.5*2^23 + sum`), whose bias removal was an FADD.

  A warp walks a group as 8 passes (one 16-row tile over one 128-weight chunk: 16 MMAs fed from
  registers). The two A vectors of the next pass are loaded at the start of the current one and
  the eight B vectors of the next chunk behind the last MMAs that use the current ones, so no MMA
  waits for a shared-memory load. The only barrier of a group stands before its last pass, when
  every warp has read the whole stage; that pass prefetches the first vectors of the next group.
  The 16 operand copies of group `g+2` are issued one per MMA step (4 in the last pass of group
  `g`, 12 in the first chunk of group `g+1`) and the scale words of group `g+1` right after the
  barrier of group `g`. The accumulators of group `g` are folded in the first chunk of group
  `g+1`, each tile right before the MMA that restarts it.

  ptxas reorders freely inside a basic block, and three of its choices cost throughput here, so
  the source pins them with data dependencies on a run-time zero (`k & 1`): the seed of a
  restarted accumulator depends on the folded value (otherwise the fold sinks below the MMAs,
  both accumulator generations stay live and the kernel spills; a spilling build measured -9%); each
  spread copy depends on the MMA it follows (otherwise the copies are hoisted into one burst);
  and every flag of a pass is a compile-time constant, with the first/last groups peeled off the
  loop (a run-time `fold` or `last group` test splits the group into basic blocks and predicates
  the MMAs). Operand addresses are 32-bit byte offsets from the plane bases, one register each
  instead of a spilled 64-bit pointer per copy. 254 registers, no spills, 98 KB shared memory,
  one CTA per SM.

  A partial last row or token tile is shifted back inside the extent and stores only its own
  rows / tokens, so no load is clamped; the route therefore needs at least one full tile in each
  direction (64 rows, 128 tokens) and operand planes below 4 GiB, and anything else falls back to
  the register tiles. Token tiles of one row tile are adjacent in the grid so each weight tile is
  read from DRAM once and re-read from L2 by the other token tiles. When the grid would cover at
  most half of the SMs (`2 * ceil(N/128) * ceil(T/128) <= SM count`: 256 rows at any `T`, 4096
  rows at `T=256`) the same kernel runs as a 64 x 64 tile (8 warps of 32 x 16, 49 KB, two CTAs
  per SM): four times the CTAs at twice the operand bytes per MAC. Measured crossover: the small
  tile wins at 64 large-tile CTAs (+40..48%) and loses at 104 (-8%). A large grid whose last wave
  fills at most half of the SMs (6656 rows: 832 CTAs = 6.5 waves at `T=2048`) is split by rows:
  the whole waves run as 128 x 128 tiles and the remaining row tiles as a second launch of 64 x 64
  tiles (`row_begin` / `row_end` in the launch arguments). The kernel selects the output matrix
  of `linear_fq4_split` per row tile, so the attention parent is one launch (two with a split
  last wave) instead of one per projection.
## Qualification (`tests/ops/test_linear_fq4.cpp`, ctest `ninfer_linear_fq4_test`)

Test-owned fixtures generate random packed planes (including all-0 and all-15 rows, positive
offsets, scale at the FP16 floor 2^-24), decode them independently into FP64, and compare:

* quantizer: exact (scale bits, every INT8 value in logical order, every group sum), K in
  {256, 6656, 19968}.
* `linear_fq4(Int8Activation)` against the FP64 dot of the decoded weight with the dequantized
  INT8 activation: pointwise `2^-8*1.01*|ref| + 2e-4*max|ref|` and normwise rel-L2 <= 2.5e-3 (BF16
  output rounding only); measured max rel-L2 2.1e-3, max pointwise criterion ratio 0.87.
* `linear_fq4(BF16 x)` (quantize + GEMM) against the FP64 dot with the BF16 input: the activation
  quantization error is modelled (std `scale_t * sqrt(sum_k W^2 / 12)` per element); pointwise
  within 6 sigma + BF16 half-ulp, aggregate rms error <= 1.3x expected; measured 0.24..1.15
  (token mixes include outlier channels, an all-zero token and a one-hot token), worst pointwise
  0.86 of the cap. The two-step and convenience routes agree bit for bit.
* the whole output is checked for unwritten (NaN-prefilled) elements and for writes past the end.
* `linear_fq4_split` against the same FP64 dot, part by part (rows on both sides of every part
  boundary are always compared; each part buffer has its own guard): the attention parent
  8704x6656 as `[4096, 256, 256, 4096]` for `T` in {1,5,9,17,33,64,65,200,256,257,300,1000,2048}
  (every register route and the tiled prefill route), 512x512 as `[128, 384]` up to `T=1500`,
  6656x6656 as `[128, 6400, 128]` at `T=2048` (parts inside the split last wave) and a single
  part.

Shapes (N x K): 4096x6656 (q_proj / attention gate), 256x6656 (k_proj / v_proj), 6656x4096
(o_proj), 19968x6656 (mlp gate / up), 6656x19968 (mlp down), 202048x6656 (lm_head, partial last
row tile). `T` in {1,2,3,4,8,17,64,200}, plus 9, 16, 32, 33, 65 (route boundaries) on the q, k/v and
gate/up shapes, `T` in {255, 256, 257, 300, 1000} on the five layer shapes (last register-route
`T`, then the tiled prefill route with both tile sizes and exact / shifted partial token tiles),
`T=1000` on 6656x4096 and 6592x4096 (row-split launch, shifted last row tile), `T=2048` on
gate/up, down and 4096x512, and the edges of the tiled route: 64 and 96 rows (one 64-row tile,
shifted second tile), 48 rows (register fallback), 144x512, 2000x256 (one group). Rows compared:
all rows up to N=512, otherwise 16 first, 16 last and 64 random (sampled, with the full output
checked for finiteness). Not covered: CUDA graph capture of the public entries (the benchmark
replays them as graphs), `T` > 2048 and operand planes of 4 GiB or more (register fallback) in
the test.

Fused producers: an independent FP64 oracle evaluates the unfused chain (RMSNorm with the
unit-offset weight, SwiGLU, residual add) per token. The BF16 intermediate is only known up to its
rounding, so the check is interval based: the stored FP16 scale must lie in the range implied by
`amax * (1 +- 2^-8 * 1.01)`, every code must lie in the range the interval allows for
`rtne(v/scale)`, the peak element must be +-127, every group sum must equal the exact integer sum
of the stored codes, and the aggregate dequantization rms must stay within 1.2x of the expected
quantization noise. `rmsnorm_residual_add` is checked pointwise against the FP64 result within
the BF16 rounding bound. K in {256, 6656, 8192, 19968, 24576}, `T` from 1 to 200, strided
gate/up row ranges included.

## Performance (RTX 4090, CUDA 13.4, cold L2 (256 MB flush), CUDA Graph replay, median of 40)

Streaming-read control on a 1 GiB buffer: 910 GB/s ("achievable"). `ctrl_us` is a plain streaming
read of the same bytes. GB/s counts both weight planes. The GPU was shared with other jobs during
development; the table is from an idle-GPU run (8% utilization at start).

| shape | T=1 us (GB/s) | T=8 us | T=32 us | T=64 us | T=512 us (TOPS) | T=2048 us (TOPS) |
|---|---|---|---|---|---|---|
| q_proj 4096x6656 | 25.7 (548) | 26.6 | 27.7 | 38.1 | 94 (296) | 359 (311) |
| k_proj 256x6656 | 7.2 (123) | 7.2 | 10.2 | 16.4 | 44 (40) | 53 (131) |
| o_proj 6656x4096 | 25.6 (549) | 25.8 | 28.7 | 37.9 | 108 (260) | 349 (320) |
| mlp gate/up 19968x6656 | 92 (744) | 93 | 96 | 125 | 418 (326) | 1616 (337) |
| mlp down 6656x19968 | 93 (735) | 94 | 99 | 141 | 458 (297) | 1592 (342) |
| lm_head 202048x6656 | 745 (930) | 758 | 781 | 840 | 4011 (343) | 16309 (338) |

* The table above is event-timed around a one-kernel graph replay, which also measures the
  start-up of the replay (10 to 25 us on this card and driver). That start-up, not a kernel ramp
  or tail, is the "14-20 us per launch" seen on the 14..66 MB matrices: inside a decode round the
  same kernels have no such cost. `--in-graph` times the launch as an interior node of one graph
  (2..16 back-to-back launches on separate copies of the weight planes, together larger than the
  L2) and matches the per-kernel times of an nsys trace of a real decode round within 2%:

  | shape (in graph, us) | T=1 | T=8 | T=16 | T=32 | T=33 | T=64 | T=128 | T=255 | control |
  |---|---|---|---|---|---|---|---|---|---|
  | q_proj 4096x6656 | 17.4 | 17.6 | 18.5 | 18.9 | 21.4 | 22.1 | 23.9 | 42.5 | 19.7 |
  | k_proj 256x6656 | 4.4 | 4.5 | 4.9 | 6.9 | 10.1 | 11.7 | 15.0 | 14.9 | 3.1 |
  | o_proj 6656x4096 | 17.5 | 17.7 | 18.0 | 18.8 | 18.5 | 18.6 | 26.7 | 49.3 | 19.7 |
  | mlp gate/up 19968x6656 | 75.2 | 75.5 | 76.9 | 77.8 | 84.5 | 85.8 | 105.6 | 202.9 | 76.6 |
  | mlp down 6656x19968 | 76.5 | 78.9 | 79.6 | 81.3 | 88.3 | 89.1 | 119.4 | 222.1 | 76.6 |
  | lm_head 202048x6656 | 759 | 762 | 764 | 769 | 795 | 789 | 1061 | 2018 | 744 |

  `T<=32` is at the DRAM bandwidth (94..113% of the same-payload streaming control, 800..910
  GB/s). In a real decode round (nsys, `T=1`) the fq4 GEMMs take 15.0 ms for the 13.7 GB they
  read, 915 GB/s: decode time beyond that is the elementwise kernels between them (RMSNorm,
  quantization, attention), not the weight stream.
* Wide decode (`33<=T<=64`, several lanes of a DFlash2 verify round) costs 0..16% over `T<=32`
  (second token tile: the weight rows are re-read from L2 and the MMA work doubles). The previous
  routes (16 rows x 64 tokens with K split, and 128 rows x 64 tokens with 32 x 32-token warps and
  no prefetch) took 27.5 / 30.5 / 106.1 / 132.0 / 805 us at `T=64` for q / o / gate-up / down /
  lm_head and 40.6 / 27.1 / 106 / 120 at `T=128`, i.e. `T=64` is now 20% / 39% / 19% / 33% faster.
  An ncu trace of the register-only tile at `T=64` shows the SMs 31% busy, the tensor pipe at 8%
  of its peak and the warps waiting on global loads: the limit is the number of load requests the
  L1/LSU serves (two 16-byte activation loads per 32 weights per warp), not the MMA rate, so
  tiles that give a warp more tokens per weight byte (64-token warp tiles, deeper register
  prefetch, more CTAs per SM with a short weight ring) were all slower than 32-token tiles with
  one CTA per SM. Shared-memory staging of a 64 x 64 tile (the prefill kernel instantiated at
  that size) ties on the large shapes and loses on `T` that is not a multiple of 64.* Prefill (`T>=256`, shared-memory tiled route), T=1024: q_proj 436, o_proj 347, gate/up 468,
  down 375 TOPS INT8-equivalent (2*N*K*T / time), against 298 / 296 / 329 / 328 for the previous
  register-only 128x64 tile; the pure-MMA ceiling measured on this card is about 680 TOPS.
  (An early diagnostic reported +0% without the group fold; a later one on o_proj `T=2048`
  measured +26% without the fold and +4.5% without the cp.async wait and barrier, see "Where the
  rest goes" below.) Wave quantization costs the 6656-row shapes at
  `T=1024` (416 CTAs on 128 SMs); `--prefill-chunk 2048` removes most of it. For `65<=T<256` the
  register-only tile is faster than the 128-token tile (measured crossover about 200), so
  the shared-memory route starts at `T=256`.
* Prefill, current kernel against the previous one (burst issue at the group barrier, A and B
  loaded per chunk, fold at the group end), same binary harness and session, TOPS at
  `T=512 / 1024 / 2048`: q_proj 433/454/470 -> 419/470/491, o_proj 345/413/438 -> 341/423/449,
  gate/up 454/465/476 -> 470/490/503, down 359/440/444 -> 393/476/490 (+3..+10% from `T=1024`;
  a single wave such as q_proj at `T=512` is 3% slower, the standalone 256-row 64 x 64 launch
  3..5% slower). The run-to-run spread of this benchmark is about 4%. End to end
  (`ninfer_bench`, text artifact, BF16 KV, `--prefill-chunk 2048`, 3 repetitions): 3.5K tokens
  7006 -> 7295 tok/s, 15.6K 6443 -> 6642, 64K 4978 -> 5056. Running the attention parent as one split
  launch instead of one launch per projection is neutral end to end (7317 / 6648 / 5052).
* Where the rest goes (standalone harness, gate/up `T=2048`, pure-MMA roof 680 TOPS with 8
  warps): the kernel without its cp.async copies runs at 560, without the barrier and its wait
  at 538, against 489 with both; three FFMA per MMA cost the roof 11% by themselves (an FFMA
  takes pipe time; one LDS.128 per four MMAs does not; FADD does too, see the instruction-cost
  table below), which is why the fold is kept
  in one block per pass instead of being interleaved. ncu: L2 at 60% of its peak throughput, so
  the kernel is not L2 bound; the tensor pipe is about 70% busy.
* Copy schedule (2026-12-21, RTX 4090, `T=2048`, interleaved A/B of two binaries, two rounds,
  run-to-run spread under 1%): the 128 x 128 tile used to issue four copies right after the group
  barrier, where all eight warps also reload their operands from shared memory (ncu: that tail is
  about 12% of the loop's warp samples, mostly `stall_mio`). Issuing every copy of group g + 1 in
  the first chunk of group g, three per pass, and none behind the barrier: q_proj 471 -> 485,
  attention parent 462 -> 481, o_proj 429 -> 440, gate/up 482 -> 506, down 471 -> 507 TOPS
  (+2.4..+7.8%, +5.4% FLOP-weighted: 470 -> 496). The 64 x 64 tile (6656/8704-row tails) keeps its
  four copies behind the barrier: without them o_proj, the attention parent and down lose 2..3%.
  Spreading the copies over six passes (two per pass, two passes of chunk 1) is 7% slower: the
  late copies make the barrier wait. End to end (`ninfer_bench`, text artifact, INT4 KV,
  `--prefill-chunk 2048`, 3 repetitions, GPU shared with other jobs between runs): baseline
  7527 / 6940 / 5786 tok/s at 3.5K / 15.9K / 64K, new kernel 7729 / 7168 / 5851 and
  7539 / 7077 / 5798 in two runs (+0.2..+3.3%).
* The fold is not a placement problem (same session): folding each tile in the passes right after
  its last MMA with the scale words two groups ahead (no extra shared memory: the words needed
  after the recycling barrier stay in registers) measured 0% (ncu identical); additionally tying
  each fold step to an MMA result -1%; spreading the units evenly over six passes -2..-3%; a
  constant restart seed (dropping the `f & opaque_zero` dependency) spills 200 B. The SASS shows
  why: ptxas regroups the folds into blocks whatever the source order. A microbenchmark (8 warps,
  64 MMAs then a block of N FFMA per warp, half the warps phase-shifted or not) gives 641 / 601 /
  515 / 447 TOPS for N = 64 / 128 / 256 / 512 independently of the shift and of 4, 8 or 16 warps:
  FP32 instructions do not overlap the INT8 MMAs of other warps on the same SM sub-partition, so
  the fold costs its FP instruction count wherever it is placed. Accumulator reuse is not a limit:
  one warp per sub-partition reaches 676 TOPS cycling over 2 accumulators (452 with 1).
* Instruction cost next to INT8 MMAs (2026-12-22, microbenchmark: 8 warps, 16 independent
  accumulator tiles, independent destinations; pure MMA 678 TOPS). TOPS with 1 / 2 / 4 extra
  instructions per MMA: FFMA 655 / 616 / 545, FADD 651 / 610 / 545, FMUL 650 / 609 / 545 (FADD and
  FMUL with an immediate 655 / 632 / 560), IMAD 654 / 626 / 602, IADD3 680 / 665 / 660, LOP3
  680 / 646 / 648; I2FP + LOP3 664 / 638 / 604 and I2FP + FFMA 647 / 604 / 549, i.e. an I2FP costs
  about a quarter of an FADD. The earlier reading "FADD and I2F are free" was an artifact of a
  harness with dependent FP chains and dead conversions.
* Fold with I2FP instead of the bias seed (same session, interleaved A/B of two binaries, two
  rounds, TOPS before -> after at `T=512 / 1024 / 2048`): q_proj 364/436/486 -> 371/447/496,
  attention parent 386/447/482 -> 391/453/489, o_proj 313/397/439 -> 317/399/448, gate/up
  456/485/507 -> 464/495/515, down 381/485/507 -> 388/492/518 (+1..+3%; FLOP-weighted at
  `T=2048` 496 -> 505). The hot loop goes from 128 FFMA + 64 FADD to 128 FFMA + 64 I2FP per 128
  MMAs, 254 registers, no spills; results are bit-identical in exact arithmetic (`acc - bias` and
  `float(acc)` are the same exact value).
* What is left of the fold (same session): the kernel with the fold removed (results wrong,
  timing only) runs at 529 / 524 / 476 / 557 / 556 TOPS on the five shapes at `T=2048`, +6..+8%
  over the I2FP fold, so even a free fold leaves the kernel below 560 and the remaining ~18% to the
  678 roof lies outside it (copies and barrier, nibble split, address IMADs, prologue/epilogue,
  waves). Two FFMA per accumulator is the floor for the exact formula: the offset term
  `offset * group_sum` is unique per (row, token), and computing it once per tile on tensor cores
  (split BF16/TF32 products over the groups) costs 8..12% of the MMA time, more than its FFMAs.
  Measured and not kept: a zero seed as a constant (`RZ`: 35 local stores in the kernel), a seed depending on the
  converted sum or on the offset-adjusted sum so that the scaling FFMAs leave the restart chain
  (both spill), and `u = fma(scale, acc, -scale*1.5*2^23)` with a precomputed `scale*offset`
  (exact products, but 16 more FMULs per group and the same FFMA count).
* Per-CTA fixed cost (16384-row shapes, 16 integer waves, `T=2048`): 421 / 467 / 491 / 490 / 494
  TOPS at K = 2048 / 4096 / 6656 / 13312 / 19968, so a persistent or stream-K kernel could recover
  at most about 1% at K=6656 and about 5% on o_proj (K=4096); not done.
* Measured and not kept: both chunks of A and B in registers (255 registers, the spilled cp.async
  pointers cost 9%); a lazy fold serialized between two MMAs (-3..-5%); folding each pass behind
  the MMAs of the next one (-6..-10%); two or three copies per MMA step (+2..-7%); B copies before
  A copies (same); passes over two 16-row tiles for the 64 x 64 tile (-1..-6%); dropping the nibble
  split as a diagnostic (+1%: not worth a format with pre-split nibbles). Not possible on sm_89:
  a 256 x 128 tile or 16 warps per CTA (the accumulators and results of 8 warps already need the
  whole register file) and two 128 x 128 CTAs per SM (98 KB of the 100 KB each).
* `--prefill-chunk 4096` gives integer waves for every layer shape (13, 39 and 17 waves) and one
  chunk for a 3.5K prompt: 7295 -> 7486 tok/s at 3.5K, 6642 -> 6639 at 15.6K, 5056 -> 5022 at
  64K, for 311 MiB more workspace. 2048 stays the default; 4096 only pays for prompts of a few
  thousand tokens.
* Ceiling: the linear layers are 50.3 GFLOP INT8-equivalent per token. At the 680 TOPS roof they
  alone take 74 us per token (13.5K tok/s with nothing else), and the non-GEMM prefill work
  measured today (attention, elementwise: about 26 us per token at short context) puts
  short-context prefill near 10K tok/s at the roof; 15K tok/s is beyond this arithmetic on this
  card.* Fused producers at `T=2048`, K=6656 (nsys, inside a prefill): norm + quantize 24 us, residual +
  norm 59 us, residual + norm + next norm + quantize 54 us, SwiGLU + quantize of the 19968 hidden
  rows 203 us (reads 164 MB, writes 41 MB). End to end the three fusions took the 15.6K-token
  prefill from 2538 to 2409 ms of kernel time.
* Quantization kernel: BF16 `[K,T]` -> INT8 costs about 3..7 us per call at decode and about 12 us at T=512
  (the `e2e_us` column of the benchmark minus the GEMM time).

Benchmark: `ninfer_linear_fq4_bench [--t-sweep ...] [--shape N,K] [--repeat N] [--in-graph]`.

## Not done

* The stored format is registered (`QType::FQ4_G256_FP16`, `QuantLayout::Fq4RowK256`,
  `fq4_g256_fp16` / `fq4_row_k256_v1`; [Muse Glimmer model](muse-glimmer-model.md)): `ops::fq4_weight`
  adapts a bound `Weight` to `Fq4Weight`, `ops::linear()` dispatches the qtype (A8 policies only) and
  `ops::embedding()` gathers fq4 rows. The Op itself still takes `Fq4Weight` planes directly.
* Concatenated-N is `linear_fq4_split` (one launch, several output matrices). Interleaving the gate and up rows in the converter would let the GEMM
  epilogue apply SwiGLU and skip the 2N-row BF16 intermediate (about 2% of a prefill); it needs a
  re-conversion.
* The post-MLP residual + norm is not chained into the next layer's norm + quantize (crosses the
  layer boundary; about 0.5%).
* Only sm_89 was built or run; the kernel uses plain `mma.sync` and is valid on sm_80+.
