# Dead ends

Approaches that were built or measured and did not pay, with the measurement and the reason. Check here before retrying one. Numbers come
from the hardware of the time (4x V100, power caps as noted); relative results are what matter.

## Speculation and drafting

* **Drafter adaptation (LoRA on the DFlash2 drafter), first attempt, GLM.** Trained on recorded Claude Code sessions (Claude's text, not the
  served model's) with 768-position contexts and served through an unmerged adapter path. +20% tokens per round live on agent turns, but
  decode tok/s was flat: the adapter added 2-5% to every round, and the survival-based depth controller answered the higher acceptance with
  longer, more expensive blocks. Simulated at the true 2048 context the gain was +7%, chat about 0.
* **Drafter adaptation, retry, Qwen3.8-27B.** The served model's own sessions (480 chat prompts, 469 Claude Code agent turns from
  `tests/agentic`), full 2048-position taps, adapter merged into FP16 weights so it costs nothing per round. Paired round simulation on
  held-out turns: hard-label CE adapter agent -0.7% [-1.6, +0.4], chat +3.4%; on-policy distillation (target top-16 recorded by `tap_spool`,
  forward KL on accepted rows, reverse KL from the first rejection, anchors from the drafter's own rollout) agent +0.8% [+0.1, +1.7], chat
  +2.9%. The released drafter is already trained on its target's outputs; without a domain shift there is nothing to adapt to.
* **Survival-cut depth (`spec_depth`) on the 27B and Flash-Next.** It helps GLM (verify cost grows ~2.3 ms per row), but on the 27B a
  7-draft round costs about what a 3-draft round does (35 vs 32 ms), so any cut loses: 0.25 gave -12%. On Flash-Next DFlash2 0.15-0.60
  traded round cost for the same share of tokens. `spec_depth_rate` (expected tokens per measured millisecond) lands within 2% of whole
  blocks on the 27B for the same reason.
* **Candidate re-ranker for the drafter's top-16.** Scores, suffix agreement, n-gram counts and a small MLP over the 16 candidates: walk
  accuracy 72.7% -> 76.6% at best, about +3-5% decode on paper with overlap against `spec_suffix`. The target is in the top-16 91-95% of the
  time, but cheap features cannot close that gap.
* **Better suffix-match policy.** Longest match or voting instead of the last occurrence: under 2% overall; coverage, not the policy, limits
  suffix speculation.
* **Sampled drafts (standard speculative sampling with the drafter's distribution) for sampled requests.** Offline on 147 held-out agent
  turns, against today's argmax drafts: T=1 / top-p 0.95 5.37 -> 5.66 tokens per round (+5.3%, best draft temperature 0.8); T=0.7 / top-p 0.8
  +1.5%.
* **Speeding up the sampled step (T > 0).** Sampled decoding is slower only through speculation's acceptance; the step itself costs the same.
  - Qwen3.8-27B without speculation: 47.3 tok/s greedy against 47.2-47.5 sampled (T=1 / top-p 0.95 / top-k 20, 8K prompts).
  - With DFlash2 the argmax drafts are accepted less often by a sampled target: 5.82 -> 5.69, 6.92 -> 5.90, 5.57 -> 4.55 and 4.06 -> 2.74
    tokens per round, a larger loss on harder prompts.
  - GLM DFlash2 at T=0 against 0.7: 43.1 against 43.2 ms per round, 4.39 against 4.27 tokens per round.

  The top-16 pass, its sync and the penalties (applied on the host over the top-16 candidates) cost nothing measurable. Sampled drafts (the
  entry above) are the only way back.
* **FastMTP-style MTP head retraining on Flash-Next.** It fixes heads whose accuracy decays when reused for later steps. Measured over 5,906
  rounds of Claude Code agent tasks (`/api/stats` `steps`): conditional acceptance 0.825, 0.831, 0.847, 0.857, 0.884, 0.867, 0.875 for
  steps 1-7. No decay to recover; step 1 is the limit.
* **Flash-Next's MTP head with its hidden input normalized over the whole stream stack** (the form of the vLLM implementations, 1Cat-vLLM
  and exllamav3: one RMS over the hc x hidden row of `pre_fc_norm_hidden`, against ours per stream, from llama.cpp's graph). bench_accept
  --mtp, 8 prompts of 256 greedy tokens (the same text with either form): Flash-Next 3.82 -> 3.48 tokens a round with thinking, 5.44 -> 4.76
  without; Qwen4-35B-A3B 2.44 -> 2.50 and 2.59 -> 2.74. The stream stack the head reads, the embedding branch's broadcast add and the
  streams' initial copies match the reference, and both checkpoints store the norm as (1 + w). Each model keeps its better form
  (`Qwen4ExpConfig::mtp_stream_norm`, from the checkpoint's model_type).
* **Longer blocks.** About 28% of agent rounds on the 27B accept all 7 drafts, but a longer block needs a drafter trained for it, and it
  only extends rounds that already succeed.
* **`spec_suffix` on Flash-Next DFlash2.** 166.1 / 160.9 tok/s at 8 / 4 against 165.1 off.
* **DeepInfer-style confidence-scheduled verification (DeepSeek DSpark, one stream).** 32.0 ms per token against 41.4 for fixed blocks,
  the same as a plain threshold; its gain comes from a budget shared across a large batch.
* **GLM DFlash2 joint rounds with the slots' drafts queued** (each slot's block drafted on the device right after the previous one, the verify
  reading the gathered tokens on the device: one host wait a round instead of one a slot). 2 clients 139 / 4 clients 140 tok/s against 138 / 139
  with a wait after every draft. A joint round is 42-44 ms, of which the drafts take about 2.5 ms (the walk's wait on each block's GPU work
  2.1 ms, launching 0.4); the drafts are GPU-bound in turn, so hiding the host waits gains nothing, and drafting all blocks in one drafter
  forward could save at most about half of those 2.5 ms (~3%).
* **A device-side DFly2 draft chain for DeepSeek (the next step's token kept on the GPU, no host merge between steps).** Sized from an nsys
  serving profile (chat turns, one slot): a draft step is 731 us on GPU 0, 621 of them GPU work and about 110 the host's argmax merge and
  launches, so at 3.7 steps a round it could save about 0.4 ms of a 29 ms round (~1.4%). The step is the GPU's: the target's LM head shard
  (one int8 GEMV, 251 us, 41%) and the drafter's NVFP4 projections (135 us).

* **The Flash-Next shared expert rotated over the ranks** (layer L's on rank L mod tp, instead of all on rank 0): the per-rank kernel time evened
  out as intended (rank 0 -88 ms, the others +27 ms over a 4096-token prefill) but the prefill got 4% slower (1826 vs 1758 ms), idle gaps
  appearing on every rank; estimated from the per-layer critical path, moving it at all (rotated or split four ways) is worth about 1%, since
  the slowest rank of a layer is set by the routed experts' imbalance between the contiguous 128-expert blocks.

* **Qwen4-35B-A3B DFlash2 joint rounds verifying 32 rows** (`spec_verify_rows` 32, the fused HC site covering them): C=4 692 -> 653 tok/s,
  C=8 812 -> 831 (code prompt, 512 tokens); 24 rows 663 / 832. A 32-row verify costs 19.8 ms a round against 12.2 for 16, about what the
  uncut blocks win.

* **Qwen4-35B-A3B's DFlash2 drafter in NVFP4, rounded to nearest at load** (`draft_nvfp4`): code prompt C=1 / 2 / 4 / 8 418.8 / 628.1 /
  692.7 / 847.4 -> 427.7 / 618.6 / 732.1 / 853.2 tok/s, 8K-token prompt C=1 227.0 -> 229.5, a prose prompt C=1 201.2 -> 190.9. The
  projections run ~half as long, but acceptance drops where the drafter is least sure (prose); off by default.
* **GLM-5.3-Flash's DFlash2 drafter from its BF16 export instead of the installed EXL3 one** (C=1, three code prompts and a prose prompt, 256
  tokens): as FP16 (the merged FP16 launches) 10-16% fewer tokens a second, its weights four times the bytes; as NVFP4 rounded to nearest
  (`draft_nvfp4`) rounds 0.6-3.6% shorter, but tokens a round fall on three of the four prompts (prose 2.29 -> 2.10): +4.6 / -2.4 / -0.9 /
  -4.9% tokens a second.
* **Queuing a Qwen4-35B-A3B DFlash2 round's next block before the round returns** (the drafter at work while the host hands the tokens on,
  taken by the next round when its slot, anchor and position match): four code prompts at C=1, 568.0 / 513.9 / 529.4 / 578.2 -> 566.9 /
  513.7 / 529.2 / 578.3 tok/s, the same text.
* **Replaying a Qwen4-35B-A3B round's GDN journal on its own stream, beside the next round's draft** (the replay, 57 us a round, joined
  by whatever reads the recurrent state next): four code prompts at C=1, two servers an arm, +0.07 to +0.09%.

## MoE kernels

* **64-row expert tile, first version** (512 threads, 4 row blocks): correct but 30.3 vs 14.7 ms at 1024 rows; it spilled at 128 registers.
  The later 32-row tile at 2 blocks per SM is what shipped.
* **`__launch_bounds__(256,2)` with exact shared memory and a doubled grid**, on its own: 16.5 vs 14.7 ms.
* **64-row expert chunks for the prefill kernel at 2 blocks per SM** (the 64-row tile above 32 rows, chunks of 64 instead of 32, the shared
  memory sized for it): 2.5x slower at 1024 to 8192 rows (4096: 80 vs 32 ms per layer), the tile spilling at the 2-block register budget.
* **Deferred shared-memory stores for the emulated `cp.async`** (loads into registers before the barrier): 19-27% slower; the kernel is
  pinned at 128 registers and spills.
* **L2 prefetch of the B tile ahead of the pipeline:** +8% / -1% / -3% at 512 / 1024 / 2048 rows.
* **Volta-order trellis decode for the MoE prefill kernel by random-access decode:** the shuffle-removed ablation bounds it at 9% of the
  kernel, under 2% end to end. The Volta tile order was built instead at the quantizer (`tile_layout: volta` checkpoints).
* **Transcoding a low-bit EXL3 checkpoint to the Volta order.** The GLM 2.60 bpw re-encode lost the original's Hessian-guided rounding:
  perplexity 4.56 -> 33.3. Volta-order checkpoints are quantized from the original weights (`tests/tools/exl3_quantize.py`).
* **Trellis dequantization (`reconstruct_cols`) with each block looping over strips, the next strip's codes loaded during the decode:**
  2 to 8% slower than a block a strip on every `test_prefill_linear` shape (27B 3-bit gate/up 577.6 -> 617.2 us); the resident blocks
  already hid the loads.
* **Per-expert slices over all ranks for DeepSeek decode with EXL3 packs (`expert_shard`):** rank waiting fell from 40% to 6%, but the fused
  MoE kernels cost per expert slot, not per byte (348 -> 815 ms), so the slowest rank got slower. GGUF experts, whose kernels cost about the
  same per byte at any slice width, run sharded by default. With the int8 MoE tile at every width it is level: decode -3%, verify +2-3%,
  speculative decode unchanged, 340 MiB more per rank of slice tables.
* **A k-sliced EXL3 GEMV of 2 to 16 rows on the fused MoE's tile** (blocks rotating their own input slice, the last block of a column group
  finishing it, no grid-wide barrier): level with the tensor-core GEMV at 3 to 8 rows (both are bound by decoding the stock tile order, whose
  tiles need operand shuffles for the MMA), slower at 9 to 16 (a decode per 8-row half), and at 2 rows 0.58 to 0.91 of the int8 GEMV on smaller
  projections, but a 2-row call then rounds differently from the 1-row decode, which speculative verification needs to match (Flash-Next's
  MTP greedy check failed). DeepSeek-V4.1's verify: 38.8 -> 38.3 ms a round.
* **Load-latency fixes in the fused decode MoE's tensor-core tile on the extended trellis** (GLM's served experts, 2 to 16 rows). The gate /
  up and down kernels read the expert codes at about 20% of HBM bandwidth with one 16-warp block per SM (97 and 87 registers); 35% of the gate /
  up kernel's stall samples wait on the tile start word, which only lane 0 of a 3-bit tile uses, and 11% on the trellis-word ring. All tried
  bit-identically on the sharded layer-3 bench (`bench_moe_prefill`, `BENCH_SHARD=1`): the start words and gain codes prefetched in the ring
  through the read-only path, 17% slower (11% more instructions); the block's activation rows and tile words staged in shared memory, 3%
  slower (load stalls per issue 2.24 -> 1.74, instructions +10%); the tile gain built from its integer bits, level; only the start word in the
  ring, 1.5% faster; an 8-slice ring, 6% slower (126 registers). Removing both load chains with wrong results bounds them at 27-33% of the
  kernels together (each alone 0-12%): the tile is balanced between issue and latency, and what is left needs a restructured tile.
* **Address and gain trims in the same tile at two blocks an SM** (after the tile went to two blocks and an 8-slice unroll): running pointers
  for the trellis words, A fragments and extended-trellis words, and the tile gain built from its integer bits (exact for every code), level
  with the tile they replace (±1%) though they halved the spilled bytes; the tile then issued in 66-69% of its cycles with no pipe above 25%.
* **More warps and other trims in the same tile** (two blocks an SM, 64 registers, all bit-identical on the sharded layer-3 bench). One
  16-column tile a warp instead of two: at three blocks an SM (40 registers) it spilled in the loop and took twice the time, at two it took
  18-27% more (the A fragments, ring and loop of a slice then serve one tile). Lane and row tests dropped from the trellis-word and A loads:
  9% fewer instructions, level. Decode shifts and pair packs moved from the ALU pipe (the busiest, with dp4a) to the FMA pipe: level to 1%.
  After the start words and gains moved to lanes loaded a slice group ahead (the change that paid): the A fragments loaded a slice ahead
  spilled and took 9% more time, an L1 prefetch of the A rows was level, the completion counter fenced once a block instead of once a thread
  was level, and a 4-slice unroll took 6-7% more time than 8.

* **The int8 EXL3 GEMV (sq kernel) at decode-sized 4 bpw shapes in the Volta order (Qwen4-35B-A3B's per-rank projections, 512 to 2048 wide, one
  row).** A launch takes 10 to 13 us for 0.5 to 2 MB of codes: only 16 to 32 (slice x 256-column) units have work, and a working block spends
  about 3.1 us staging its input slice (rotation, max, quantization), 3.3 us in the row loop (issue-bound: ~90 instructions a row a warp on the
  few active SMs), 0.5 us on the completion counter and, in the last block of a column group, 2.6 us in the epilogue. Measured per phase with
  clock64 marks; none of these paid: a minimum slice height of 8 rows (row loop -25%, but the epilogue's per-slice combine grows with the slice
  count and the launch got 10-20% slower) or 32 rows (25-40% slower); a prefetch ring of 4 rows instead of 2 (row loop +30%); a 1024-thread
  variant with four warps a column pair (row loop -13%, staging +25%, launch level); the epilogue's slice loads batched four at a time
  (register pressure, every phase slower, +25%). What did pay: one int8 launch over the projections that share an input (GDN z and qkv,
  attention k / v / q; decode 8.89 -> 8.24 ms at TP=4). At two rows the tensor-core GEMV stays the faster choice, merged or not.

* **Gemma 4 31B (EXL3) projections of one input in one int8 launch** (q / k / v and gate / up, as Qwen4-35B-A3B's): 1 row 13.86 -> 12.84 ms,
  2 rows 20.35 -> 18.21, but the outputs move (1-row chunks: NLL 6.515 -> 6.553; 2 rows: KL 0.0028). The GGUF checkpoints merge two projections
  with the same bits as two launches; the EXL3 ones keep separate launches.
* **GLM's KDA gate projections in the prefill rows kernels at verify rows** (8 rows share each weight row, bit-identical): 32K context, 2 rows
  +5.8%, 4 rows +6.9%, 8 rows +5.0%, 16 rows +0.6%. A block of 8 rows leaves a fraction of the one-row kernels' blocks, and the weights stay in L2.
* **DeepSeek-V4.1's shared expert on a side stream at verify rows:** the 1-row step gains 3.3% (16.56 -> 16.02 ms), but from 2 rows on the
  routed experts fill the GPU and the side stream only competes (2 rows +1.2%, 4 rows +2.4%, 8 rows +1.5%, 16 rows level); it runs beside them
  only in one-row steps.
* **Flash-Next decode attention one block a KV head** (the 6 query heads of a rank reading each selected key row once, the list in up to 64
  chunks; test_sparse_attn at 4, 6 and 8 heads a KV head): level at 32K context (1 row 9.38 / 9.37 ms), slower at verify rows (32K: 8 rows
  +0.8%, 16 rows +1.7%) and at short context (+1-2%). The per-head kernel's 33 us a layer at 32K in an nsys profile was the profiler's cost on
  small kernels, not the attention's.
* **GLM's DSA selection over many blocks a row without `kv_shard`** (QSA's `select_wide`, the same list as the one-block selection, for decode
  rows past 128K tokens): the 160K decode step 18.26 / 18.27 -> 19.06 / 19.02 ms (bench_decode with the wide variant's graph captured before
  timing, `expert_cache=auto`, NVFP4 KV; greedy tokens identical). GLM selects on a side stream beside the kv and latent chain, where the
  one-block selection hides behind them; the wide one's five dependent launches do not.
* **FP32 QSA / DSA indexer scores** (exllamav3 63efe980: FP16 scores tie at the top-k cut, which then goes by pool index): on Flash-Next at
  64K tokens (15K pools a row) the tie group at the cut straddles it in 65% of rows, so 1.45 of the 512 selected pools are picked by index rather than
  score, among pools whose scores agree to FP16. A comparable near-tie change (Qwen4's tensor-core against its scalar scorer) moved KL by 0.0013,
  at the noise floor.
* **Qwen4-35B-A3B / Flash-Next gated residual sharded over the ranks at decode rows** (1Cat-vLLM's HCX idea as two launches after the fused
  all-reduce: a rank its 64 of t's 256 columns from its quarter of the down rows, LL exchange, then its quarter of mixed's columns from its
  slices of the up rows, LL exchange): NVFP4 Qwen4 1 row 6.08 -> 6.55 ms, 8 rows 9.90 -> 11.07, 16 rows 13.34 -> 16.30. At decode rows the
  site's kernels are latency-bound: the gate on a quarter of the bytes took 7.3 against 8.9 us at 1 row, and the up mix grew 10.1 -> 13.6 us
  waiting on the exchanges. 1Cat's gain is the whole site in one kernel (all-reduce, norm, both projections and the exchanges, weights preloaded
  under the waits), not the sharding; a graph node alone costs 1.5-2.1 us on the V100 (1026 of them in a 1-row Qwen4 step).
* **Qwen4-35B-A3B / Flash-Next decode router in one launch** (1Cat-vLLM fuses router, top-k and route plan): logits in 64 blocks (16 slices of
  the hidden size x 64-expert tiles, a row's sums independent of the other rows), each tile's last block its rows' top-k, the last tile's a
  one-pass rank merge and the softmax. bench_router Q4=1: 9.9 against 12.3 us a layer at 1 row, 12.5 against 14.8 at 8, level at 4 and 16
  (~0.1 ms a step); the three ticketed stages cost what the second launch did.
  Superseded by `router_fused` (logits on the tensor cores, the weights read once for all rows, one completion count, a sorted-then-knockout
  top-k): bench_router runs at boost clocks, while in a forward the router runs at the power-capped clocks, ~1.7x its bench time.
* **Qwen4-35B-A3B's shared expert cut over the ranks** (as GLM's and DeepSeek's; NVFP4 slices of 128 columns): 1-row step 6.28 -> 6.42 ms,
  8 rows 10.09 -> 10.27. Rank 0's whole shared expert on its side stream is already hidden: skipping it outright leaves the step at 6.33 / 10.09.
  The other ranks' all-reduce wait in a profile is mostly the first all-reduce of a forward (rank 0 samples the previous token first).
* **INT8 gated-residual weights for Flash-Next and Qwen4-35B-A3B decode** (down and up matrices with a scale per 128 values, the decode kernels
  converting them; test_gr_decode): a 1-row mix 30.1 -> 23.6 us at Flash-Next's width (about 6% of the step), 8 rows -11%, 16 rows +5%; but KL
  against the FP16 weights 0.019 on Flash-Next and 0.015 on Qwen4-35B-A3B (16K tokens), 3.5-5x the 0.0043 of a summation-order change (a scale
  per row: 0.024 / 0.015). The BF16 originals repacked losslessly (sign and mantissa bytes, a 4-bit exponent offset from a per-16 base: 12.5
  bits) would save 22% of the bytes, about 2% of a step.
* **Qwen4-35B-A3B verify blocks (2-16 rows), 2026-12-05.** After the gated residual's split-K gate was opened to its width (d5dd1c1):
  - The router's 16-rows-a-block logits kernel for 2-16 rows: level or slower (bench_router Q4=1: 16 rows 19.1 against 17.2 us a layer; Flash-Next
    21.2 against 19.5). The router weights (1-2 MB a layer) stay in L2, so the per-row re-reads cost little.
  - The gated residual on the tensor cores at verify rows (the prefill path's hi / lo FP16 GEMM pairs at the call's rows, test_gr_decode's third
    timing pass): 61-69 us a mix at 1-16 rows against 23-51 us for the streaming and split-K kernels; the generic GEMM's small-row cost and seven
    launches a mix.
  - More blocks for the split-K kernels at Qwen4's 64 slices (outputs split over 2-3 blocks a slice; the up-mix at one channel pair a thread,
    256 blocks): level or slower (16 rows 53 / 60 against 51 us). They are not occupancy-bound.

* **Qwen4-35B-A3B experts sliced over the ranks** (GLM's `expert_shard` layout: every rank a quarter of every expert's width, NVFP4):
  bench_nvfp4_moe at 8 rows 85 us a layer against 50-80 for the expert-parallel layout's ranks (a slice route costs ~1.2 us against ~2.7
  for a whole expert); 16 rows 131 against 121. The balance gain goes to the per-expert cost of the narrow slices. Also with a down projection
  that sums one output tile's routes of every expert in one block (no partial buffer or completion count): 8 rows 90 us, 16 rows 124. The
  imbalance it would remove is measurable (the HC site after the experts waits ~10 us a layer at 8 rows), but a rank's ~57 expert slices
  cost more than its ~16 whole experts of the same bytes.
  Measured again after the fused router (its last block building the dispatch), in the forward (bench_decode, Qwen4 NVFP4): with the
  gate / up kernel at three blocks a multiprocessor and a narrow-slice down kernel (a warp a 32-column tile and expert over all of K, the
  tile's last warp summing the routes), 8 rows 7.51 -> 7.69 ms, 4 rows 6.81 -> 7.01, 1 row 5.51 -> 5.69. With balanced experts rank 0 becomes
  the late rank (its shared expert's side stream, join and gated add: the other ranks wait ~8 us a layer at the next site); without any shared
  expert (timing only) the sliced forward is still 7.49 against the expert-parallel one's 7.41 ms.
  The slice kernels since (`expert_shard=1`, NVFP4MoE::forward_slices, the shared expert a route of every rank) leave the layout level:
  bench_decode 1 / 4 / 8 / 16 rows 4.94 / 5.94 / 6.83 / 9.85 -> 4.86 / 5.86 / 6.82 / 10.04 ms, prefill 8K tokens -2%. In-graph stamps at 8 rows:
  the expert-parallel ranks 38.8 us a layer on average, 46.8 for the slowest rank of a layer; the sliced ranks 47.7 to 48.7 (gate / up at
  parity per byte, the per-route down ~5 us slower than the expert-parallel one). bench_nvfp4_moe on random routes overstates the slices
  (8 rows 52.6 against a slowest rank of 66.9 us): a verify block's tokens share experts, which the expert-parallel kernels group by.
  Tried for the slice down, all slower in-graph at 8 rows: grouping an expert's routes through the dispatch (its tile read once, up to 8
  routes as MMA rows; 57.7 us, the per-item dispatch / table / weight loads in series and 116-126 registers), the expert-parallel down
  kernel at one warp a block (57.2 us). The gate / up chain fully unrolled (2760 instructions) was level with a rolled one: half its stalls
  were instruction fetch.
* **Qwen4-35B-A3B's shared expert sliced over the ranks** (`shared_slice`, as GLM / DeepSeek): every rank's side stream then carries the
  latency-bound chain of four small projections beside the router and the experts. bench_decode 1 / 8 / 16 rows 5.89 / 8.67 / 11.55 ->
  6.00 / 8.86 / 11.71 ms. Without the shared expert at all (timing only) the forward is 0.21-0.24 ms shorter, the bound for fusing it into
  the expert kernels.
* **DeepSeek-V4.1's decode router in one tensor-core launch** (GLM's fused sigmoid router with DSV4::route's sqrt-softplus scores, vision
  bias and permutation; hidden 5120, 384 experts): bench_router DS=1 14.2 -> 13.2 us a layer at 1 row and 19.2 -> 15.4 at 8, but bench_decode
  1-row decode 16.53 -> 16.86 ms and 2 to 6 rows +1.5% (8 rows level): the 120-block launch with its serial tail runs beside the shared
  expert's side stream, which the two small kernels left room for.
* **Decode router (softmax top-k) in one launch** (the last block of a row's k slices sums them in slice order, the last tile selects with
  one warp; routes bit-identical), also with the weight tile staged by the whole block, and a multi-row logits kernel (a block per tile and
  k slice for all rows): 14.5 -> 14.5-15.8 us a layer at 8 rows (bench_router Q4=1). The serial tail of sums and selection inside one call
  costs what the second launch did. Superseded by `router_fused` (see the entry above).
* **NVFP4 skinny kernel with a warp's groups prefetched** (codes, scales and activations of up to 8 groups loaded before the math): slower
  at every shape (8 rows, 2048 x 2048: 7.68 -> 8.81 us). At 16 rows the cost is the activation loads (each instruction touches 8 rows K x 2
  bytes apart; without them 16 rows cost what 8 do), which shared-memory staging or shuffles only move, the m8n8k4 operand needing each
  value in four lanes.
* **The fused HC site's down-projection partials on the tensor cores** (m8n8k4, FP16 hi / lo halves of the FP32 operand, the weights
  staged in shared memory): bench_decode 1 / 8 / 16 rows 5.89 / 8.66 / 11.53 -> 6.23 / 8.85 / 11.38 ms; the staging and the operand
  conversions cost more than the FMA chains at 1-8 rows.
* **Qwen4-35B-A3B's routed shared expert owned per row** (the rank with the fewest of the row's own routes, so a row's MoE bits would not
  depend on the other rows; `.agents/wip/shared_owner_per_row.patch`): bench_decode 8 rows 7.00 -> 7.32 ms (1 row level), served DFlash2
  C=1 chat round 8.54 -> 9.04 ms. Several ranks read the shared expert and the busiest rank takes some of its rows. The owner stays the rank
  with the fewest distinct experts over the batch (a decode row's MoE sums depend on the batch's routes; Qwen4's verify rows and one-row
  decode differ in the last bits anyway).
* **The routed shared expert kept apart from the routes and added after the ranks' sum** (so a row's result would not depend on the owner and
  routing could stay on with verify rows computing as single rows: the owner's expert kernels write the gated output to its own buffer, the
  fused hcx site receives the owner's rows beside the partials and adds them after the rank-order sum; `.work/parity/shared_apart.patch`).
  Exact (diag_rows, every block size), perplexity level, but no faster than the shared expert on rank 0: Qwen4-35B-A3B one row 207.8 tok/s
  against 207.6 with routing off and 214.4 with the shared output inside the owner's partial, 8-row blocks 6.86 against 6.53 ms; with the
  shared rows in their own hcx instantiation 186.9 tok/s. GPU kernel time +3%, step time +9%: every rank now waits for the owner's rows at the
  site, where the owner's partial used to carry them.
* **EXL3 tensor-core GEMV without grid barriers for one row** (each block Hadamard-transforms the input k range it reads into shared memory,
  the last block of a 128-column span sums its k slices and runs the output transform; a plain launch, bit-identical to the cooperative kernel).
  Per launch 0 to 13% faster at one row (5-bit 39.1 -> 34.8 us, the 6-bit head shard 389 -> 363), slower at two rows, and in the model DeepSeek-V4.1's
  one row level while Qwen4-35B-A3B EXL3's went 10.4 -> 13.7 ms. The cost of the narrow, wide-input launches is the GEMV's k split, not its barriers.
* **Exact int8 GEMV rows for verify blocks** (so a block's rows would match the one-row int8 GEMV): the dp4a kernel at 2 to 8 rows a launch on the
  one-row decomposition is exact but issue-bound (8 rows 5x one row, against the tensor-core GEMV flat to 8 rows); a tensor-core unit forming the same
  int32 slice sums (the codebook byte sum and the int8 activations as FP16, FP32 accumulators folded every 128 k) is exact too, 8 rows 78 to 143 us
  against 31 to 60 for the tensor-core GEMV (per-row staging). The tensor-core GEMV became the default for Volta-order weights instead.
* **Balanced expert routes at decode rows** (timing bound: each row's routes remapped two a rank inside the ranks' own experts, as experts
  replicated on every rank would allow): 8 rows 7.35 -> 7.58 ms (rows stop sharing experts), 1 row 5.17 -> 5.15. Expert-parallel imbalance
  costs less than the sharing that balancing gives up.
* **The NVFP4 expert kernels' one-trip loops and the fused router's sort rolled** (code size, after the HC site's cold-code fix): 8 rows level,
  1 row 5.00 -> 5.07 ms. The router's serial tail and the slice sums need their unrolled loads in flight.
* **The fused HC site prefetching the next sublayer's weights into L2** (the GDN input projections or q / k / v after the MoE, the router after
  attention; prefetch.global.L2 spread over the grid while the site waits): bench_decode 8 rows 7.068 -> 7.093 ms, 1 row 5.102 -> 5.088.
  The hook's own code cost the site ~0.07-0.1 ms a forward with the prefetch off (the site's code is fetched cold at every launch).
* **Slimming the Qwen4-35B-A3B fused router's last-block tail** (2200 -> 1520 instructions: every warp through the selection so its shuffles
  need no divergent fallbacks, a lane's experts consecutive so its partials load as 16-byte vectors, FP16 rounding a template flag; routes
  identical by bench_router CHECK / TIES / SHARED): the stamped partials + keys phase 3.06 -> 1.86 us, but bench_decode 8 rows level (7.003
  -> 7.001 ms) and 1 row 5.008 -> 5.061 (the seven extra warps' issue slots). Run twice in a row, the tail takes 9.3 us cold and ~4.6 warm,
  so half of it is instruction fetch, yet the code cut did not move the forward. Building the dispatch in one warp (no block barriers):
  dispatch phase 1.96 -> 2.87 us.
* **DeepSeek-V4.1's fused HC site leaving the next site's comb (the Sinkhorn, one thread) to its own kernel on a side stream beside the
  sublayer:** bench_decode 8 rows 27.55 -> 28.12 ms (the Sinkhorn inside the site; site off 27.79), 1 row level. An nsys node trace shows
  ~5 ms a forward of idle gaps from the per-site fork and join, more than the ~6 us a site the Sinkhorn costs on the site's path.
* **Warming a fused site's tail code with a dummy pass in an idle warp while the site waits** (DeepSeek's finalize as one `__noinline__`
  function, called once on stale partials before the exchange completes): the dummy pass took ~15 us, the real one got slower (8 -> 9.4 us,
  the call's spills), 1 row 15.96 -> 16.70 ms.
* **Qwen4-35B-A3B decode / verify QSA attention on the tensor-core prefill kernel** (one block a row and KV head, all counts): 1K context
  1 / 8 rows 5.90 / 8.72 -> 5.97 / 8.78 ms, 8K 6.01 / 9.10 -> 6.27 / 9.29 (see the Flash-Next entry above: the decode kernel's nsys time is
  the profiler's).
* **Qwen4-35B-A3B GDN decode / verify rows in fewer launches** (bit-identical to the conv, l2 norm, recurrence and gated-norm kernels;
  `.agents/wip/gdn_verify_rows_fused.patch`). One kernel, every block recomputing its k head's q / k conv and norms: 8 rows 27 -> 31 us
  (the 32-fold recomputation); two kernels (the conv and norms with every row and channel in parallel, then the recurrence with the gated
  norm done by the last block of each head): 27 -> 21 us standalone, but bench_decode 8 rows 8.62 -> 8.65 ms, also with the conv launched
  before the wait for the side stream's gates. Launching each of those GDN kernels twice costs 1.17 ms a forward, which made them look like
  the largest lever. Superseded by `gdn_rows_fused`: one launch pays once its gate projections leave the critical path (on a second side
  stream beside the qkv and z projections) and the verify journals its rows instead of writing per-row state snapshots.
* **Unrolled row loops in a once-per-layer fused kernel** (the GDN rows kernel with its gate, conv and norm row loops unrolled, ~2700
  instructions a warp): ncu stall sampling puts the time in instruction fetch ("no instruction"), as the code runs once a launch and the
  instruction caches are cold after the layer's other kernels; with runtime row loops the same kernel ran 39 -> 30 us (8 rows, ncu).
* **NVFP4 routed experts without the dispatch launch** (each expert's blocks list their routes themselves; block row y is local expert y,
  bit-identical): bench_decode 8 rows 8.62 -> 8.88 ms. The down kernel's 4096 blocks each scan the routes before the empty ones can leave.
* **qwen4_exp side streams at the highest stream priority** (so the shared expert's kernels start ahead of the routed experts' waiting
  blocks): bench_decode 1 / 8 / 16 rows level (5.80 / 8.58 / 11.09 ms). An nsys node trace shows the side kernels queued behind the expert
  grids, but the node tracing changes that scheduling.
* **The DFlash2 drafter's per-round context ingest inside its block graph** (a graph per ingested row count, positions and ring slots read
  from the device; 37 launches a round): Qwen4-35B-A3B serving C = 1 / 2 / 4 / 8 level (435.5 / 638.7 / 732.0 / 872.2 against 435.8 / 598.3 /
  732.8 / 869.9 tok/s, the C = 2 pair within run-to-run noise). The launches overlap the GPU's own work.
* **The drafter's FP16 GEMV with its weight loop unrolled** (several weight loads of a lane in flight): slower at the Qwen4-35B-A3B drafter's
  shapes (8 rows, 512 x 2048 10.1 -> 12.6 us, 2048 x 1536 14.2 -> 17.8 us; bench_f16_gemv).
* **Adaptive DFlash2 block depth on Qwen4-35B-A3B at one client** (code, code, prose; tok/s): `spec_depth_rate` 456 / 411 / 210 against
  436 / 417 / 209, `spec_depth` 0.25 420 / 389 / 205. The verify's row cost is too flat for shorter blocks to pay.

## Prefill and multi-GPU balance

* **Rank-order sums in the row-owned prefill reduce-scatter as the cure for split-prefill drift** (1Cat-vLLM #1877's fix; ours summed from
  the row's owner). The partials are FP16 summed in FP32 and rounded to FP16, so four of them give the same FP16 in any order except under
  cancellation (a 2^-14 beside +-1024): test_all_reduce's random rows match bit for bit with either order. test_prefix_restore on Flash-Next,
  split prefill against cold, max |dlogit|: 0.25 at a chunk-aligned cut and 0.44 at an unaligned one with either order; with prefill_window 1
  the aligned cut is 0 and the unaligned one 0.33. The window (its boundaries move with the cut) and the rows a chunk holds move the bits, not
  the order. The rank order stays (it costs nothing).

* **Rotating Flash-Next's shared expert over the ranks in prefill:** rank imbalance halved, prefill +0.4% (within noise). A layer's
  all-reduce waits for the slowest rank of that layer. With the row-owned gated residual, every rank running the shared expert for its own
  rows (a copy on every rank) was level too: Qwen4-35B-A3B 8K 6031 vs 6008 tok/s, Flash-Next 4K 3713 vs 3724.
* **Overlapping rank 0's shared expert with the routed experts in prefill:** +0.2%. Rank 0's shared-expert work does not limit a chunk.
* **Flash-Next routed experts placed by route counts** (each layer's experts dealt to the ranks heaviest first from calibration texts, the
  router's columns permuted to match): on held-out code and agent transcripts the most-loaded rank's expert work per 512-row chunk fell from
  1.15-1.19x to 1.12-1.14x the mean, and an 8192-token prefill of an agent transcript from 3325 to 3305 ms (-0.6%). Most of the imbalance
  changes from chunk to chunk, which no fixed placement follows.
* **Flash-Next routed experts sliced over the ranks** (every rank 160 of each NVFP4 expert's 640 intermediate columns, as GLM's sharded
  layout): the ranks no longer wait for each other at the MoE, but the agent-transcript prefill went from 3326 to 3518 ms (+5.8%), M=1
  decode stayed level (10.41 vs 10.45 ms) and the 8-row verify got 2.3% slower. Each rank then runs every active expert with a quarter of the
  work per weight pass.
* **FP16 residual window for layered prefill:** `hc_collapse_norm` is bound by re-reading its mixing matrix, not by the stream bytes; FP16
  streams would save memory only. Row-blocking the mix was the lever (`hc_rows`).
* **Multi-accumulator `kda_recurrent_rows`:** a latency-bound sequential chain; reordering would break bit-identity with the fused, journal,
  replay and decode kernels for about 4% of prefill.
* **DeepSeek-V4.1 prefill router logits several rows a block in the decode kernel's summation order** (8 rows a block, with and without the
  weight slice staged in shared memory): 579 and 1106 us a layer at 512 rows against 517 for one row a block (bench_router DS=1); the
  3.9 MB weight stays in L2, so the per-row re-reads were not the cost. The prefill router is one tensor-core GEMM instead (73 us), whose
  KL against the per-row order (0.0084 on 16K tokens) matches that of only reversing the per-row kernel's partial sums (0.0076).
* **Ruled out from measurements:** decode rows piggybacked on prefill chunks (the chunk time sets the stall), 1024-row prefill chunks (MoE
  per row only -22%), FP16 KDA state (~0.1 ms), expert-aware row choice in a verify block (rows form a chain).

## Expert offload and the host link

* **Flash-Next's n-gram (PLE) rows gathered on the GPU from a pinned host table** (1Cat-vLLM's `ple_gather_pinned_fp8_kernel`, overlapping layer 0):
  the host lookup it would replace costs 0.07-0.13 ms a decode forward with the table's pages cached (`ple_log` over 600 steps: 0.6-1.1% of the
  10.7-11.2 ms step); the larger swings are cold pages. Measured again with the gather Qwen4-35B-A3B uses (its 47.7 GiB FP8 table pinned, the
  pin limit raised from a quarter to a third of host memory): served MTP at C=1, three code prompts, two servers an arm, 14.11 -> 14.09 ms a
  round.
* **Copy-engine DMA staging of cold experts for DeepSeek prefill** (double buffer, event-ordered): 17.9 vs 13.8 s against the kernels'
  zero-copy reads.
* **One-layer-ahead (L+1) expert prefetch for decode:** a decode layer is ~0.37 ms and a cold expert ~0.8 ms on its own (~3 ms with four
  GPUs on the shared link), so a prefetch hides 10-40% of one read; prefill staging (`expert_stage`) covers the case where it works.
* **CPU cold experts for DeepSeek decode:** no change (45.1 vs 44.5 ms); a group usually has one distinct cold expert, which the CPU split
  never takes. On GLM plain decode the CPU path is slower at every setting (1.7-2.3 ms per expert vs 0.8 ms over PCIe); it pays only with
  speculation (several cold experts per layer) and on Flash-Next NVFP4.
* **CPU experts read in place (EXL3, no repacked copy):** the kernel reached 1.07-1.10x the repacked layout, but decode lost 27%
  (21.2 -> 15.4 tok/s): each thread's small output slice strides across tiles and NUMA nodes. Patch kept in
  `.agents/shelved/cpu_exl3_in_place.patch`.
* **Widening the AVX2 CPU expert kernel to AVX-512 on Skylake-SP (Xeon Gold 6132).** Two of the kernel's tiles per 512-bit vector:
  4.44 -> 4.14 ms per 3-bit GLM expert on one thread, 0.76 -> 0.82 ms on ten (slower), outputs unchanged. Integer accumulation with int16
  activations: 0 to 6%. Skylake-SP issues the 512-bit integer multiply of the state hash on a single port and lowers the clock under heavy
  AVX-512 load; the AVX2 kernel already does about 6 billion weights per second per core. This rules out the widening only: a kernel
  designed for AVX-512BW (exllamav3's int8 paired-row tier: 16-bit state hashing, 32 states per vector, int8 activations with about 1%
  output error, reported about 2x on a Xeon Gold 6148) has not been measured here.

## Quantization

* **Agent-heavy calibration for the GLM Volta requant:** 70% own agent sessions overfit the experts (8% better on calibration rows, 4-16%
  worse on held-out prose and multilingual). Calibrate broadly and score on held-out text of several kinds.
* **Best-of-N quantizer seeds:** 8 sign-vector seeds on three 27B tensors gave the same proxy error within 0.1%.
* **NVFP4 as an intermediate (BF16 -> NVFP4 -> EXL3):** ~0.02 nats worse (perplexity +2%) at 4 bpw than direct; use original weights.
* **EXL3 from a QAT NVFP4 checkpoint:** +0.009 nats against the QAT checkpoint itself; the quantization-aware tuning is lost.
* **Agent-turn NLL as a quantization metric:** too low-entropy to resolve differences; use high-entropy text, weight-space error or KL.

## Vulkan

* **Folding the split-K attention reduce into `fa_decode` (Gemma 4 E4B decode).** Decode keeps the split count chosen at graph capture, sized for
  the longest context, so `fa_reduce` runs on every layer at every step. Skipping it (wrong output, timing only) bounds the gain at 3.8%: 9.33
  -> 8.98 ms per step on a V100.
  - A correct fold needs the last workgroup to read the other splits' partials coherently. Slang rejects `globallycoherent` on the
    buffer-device-address pointers every kernel uses.
  - Atomic loads of 64 splits' partials would cost more than the dispatch.

  llama.cpp's Vulkan flash attention keeps its split-K reduce as a separate dispatch too.

* **Other forms of the multi-row GGUF mat-vec (E4B's Q4_0 projections at 8 rows on a V100).** Each of these stayed at 95 to 130 us for the
  2560 x 10240 and 10240 x 2560 weights at 8 rows (CUDA's int8 GEMV: 78 and 61 us), against which the block mat-vec takes 86 and 83 us in
  isolation and more inside the model:
  - llama.cpp's FP16-activation mat-vec as vendored, with each weight block dequantized once for all activation rows instead of per row
    (bit-identical): faster at 8 rows on the down projection only, slower at 2 and 4 rows.
  - 4 or 8 weight rows per workgroup, or workgroups of 64 or 128 threads splitting K.
  - llama.cpp's integer mat-vec (`mul_mat_vecq.comp`, q8_1 activations, 8 values per step), also with each weight block unpacked once.

  What they share: converting an int8 or FP16 sum to FP32 once per 8 values and activation row, which Volta runs at a quarter of its FP32 rate.

## Steering

* **Static clamp files on GLM-5.3-Flash and DeepSeek-V4.1-Flash:** only the 27B responds; see [STEERING.md](STEERING.md).
* **Router steering against refusals (GLM-5.3-Flash):** a bias on the router scores of the experts that separate declined prompts from
  answered ones (held-out AUC 0.99) left 0.47 to 0.60 of held-out declined targets declining, against 0.60 without it; the experts mark a
  refusal rather than cause it. See [STEERING.md](STEERING.md).

## Reasoning control

* **Per-turn thinking (DART-style: two quick drafts without reasoning, think only when they disagree), Qwen3.8-27B in Claude Code.** On 20
  harder agent tasks thinking off passed 34/40 and thinking high 39/40 (1.79x the wall time), so a gap exists; but replaying 202 recorded
  thinking-high turns, the two no-think drafts agreed on 65% of turns (same kind of step and files) and 25% of those agreed steps differed
  from the reasoned one, mostly hastier (running before fixing, acting before reading, finishing without running). Skipping reasoning on
  agreement would take a hasty step on about one turn in ten. Tool: `tests/agentic/dart_replay.py`.
* **Thinking intervention (a first-person thought in the empty reasoning block of thinking-off turns), Qwen3.8-27B.** "Before I act I make
  sure the step is ready: I read the code or data it depends on, follow the task's rules exactly as stated, and check the result before I
  report it." On the same 20 tasks, 2 runs each: 33/40 with it and 33/40 without (143 s and 147 s per task).
