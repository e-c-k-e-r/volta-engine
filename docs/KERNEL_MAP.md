# Kernel map

Kernel family -> file -> what verifies it. The tier of each module entry point (Portable, PortablePending, CudaSm70) is in [CAPABILITIES.md](CAPABILITIES.md);
the tests are described in [TESTS.md](TESTS.md). `gate.sh sass` fingerprints every kernel (any change to a kernel changes its per-function SASS hash).

## Trellis (EXL3) weights: `src/kernels/cuda/trellis/`

| Kernel family | Files | Verified by |
|---|---|---|
| GEMM (prefill and mid-M, HMMA m8n8k4) | `exl3_gemm.cu`, `exl3_gemm_kernel.cuh`, `exl3_gemm_inner.cuh`, `exl3_kernel_map.*`, `exl3_instances.cu` | `test_trellis`, `test_prefill_linear`, `bench_shapes` |
| GEMV / skinny M (M <= 8) | `exl3_gemv.cu`, `exl3_gemv_kernel.cuh`, `exl3_mgemm_gv_kernel.cuh` | `test_trellis`, `bench_decode` |
| int8 dp4a GEMV (M <= 2) | `exl3_gemv_int8.cu`, `exl3_gemv_int8_kernel.cuh` | `test_gemv_int8` |
| Dequantize for large M (recon + the FP16 GEMM) | `reconstruct.cu`, `exl3_dq.cuh`, `codebook.cuh` | `test_trellis`, `test_ops_linear`, `test_trellis_layout` |
| Extended trellis decode (tile start states, tile gains) | `exl3_dq_ext.cuh` | `test_exl3_encode`, `test_moe` (`MOE_SYNTH=1 MOE_EXT=1`) |
| Hadamard rotation | `hadamard.cu`, `hadamard_inner.cuh` | `test_trellis` |
| Fused MoE (persistent and cooperative, int8 tile; prefill chunks write each route's down projection to its own row, summed per token by `moe.cu`'s combine kernel; non-gated experts, NemoChonk: up alone and the tanh-clamped squared ReLU) | `exl3_moe_kernel.cuh`, `exl3_moe_launch.cu`, `exl3_moe_coop.cu`, `exl3_moe_common.cuh` | `test_moe`, `test_ops_moe`, `bench_moe_prefill`, `bench_moe_routes` |
| Volta tile order copies (every unit above compiled a second time in namespace `exl3_vl` on SM_70 builds) | `exl3_vl.cuh`, `exl3_vl_prelude.cuh`, `exl3_vl_unit.cu.in` | `test_trellis_order`, `bench_trellis_order` |
| Workspace state | `trellis_context.cu/.h` | used by every kernel above |
| Quantizer: trellis encoder (Viterbi over a tile's ring, integer and half-integer rates) and the GPU quantization steps (`engine_quant`) | `quant/exl3_encode*.cu`, `quant/exl3_encode_kernel.cuh`, `quant/exl3_quantize.cu` | `test_exl3_encode`, `test_exl3_quantize` |

## NVFP4: `src/kernels/cuda/nvfp4/`

| File | Kernels | Verified by |
|---|---|---|
| `nvfp4_linear_kernels.cuh`, `nvfp4_skinny.cuh`, `skinny_kernels.cu`, `nvfp4_common.cuh`, `nvfp4_frag.h` | skinny (M <= 32; split-K over up to 4 row tiles from 17 rows where the outputs are few enough, narrow outputs on the GEMM; `skinny_nvfp4_multi` runs the tiles of several projections of one input in one launch, with a caller's blocks past them) and fused-GEMM kernels with FP16-rounded dequant, the dequantization into FP16 for the GEMM of larger chunks (a row's 64 weights per 128-byte store, staged in shared memory), plus the `LinearNVFP4` module entry in skinny_kernels.cu (CPU has a mirrored implementation) | `test_nvfp4_linear`, `test_ops_linear`, `bench_nvfp4_shapes`, `test_mma_frag` |
| `nvfp4_vk.cu` | the same kernels as PTX entry points with C names (`cuda_nvfp4.ptx`, beside `cuda_gemm.ptx`) for the Vulkan backend's CUDA launches below the dequantized chunks, skinny_kernels.cu's choice by row count | `test_ops_linear` (Vulkan build) |
| `moe_kernels.cu` | fused routed experts: dispatch by expert, gate / up / SiLU, down + ordered weighted sum; up to 8 rows per pass of an expert's weights, 16 in prefill chunks (gate / up from 256 rows, down from 512), every row summed in the same order; at decode rows the shared expert as one more route a row (`NVFP4ExpertTable::sh_gate`: a leading block row finds the owning rank, the rank with the fewest distinct chosen experts, whose first tile fills every row's slot with its gate); the tiled path for chunks with many routes an expert (`moe_tiled_routes`): a counting sort into 64-route tiles, gate / up and down over K slices staged in shared memory (an expert's weights decoded once per 32 of its rows), an FP16 partial per route and the ordered weighted sum | `bench_nvfp4_moe` (parity with the chained calls, tiled against the row kernels, `BENCH_QWEN4=1` for Qwen4-35B-A3B's shapes, `BENCH_SHARED=1` the shared expert's route over four ranks), `test_cpu_nvfp4_vs_gpu` |
| `quant/nvfp4_quantize.cu` | the NVFP4 quantizer (`engine_quant`): block LDL of the damped mean Hessian (cuSOLVER, double), the 16-row blocks with the error feedback (SGEMM) and a column-per-thread block quantizer with the scale search, proxy errors, modelopt packing | `test_nvfp4_ldlq` |

## GGUF weights

| Files | Kernels | Verified by |
|---|---|---|
| `src/kernels/cuda/gguf/gguf_linear.cu`, `gguf_common.cuh`, `ggml/` (llama.cpp's vendored CUDA code) | `LinearGguf`: q8_1 activations (each block's d times the sum of its quantized values, as llama.cpp's quantizer stores it, which the offset types' `vec_dot` cancels exactly) and a GEMV per block type on llama.cpp's `vec_dot` up to 8 rows, a tile decoded once into shared memory and multiplied on the tensor cores for 9 to 16 rows, passes of 16 rows through those kernels from 17 rows up to the block type's crossover (20 to 48 rows; narrow Q8_0 weights never), dequantize + the FP16 GEMM above; the Q8_0R repack of dense Q8_0 weights | `test_gguf_linear`, `bench_gguf_shapes`, `bench_kernels` |
| `src/kernels/cuda/gguf/gguf_moe.cu` | `MoEGguf`: routes grouped by expert, the expert's weight rows read once for an item's routes; prefill chunks on decoded tensor-core tiles | `test_ops_moe`, `bench_gguf_moe` |
| `src/kernels/cuda/fp8/fp8_moe.cu` | `FP8MoE`: routed experts of an original FP8 checkpoint (E4M3, F32 128 x 128 block scales): tiles of 32 rows decoded to FP16 per 128-wide step, WMMA, the step's sum scaled by its block scale; gate and up with SwiGLU in one pass, down into FP32 partials | `test_fp8_moe`, `bench_fp8_moe` |
| `src/kernels/cuda/fp8/fp4_moe.cu` | `FP4MoE`: routed experts of an MXFP4 original (DeepSeek-V4.1, NemoChonk: e2m1 codes, E8M0 scale per 32 values): a code's bits placed as an FP16 value times 2^-14 and scaled by its block's power of two per 128-wide step, WMMA as in `FP8MoE`; gate and up with SwiGLU (clamped at the activation limit) in one pass, or (non-gated experts, NemoChonk) up alone with the clamped squared ReLU; down into FP32 partials | `test_fp4_moe`, `test_nemochonk` |
| `src/kernels/cuda/moe_items.cuh` | the route grouping (work items per expert) and the per-token combine shared by `MoEGguf`, `FP8MoE` and `FP4MoE` | `test_ops_moe`, `test_fp8_moe`, `test_fp4_moe` |
| `src/kernels/cpu/gguf/gguf_cpu.cpp`, `ggml/`, `ik/` (llama.cpp's and ik_llama.cpp's vendored CPU code), `src/backend/cpu/linear_gguf.cpp` | CPU: llama.cpp's dot products and block decoders, ik_llama.cpp's iqk GEMM for several rows | `test_gguf_linear` (CPU build), `test_ops_moe` |
| `src/backend/vulkan/mod_gguf.cpp`, `src/kernels/slang/gguf.slang`, `src/kernels/vulkan/ggml/`, `src/kernels/vulkan/gguf_mmv_block.comp` | Vulkan: Slang block decoders, GEMV and tiled GEMM against FP16 activations, llama.cpp's vendored mat-vec and matmul shaders, and the block mat-vec (Q4_0 and Q8_0 at up to 8 rows: the rows quantized to q8_1 x4 by `gguf_quantize_q8_1x4`, a subgroup per 32-value block; a thread per weight block and step, eight packed int8 dot products, two weight rows per 32-thread workgroup, four for the head under 3+ rows; within a run of independent ops one quantization serves every projection of the same input). Dense Q8_0 weights are repacked at load into Q8_0R (`gguf_q8r_repack`: each row's values, then its scales), which the block mat-vec reads in 16-byte loads up to 16 rows (two dispatches) and `gguf_q8r_dequant` decodes for the FP16 GEMM beyond | `test_gguf_linear` (Vulkan build), `test_ops_moe`, `bench_gguf_shapes` (Vulkan build) |

## Dense FP16 GEMM: `src/kernels/cuda/gemm/gemm_f16.cu`

`Gemm::tn` and `Gemm::nn` on Volta's tensor cores (`mma.sync.m8n8k4`, FP32 accumulation, swizzled two-stage shared-memory tiles, split-k), the engine's GEMM
for the language models' dense products (on ROCm it forwards to hipBLAS); the device code is `gemm_f16_kernel.cuh`. Verified by `test_gemm`, `bench_gemm`.
`gemm_f16_vk.cu` makes the same kernels PTX entry points with C names (`cuda_gemm.ptx` in the Vulkan build's kernel directory, where nvcc is
found): on NVIDIA GPUs whose Vulkan driver has `VK_NV_cuda_kernel_launch` but no cooperative matrices (Volta) the Vulkan backend launches them
from its command buffers for every FP16 matmul (`src/backend/vulkan/mod_cuda.cpp`, gemm_f16.cu's tiles and split-k; GGUF prefill chunks
dequantize their weight in slices for it; `vk_cuda_launch` turns it off), held against the CUDA goldens by `test_ops_linear`, `test_ops_flash`
and `test_ops_moe`.

Where the device has `VK_KHR_cooperative_matrix` instead (RDNA3), `tensor_path()` is `Coopmat`: `ggml_f16_matmul` runs `mul_mm.comp` built with `-DCOOPMAT`
(`ggml_mm_1_cm`, `ggml_mm_1_f32_cm`: 64 x 64 tiles, 128 x 128 from 512 rows over outputs 4096 wide or more), and `LinearGguf` runs the same file's quantized form
for every GGUF type: the `MULMAT_QUANT` build (`ggml_mm_quant_cm`) for the legacy and K-quant types, one build per lookup-table type
(`ggml_mm_<id>_cm`); `vk_coopmat` turns it off. Held against the ROCm build's goldens by `test_ops_linear` and `test_gguf_linear`, and at every
prefill row count and width by `test_vulkan_bigbuf`; timed by `bench_vk_matmul`.

## Module kernels: `src/backend/cuda/modules/`

| File | Kernels | Verified by |
|---|---|---|
| `attention.cu` | decode / prefill tensor-core attention, KV store (FP16, FP8, K8V4, NVFP4) | `test_attention`, `test_attention_prefill`, `test_kv_quant`, `test_ops_attention` |
| `gdn.cu` | GDN / KDA projections, conv1d, recurrent step, per-row snapshots; the NVFP4 qkv, z and gate projections of decode / verify rows in one launch (`in_proj_nvfp4`); decode / verify rows of a GDN layer in one launch (`gdn_rows_fused_kernel`: conv, q / k norms, recurrence and gated norm, bit-identical to the separate kernels, the last block of a head running its norm; in journal mode the rows' inputs instead of the state snapshots, `gdn_rows_replay_kernel` applying the accepted ones at the commit); GLM's KDA decode / verify rows in one launch (`kda_rows_fused_kernel`: conv, q / k norms, the recurrence with a block's 16-column state tile staged through shared memory and a column's key sums as warp butterflies, gated norm; `kda_rows_replay_kernel` replays its journal in that order); the chunked delta rule of prefill chunks (`gdn_chunk_prep_kernel`: a chunk's decayed query-key products, the inverse of its key matrix in 16 x 16 blocks, W and U; `gdn_chunk_scan_kernel`: the chunks in order on the tensor cores, the state's FP32 operands split into FP16 halves; `gdn_chunk_out_kernel`: the outputs of every chunk); the same three steps for KDA with the decay per key channel (`kda_chunk_prep_kernel`: the pairs' exact decays in FP32; `kda_chunk_scan_kernel`; `kda_chunk_out_kernel` with the gated RMS norm) | `test_gdn`, `test_slang_kernels`, `test_ops_attention` |
| `mla_latent.cu` | absorbed latent attention (dense, sparse, split-KV; latent cache FP16, FP8, int8 or NVFP4 via kv_format) | `test_mla_latent`, `test_ref_attention` |
| `gated_residual.cu` | Flash-Next gated residual (norm, low-rank gate, mix, post gate, apply), MTP stream norm / broadcast, shared-expert gate | `test_gr_tc`, `test_gr_decode`, `test_ops_flash` |
| `ple.cu` (with the host table reader `src/loader/ngram_table.cpp`: mul1 ring codec, hashing) | Flash-Next n-gram embedding layer: gate, grouped norms, dilated conv ring; the slots' token histories and the n-gram rows gathered from a pinned FP8 table | `test_ops_flash`, `test_prefix_restore --model qwen4_exp` |
| `qsa.cu` (+ `attention.cu` `forward_sparse`, `dsa.cu` `select`) | Flash-Next QSA indexer: q / k prep, pooled keys, scoring, token-list sparse GQA attention (prefill: consecutive rows over the union of their lists, `sp_union_kernel` building it) | `test_sparse_attn`, `test_ops_flash`, `test_longctx --model qwen4_exp` (`gate.sh needle`) |
| `dsa.cu` | indexer projection, plane / pool update, score, top-k select | `test_dsa` (FP64 reference) |
| `moe.cu`, `expert_tier.cu` | router (the softmax router's decode rows, 1-8, in one tensor-core launch whose last block takes the top-k and builds the NVFP4 dispatch, optionally leaving a slot a row for the shared expert's route; GLM's sigmoid router's decode rows the same way, `router_mma_sigmoid_kernel` weighting the chosen by their raw scores; other decode rows as per-slice partial logits; `select_topk` the sigmoid selection from logits computed elsewhere (NemoChonk's decode rows, after `dflash_f16_gemv_splitk_f32`); prefill chunks as one tensor-core GEMM), dispatch histogram / scatter, combine (per-group planes, or the prefill chunks' rows per route: each token's routes rotated, scaled and summed in route order), two-tier expert residency | `test_moe`, `test_ops_moe` |
| `cpu_experts.cu` | the device half of the CPU expert path: post the routes handed to the CPU, wait for its answer, add it | `test_cpu_bridge` |
| `mhc.cu` | hyper-connection mix, collapse + norm, update | `test_mhc`, `test_slang_kernels`, `bench_mhc` |
| `nemochonk.cu` | NemoChonk: the wide residual (a sublayer's write of the streams and the next sublayer's reads and norms in one pass, float4 a thread; two reads at a shortcut MoE's block), the strided clamped squared ReLU and a column slice of an RMSNorm (the shared expert's activation beside the rank's latent columns), the image encoder's scaled SwiGLU, the Gated DeltaProduct gates and recurrence (a warp a value row of a head, the state in registers across the rows of a slot, several delta-rule updates a row, per-row snapshots) and its gate-before-norm output norm, the clamped squared ReLU, LayerNorm, and the token-level DSA indexer (key LayerNorm into the cache, ReLU-weighted head scores, a radix top-k per row in position order) | `test_nemochonk` (`trace_layers` against `tests/tools/nemochonk/ref_nano.py`, an FP32 numpy reference, with `compare_trace.py`) |
| `dsv4.cu` | DeepSeek-V4.1: window ring store, KV compressor (the caches as packed FP8 / FP4 codes, decoded in the readers), indexer (scalar and tensor-core scorer, top-k select), window + selected-entry attention (tensor-core split-KV for prefill chunks in groups of rows, decode, verify and the DSpark drafter; one block a row elsewhere), DSpark taps, routing, Engram gate, FP8 projections | `test_dsv4_indexer`, `test_dsv4_fp8`, `test_dsv4_engram`, `bench_dsv4_attend`, `test_dsv41` |
| `norm.cu`, `rope.cu`, `swiglu.cu`, `embedding.cu` | RMSNorm (plain, heads, gated), RoPE, SwiGLU, embedding gather | `test_norm`, `test_rope`, `test_slang_kernels` |
| `vision.cu` | vision tower operators: patch-embedding GEMM, LayerNorm, qkv bias + 2-D rotary, register-resident mma.m8n8k4 flash attention (head_dim 64 / 72, `vision_attn_mma.cuh`, also the Vulkan backend's CUDA launch; WMMA fallback up to 80, and at head_dim 128 with Q in registers: Pixtral), bias + GELU / SiLU, position-embedding interpolation; Gemma 4's audio tower: the clipped projections' clamp, the GLU through causal depthwise taps, local attention with relative position keys and a softcap | `test_vision`, `test_ops_vision`, `test_gemma4_audio` |
| `linear_trellis.cu` | trellis `Linear` dispatch (GEMM / GEMV / recon by M) | `test_ops_linear`, `bench_decode` |
| `steer.cu` | runtime steering: residual edit (plain and hyper-connection streams), probe scores, logit penalty | `test_steer`, `test_steer_probe`, `test_steer_model` |
| `sparse_head.cu` | sparse drafter head: column extraction through identity rows, subset logits, scatter | `test_sparse_head`, `bench_sparse_head` |
| `hessian.cu` | calibration: x^T x of projection inputs (`hessian_dir`) | `test_ppl --calibrate` |
| `logit_rows.cu` | per-row maximum, log-sum-exp, target NLL, top k and KL against a stored teacher (scoring tools) | `test_ppl`, `test_ear` |

## Training primitives: `src/kernels/cuda/train/`

| File | Kernels | Verified by |
|---|---|---|
| `grad.cu` | FP32 elementwise kernels and reductions, the scaled linear (a core between per-channel scales) with its gradients, Adam (FP32 and 8-bit moments) | `test_train_grad` |
| `qwen4_exp.cu` (with `src/train/`) | training forms of the qwen4_exp layer operations, each forward with its backward | `test_train_qwen4_exp`, `test_train_qwen4_exp_layer`, `test_train_qwen4_exp_tp` |

## Host CPU kernels: `src/kernels/cpu/`

| File | Kernels | Verified by |
|---|---|---|
| `trellis_linear.cpp` | EXL3 trellis (mul1 codebook, whole bits) repack and the AVX2 tile GEMV of the CPU experts | `test_cpu_experts`, `test_cpu_trellis_vs_gpu` |
| `nvfp4_linear.cpp` | NVFP4 W4A16 linear, the prepacked tiles read in place | `test_cpu_nvfp4_vs_gpu`, `test_cpu_bridge` |
| `pool.cpp`, `cpu_util.cpp` | the CPU kernels' thread pool and helpers | used by the above |

## ROCm forms: `src/kernels/rocm/`

Included by the CUDA sources under `USE_ROCM` ([ROCM.md](ROCM.md)): the `mma.sync` emulation in NVIDIA's fragment layouts (`mma_emu.h`), the WMMA vector types
(`wmma.cuh`), attention (`attn_wmma.cuh`, `attn_decode_rdna.cuh`, `dflash_attn_wmma.cuh`), NVFP4 GEMV and GEMM (`nvfp4_gemv.cuh`, `nvfp4_gemm.cuh`), the MLA
absorb GEMV (`mla_absorb_gemv.cuh`), a vectorized RMSNorm (`rms_norm_vec.cuh`), and in `trellis/` the RDNA trellis decode (`codebook_rdna.cuh`,
`exl3_tile_rdna.cuh`), the EXL3 GEMV, WMMA GEMM and MoE (`exl3_gemv.cu`, `exl3_gemm.cu`, `exl3_moe.cu`) and the GEMM shape selection (`exl3_shape_rdna.cuh`).
Verified by `test_mma_frag` (the emulations on a simulated warp), `test_trellis_decode` (the RDNA decode against the 32-bit multiply form), `test_trellis`,
`test_prefill_linear`, `test_attention_prefill` and `test_moe` on a ROCm build.

## MiniMax-H3: `src/kernels/cuda/h3/`, `src/video/`

| File | Kernels | Verified by |
|---|---|---|
| `src/kernels/cuda/h3/h3_attn.cu` | WMMA flash attention for head_dim 128 (full, causal) and 64: register Q / output, double-buffered K / V, online softmax on the accumulators; key-range variants carrying (max, sum, output) | `test_h3_attn`, `bench_h3_attn` |
| `src/video/h3_kernels.cuh` | AdaLN indexed norm / modulation, gated residuals, SiLU-mul with row scale (and its tensor-parallel split into max and apply passes), QK norm + 3-D RoPE, dtype conversion | `test_h3_dit`, `test_h3_dit_sp`, `test_h3_dit_tp` |
| `src/video/h3_dit.cu` | ConvRot INT8 dequantization + un-rotation to FP16 per matrix, then cuBLAS GEMMs; staged LoRA deltas; sequence- and tensor-parallel blocks | `test_h3_dit*`, `bench_h3_dit`, `bench_h3_gemm` |
| `src/video/h3_vae.cu` | video decoder (ViT) tiles, placement / blending, RGB8 conversion | `test_h3_vae`, `test_h3_vae_det` |
| `src/video/h3_vae_enc.cu`, `h3_audio.cu` | causal 3-D conv encoder as FP16 im2col + GEMM; audio conv1d, snake, alias-free resampling | `test_h3_vae_enc`, `test_h3_audio`, `test_h3_audio_enc` |
| `src/video/h3_text.cu` | Qwen3-VL text tower: interleaved mRoPE, causal attention on `h3_attn.cu`, resident EXL3 / NVFP4 projections through `Linear::forward`, tensor-parallel shards | `test_h3_text`, `test_h3_text_mm`, `test_h3_text_tp` |
| `src/video/h3_vision.cu` | adapter around `Qwen3VisionTower` (dense BF16 tower, fused qkv, DeepStack taps) | `test_h3_vision` |

The H3 tests take the checkpoints and their goldens (safetensors files written by `tests/tools/h3_*.py`) on the command line; see [VIDEO.md](VIDEO.md).

## Portable Slang kernels: `src/kernels/slang/`

`*.slang` compile to CUDA (launchers in `slang/cuda`), SPIR-V and host C++. Reference kernels (`ref_gemm`, `ref_trellis`,
`ref_attention`, `ref_latent`) are the parity oracle for the CPU and Vulkan backends. Verified by `test_slang_kernels` (CUDA),
`test_slang_cpu` (host), `test_ref_linear`, `test_ref_attention`, `test_vulkan_kernels`, `test_vulkan_ref`, `test_cpu_smoke`.
`fa.slang` is the Vulkan backend's attention (decode and prefill): `fa_attn` takes a KV head's query heads for up to 16 query vectors, stages K and V
tiles in shared memory (16-byte loads, FP16 products accumulated in FP32), and splits a long key range over workgroups whose partials `fa_reduce` combines;
a decode or short verify on an FP16 cache with head_dim 256 or 512 takes `fa_decode_256` / `fa_decode_512` (the same grid and partials, no tiles: each
lane holds its dimensions of the query vectors and accumulators, each warp streams its keys from the cache and sums their dot products across the warp);
`test_vulkan_attention` holds both against `ref_attention` on the same device. Where the device launches CUDA kernels (Volta), head_dim 256 and
512 take `src/kernels/cuda/attention/attn_prefill_vk.cu` instead for prefill chunks and, on quantized caches, decode rows (`cuda_attn.ptx`: the
tensor-core tiles of attention.cu's prefill kernel on 32-key tiles within a launch's 48 KiB of shared memory, the K and transposed V tiles in one
buffer, every cache format through the CUDA backend's codecs, a block per 32 query vectors of a slot or per row, its key splits merged by
`fa_reduce`), held against `ref_attention` by the same test. Without a cache (no slots) `fa_attn` attends dense rows to every key,
and `fa_dense_64` is the head_dim 64 form of that (a thread per query with its accumulators in registers, a warp per quarter of each 64-key tile,
FP32 scores): bidirectional attention for the TTS backbone and the vision towers (`test_ops_vision`, `tts_generate --golden`); where the device
launches CUDA kernels the vision towers at head_dim 64 and 72 take `src/kernels/cuda/attention/vision_attn_vk.cu` instead (`cuda_vision.ptx`: the
CUDA backend's register-resident Volta kernel, `vision_attn_mma.cuh`, shared with `vision.cu`). `attn_prep.slang`'s `norm_rope_store` is
the step before the attention in one kernel (`Attention::norm_rope_store`: q / k / v head norms, the rotary embedding of q and k, k and v into
an FP16 cache, a group per row and head), bit for bit the three kernels it replaces; other cache formats take those three. `gdn_chunk.slang` is the
Vulkan form of the GDN prefill's chunked delta rule (the CUDA kernels' three steps in FP32 on the shader cores, held against the rows kernel and the
CUDA kernels by `test_ops_attention`); `kda_chunk.slang` is the same for GLM's KDA prefill (the decay per key channel, with the gated RMS norm as a fourth
step). `tts.slang` holds the
TTS and NeMo codec operators of the Vulkan build (embedding mix, the norms, QK norm + RoPE, gate, SwiGLU, the flow head's AdaLN and guided step,
FSQ, the codec's K-major columns, HalfSnake, interleave); the CUDA forms are `src/backend/cuda/modules/tts.cu`, and the Vulkan GEMMs are llama.cpp's
FP16 matmul (FP16 or FP32 out; the CUDA GEMM where the device launches CUDA kernels, see the dense GEMM) and its FP32 one (`bench_tts_ops`). `trellis.slang` is the Vulkan EXL3 linear, compiled once per width code (and
with the codebook's byte sum as a packed dot product where the device has one): `trellis_had128` (the rotations, a butterfly), `trellis_gemv`
(up to 16 rows: a warp per 16 x 16 tile, a lane's 8 windows funnel shifts of three words, the codebook on FP16 pairs, FP32 sums) and
`trellis_dequant` (the weight decoded to FP16 [n, k] for llama.cpp's matmul, staged for whole-row writes), both also in an `_ext` form for the
extended trellis' tile starts and gains (the MoE's experts), held against the CUDA kernels by
`test_ops_linear` (`bench_trellis_shapes`). `nvfp4.slang` holds the Vulkan NVFP4 linear (`nvfp4_gemv` compiled for 1, 2, 4 and 8 rows: a lane per
column of a 32-column tile, the warps over contiguous slices of K eight groups at a time, each warp's activations converted to FP32 once into
shared memory, the weights decoded once per K group for every row; `nvfp4_dequant` for the FP16 matmul beyond, staged in shared memory so a
row's 64 weights go out as one 128-byte store; `nvfp4_gemm` the reference; where the device launches CUDA kernels, CUDA's own below the
dequantized chunks) and
the NVFP4 experts (`nvfp4_moe_gate_up`, `nvfp4_moe_down`: a workgroup per 32-column tile and route, a lane per column of the prepacked layout,
the weights rounded to FP16 as the CUDA kernels round them), held against the CUDA kernels by `test_ops_linear` and `test_ops_moe`. `kv_codec.slang` holds the KV cache element codecs (FP8, int8, Q4, NVFP4 with
their scales) that `kv_store_q` and the attention kernels (`ref_attention`, `fa`, the QSA sparse attention in `flash`, the latent attention in `glm`) share; the stored bytes and scales are checked bit for bit against the CUDA kernels by
`test_ops_attention` and `test_ops_flash` (dumped on CUDA, checked on CPU and Vulkan).

## Speculation and communication

| File | Kernels | Verified by |
|---|---|---|
| `src/spec/dflash_kernels.cu`, `dflash_backbone.cu`, `dflash_speculator.cu` | drafter backbone (DFlash2 and DFlash v1), context projection, selector, bilinear lattice walk; the FP16 projections of up to 8 rows as split-K blocks (`dflash_f16_rows`: q / k / v, gate / up with SwiGLU, every layer's context k / v in one launch; NemoChonk's attention q / k / v and indexer projections); `dflash_f16_gemv_splitk` (narrow FP16 weights at decode rows, four warps a column over quarters of k; FP16 or FP32 out) | `test_dflash`, `test_dflash2_blocks`, `test_dflash2_backbone`, `test_coherence` |
| `src/spec/tap_ring.cu` | tap ring publication | `test_dflash` |
| `src/comm/all_reduce_ipc.cu` | 2- and 4-rank NVLink all-reduce (flag polling, peer pointers, LL lines for decode rows), fused with the residual norm, the gated add, the hyper-connection post-step and Gemma 4's normed add; reduce-scatter and all-gather by row for row-owned prefill, pushed into the receiver's slot with one fence and flag per block (a window's reduce-scatter as one push streaming to every peer at once and one summing kernel); qwen4_exp's fused decode / verify site (`hc_site`: the all-reduce, gated add, norm and gated-residual mix in one kernel, a quarter of the low-rank projections a rank, LL exchanges of y, t and the mixed rows) | `test_all_reduce`, `test_hcx`, `bench_all_reduce` |
