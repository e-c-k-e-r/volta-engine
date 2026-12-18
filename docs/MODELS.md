# Models

One section per model type. The type is read from the checkpoint's `config.json` (`model_type`), or for Mistral's own layout (`params.json`, no
`config.json`) from its `params.json`, never configured; anything else is a fatal error at start, and a MiniMax-H3 pipeline directory starts the video
service instead ([VIDEO.md](VIDEO.md)). Every pipeline but Gemma 4's
implements one layout (its fine-tunes share it): before allocating anything it checks the config's sizes, layer kinds and constants against it and
refuses another variant with each differing field named (`test_config_check`). Gemma 4 reads its layout from the config. Options are described in
[CONFIG.md](CONFIG.md), weight formats, bit widths and perplexity in [QUANTIZATION.md](QUANTIZATION.md), speed in [PERFORMANCE.md](PERFORMANCE.md),
and the features shared by every model (prefix cache, expert tier, speculation, images, serving) in [FEATURES.md](FEATURES.md).

| Model | Type | Weights | `tp` | Speculators | Input | Backends |
|---|---|---|---|---|---|---|
| Qwen3.8-27B | `qwen3_5` | EXL3, NVFP4, GGUF | 1, 2, 4 | DFlash2, MTP | images, video | CUDA, CPU, Vulkan |
| GLM-5.3-Flash | `glm5_next` | EXL3 (stock or Volta tile order), NVFP4 dense groups and expert layers, GGUF | 1, 2, 4 | DFlash2, MTP | images, video | CUDA, CPU, Vulkan |
| Qwen3.8-Flash-Next | `qwen4_exp` | EXL3, NVFP4, GGUF | 1, 2, 4 | MTP, DFlash2 | images, video | CUDA, CPU, Vulkan |
| Gemma 4 31B, E4B | `gemma4` | EXL3, NVFP4, GGUF | 1, 2, 4 (E4B: 1, 2) | DFlash (31B), the assistant drafter (`tp` 1), suffix | images, video; audio (E4B) | CUDA, CPU, Vulkan |
| DeepSeek-V4.1-Flash | `deepseek_v41` | EXL3, GGUF | 1, 2, 4 | DSpark, suffix | images | CUDA |
| Mistral 5 Nano (NemoChonk) | `nemochonk` | the original (MXFP4 experts, BF16) | 1, 2, 4 | MTP | text, images | CUDA |

* Speculators (`speculator`, with `--speculative` / `use_speculation`): `dflash` (the default: a DFlash2 or DFlash drafter in `draft_model_dir`), `mtp`
  (the checkpoint's own head, no draft model), `dspark` (DeepSeek's block drafter in `draft_model_dir`) and `suffix` (no model: the text that followed the
  last earlier occurrence of the request's current suffix; needs `spec_suffix` > 0 and a model whose caches are indexed by position, so not the models
  with recurrent state). `spec_suffix` also offers such matches inside DFlash2 and DSpark rounds. The drafters are CUDA only.
* GGUF: a model directory holding the `.gguf` file, or every file of a split one (`-00001-of-0000N.gguf` ...), plus the original `config.json`,
  tokenizer files and chat template, loads like a safetensors one. Block types Q4_0 to Q8_0, Q2_0, Q2_K to Q6_K and IQ1_S to IQ4_XS; norms,
  embeddings and other small tensors are dequantized once at load. Routed experts run route by route on llama.cpp's dot products in decode and
  verify blocks, and prefill chunks of more than 64 rows decode each expert's weight tiles to FP16 and multiply its routes on the tensor cores;
  they take part in the expert tier. The CPU backend runs GGUF projections through llama.cpp's CPU kernels (the q8_K types through ik_llama.cpp's
  iqk kernels), the Vulkan backend through llama.cpp's mat-vec and matmul shaders and Slang kernels (every type but Q2_0).
* CPU and Vulkan builds: the routed experts are always resident there (no expert tier). What has been checked against CUDA on each backend
  is listed in [TESTS.md](TESTS.md).
* Images: OpenAI `image_url` parts (base64 `data:` URLs) or Anthropic `image` blocks, also inside `tool_result` blocks; remote URLs are not
  fetched. `max_image_tokens` (default 1024 language-model tokens per image, 0 = off) sizes the tower's scratch; the tower runs on rank 0 and loads
  last, into what is left of the arena. Without a loaded tower an image part reaches the model as the note `[image omitted: this model cannot view
  images]`. `vision_cpu` runs the tower on the host CPU instead (every model but Gemma 4; [FEATURES.md](FEATURES.md#multimodal)).
* Video: Qwen3.8 (27B, Flash-Next), GLM-5.3-Flash and Gemma 4 take videos through the same tower, as OpenAI `video_url` parts (a file, decoded
  with FFmpeg's libraries) or `video` parts with the frames; `max_video_tokens` (default 8192) bounds a video ([FEATURES.md](FEATURES.md#multimodal)).
* Audio: Gemma 4 E4B, as OpenAI `input_audio` parts (`max_audio_seconds`, default 300).

## Qwen3.8-27B (`qwen3_5`)

* 64 layers: 48 GDN linear-attention layers and every 4th a full-attention layer (24 Q heads, 4 KV heads, head_dim 256, rotary over 64 dims);
  hidden 5120, a dense MLP of 17408, vocabulary 248320. The GDN state and conv history are kept per slot.
* Weights: EXL3 (`Qwen3.8-27B-exl3`), NVFP4 (`Qwen3.8-27B-QUASAR-NVFP4`, runs as it is; `nvfp4_dense=head` quantizes the FP16 head to NVFP4
  at load), GGUF (llama.cpp's `qwen35` architecture; the MTP head is read from the GGUF file).
* Speculation: the DFlash2 drafter (`draft_model_dir`; taps of layers 5, 19, 33, 47 and 61; also a GGUF conversion, llama.cpp's `dflash`
  architecture, with the release's `config.json`), or `speculator=mtp`. `sparse_head` gives the MTP draft steps a head over the most frequent tokens.
* Images: the checkpoint's vision tower (27 LayerNorm / GELU blocks, M-RoPE).
* Defaults: `max_seq` 32768, `max_slots` 8; `embed_host` keeps the embedding table in pinned host memory (one copy for every rank; on Vulkan,
  which has no device-readable pinned host memory, a copy per device).

```
build/volta_server --config configs/example_qwen.json                                     # EXL3 + DFlash2 drafter
build/volta_server --config configs/qwen_agent.json                                       # 256K window, 2 slots
build/volta_server --config configs/qwen_nvfp4.json                                       # the NVFP4 checkpoint
build/volta_server --model-dir <Qwen3.8-27B-exl3> --speculative --set speculator=mtp     # the MTP head
```

## GLM-5.3-Flash (`glm5_next`)

* 45 layers on four hyper-connection streams: 34 KDA linear-attention layers and 11 absorbed-MLA layers (layers 3, 7, ..., 43; the cache holds
  a 512-wide latent per token, no decoupled rope key) whose DSA indexer selects 2048 keys per row (`dsa`; false attends densely; from 4 rows,
  neighbouring rows attend two at a time over the union of their selections, `mla_pairs`). Layers 0-2
  have a dense MLP (12288), layers 3-44 a routed MoE of 288 experts (top 8, intermediate 2048) plus a shared expert. Hidden 4096, vocabulary 154880.
* Weights: EXL3 (`GLM-5.3-Flash-exl3-3.05bpw`, or a re-encode in the Volta tile order, `configs/glm_volta.json`; see
  [QUANTIZATION.md](QUANTIZATION.md#volta-tile-order-exl3)). The dense groups can come from the modelopt NVFP4 checkpoint: `nvfp4_dense_src=<NVFP4 dir>`
  with `nvfp4_dense=kda,mla,idx,head,dense,shared` (`dense` is the MLP of layers 0-2), and `nvfp4_dense_dir` for calibrated tensors; the routed
  experts stay EXL3, except the layers `nvfp4_expert_layers` names, which load their experts from the NVFP4 checkpoint (resident, outside the
  expert tier). GGUF: llama.cpp's `glm5-next` architecture (its MTP block is not read).
* The original checkpoint (`GLM-5.3-Flash`, FP8 E4M3 with F32 128 x 128 block scales, about 350 GB) runs as it is: the routed experts stay FP8 (`FP8MoE`,
  dequantized inside the expert GEMM), the other FP8 tensors and the BF16 ones are converted to FP16 at load, and q / k / v and their convolutions are
  stacked per rank as the conversions' fused `qkv_proj` / `conv1d` hold them. Its experts are larger than host RAM: `expert_cache=auto` with
  `expert_stream=true` reads the cold experts of each layer from the checkpoint before the layer runs, and `expert_stream_host_gib` keeps that many GiB
  of them per rank in pinned RAM instead (read once at load); with the expert tier's staging each layer's cold experts are copied to the device once
  per prefill window, and the next layer's are read from the checkpoint while a layer runs. A teacher pass over a text file is
  `test_ppl --model glm5_next --chunk 512 --topk-out <file>` with `glm_logit_rows` at the prefill window's rows (8192 for `prefill_window=16` chunks of 512), each
  window scoring every row; with `--seq` rows shorter than a window, one window holds several rows, one slot each (`max_slots` of them). It can also be the source of the MTP head (`nvfp4_dense_src=<GLM-5.3-Flash>`: layer 45 quantized to NVFP4 from FP8 at load).
* `tp` 1, 2 or 4; on two GPUs the experts need the expert tier (`expert_cache` below 1) to fit. At `tp` 4 with every expert resident, the experts
  are sharded over the ranks (a quarter of every expert's intermediate width each); `expert_shard=0` keeps 72 whole experts per rank instead. On an
  agent transcript (8192 tokens, 512-row chunks) whole experts prefill in 5620 ms against 5880 sharded, and decode at 18.9 ms against 15.8 at M=1 (33.96 against
  31.0 ms for an 8-row verify): every rank of the sharded layout gathers and rotates the full hidden width of every route, four times the per-route work of
  whole experts, while a decode step with whole experts waits for the rank that drew the most routes. `shared_slice` (on) cuts the
  shared expert and the dense MLP of layers 0-2 over the ranks.
* Speculation: the DFlash2 drafter (`draft_model_dir`, taps of layers 5, 14, 24, 33 and 42) keeps a drafter context and tap ring per slot, so
  concurrent requests all speculate; with two slots a round drafts each slot's block in turn and verifies them in one target forward (`spec_joint`, on by
  default for DFlash2). The verify records each KDA row's inputs and replays the accepted rows instead of keeping a state snapshot per row.
  `speculator=mtp` uses layer 45 of the NVFP4 checkpoint or the original FP8 one (a plain MLA + MoE layer, quantized to NVFP4 at load), so it needs
  `nvfp4_dense_src` (`configs/glm_mtp.json`); with `spec_suffix` a round verifies a suffix match over the request's own text instead of the head's chain.
* Images: GLM's own tower (24 RMSNorm / SwiGLU blocks, 2x2 conv merge). With the DFlash2 drafter the arena has too little left for it, so image
  input stays off unless memory is freed, for example `--set expert_cache=0.95`.
* Memory and context (defaults `max_seq` 12288, `max_slots` 1):
  * `expert_cache` (0 to 1, or `auto`): the resident share of the routed experts; the cold ones stay in pinned host memory and are read over PCIe.
    `auto` takes the largest share the arena holds after the other weights, the drafter (its file size) and a 0.25 GiB margin; the log prints the plan.
    Each point of `expert_cache` costs about 0.26 GiB per GPU.
  * `kv_format=nvfp4` stores the single latent tensor in 4 bits (`fp8`, `k8v4` = 8 bits; against FP16 the 4-bit cache moves the perplexity by +0.008 NLL
    on 3000 tokens, FP8 by +0.001); `kv_pool=<tokens>` lets the slots share one pool of KV pages
    instead of owning `max_seq` each: a request starts once the pool holds its prompt, and one that grows past it ends with finish reason `length`.
  * `kv_shard=true` (with `kv_pool`, 2 or 4 GPUs) spreads the latent cache over the GPUs: page p of a slot lives on GPU p % tp, which stores its
    rows, and the attention reads the rows it selects from the GPU that holds them over NVLink, so each GPU keeps a quarter of the latent pages at
    tp 4. The indexer's pooled keys follow the same pages: a GPU builds and scores the pools of its own pages, keeps its best 512 by (score,
    lowest pool), and after a barrier every GPU merges the four lists into the selection the unsharded indexer makes (the global best 512
    are each among their own GPU's best). A GPU reads the owner's copy of a row, which can differ from its own in the last bit (each GPU
    sums the all-reduce starting from its own part), so the results match the unsharded cache up to that rounding.
  * with the expert tier, `expert_stage` copies a layer's cold experts once into device scratch for prefill chunks, `route_resident_bias` adds a bias to the
    router score of resident experts (near-ties go to the device; it changes the routing), `cpu_experts` hands part of the cold experts to the CPU.
  * `prefill_window` (default 8) prefills several chunks layer by layer so the routed experts run once over all their rows; `moe_heavy_rows` runs an
    expert that at least that many rows of a chunk or window route to as FP16 dequantization + a tensor-core GEMM; it pays once a window
    gives an expert about 100 rows (128 with a window of 8 on GLM, 96 with 4 on DeepSeek).
  * `mem_log=true` prints the per-GPU breakdown at startup as `[mem]` lines.
* 256K context with the drafter on four 32 GB GPUs: `configs/glm_256k.json` (four slots sharing a 262144-token pool, `kv_format=nvfp4`, `expert_cache=auto`,
  NVFP4 dense groups, images off). Two slots with every expert resident:

```
build/volta_server --model-dir <GLM-5.3-Flash-exl3-3.05bpw> --speculative --draft-model-dir <GLM DFlash2> \
	--set max_seq=262144 --set max_slots=2 --set kv_format=nvfp4 --set kv_pool=262144 --set expert_cache=1.0 --set max_image_tokens=0
```

## Qwen3.8-Flash-Next (`qwen4_exp`)

| Item | Value |
|---|---|
| Layers | 48: every 4th is full attention (QSA), the rest GDN linear attention |
| Hidden | 2560, vocabulary 248320, untied head, no final norm (a final mixer collapses the streams) |
| Full attention | 24 Q heads, 2 KV heads, head_dim 256, partial rotary 0.25, interleaved M-RoPE (11/11/10), q / k RMSNorm, interleaved output gate |
| GDN | 16 K heads x 128, 48 V heads x 128, conv kernel 4, sigmoid-gated output RMSNorm |
| QSA indexer | 4 heads x 128 and one key per token, scored over pools of 4 tokens; past 2048 tokens of context a row attends the best 512 pools plus the incomplete tail |
| MoE | 512 experts, top 10, intermediate 640, plus a shared expert (640) with a sigmoid gate |
| Residual | 4 FP32 streams with a gated residual (low rank 320, per channel) instead of input / post norms |
| PLE | an n-gram embedding layer ahead of decoder layer 1: hashed 3-grams, 16 heads x 160, a table of 128 shards x 2.5M rows, causal dilated conv, grouped RMSNorms, key / value projections into the streams |
| MTP | one full-attention block with its own gated residuals, MoE and mixer, the shared head |
| Vision | the tower of the Qwen3.5 family |

The gated residual, per site (it replaces norm + residual add), with `x` the FP32 streams `[R, 4, 2560]` and FP16 weights (`hc_norm` `[10240]`,
`down` `[320, 10240]`, `up` `[10240, 320]`, `inject` `[4, 10240]`):

```
normed = x * rsqrt(mean(x^2, -1) + eps) * (1 + hc_norm).reshape(4, 2560)
flat   = normed.reshape(R, 10240)
t      = silu(flat @ down^T / 4)                                  # [R, 320]
mixed  = mean_over_streams(sigmoid(t @ up^T).reshape(R, 4, 2560) * normed)   # the sublayer input, FP16
post   = 2 * sigmoid(flat @ inject^T / 4)                         # [R, 4]
after the sublayer: x[:, s, :] += post[:, s] * sublayer_out
```

The final mixer is the same without `post` and gives the head's input. Decode rows compute it in FP32; at `tp` 4 a decode or verify forward (up
to 32 rows) runs each site as one kernel (`hcx`): the sublayer's all-reduce, the gated add, the norm and the mix, each rank computing a quarter of
`t` and of the mixed columns and exchanging them. Prefill chunks run `flat @ down^T` and `t @ up^T` as tensor-core GEMMs on the FP16-rounded
operands (`gr_hilo` adds a second GEMM on the rounding errors). At `tp` above 1 a prefill
chunk's rows are owned a quarter per rank (`gr_rows`): a rank mixes, gates and applies only its own rows, the sublayer outputs are reduce-scattered
by row instead of all-reduced and the mixed rows all-gathered, and the streams are gathered whole before the PLE layer and the head. Forwards with
drafter taps, steering or a looped core mix every row on every rank.

With the routed experts all resident, a prompt prefills eight 512-row chunks at a time layer by layer (`prefill_window`), as one forward of
their 4096 rows except for the kernels that run along the sequence: the gated residuals (row ownership split over the window), the projections,
norms, shared expert and collectives run once over every row, the routed experts too (NVFP4 on the tiled kernels, `moe_tiled_routes`: the routes
sorted by expert into tiles of 64, an expert's weights decoded once per 32 of its rows; EXL3, GGUF and FP16 on their prefill kernels), and the
GDN conv and scan, the QSA indexer, RoPE, the KV store, the attention and the PLE layer chunk by chunk. A row's results do not depend on the
rows beside it, so the logits match chunk-by-chunk prefill up to the GEMMs' tile choice; the MTP head's prompt pass reads each chunk's streams
afterwards, and a DFlash2 drafter's taps are published for each chunk's rows from the window's. Not with images, a looped core, steering or
`expert_cache` below 1.

* Parallelism: `tp` 1, 2 or 4. GDN, attention and the dense projections are split over the ranks, the routed experts are placed whole (512 / `tp` per
  rank), the shared expert runs on rank 0 beside the routed ones, and the vocabulary is sharded for the head. The EXL3 conversion keeps 61 GB of
  weights on the GPUs (15.3 GiB per GPU at `tp` 4); `expert_cache` below 1 keeps the cold experts in pinned host memory (`cpu_experts` hands part of them
  to the CPU, `configs/flash_next_cpu_experts.json`).
* PLE: the n-gram table stays in host memory, memory-mapped (the conversion's `ngram_embedding.safetensors`, 39 GB of trellis rows; the NVFP4
  checkpoint's FP8 shards, 51 GB; a GGUF conversion's block-quantized rows). `ngram_resident` reads it into memory at load (a thread; lookups that
  went to the disk stalled the GPUs before a forward). An FP8 table of at most a quarter of the host's memory (Qwen4-35B-A3B's 20.5 GB) is then pinned,
  and the GPUs gather a forward's rows themselves from the token history of every slot they keep, so a speculation round's verify reads its draft block
  without a trip through the host. Otherwise the rows of a forward are decoded on the host, every rank a share of the rows (for prefill chunks while
  the GPUs run the layers before the PLE layer).
* Weights:
  * EXL3: `Swift-Qwen3.8-Flash-Next-exl3-4.00bpw` (stock tile order) or a Volta-order conversion of the base model; experts 2, 3 or 4 bits, the
    attention and GDN projections 7 / 8 bits ([QUANTIZATION.md](QUANTIZATION.md#bit-widths-of-the-exl3-checkpoints)).
  * NVFP4, with the EXL3 directory as the model: `nvfp4_experts=<NVFP4 dir>` takes the routed experts from the
    modelopt checkpoint (`Qwen3.8-Flash-Next-NVFP4`), `nvfp4_dense=<groups>` quantizes dense groups from its BF16 tensors at load (`gdn`, `attn`, `idx`,
    `head`, `shared_gate`, `shared_up`, `shared_down`, `shared`, `all`; `gdn,attn,idx,head,shared_gate,shared_up` is the recommended set, `shared_down`
    costs perplexity), `nvfp4_dense_dir` loads calibrated tensors instead of round-to-nearest, `mtp_nvfp4=true` reads the MTP head from the NVFP4 checkpoint
    (its FP8 experts and BF16 dense tensors quantized to NVFP4 at load).
  * NVFP4 only: the NVFP4 checkpoint as `model_dir` (`configs/flash_next_nvfp4.json`: 4 slots of 256K, MTP, `vram_reserve_mib` 1536 for the
    decode graphs). Its routed experts load as they are, its BF16 tensors (the dense projections, the head, the hyper-connections, the vision
    tower) as FP16, and the MTP head's FP8 experts are quantized to NVFP4 at load; `nvfp4_dense=<groups>` quantizes dense groups (and with `all`
    the MTP head's) to NVFP4 instead (`configs/flash_next_nvfp4_only.json`: `all`, the smallest). The n-gram table is read in place from its FP8 shards.
  * GGUF: llama.cpp's `qwen4exp` architecture. Its MTP block is not read; `mtp_head_dir=<NVFP4 dir>` takes the head from the NVFP4 checkpoint.
  * calibrated NVFP4 dense tensors come from `volta_nvfp4 --model flash|glm` over the Hessians that
    `ENGINE_HESSIAN_DIR=<dir> test_ppl --model qwen4_exp|glm5_next --calibrate --file <text>` writes (GLM: `ENGINE_HESSIAN_LAYERS=lo-hi`, a third of the layers per pass).
* Speculation: `--speculative --set speculator=mtp` drafts with the checkpoint's head (state per slot; `mtp_depth`, default 7, is the most draft
  tokens per round). Concurrent requests speculate together: a round runs one draft chain for every speculating slot and verifies their blocks
  in one forward of up to 16 rows (`spec_joint`; with 4 slots the blocks are 4 rows). The DFlash2 drafter (`draft_model_dir` = `Qwen3.8-Flash-Next-DFlash2`, `configs/flash_next_dflash2.json`) drafts a block per round
  from the outputs of layers 5, 15, 25, 35 and 45 (each the mean of the four streams), kept in a per-slot ring of the last 2048 positions that
  prefix-cache snapshots carry; it is tensor-parallel like the target, and the blocks of concurrent slots are verified in one forward of up
  to `spec_verify_rows` rows (16 by default, four slots a round with their blocks cut to fit; 64 holds eight whole blocks; `spec_joint_max`
  sets how many slots share a round). Greedy output equals plain decoding with either.
* Context: decode attends the QSA selection through a sparse kernel, so it stays nearly flat in context; the 256K window with 2 slots fits.
  Prefill chunks past the budget run the sparse attention on consecutive rows together (`qsa_group`): a block takes the union of their
  selected keys once and masks each key to the rows that chose it.
* Prefix snapshots hold the GDN state, conv history, the n-gram conv ring and token context, KV rows and pooled index keys.
* Tokenizer: the split regex differs from Qwen3.8-27B's (marks are not letters), handled in `tokenizer.cpp`.
* Known limit: when the model writes about its own chat template inside a thinking block it can emit the real `<|im_end|>` token, which ends the
  generation with `end_turn` and no visible output.

```
build/volta_server --config configs/flash_next_nvfp4.json      # the NVFP4 checkpoint, MTP, 256K x 4 slots
build/volta_server --model-dir <Flash-Next EXL3> --speculative --set speculator=mtp
```

## Qwen4-35B-A3B (`qwen4_moe`)

The Flash-Next architecture at other sizes: `model_type: qwen4_moe` loads through `qwen4_exp` with every size read from `config.json` (the sizes below), the stacked
BF16 experts, a BF16 n-gram table and the tokenizer / chat template under `tokenizer-compat/`.

| Item | Value |
|---|---|
| Layers | 40, the same 3 GDN : 1 full attention pattern |
| Hidden | 2048, vocabulary 248320 |
| Full attention | 16 Q heads, 2 KV heads, head_dim 256 |
| GDN | 16 K heads x 128, 32 V heads x 128 |
| MoE | 256 experts, top 8, intermediate 512, plus a shared expert (512); the router softmaxes the selected logits (the weights sum to 1) |
| Residual | 4 FP32 streams, low rank 256 |
| PLE | 128 BF16 shards of [1250028, 128] rows, memory-mapped on the host (38 GiB) |
| Context | 1048576 positions in the config |

* **BF16 original.** The routed experts are stacked tensors (`mlp.experts.gate_up_proj` [E, 2 I, H], gate rows first, and `down_proj` [E, H, I]); they are converted to FP16
  at load and run on the dense FP16 expert kernel (`FP16MoE`, `inc/engine/modules/fp16_moe.h`: the FP8 MoE kernels with a dense expert template). TP=4 holds 16.9 GiB of
  weights a GPU; decode is 7.6 ms a token (132 tok/s).
* **Chat format.** The real encoder (`encoding_qwen4.py`) is code; `tokenizer-compat/chat_template.jinja` renders the same text on the 224 cases in `tests/data`
  (`tests/tools/gen_chat_goldens.py` checks it against the encoder). The reasoning efforts are `xhigh`, `high`, `low` and `off`; the server maps the OpenAI names onto them
  (`minimal` / `low` to low, `medium` / `high` to high, `off` / `none` to off, the rest xhigh) and the prompt without a setting says `high`.
* **Quantized checkpoints.** NVFP4 (`volta_nvfp4 --experts` for the stacked experts, `--model flash` for the dense groups) and EXL3 (`volta_quantize` without a template),
  see [QUANTIZATION.md](QUANTIZATION.md#qwen4-35b-a3b). A ModelOpt NVFP4 checkpoint (`RadixArk/Qwen4-35B-A3B-NVFP4`) loads as the model directory: its NVFP4
  routed experts, its BF16 tensors as FP16, its FP8 n-gram table (one FP32 scale) and its MTP block's stacked BF16 experts as dense FP16.
* **Images and video** run on the Flash-Next tower code: the same vision config apart from the merger's output width (2048, read from `vision_config`).
* **Speculation.** `speculator=mtp` with the checkpoint's own MTP block. A verify block's rows (up to 16, one slot's block or several slots'
  together) compute exactly as single rows do, so speculative output equals plain greedy decoding (`diag_rows` measures it): the fused sites sum in
  an order that does not depend on the row count, the mixes outside them take the split-K gate at every row count, and with `exact_rows` at its
  default (`auto`) NVFP4 blocks of 9 to 16 rows keep the 8-row kernel's split of the inputs at every output width and a GGUF checkpoint's
  projections stay on the GEMV up to 8 rows (an EXL3 checkpoint's GEMV takes one split of the inputs at every row count). Exceptions that can
  flip near-ties (`test_mtp --max-gap`): a dense trunk left in FP16 at 12 to 16 rows and a GGUF checkpoint's blocks of 9 to 16 rows
  (`exact_rows=all` covers both), and everything under `exact_rows=off`. A DFlash2 drafter (`draft_model_dir`, e.g.
  `RadixArk/Qwen4-35B-A3B-Dflash2`: 2 KV heads, each held by two of the four GPUs) is tapped at the layers its `target_layer_ids` name, at the
  boundary after each, in the form it was trained on: an SGLang / SpecForge export (`specforge_artifact.format` `sglang`, as RadixArk's) reads the
  next layer's attention-site input (the mix of the streams that sublayer reads), other drafters (Flash-Next's) the mean of the streams.
* **Shared expert.** It runs on rank 0 beside the routed experts. With NVFP4 experts and an NVFP4 shared expert at `tp` > 1, `moe_shared_routed` instead runs it at
  decode rows (1-8) as one more route of each row in the routed-expert kernels of the rank whose experts were chosen least that call, so no rank waits for
  another's shared expert at the next site (about 3% faster plain decode); the rank then depends on every row of the call, and with it a row's logits.
* **Context.** The 1M positions of the config fit at BF16 with one slot (11.1 GiB of buffers a GPU at TP=4, about 11 KB a token); the needle test passes at
  32K, 128K, 256K and 1M. QSA keeps the attention at about 2K tokens a row, but its indexer reads every pooled key: prefill and the selection grow with
  the context (see [PERFORMANCE.md](PERFORMANCE.md)).

## Gemma 4 (`gemma4`)

* The text models of `google/gemma-4-31B-it` and `google/gemma-4-E4B-it`, the layout read from the checkpoint's `config.json` (`text_config`): the
  layers in the order of `layer_types` (sliding-window or full attention), each kind's KV heads and head_dim, the window, the full layers' K = V
  (`attention_k_eq_v`) and proportional RoPE (`partial_rotary_factor`), the widths, KV sharing and per-layer inputs. A field the pipeline doesn't
  implement (the MoE block of the 26B-A4B, attention biases, another activation or RoPE) fails the load with the reason.
  * 31B: 60 layers, every 6th full attention (10 layers: 4 KV heads, head_dim 512, K = V, proportional RoPE over 64 pairs), the other 50
    sliding-window attention (1024 positions, 16 KV heads, head_dim 256); 32 Q heads, hidden 5376, MLP 21504.
  * E4B: 42 layers, every 6th full attention (7 layers: 2 KV heads, head_dim 512, a V projection of their own), the other 35 sliding-window attention
    (512 positions, 2 KV heads, head_dim 256); 8 Q heads, hidden 2560, MLP 10240. The last 18 layers have no K / V of their own: each attends with
    those of layer 22 (sliding) or 23 (full). Per-layer inputs: a [262144, 42 x 256] table that stays in the checkpoint's mapping on the host (a
    forward's rows are copied up and decoded on the device), mixed with a projection of the token embeddings, a 256-value slice of it gated into every
    layer after its MLP. A prefill chunk that needs at most its last row's logits runs the KV-sharing layers over its last 17 rows only (the smallest
    prefill-sized forward, so those logits are the whole chunk's), and none of them without logits. `tp` 1 or 2.
  * Both: sandwich norms, an FP32 residual stream, a tied head with a final logit softcap of 30, vocabulary 262144.
* Weights: EXL3 (exllamav3's conversions), NVFP4 (modelopt: the MLP in NVFP4, attention and the tied head BF16; `nvfp4_dense=attn,head` or `all`
  quantizes those at load), GGUF (llama.cpp's `gemma4` architecture, e.g. the QAT Q4_0 releases).
* Caches: the sliding-window layers keep a ring of the window and one 512-row prefill chunk per slot (31B: 1536 positions, E4B: 1024), the
  full-attention layers every position; prefix-cache snapshots keep the sliding layers' last window.
* Speculation (31B): the DFlash drafter `z-lab/gemma-4-31B-it-DFlash` (a DFlash v1 `DFlashDraftModel`, also as an EXL3 conversion) through
  `draft_model_dir`: a 16-row block of which the first 8 rows are verified, taps of layers 1, 12, 23, 35, 46 and 57, one full-attention layer over every
  position (the drafter takes each prefill chunk's taps as they are written). `speculator=suffix` with `spec_suffix` needs no model.
* Speculation with Google's assistant drafter (`speculator=mtp`, `tp` 1): `google/gemma-4-*-it-assistant` or llama.cpp's `mtp-*.gguf` conversions of
  it (the `gemma4-assistant` architecture), found beside a GGUF model or named by `mtp_head_dir`. Of several `mtp-*.gguf` files the one with the model
  file's type tag is taken: the Q4_0 conversions are of the assistant Google trained for the QAT Q4_0 model, the others of the plain one. Four layers
  of width 256 without K / V of their own: a draft step projects [the token's scaled embedding | a 2560-wide state] down, attends with the model's
  K / V (its sliding layers with layer 22's, its full layer with layer 23's on E4B) at the position of the round's first draft token for every step,
  and scores the vocabulary with its own tied head; the state is the model's final-norm row of the last committed position, then the projection of
  the step's output. The centroid head of the checkpoint is not used.
* Images: the checkpoint's vision tower (ViT blocks with a 2-D rotary, 3 x 3 pooling into at most 280 soft tokens, `max_image_tokens` caps that)
  from the BF16 `model.vision_tower.*` tensors, on CUDA, CPU and Vulkan; E4B's projections clamp to the checkpoint's ranges. The 31B's image tokens
  attend to the whole image on the sliding-window layers and causally on the full-attention ones, and a prefill forward never splits an image. A GGUF
  directory's towers are its `mmproj` file (llama.cpp's `clip` architecture with the `gemma4v` projector, and for E4B the `gemma4a` audio tower, e.g.
  `mmproj-gemma-4-E4B-it-BF16.gguf` beside the model). Video: 32 frames as images of at most 70 soft tokens each, with `mm:ss` stamps.
* Audio (E4B): the checkpoint's conformer audio tower, 25 tokens a second of audio (`input_audio` parts; `max_audio_seconds`, [FEATURES.md](FEATURES.md#multimodal)).
* Prompts: the chat template's `<|channel>thought ... <channel|>` reasoning and `<|tool_call>` calls are parsed ([SERVER.md](SERVER.md#output_parsercpp)).
* Defaults: `max_seq` 32768, `max_slots` 8.

```
build/volta_server --model-dir <gemma-4-31B-it-exl3> --speculative --draft-model-dir <gemma-4-31B-it-DFlash>
build/volta_server --model-dir <gemma-4-E4B-it-Q4_0> --speculative --set tp=1 --set speculator=mtp     # mtp-gemma-4-E4B-it-*.gguf beside the model
```

## DeepSeek-V4.1-Flash (`deepseek_v41`)

* 40 layers on four hyper-connection streams: every layer attends a 128-token sliding window, and from layer 2 on also compressed KV entries
  chosen by sparse indexers (layers 2, 8, 14 and 20 write the compressed KV, layers 20-39 read layer 20's); 64 heads, hidden 5120, a routed MoE of
  384 experts (top 6, intermediate 2304) plus a shared expert; Engram n-gram lookups at layers 1 and 14; vocabulary 129280. CUDA only; `tp` 1, 2 or 4.
* Weights:
  * EXL3: exllamav3's own conversions (such as `turboderp/DeepSeek-V4.1-Flash-1017-exl3`; its 1.68 bpw experts are 1.5 and 2 bpw) or those of the
    sudoingX / 0xSero layout. exllamav3's releases keep the Engram tables in `ngram_embedding.safetensors`, which the loader opens next to the shards;
    for the other repositories `model-00047-of-00048.safetensors` and `model-00048-of-00048.safetensors` of `deepseek-ai/DeepSeek-V4.1-Flash-1017`
    go into the model directory.
  * Packs that keep the original FP8 attention, shared-expert and indexer weights and quantize only the routed experts (each projection of an expert at
    its own width, 1 to 4 bits) load as they are: the FP8 tensors stay FP8 in device memory (`fp8_resident`), and a layer's experts run as one launch with a
    per-expert width table.
  * The original (`deepseek-ai/DeepSeek-V4.1-Flash-1017`): FP8 E4M3 dense weights with E8M0 32 x 32 block scales, converted to FP16 at load, and
    MXFP4 routed experts (e2m1 codes with an E8M0 scale per 32 values) kept as they are and decoded inside the expert GEMM (`FP4MoE`). When they do
    not all fit (290 GB) whole experts go to the ranks' expert tiers, the rest in pinned host memory, or with `expert_stream` read from the
    checkpoint before each layer: the teacher and calibration runs (`test_ppl`) of the engine's own quantization load it that way.
  * GGUF: llama.cpp's `deepseek41` conversions (such as `ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF`): a build's parts and the shared Engram file
    (`DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf`, linked as the build's next part) in one directory with the original `config.json` without its
    `quantization_config`, the tokenizer files and `engram_hash.bin`. The Engram rows are IQ4_NL blocks, decoded on the host.
  * either way, `python tests/tools/dsv41/engram_hash_tables.py <model dir>` (a venv with `torch`, `transformers` and `sympy`) writes the hashing tables
    the engine reads, `engram_hash.bin`, once per directory.
* Routed experts: they take what the arena holds after the drafter (each rank sizes its share from its own remainder); the rest stay in pinned host
  memory and are read in place. With `expert_heat_file` the route counts are saved at exit and the next start deals the experts to the ranks by heat and
  keeps the hottest on the device; every `expert_adapt_every` decode steps the most used host-memory experts swap with the least used resident ones of the
  same width. `expert_shard` (auto: on for GGUF experts) gives every rank a slice of every expert instead of whole experts.
* Prefill: `prefill_window` (-1: as many chunks, up to 4, as the arena holds once every routed expert is resident, else one chunk at a time; up to 16)
  runs several chunks layer by layer; `prefill_truncate` (-1, exact) runs layers 20-39 only for the last 2541 rows of a prefill call (0 runs every row
  through every layer). The indexer scores every row on tensor cores (two rows a block, so decode, verify and prefill rows sum in one order) and
  splits each row's top-k selection over many blocks (a radix pass a launch; the list is the one a single block would pick), the router runs
  prefill rows as a GEMM, and the Engram rows of the next prefill window are read ahead on host threads.
* One-row decode steps run each rank's slice of the shared expert on a side stream beside the routed experts (`side_streams`; at verify rows the
  two compete for the GPU and run one after the other).
* Caches: the checkpoint's own grids (window rows E4M3, compressed entries and index keys E2M1, each with its block scales), a full copy on every rank:
  about 0.9 KB per token of a slot, plus 0.75 KB per token of `max_seq` for the rotary tables and the indexer's scores. `kv_format` is ignored.
  Prefix-cache snapshots hold the compressed KV and index keys of their positions plus the last 128 window rows of each layer.
* Speculation: `speculator=suffix` with `spec_suffix` (no model), or `speculator=dspark` with the checkpoint's own block drafter (three small blocks of
  window attention and a 128-expert MoE, entered through the trunk's stream means at layers 37-39, with a bigram head and a confidence head):
  `tests/tools/dsv41/quantize_dspark.py --model <checkpoint> --out <dir>` quantizes it to EXL3 (experts at 3 bits by default) plus the official tensors it
  needs, and `draft_model_dir` points at that directory. A round drafts 5 tokens, keeps those whose confidence passes `dspark_conf`, and verifies them in
  one forward. Snapshots carry the trunk taps of the last 128 positions, so a restored slot keeps speculating.
* Images: the checkpoint's ViT and aligner on rank 0 (`max_image_tokens`, 9 patches per token, the span adding a start, an end and a newline token per row);
  image tokens route with the checkpoint's `bias_vl` and stay out of the Engram n-grams. The tower's memory comes out of rank 0's resident experts.
* Prompts: the checkpoint's `encoding/encoding.py`, built in (no chat template): thinking and reasoning effort (low 50, medium 60, high 75, max 100),
  tools as DSML tool calls.
* Calibration: `hessian_dir` captures the inputs of the attention projections (`wq_a` / `wkv`, `wq_b`, each `wo_a` group, `wo_b`), the shared and
  routed experts (the FFN input, the shared expert's `w2`), `engram.wkv` and the head; `route_dump` (`route_dump_rows` caps the rows a layer) the
  router's input rows and choices. A capture runs every row through every layer (`prefill_truncate` is off) with the shared expert whole on rank 0.
* Defaults: `max_seq` 16384, `max_slots` 1. `configs/deepseek_v41.json` serves the 1.68 bpw EXL3 pack with the DSpark drafter (`dspark_conf` 0.7)
  and 576 image tokens:

```
build/volta_server --config configs/deepseek_v41.json
```

## Mistral 5 Nano (`nemochonk`)

* 72 sublayers in 40 blocks, each a mixer and at most one feed-forward (`hybrid_layer_pattern`): 32 Gated DeltaProduct mixers (24 heads, 128-wide
  keys and 64-wide values, three delta-rule updates a token, the output gate before a per-head RMSNorm), 8 sparse MQA mixers (16 query heads over one
  256-wide KV head, no positional encoding, each with a DSA indexer of 4 heads of 128 picking 2048 positions per row once a row sees more), 28 latent MoE
  layers (512 experts, top 10, normalized sigmoid routing with a score-space bias, times 3.16, plus a shared expert; the routed experts compute in a
  768-wide latent of the 3072-wide hidden and, as a shortcut, read the residual from before their block's mixer) and 4 dense FFNs. Every MLP is a
  non-gated squared ReLU clamped with `16 tanh( x / 16 )`. The residual is three streams that each sublayer reads and writes with fixed learned
  weights. Vocabulary 262144 (Tekken). CUDA only; `tp` 1, 2 or 4.
* Weights: Mistral's release as it is (`mistralai/NemoChonk-Nano-95B-A7B-Preview`: `params.json`, `consolidated-*.safetensors`, `tekken.json`, no
  `config.json`). The routed experts stay MXFP4 (e2m1 codes, an E8M0 scale per 32 values) and run in `FP4MoE`; every other weight is BF16, converted
  to FP16 at load (the attention and FFN weights' MXFP8 training scales are not applied). 13.3 GiB a GPU at `tp` 4.
* Tensor parallel: every rank holds its slice of every routed expert's intermediate width (a token's ten routes run on every rank at a quarter of the
  bytes), the latent's partial sums go to the all-reduce of the mixer's update (one reduce for both), and the shared expert's down projection sits
  beside the rank's input columns of the latent up projection, so the shared and the routed experts' updates come out of one GEMV.
* `expert_cache`: below 1 (a fraction, or `auto` for what the arena holds after the dense weights) the other experts of every MoE layer keep
  their MXFP4 codes in pinned host memory, read in place over PCIe (a static split; for a checkpoint whose experts do not fit the GPUs).
* `nvfp4_dense`: `gdp` (the Gated DeltaProduct projections), `head` and `latent` (the latent down projection), or `all`, quantize those BF16
  weights to NVFP4 at load (round to nearest): fewer bytes a token at a cost in agreement with the BF16 weights (opt-in; the FP8 attention and
  shared-expert weights stay FP16).
* Caches: the K and V of the one KV head and the indexer's 128-wide key of every attention layer in FP16, a full copy on every rank (10 KB per token of a
  slot); the Gated DeltaProduct state in FP32 (24 MiB a slot, split over the ranks). Prefix-cache snapshots hold the state and the KV and index-key
  rows of their positions.
* Speculation: `speculator=mtp`, the checkpoint's MTP head (its own sparse MQA block with an indexer and a latent MoE), chained on its own output.
* Prompts: the chat template mistral_common generates for the v15 tokenizer, built in (the checkpoint ships none): `[MODEL_SETTINGS]` with the
  reasoning effort (low, high, max; high by default), `[THINK]` reasoning, `[TOOL_CALLS]name[ARGS]{...}` tool calls.
* Images: the checkpoint's Pixtral tower on rank 0 (3.4 GiB with the scratch for `max_image_tokens` 1024; [FEATURES.md](FEATURES.md#multimodal)).
  mistral_common's preprocessing; an image's span is ( `[IMG]` * w + `[IMG_BREAK]` ) * h with the last break `[IMG_END]`. A larger budget than the
  default 1024 tokens is needed for mistral_common's full 1540-pixel sides (3025 tokens).
* EXL3 experts: `volta_quantize` quantizes the routed experts from the release's MXFP4 (calibration and route dump from `test_ppl --calibrate`,
  [QUANTIZATION.md](QUANTIZATION.md)); the pipeline loads a layer's experts as trellises where the checkpoint has them (the others MXFP4) and runs them
  on the trellis MoE kernels' non-gated form.
* Flash (`NemoChonk-Flash-422B-A24B`): the router's bias on the logits is implemented; its experts do not fit the GPUs unquantized (`expert_cache`).
* Defaults: `max_seq` 32768, `max_slots` 2.

```
build/volta_server --model-dir /path/to/NemoChonk-Nano-95B-A7B-Preview --speculative --set speculator=mtp
```
