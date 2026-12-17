# Volta Engine

Yet another (slopped) inference engine, tailored in C++ for Volta, specifically 4xV100 SXM2 systems (~~T180-G20~~ T181-G20).

## Build

CUDA 12.x is required for SM_70, as 13+ drops SM_70 support.
* Additional backends are in place (CPU/Vulkan), but are untuned and merely for scaffolding, not performance.

To compile, run `cmake -B build && cmake --build build`. SM_86 (RTX 30xx) and SM_89 (RTX 40xx) are built with `-DCMAKE_CUDA_ARCHITECTURES="86;89"` (or `"70;86;89"` for one binary covering all three); the tensor-core kernels take native `mma.m16n8k16` paths there (the Volta `m8n8k4` is only emulated on newer cards). Details in [docs/GETTING_STARTED.md](/docs/GETTING_STARTED.md).

AMD RDNA GPUs (e.g. RX 7900 XTX, gfx1100) build with ROCm: `cmake -B build_rocm -DENGINE_BACKEND=ROCM -DCMAKE_HIP_ARCHITECTURES=gfx1100`. The port runs every kernel with the tensor-core instructions emulated, so it is correct before it is fast; see [docs/ROCM.md](/docs/ROCM.md).

## Run

You can either pass a [config.json](/configs/example_qwen.json) via: `build/volta_server --config ./path/to/config.json`, or specify config variables per the auto-generated [docs/CONFIG.md](/docs/CONFIG.md).

Accepts either OpenAI-formatted payloads via `/v1/chat/completions`, or the Anthropic-formatted endpoint via `/v1/messages`.

A monitor page of possibly-useful runtime statistics are provided via `/monitor`.

Additional details are in [docs/GETTING_STARTED.md](/docs/GETTING_STARTED.md) (building and running) and [docs/MODELS.md](/docs/MODELS.md) (per-model setup); [docs/README.md](/docs/README.md) indexes the rest.

## Why?

This aims to milk every drop of perf from my V100s with the realistic goal of serving GLM-5.3-Flash as lossless-ly as possible.

Most inference engines treat Volta (SM_70) as a second class citizen and fall back to eager, unfused kernels. Existing solutions do come with their pros and cons:
* 1Cat-vLLM boasts the best performance out of the box, but only really guarantees that with NVFP4 weights and quite a hefty stack. Models that require higher quantization like GLM-5.3-Flash are boxed out (and solutions like `vllm-exl3` are severely capped).
* exllamav3, while boasting higher quantization, better perplexity, and utilization of the CPU for host-side expert residence, but can only achieve ~60% of the cap due to quantization overhead, even with optimizations.
* llama.cpp is a mixed bag, and forking it dooms it to never get rebased without headaches (and submitting it as a valid PR is a fools errand).
* Strata targets one model (Qwen3.8-Flash-Next) really well, but neglects the specialized coverage for SM_70, and is geared towards lower end specs.

### Why not?

This project is heavily slopped. Strict tests are in place to ensure lossless-ness and corrrectness, but those only go so far. A lot of the documentation is a heavy reflection of this slop.

I am *heavily* prone to sidequests with heavily experimental/exotic features (such as extended trellis quantization) whose mileage HEAVILY varies.

Supported, tested configurations are narrow, as it's limited to what I currently have on hand, so gaps in coverage may exist. On the other side, some values may end up hard-coded, or undocumented, that may only pertain to a specific system used during development.

## Features

* models: Qwen3.8-27B, GLM-5.3-Flash, Qwen3.8-Flash-Next, Gemma 4 (31B, E4B), DeepSeek-V4.1-Flash and Mistral 5 Nano (NemoChonk), plus MiniMax-H3 video + audio generation
* weight formats: EXL3 (stock or Volta tile order), NVFP4 and GGUF, and EXL3 checkpoints with NVFP4 experts or dense groups swapped in at load
* serving: OpenAI and Anthropic APIs with reasoning and tool-call parsing, a prefix cache in pinned host RAM, a `/monitor` page
* speculative decoding: MTP, DFlash(2), DSpark
* image input on every text model
* two-tier expert residency for the MoE models (hot experts on the GPUs, the rest in pinned host RAM)
* backends: CUDA (SM_70, SM_86, SM_89), ROCm (RDNA), CPU and Vulkan

The full list, with the docs for each part, is in [docs/README.md](/docs/README.md).

## Metrics

Decode speed of one request through the streaming API on 4x V100-SXM2-32GB at 250 W, every expert on the GPUs, greedy, thinking off. Agent turns are replayed from a recorded Claude Code session (11-20K-token prompts); math and code are GSM8K and MBPP problems. Each model's best speculator for the kind of text:

| Model | Weights | Agent turns, tok/s | Math / code, tok/s |
|---|---|---|---|
| Qwen3.8-27B | NVFP4 | 197 (DFlash2) | 368 / 347 (DFlash2) |
| Qwen3.8-Flash-Next | NVFP4 | 277 (MTP) | 442 / 414 (DFlash2) |
| Qwen4-35B-A3B | NVFP4 | 284 (DFlash2) | 676 / 603 (DFlash2) |
| GLM-5.3-Flash | EXL3 3.05 bpw, Volta order | 127 (DFlash2) | 182 / 192 (DFlash2) |
| DeepSeek-V4.1-Flash | EXL3 1.68 bpw, Volta order | 121 (DFly2) | 149 / 139 (DFly2) |
| Gemma 4 31B | EXL3 4.0 bpw | 72 (DFlash) | 163 / 147 (DFlash) |
| Gemma 4 E4B (one GPU) | GGUF Q4_0 | 165 (MTP) | 268 / 239 (MTP) |

Which speculator wins depends on the text: on Flash-Next the checkpoint's MTP head on agent turns, which copy much of their input, and the DFlash2 drafter on math and code; on Qwen4-35B-A3B the DFlash2 drafter on all of them. Step latency, prefill, the method, and an earlier session's configurations (EXL3 and GGUF builds of the Qwen models, both GLM tile orders, DeepSeek-V4.1-Flash's earlier checkpoints, MTP depths) are in [docs/PERFORMANCE.md](/docs/PERFORMANCE.md); perplexity per configuration and the EXL3 bit widths are in [docs/QUANTIZATION.md](/docs/QUANTIZATION.md).

A model's weight format largely decides its speed (NVFP4 decodes faster than EXL3 trellis at a similar size, and a smaller EXL3 quant faster than a bigger one), at the cost of perplexity.

## Notices

Unless otherwise credited/noted in this repo or within the designated file, this repository is licensed under AGPLv3.

CUDA kernels / code scaffollding are heavily referenced from:
* [dnv2003/v100-skinny](https://github.com/dnv2003/v100-skinny) for NVFP4 kernels
* [1CatAI/1Cat-vLLM](https://github.com/1CatAI/1Cat-vLLM) for NVFP4 kernels
* [turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3) for EXL3 kernels
* [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) for the GGUF block formats, their CUDA and CPU dot-product and dequantization kernels and their Vulkan mat-vec and matmul shaders, vendored unchanged under the MIT license in [src/kernels/cuda/gguf/ggml](/src/kernels/cuda/gguf/ggml), [src/kernels/cpu/gguf/ggml](/src/kernels/cpu/gguf/ggml) and [src/kernels/vulkan/ggml](/src/kernels/vulkan/ggml)
* [ikawrakow/ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) for its iqk CPU matrix multiplications of several GGUF rows, vendored unchanged under the MIT license in [src/kernels/cpu/gguf/ik](/src/kernels/cpu/gguf/ik)
* [Niko1221/Strata](https://github.com/Niko1221/Strata/) for online experts streaming (rather than a static/offline approach)
* a bunch of extra slopped optimizations from abandoned private experiments of the above
