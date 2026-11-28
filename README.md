# mINF

**Metal-native inference.**
High-performance AI inference for Apple Silicon.

mINF is an LLM inference engine written for Apple Silicon GPUs. Every forward pass runs on the GPU through Metal 4 with hand-written MSL kernels; the CPU only tokenizes, samples and schedules. It has no third-party runtime dependencies: the binary links only the system frameworks Metal, Foundation, Accelerate and IOKit.

mINF is not a general-purpose engine. It supports two models and tunes kernels, threadgroup sizes and weight layouts for them. Development and all measurements are on a Mac mini with an M5 Pro (16-core GPU, 48 GB). Other Apple chips with Metal 4 (Apple7 GPU family and later) run the same kernels but are untested.

## Features

- **Qwen MTP speculative decoding** with confidence-adaptive drafts: the MTP head drafts 2 tokens, extends up to the `--spec` limit (default 7) while the cumulative draft probability stays high, and truncates the verify batch to maximize expected tokens per unit time. Batch verification runs on the matrix units.
- **Inkling DSpark speculative decoding** (greedy) reading the DSpark Q8_0 GGUF draft directly.
- **int8 x int4 `matmul2d` prefill** for Qwen, plus `matmul2d` flash attention for prefill; Inkling prefill groups tokens by expert.
- **Native Inkling weights**: experts stay in their original NVFP4 / MXFP8 bytes and are decoded inside the kernels.
- **Prompt cache**: save and reuse the model state for a prompt (`--prompt-cache`), including DeltaNet state and all 48 Inkling KV/conv caches.
- **OpenAI-compatible server**: streaming `/v1/chat/completions` with separate `reasoning_content` and tool calls; one resident model, switched per request.
- **Own weight format** (`model.mtw`): weights pre-arranged for the GPU kernels, 256-byte aligned and memory-mapped at load time.
- **Multi-chip device profile**: GPU family, neural accelerator, core count and working-set limit are detected at startup; memory is checked before loading; `matmul2d` falls back to non-tensor kernels when unavailable; `minf tune` measures prefill parameters on the current machine.

## Supported models

| Model | Source weights | Convert |
|---|---|---|
| Qwen3.8-27B 4-bit (primary) | [`mlx-community/Qwen3.8-27B-4bit`](https://huggingface.co/mlx-community/Qwen3.8-27B-4bit), MTP head [`mlx-community/Qwen3.8-27B-MTP-4bit`](https://huggingface.co/mlx-community/Qwen3.8-27B-MTP-4bit) | `minf convert models/mlx-community__Qwen3.8-27B-4bit models/qwen3.8-27b-mtw models/mlx-community__Qwen3.8-27B-MTP-4bit` |
| Qwen3.8-27B 3.5 bpw | IQ3_S from [`ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF) | `minf convert models/ISTA-DASLab__Qwen3.8-27B-GSQ-RCO-GGUF/Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf models/qwen3.8-27b-iq3s-mtw models/mlx-community__Qwen3.8-27B-4bit` |
| Inkling 2 Mini | [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (native NVFP4 / MXFP8 experts) | `minf convert models/thinkingmachines__Inkling-2-Mini models/inkling-2-mini-mtw` |
| Inkling DSpark draft | `dspark-Inkling-2-Mini-Q8_0.gguf` from [`unsloth/Inkling-2-Mini-GGUF`](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) | none; `--dspark` reads the GGUF directly |

For the GGUF source, the third argument is the Hugging Face config and tokenizer directory of the same model (the MLX directory works). Inkling dense matrices are requantized to Q8_0 during conversion; expert bytes are kept as-is ([docs/inkling.md](docs/inkling.md)).

Models live in `models/` (not committed). Directory names are the Hugging Face repo name with `/` replaced by `__`. [`tools/download_models.sh`](tools/download_models.sh) downloads all files used by the project (including the GGUF baselines) and checks their SHA-256. To fetch a single model:

```
.venv/bin/hf download mlx-community/Qwen3.8-27B-4bit --local-dir models/mlx-community__Qwen3.8-27B-4bit
```

## Requirements

- macOS with Metal 4 and an Apple GPU of family Apple7 or later
- Xcode or Xcode Command Line Tools with the Metal toolchain (`xcrun metal`)
- CMake 3.28 or later
- Enough memory for the model: at a 32768-token context, Qwen 4-bit needs about 18.4 GB and Inkling about 21.2 GB of GPU memory, so machines with 24 GB or less cannot hold them.

## Build

```
cmake -S . -B build
cmake --build build -j
```

This produces `build/minf` and `build/minf.metallib` (kernels are compiled offline at build time). The build uses `-mcpu=native`, so build on the machine you run on.

## Quick start

```
# convert (see the table above)
build/minf convert models/mlx-community__Qwen3.8-27B-4bit models/qwen3.8-27b-mtw models/mlx-community__Qwen3.8-27B-MTP-4bit

# generate
build/minf run -m models/qwen3.8-27b-mtw -p "Write a quicksort in C" [--no-think] [--temp 0] [-n 512] [--spec 7] [--prompt-cache FILE]
build/minf run -m models/inkling-2-mini-mtw -p "Explain RAID 5" [--effort low] [--temp 0] [--prompt-cache FILE]
build/minf run -m models/inkling-2-mini-mtw -p "..." --temp 0 --dspark models/unsloth__Inkling-2-Mini-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf [--spec 2]

# benchmark prefill and decode
build/minf bench -m models/qwen3.8-27b-mtw -p 512 -n 128

# serve
build/minf serve --models inkling=models/inkling-2-mini-mtw,qwen=models/qwen3.8-27b-mtw --port 8080

# inspect
build/minf info <model.gguf | model.safetensors | model_dir>
build/minf device
build/minf tune -m models/inkling-2-mini-mtw
```

Full usage:

```
minf info <model.gguf | model.safetensors | model_dir>
minf device
minf tune -m <inkling_mtw_dir>
minf run -m <mtw_dir> -p <prompt> [--raw] [--no-think] [--effort none|minimal|low|medium|high|xhigh|max] [-n N] [--ctx N]
        [--temp T] [--top-k K] [--top-p P] [--min-p P] [--presence X] [--repeat X] [--seed S] [--spec K] [--prefill-chunk N]
        [--prompt-cache FILE]
minf bench -m <mtw_dir> [-p N] [-n N] [--prefill-chunk N]
minf convert <mlx_model_dir> <out_dir> [mlx_mtp_dir]
minf convert <model.gguf> <out_dir> <hf_config_dir>
minf convert <inkling_dir> <out_dir>
minf serve --models name=mtw_dir[,name=mtw_dir...] [--port 8080] [--ctx N]
```

- `run` wraps the prompt in the model's chat template (`--raw` skips it). Qwen uses MTP speculative decoding when the converted model has an MTP head; `--spec` is the maximum draft length and `--spec 0` disables it. With `--prompt-cache`, a full cache hit reaches the first token in about 0.05–0.1 s.
- `serve` exposes `POST /v1/chat/completions` (streaming SSE, `reasoning_content`, tool calls), `GET /v1/models` and `GET /health`. One model is resident; a request for a different `model` switches in about 0.4–0.5 s. See [docs/server.md](docs/server.md).
- `device` prints the GPU family, whether the GPU has neural accelerators, core count, memory, recommended working-set limit, and whether `matmul2d` pipelines can be built.
- `tune` measures Inkling prefill thresholds, dense kernel and chunk length on the current machine (about one minute) and writes `tune-<device>-<cores>c.txt` into the model directory; later loads use it automatically.
- Logs go to stderr with the prefix `[minf]`.

## Performance

Mac mini M5 Pro, 48 GB. From [bench/regression.md](bench/regression.md) (2026-11-27). llama.cpp and MLX numbers are measured on the same machine; the last column divides by the faster of the two.

| Metric | mINF | llama.cpp | MLX | vs. fastest |
|---|---|---|---|---|
| Qwen 4-bit decode, tg128 | 17.3 tok/s (254 GB/s) | 16.1 (Q4_K_M) | 18.4 | 0.94 |
| Qwen 4-bit MTP speculative, code prompt | 44.7 tok/s | | | 2.43 |
| Qwen 4-bit prefill, pp512 / pp2048 | 458 / 448 tok/s | 309 / 307 | 392 / 411 | 1.17 / 1.09 |
| Qwen IQ3_S decode, tg128 | 16.0 tok/s | 18.2 | | 0.88 |
| Inkling decode, tg128 | 49.3 tok/s | 35.3 (IQ4_NL) | not supported | 1.40 |
| Inkling DSpark speculative, code prompt | 57.1 tok/s | | not supported | 1.62 |
| Inkling prefill, pp512 / pp2048 | 1018 / 1119 tok/s | 435 / 373 | not supported | 2.34 / 3.00 |

Submit and sync overhead per token is 0.18% (Qwen) and 1.6% (Inkling) of decode time. Speculative rows are compared against the fastest non-speculative decode.

### End-to-end: mINF vs. ollama vs. oMLX

One client drives each engine's OpenAI-compatible streaming API (`temperature=0`, 256 output tokens). Short prompt: "Why does ice float?"; long prompt: a document of about 3,300–3,500 tokens plus a summary request. Decode rates are averages of 2 runs; time to first token (TTFT) is for the long prompt. Only one engine runs at a time. ollama 0.40.17, oMLX 0.8.3.

**Qwen3.8-27B** (2026-11-28)

| Engine (speculation) | Weights | Short decode | Long decode | Long TTFT |
|---|---|---|---|---|
| mINF (MTP, adaptive ≤ 7) | mtw (MLX 4-bit), 15.4 GB | 29.2 tok/s | 31.5 tok/s | **8.3 s** |
| ollama (MTP, adaptive ≤ 7) | nvfp4, 18.2 GB | **34.7 tok/s** | **36.4 tok/s** | 9.8 s |
| oMLX (MTP, same MTP head as mINF) | MLX 4-bit, 15 GB | 29.6 tok/s | 27.8 tok/s | 9.5 s |
| oMLX (none) | MLX 4-bit, 15 GB | 17.3 tok/s | 17.1 tok/s | 9.5 s |

mINF has the fastest first token, ties oMLX on short-prompt decode and is 13% faster on the long prompt. ollama decodes about 1.2× faster; its long-prompt rate varies between runs (35–47 tok/s) with its adaptive draft depth.

**Inkling 2 Mini** (2026-11-27)

| Engine (speculation) | Weights | Short decode | Long decode | Long TTFT |
|---|---|---|---|---|
| mINF (none) | Q8_0 dense + native NVFP4 / MXFP8 experts, 17.5 GB | **51.2 tok/s** | 48.4 tok/s | **3.2 s** |
| mINF (DSpark, draft 2)¹ | same | 44.8 tok/s | **52.0 tok/s** | 3.2 s |
| ollama (MTP) | nvfp4, 20.2 GB | 24.4 tok/s | 42.0 tok/s | 6.9 s |
| oMLX (MTP) | bf16 dense + native experts, 19 GB | 33.0 tok/s | 35.0 tok/s | 3.4 s |

¹ `minf run --dspark ... --spec 2`, timed from its log; `minf serve` does not run DSpark.

mINF leads every column: 1.55× oMLX and 2.1× ollama on short-prompt decode, 1.24× ollama on the long prompt with DSpark, and about half of ollama's TTFT.

The engines use different weight formats, and ollama uses its own chat template, so only speed is compared, not output quality. Method, caveats and the full numbers: [docs/performance.md](docs/performance.md).

## Documentation

- [docs/architecture.md](docs/architecture.md): runtime, weight format, kernels and code layout
- [docs/qwen.md](docs/qwen.md): Qwen3.8-27B decode, MTP speculative decoding and prefill
- [docs/inkling.md](docs/inkling.md): Inkling 2 Mini weights, looped forward, MoE and DSpark
- [docs/performance.md](docs/performance.md): benchmarks and comparisons
- [docs/chips.md](docs/chips.md): other Apple chips, memory budget, fallback and `minf tune`
- [docs/server.md](docs/server.md): HTTP server
- [docs/PRD.md](docs/PRD.md): product requirements and performance targets
- [docs/TASKS.md](docs/TASKS.md): task checklist
- [bench/README.md](bench/README.md): benchmark tools and result files
- [CONTRIBUTING.md](CONTRIBUTING.md): building, testing and conventions

## Testing

Correctness tests compare against reference implementations: mlx-lm for the Qwen MLX path, llama.cpp for GGUF paths, and transformers for native Inkling weights. Kernel unit tests are built with the project (`build/kernel_test`); the Python checks in `tests/` run with a project-local `.venv`. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Acknowledgements

- The Qwen prefill GEMM follows the structure of the int8 NAX GEMM in [MLX PR #4802](https://github.com/ml-explore/mlx/pull/4802).
- Confidence-based draft truncation for MTP is adapted from the D-cut idea in [nanoattention](https://github.com/justrach/nanoattention).
- GGUF quantization formats and their lookup tables come from llama.cpp / ggml (MIT, see [licenses/ggml-MIT.txt](licenses/ggml-MIT.txt)).
- [mlx-lm](https://github.com/ml-explore/mlx-lm), [transformers](https://github.com/huggingface/transformers) and [llama.cpp](https://github.com/ggml-org/llama.cpp) serve as references in the correctness tests and as performance baselines.

## License

MIT. See [LICENSE](LICENSE).
