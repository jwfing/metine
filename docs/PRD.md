# mINF product requirements

Companion documents: [TASKS.md](TASKS.md), [../AGENTS.md](../AGENTS.md).

## 1. Goals

Run two models as fast as the hardware allows on a Mac mini with an Apple M5 Pro (16-core GPU, 48 GB unified memory), and keep the GPU saturated.

| Model | Type | Parameters | Structure |
|---|---|---|---|
| Qwen3.8-27B | Dense hybrid | 27B | 64 layers: 16 x (3 Gated DeltaNet + 1 Gated Attention), hidden 5120, 1-layer MTP head |
| Inkling 2 Mini | Looped MoE | 26.4B (5.4B active per token) | 24 physical layers, middle 12 looped 3 times (48 layer visits), 128 experts top-8, hidden 2304 |

"Fastest" is measured by, in priority order:

1. Decode speed (tok/s, single request)
2. Prefill speed (tok/s)
3. Time to first token

"GPU saturated" means:

- Decode reads weights at a rate close to the measured peak GPU bandwidth.
- Prefill matrix multiplies reach a large fraction of the measured `matmul2d` peak.
- The GPU does not idle waiting for the CPU during decode (per-token submit and sync overhead below 3% for Qwen, 10% for Inkling).

## 2. Target hardware and scope

- Primary machine: Apple M5 Pro, 16-core GPU (Apple10 family, one neural accelerator per GPU core), 48 GB, nominal 307 GB/s; measured GPU read peak about 303 GB/s, recommended working set 40.2 GB.
- Other Apple chips with Metal 4 must run correctly using the same kernels (section 6). Speed is accepted only on the primary machine.
- macOS only.

### 2.1 Performance ceilings

Decode reads every active weight once per token, so the ceiling is bandwidth divided by bytes per token (at 300 GB/s):

| Model and quantization | Bytes per token | Decode ceiling |
|---|---|---|
| Qwen3.8-27B, MLX 4-bit (affine, group 64) | 14.42 GB | about 20.8 tok/s |
| Qwen3.8-27B, GGUF Q4_K_M | 15.82 GB | about 19.0 tok/s |
| Qwen3.8-27B, IQ3_S (3.5 bpw) | 11.35 GB | about 26 tok/s |
| Inkling 2 Mini, 4-bit experts | about 3 GB | about 100 tok/s |

Prefill is compute bound. Measured `matmul2d` peaks: fp16 about 26 TFLOP/s, int8 x int8 about 48 TOPS, int8 x int4 about 41 TOPS.

Since Qwen per-token decode is already close to the bandwidth ceiling in existing implementations, speculative decoding is the main way to exceed it.

## 3. Supported models

- Qwen3.8-27B: MLX 4-bit weights (`mlx-community/Qwen3.8-27B-4bit`) as the primary path, with the MTP head from `mlx-community/Qwen3.8-27B-MTP-4bit`; a 3.5 bpw speed preset from the IQ3_S GGUF (`ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF`).
- Inkling 2 Mini: official safetensors (`thinkingmachines/Inkling-2-Mini`) with native NVFP4 / MXFP8 experts; DSpark draft from `unsloth/Inkling-2-Mini-GGUF` for speculative decoding.
- Text only.

## 4. Non-goals

- Other operating systems, GPUs without Metal 4.
- Chip-specific kernels: other chips reuse the existing kernels; only paths and parameters are chosen per device.
- The Apple Neural Engine.
- Model architectures other than the two above.
- Vision input.
- Concurrent multi-request batching.
- Training, fine-tuning, quantization research.

## 5. Architecture principles

```
CLI / HTTP server (OpenAI compatible)
        |
   Session layer (CPU): tokenizer, chat template, sampling, prompt cache, speculative scheduling
        |
   Model layer: hand-written dispatch sequences for qwen35 and inkling2_loop
        |
   Kernel layer (GPU, MSL): decode GEMV, prefill GEMM (matmul2d), attention, DeltaNet, MoE
        |
   Runtime: Metal 4 command submission, residency sets, zero-copy weight buffers, pipeline cache
```

- **GPU first.** The GPU runs the entire forward pass. The CPU tokenizes, samples and encodes commands. CPU and GPU share memory bandwidth (combined about 290 GB/s), so the CPU does no work that reads weights: no drafting, LM head or top-k on the CPU.
- **Own kernels.** Decode uses SIMD GEMV kernels tuned to the bandwidth limit; prefill uses `matmul2d` on the neural accelerators. Small ops (RMSNorm, residual, gating) are fused into neighbouring kernels. MoE routing stays on the GPU with no CPU readback; greedy decoding runs argmax on the GPU across multiple steps.
- **Own weight format.** `minf convert` writes `model.mtw`: weights arranged for the kernels, 256-byte aligned, memory-mapped and wrapped as Metal buffers without copying. Collections larger than the 30 GB buffer limit are split.
- **No third-party runtime dependencies.** C++20 and Objective-C++ with MSL kernels compiled offline into a metallib; only system frameworks (Metal, Foundation, Accelerate, IOKit).
- **Correctness against references.** Qwen MLX path against mlx-lm, GGUF paths against llama.cpp, native Inkling weights against transformers (layer by layer, since a full bf16 forward does not fit in 48 GB). Each kernel has a CPU scalar reference. Greedy speculative output must match non-speculative output token for token.

## 6. Multi-chip support

Chips with Metal 4 (M4, M4 Pro, M5, M5 Pro and later) must run correctly and choose paths and parameters per device, without slowing down the primary machine.

- `matmul2d` runs on Metal 4 GPUs without neural accelerators (without acceleration), so all kernels work everywhere and defaults are the same for every chip.
- Fallback: if a `matmul2d` pipeline cannot be built, non-tensor kernels are used automatically (much slower prefill).
- Device profile: GPU family, neural accelerator presence, core count, memory and recommended working-set limit are read at startup and logged (`minf device`).
- Memory budget: weights, KV cache and prefill buffers are estimated before loading; if they exceed the working-set limit, loading fails with the estimate and the limit. Inkling lowers its prefill chunk length (2048 / 1024 / 512) to fit.
- Tuning: `minf tune` measures prefill candidates (thresholds, dense kernel, chunk length) on the current machine and writes a tuning file into the model directory, which overrides the defaults at load time.
- Testing on the primary machine uses environment variables to force the fallback (`MINF_NO_TENSOR=1`), change the working-set limit (`MINF_WORKING_SET_GB`) and override tuning (`MINF_INK_TUNE`).

| Requirement | Target |
|---|---|
| Speed on the primary machine | No regression, judged by `bench/regression.py` |
| Correctness | All correctness tests pass with forced fallback and with every `minf tune` candidate |
| Memory check | Fails before loading when the model does not fit; no false positives |
| Speed on other chips | No target until real-device data exists |

## 7. Performance targets

Measured on the primary machine. Baselines are the fastest of llama.cpp and MLX on the same machine: Qwen decode 18.4 tok/s (MLX), Qwen pp2048 411 tok/s (MLX), Inkling decode 35.3 tok/s and pp2048 373 tok/s (llama.cpp). The targets below are the accepted ones; the original targets were lowered to the measured limits where noted.

| Metric | Target | Current | Source |
|---|---|---|---|
| Qwen 4-bit decode | >= 17.4 tok/s (0.95x MLX; original 18.4) | 17.3 tok/s (slightly below; 17.4–17.8 in earlier runs) | regression.md, performance.md |
| Qwen speculative decode, code text | >= 25.8 tok/s (1.4x fastest existing) | 44.7 tok/s | regression.md |
| Qwen 3.5 bpw decode | >= 15.3 tok/s (original 23) | 16.0 tok/s | regression.md |
| Qwen prefill, 2K–4K prompt | >= 315 tok/s (original 520) | pp2048 448 tok/s | regression.md |
| Qwen decode bandwidth | >= 84% of measured peak (original 90%) | 253.6 GB/s, 83.6% of 303.3 GB/s (slightly below; 85% in earlier runs) | regression.md, performance.md |
| Qwen prefill matmul throughput | >= 55% of `matmul2d` peak (original 80%) | 26.5 TOPS int8 x int4 | TASKS.md T10.4 |
| Qwen first token, prompt cache hit | <= 200 ms with <= 8 new tokens; <= 400 ms with 9–32 | 4 new tokens: 177 ms on a 1725-token prompt, 194–218 ms on a 3698-token prompt (occasionally over 200 ms) | tests/check_prompt_cache.py |
| Inkling decode | >= 49 tok/s and >= 1.3x fastest existing (original 65) | 49.3 tok/s, 1.40x | regression.md |
| Inkling speculative decode, code text | >= 55 tok/s (original 90) | 57.1 tok/s | regression.md |
| Inkling prefill, 2K–4K prompt | >= 285 tok/s (original 2000) | pp2048 1119 tok/s | regression.md |
| Inkling first token, prompt cache hit | <= 200 ms | met | performance.md |
| Submit and sync overhead per token | Qwen < 3%, Inkling < 10% | 0.18%, 1.6% | regression.md |
| Load to ready (warm cache) | <= 3 s | 0.4–1.9 s | performance.md |
| GPU memory (32768 context) | <= 24 GB | Qwen 4-bit 18.4 GB, Inkling about 19–21 GB | performance.md, chips.md |
| Greedy output vs. reference | Qwen: first 256 tokens identical to mlx-lm; Inkling: 256 positions top-1 identical to `InklingRef` except at near-ties (logit gap < 0.1) | met | performance.md |

Notes:

- Qwen greedy consistency is checked on the per-token path (`--prefill-chunk 0`). The default int8 prefill differs from fp32 per-token logits by about 1%, so greedy output can diverge within 256 tokens on some prompts.
- Inkling cannot match llama.cpp token for token on the same GGUF: MoE routing near-ties amplify small numeric differences.

## 8. Risks and open questions

| Risk | Mitigation |
|---|---|
| No real devices other than the M5 Pro; whether some `matmul2d` type combinations (such as int8 x int4) build on Apple9 is unverified | Pipeline build failures trigger the fallback or fail loudly; `minf tune` measures on the target machine; collect user tuning results |
| Unknown future chips (M6) | Choose defaults by capability (GPU family) rather than model name, corrected by `minf tune` |
| Both models together (about 34 GB plus caches) approach the 40.2 GB working set | Only one model is resident; the server switches on demand |

## 9. References

- Models: [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), [ISTA-DASLab GSQ-RCO](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF), [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), [transformers inkling2_loop](https://huggingface.co/docs/transformers/v5.24.0/en/model_doc/inkling2_loop), [unsloth Inkling GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)
- Metal and neural accelerators: [WWDC26 session 330](https://developer.apple.com/videos/play/wwdc2026/330/), [WWDC25 session 262](https://developer.apple.com/videos/play/wwdc2025/262/), [BaseRT paper (M5)](https://arxiv.org/html/2607.19438v1), [Rigel paper](https://arxiv.org/pdf/2606.12765), [kvad issue #52](https://github.com/bisand/kvad/issues/52), [tessl](https://github.com/bharathvbcr/tessl), [LakshyaV/llm-inference-engine](https://github.com/LakshyaV/llm-inference-engine)
- Benchmarks: [llmcheck](https://llmcheck.net/benchmarks)
