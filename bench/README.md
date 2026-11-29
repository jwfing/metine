# Benchmarks

Benchmark tools and their result files. All tools are built by the main CMake build (`cmake -S . -B build && cmake --build build -j`) and land in `build/`. Results and analysis are summarized in [docs/performance.md](../docs/performance.md).

## Regression

| Tool | What it does | Run |
|---|---|---|
| `regression.py` | Runs `minf bench` (pp512, pp2048, tg128, bandwidth, overhead) and the speculative code-prompt runs for all three models, compares with llama.cpp and MLX baselines and with the previous run. Writes `regression.md` and `regression.json`. Exits with 1 on a drop over 5% in throughput or a rise over 1 point in overhead. | `python bench/regression.py [--llama]` |
| `minf bench` | Prefill and decode throughput, effective bandwidth and submit/sync overhead for one model. | `build/minf bench -m <mtw dir> -p 512 -n 128` |

`--llama` reruns `llama-bench` from `third_party/llama.cpp/build/bin`; without it the llama.cpp column comes from `baseline.md`. MLX numbers are fixed and never rerun.

## Engine comparison (AIPerf)

| Tool | What it does | Run |
|---|---|---|
| `aiperf.sh` | Serving benchmark of mINF, ollama and oMLX with [NVIDIA AIPerf](https://github.com/ai-dynamo/aiperf): one engine resident at a time, concurrency 1, thinking off, fixed input/output lengths, several trials. Writes `.tmp/aiperf/<model>/`. | `OMLX_API_KEY=... bench/aiperf.sh <qwen\|inkling> minf ollama omlx` |
| `aiperf_report.py` | Mean ± standard deviation across trials per engine and length. | `.venv/bin/python bench/aiperf_report.py <qwen\|inkling>` |

Method and results: [aiperf.md](aiperf.md).

## Hardware probes

| Tool | What it does | Run |
|---|---|---|
| `gpu_info` (`gpu_info.mm`) | Prints Metal device properties (family, working set, buffer and threadgroup limits). | `build/gpu_info` |
| `gpu_bw` (`gpu_bw.mm`, `gpu_bw.metal`) | GPU read bandwidth over a 4 GiB buffer for a grid of threadgroup sizes; `concurrent` measures GPU and CPU reading at the same time. | `build/gpu_bw [concurrent]` |
| `cpu_bw` (`cpu_bw.c`, `cpu_read.h`) | CPU read bandwidth by thread count and QoS class. | `build/cpu_bw` |
| `dispatch_bench` (`dispatch_bench.mm`, `dispatch.metal`) | Submit round trip and per-dispatch cost of dependent dispatches, legacy API vs Metal 4. | `build/dispatch_bench` |
| `tensor_probe` (`tensor_probe.mm`, `tensor_probe.metal`) | Correctness of `matmul2d` for fp16, int8, int4 and fp4 operands, strides, slices, ragged shapes and block scales. | `build/tensor_probe` |
| `gemm_bench` (`gemm_bench.mm`, `gemm_bench.metal`) | `matmul2d` throughput per operand type and tile on Qwen and Inkling shapes; `sg_scan` sweeps `execution_simdgroups`. | `build/gemm_bench [kernel \| sg_scan \| sg_f16_f16]` |

## Kernel and model benchmarks

| Tool | What it does | Run |
|---|---|---|
| `gemv_bench` (`gemv_bench.mm`) | Bandwidth of the 4-bit and GGUF decode GEMV kernels on the real weight matrices of a model. | `build/gemv_bench <mtw dir> [simdgroups per threadgroup]` |
| `gemm_q4_bench` (`gemm_q4_bench.mm`) | Throughput of the Qwen int8 × 4-bit prefill GEMM on Qwen shapes (random data), plus attention and DeltaNet prefill timings. | `build/gemm_q4_bench` |
| `verify_bench` (`verify_bench.cpp`) | Qwen batched verify cost for 1–8 tokens per forward, at the given context positions (default 64). | `build/verify_bench models/qwen3.8-27b-mtw 64 32768` |
| `mtp_accept` (`mtp_accept.cpp`) | Qwen MTP draft acceptance by draft length on code and chat prompts. | `build/mtp_accept models/qwen3.8-27b-mtw <n_gen> <k_max>` |

## Result files

| File | Content |
|---|---|
| `regression.md`, `regression.json` | Latest regression run (written by `regression.py`). |
| `baseline.md` | llama.cpp and MLX baselines on this machine. |
| `hw.md` | GPU/CPU bandwidth, concurrent reads and dispatch overhead. |
| `gemm.md` | `matmul2d` correctness and throughput. |
| `gemv.md`, `decode.md` | Qwen decode GEMV and decode path. |
| `prefill.md` | Qwen prefill GEMM, attention, DeltaNet and prompt cache. |
| `mtp.md` | Qwen MTP acceptance, verify cost and draft length. |
| `engines.md`, `omlx.md` | End-to-end comparisons with oMLX and ollama. |
| `acceptance.md` | Measurements against the PRD targets. |

The result files other than `regression.md` are development records in Chinese. [docs/performance.md](../docs/performance.md) has the current numbers in English.
