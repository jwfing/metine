# Chip support

mINF is developed and measured on a Mac mini with an M5 Pro (16-core GPU, 48 GB). It also runs on other Apple GPUs that support Metal 4. Instead of tuning per model name, it detects the chip's capabilities at startup, checks memory before loading, and lets `minf tune` measure prefill parameters on the target machine.

## Requirements

- The GPU must support Metal 4 (`MTLGPUFamilyMetal4`) and be Apple7 family or newer. Otherwise mINF exits with an error.
- Weights and the working set must fit in GPU memory (see below).

## Device profile

At startup `Gpu` reads:

- the GPU family (Apple7–10)
- whether the GPU has neural accelerators (Apple10 and newer)
- the GPU core count (`gpu-core-count` of `AGXAccelerator` in the IO registry)
- physical memory and the recommended working-set limit

The startup log prints this as one `[minf] gpu:` line. `minf device` prints it as a table:

```
name, family, gpu_cores, neural_accelerators, tensor_kernels, memory_gb, working_set_gb, overrides
```

`tensor_kernels` shows whether the `matmul2d` kernels (`ink_q8_m2d`, `ink_attn_b`, `moe_gate_up_mm`, `moe_down_mm`, `gemm_q4`) actually build pipelines on this device.

## Memory budget

- **Inkling.** Weights, full-attention KV caches and fixed buffers are allocated first. mINF then picks the largest prefill chunk out of 2048, 1024 and 512 that fits the remaining working set. Only the prefill buffers and the sliding-window ring KV (window + chunk) depend on the chunk size. If even 512 does not fit, it exits and prints the required and available memory.
- **Qwen and DSpark.** After construction, allocated GPU memory is checked against the working set, and mINF exits if it is over. DSpark is allocated after Inkling has picked its chunk, so it does not lower the chunk. If it does not fit, mINF exits.
- **Measured on the M5 Pro** (`minf bench`, context 2048 + 128). The estimate matched the allocation (19.70 / 19.70 GB). With the working set overridden:

| Working set | Result |
|---|---|
| 22 GB | chunk 2048 |
| 19.5 GB | chunk 1024 (18.68 GB) |
| 18.5 GB | chunk 512 (18.17 GB) |
| 17 GB | error: needs 18.17 GB |

## Prefill parameters and tensor-kernel fallback

Inkling prefill kernel choices are runtime parameters (`InkTune` in `src/inkling_gpu.h`). The startup log prints the values in use.

| Key | Default | Meaning |
|---|---|---|
| `chunk` | 2048 | Prefill chunk: 2048, 1024 or 512 (may be lowered by the memory budget) |
| `dense_gemv` | 16 | Chunks of ≤ N tokens use GEMV for dense projections, message gates and routing |
| `attn_scalar` | 16 | Chunks of ≤ N tokens use per-token attention (`ink_attn_bs`) |
| `expert_gemv` | 4 | Chunks of ≤ N tokens use grouped-GEMV experts |
| `dense_mm` | 0 | 1 uses the simdgroup `ink_q8_mm` instead of `matmul2d` `ink_q8_m2d` for large dense chunks |

The defaults are the same on every chip. `matmul2d` also runs on GPUs without neural accelerators, so mINF does not fall back by default. At startup it tries to build the `matmul2d` pipelines. If any of them fails, or `MINF_NO_TENSOR=1` is set:

- Inkling switches every stage to kernels that do not use tensor ops (simdgroup matrix, GEMV, per-token attention).
- Qwen prefill switches to batched GEMV in blocks of 8 rows.
- If a tune override still asks for `matmul2d`, mINF exits with an error.

Prefill speed on the M5 Pro (tok/s):

| Setting | pp512 | pp2048 |
|---|---|---|
| Default | 1013–1021 | 1112–1132 |
| `dense_mm=1` | | 789 |
| `attn_scalar=all` | | 899 |
| `dense_gemv=all` | | 360 |
| `expert_gemv=all` | | 169 |
| `MINF_NO_TENSOR=1` (full fallback) | 169–171 | 149–156 |

The fallback is slow mainly because the experts use grouped GEMV. mINF has no faster non-tensor expert kernel. In every setting above, the next token after prefill matches step-by-step decoding (`inkling_gpu_test --prefill-vs-step`). In fallback mode, Qwen greedy output matches token-by-token prefill exactly.

## `minf tune`

```
minf tune -m <inkling_mtw_dir>
```

`minf tune` measures prefill on the current machine and writes one line, in `MINF_INK_TUNE` syntax, to `<model_dir>/tune-<device name>-<cores>c.txt`. Non-alphanumeric characters in the device name become `-`. On a device without working `matmul2d` kernels, `-fallback` is added to the file name.

Method:

1. Generate 4096 pseudo-random tokens.
2. Compare `ink_q8_m2d` with `ink_q8_mm` on one full chunk.
3. For `dense_gemv`, `expert_gemv` and `attn_scalar`, time each chunk size with the stage forced to GEMV (or per-token attention), then forced to matmul, keeping the best of several runs. Attention is timed after a 1024-token prefix. The threshold is the largest size, counting up from the smallest, where GEMV is not slower; the search stops at the first size where it is.
4. Compare 4096-token prefill at chunk 2048, 1024 and 512.

It refuses to run while any test variable (`MINF_INK_TUNE`, `MINF_NO_TENSOR`, `MINF_WORKING_SET_GB`) is set. Without `matmul2d` it tunes only the chunk size. On the M5 Pro it takes about 71 s and picks `chunk=2048,dense_gemv=16,attn_scalar=16,expert_gemv=4,dense_mm=0`, the same as the defaults. Its 4096-token chunk comparison gave 1070 / 1025 / 964 tok/s for 2048 / 1024 / 512.

`InklingGpu` reads the tune file at load and logs where the values came from. Precedence: defaults < tune file < `MINF_INK_TUNE`. The memory budget can still lower the chunk.

## Test environment variables

These variables are for testing only:

| Variable | Effect |
|---|---|
| `MINF_WORKING_SET_GB=<number>` | Overrides the working-set limit (must not exceed physical memory) |
| `MINF_NO_TENSOR=1` | Behaves as if the `matmul2d` kernels were unavailable |
| `MINF_INK_TUNE=key=value,...` | Overrides Inkling prefill parameters; values are numbers or `all`; `chunk` must be 2048, 1024 or 512 |

## Verified and not verified

- **Verified on the M5 Pro**: correctness and speed with the defaults, with each override above and in full fallback mode.
- **Not verified**: no other chip has been tested. Speed and parameter choices elsewhere are unknown; run `minf tune` on the target machine.
- Qwen prefill has no per-chip tuning.
- `minf bench` computes bandwidth percentages against the M5 Pro's 303.3 GB/s peak, so the percentage is wrong on other chips.

See also [architecture.md](architecture.md) and [performance.md](performance.md).
