# Regression benchmark

Commit 340e1e2 plus the mINF rename (run before committing), 2026-11-27 22:59, `python bench/regression.py`. llama.cpp column: baseline measurement in docs/performance.md.

| Model | Metric | minf | llama.cpp | MLX | vs fastest existing | Previous minf | Change |
|---|---|---|---|---|---|---|---|
| qwen 4-bit (MLX) | pp512 | 455.46 tok/s | 308.91 | 391.60 | 1.16 | 457.64 | -0.5% |
| qwen 4-bit (MLX) | pp2048 | 455.95 tok/s | 306.92 | 411.20 | 1.11 | 448.06 | +1.8% |
| qwen 4-bit (MLX) | tg128 | 17.51 tok/s | 16.06 | 18.36 | 0.95 | 17.29 | +1.3% |
| qwen 4-bit (MLX) | tg_spec_code | 45.37 tok/s | 16.06 | 18.36 | 2.47 | 44.69 | +1.5% |
| qwen 4-bit (MLX) | bandwidth | 256.70 GB/s |  |  |  | 253.60 | +1.2% |
| qwen 4-bit (MLX) | overhead | 0.18% |  |  |  | 0.18 | +0.00 pp |
| qwen IQ3_S | pp512 | 16.08 tok/s | 317.10 |  | 0.05 | 15.82 | +1.6% |
| qwen IQ3_S | pp2048 | 15.96 tok/s | 304.91 |  | 0.05 | 15.88 | +0.5% |
| qwen IQ3_S | tg128 | 16.00 tok/s | 18.15 |  | 0.88 | 15.97 | +0.2% |
| qwen IQ3_S | bandwidth | 181.70 GB/s |  |  |  | 181.30 | +0.2% |
| qwen IQ3_S | overhead | 0.31% |  |  |  | 0.31 | +0.00 pp |
| inkling | pp512 | 1020.74 tok/s | 435.26 |  | 2.35 | 1018.02 | +0.3% |
| inkling | pp2048 | 1125.73 tok/s | 372.62 |  | 3.02 | 1119.36 | +0.6% |
| inkling | tg128 | 49.29 tok/s | 35.33 |  | 1.40 | 49.30 | -0.0% |
| inkling | tg_spec_code | 57.25 tok/s | 35.33 |  | 1.62 | 57.14 | +0.2% |
| inkling | bandwidth | 185.20 GB/s |  |  |  | 185.30 | -0.1% |
| inkling | overhead | 1.57% |  |  |  | 1.58 | -0.01 pp |

llama.cpp files: qwen 4-bit rows use lmstudio Q4_K_M (minf reads the MLX 4-bit weights), qwen IQ3_S rows use the same ISTA IQ3_S file, inkling rows use ggml-org IQ4_NL.
The MLX column is the maximum over all trials of two baseline sessions (docs/performance.md); this script does not rerun MLX. mlx-lm does not support Inkling. "vs fastest existing" divides by the larger of llama.cpp and MLX.
For Qwen, `minf bench` prefills N − 1 tokens and decodes the last one; the script passes N + 1, so pp512 / pp2048 are exactly 512 / 2048 tokens.
tg_spec_code: the qwen row is `minf run --temp 0 --no-think -n 256 --spec 7` on a code prompt with MTP speculative decoding (confidence-adaptive draft length, at most 7; the log must show mtp speculative). The inkling row is `minf run --temp 0 -n 256 --dspark <DSPARK Q8_0 gguf> --spec 2` (default effort; the log must show dspark speculative). Both are compared with the fastest existing token-by-token decode.
qwen IQ3_S pp processes the prompt token by token: batched prefill exists only for MLX 4-bit weights; the GGUF path has decode kernels only.
inkling pp is batched prefill (chunk 2048; experts use `matmul2d` above 4 rows and dense projections above 16 rows, fp16 activations; see docs/inkling.md, and docs/chips.md for parameters and tuning).
Regression rule: throughput more than 5% below the previous run, or submit overhead more than 1 percentage point higher.
