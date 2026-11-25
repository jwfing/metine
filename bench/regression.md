# 回归基准（T7.4）

提交 0c9950b，2026-11-25 05:43，`python bench/regression.py`。llama.cpp 列取 T0.9 实测（bench/baseline.md）。

| 模型 | 指标 | m5e | llama.cpp | MLX | 相对最快现有实现 | 上次 m5e | 变化 |
|---|---|---|---|---|---|---|---|
| qwen 4-bit (MLX) | pp512 | 401.10 tok/s | 308.91 | 391.60 | 1.02 | 401.77 | -0.2% |
| qwen 4-bit (MLX) | pp2048 | 353.71 tok/s | 306.92 | 411.20 | 0.86 | 362.50 | -2.4% |
| qwen 4-bit (MLX) | tg128 | 17.47 tok/s | 16.06 | 18.36 | 0.95 | 17.51 | -0.2% |
| qwen 4-bit (MLX) | tg_spec_code | 29.39 tok/s | 16.06 | 18.36 | 1.60 | 30.42 | -3.4% |
| qwen 4-bit (MLX) | bandwidth | 256.10 GB/s |  |  |  | 256.80 | -0.3% |
| qwen 4-bit (MLX) | overhead | 0.19% |  |  |  | 0.19 | +0.00 个百分点 |
| qwen IQ3_S | pp512 | 15.55 tok/s | 317.10 |  | 0.05 | 15.96 | -2.6% |
| qwen IQ3_S | pp2048 | 15.83 tok/s | 304.91 |  | 0.05 | 15.93 | -0.6% |
| qwen IQ3_S | tg128 | 15.66 tok/s | 18.15 |  | 0.86 | 15.74 | -0.5% |
| qwen IQ3_S | bandwidth | 177.80 GB/s |  |  |  | 178.80 | -0.6% |
| qwen IQ3_S | overhead | 0.30% |  |  |  | 0.31 | -0.01 个百分点 |
| inkling | pp512 | 318.99 tok/s | 435.26 |  | 0.73 | 131.85 | +141.9% |
| inkling | pp2048 | 299.97 tok/s | 372.62 |  | 0.81 | 127.86 | +134.6% |
| inkling | tg128 | 48.98 tok/s | 35.33 |  | 1.39 | 47.97 | +2.1% |
| inkling | bandwidth | 184.10 GB/s |  |  |  | 180.30 | +2.1% |
| inkling | overhead | 1.58% |  |  |  | 1.53 | +0.05 个百分点 |

llama.cpp 的文件：qwen 4-bit 行为 lmstudio Q4_K_M（m5e 读的是 MLX 4-bit 权重），qwen IQ3_S 行为同一份 ISTA IQ3_S，inkling 行为 ggml-org IQ4_NL。
MLX 列取 T0.9 两次会话所有试验的最大值（bench/baseline.md），本脚本不重跑 MLX；mlx-lm 不支持 Inkling。“相对最快现有实现”除以 llama.cpp 与 MLX 中较大者。
Qwen 的 `m5e bench` 预填充 N − 1 个 token、最后一个走解码，脚本传 N + 1，所以 pp512 / pp2048 正好是 512 / 2048 个 token。
tg_spec_code：`m5e run --temp 0 --no-think -n 256 --spec 2`，代码类提示，MTP 推测解码（k = 2，日志须显示 mtp speculative），相对逐 token 解码的最快现有实现。
qwen IQ3_S 的 pp 是逐 token 处理提示：批量预填充只为 MLX 4-bit 权重实现（T4.1–T4.4），GGUF 路径只有解码内核（T2.9）。
inkling 的 pp 是 T6.6 的批量预填充（[!]：专家与稠密投影用 simdgroup 矩阵乘，未用 `matmul2d`）。
回归判据：吞吐比上次低 5% 以上，或提交开销高 1 个百分点以上。
