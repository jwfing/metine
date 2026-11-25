# 回归基准（T7.4）

提交 c78a8dc，2026-11-25 05:08，`python bench/regression.py`。llama.cpp 列取 T0.9 实测（bench/baseline.md）。

| 模型 | 指标 | m5e | llama.cpp | MLX | 相对最快现有实现 | 上次 m5e | 变化 |
|---|---|---|---|---|---|---|---|
| qwen 4-bit (MLX) | pp512 | 401.77 tok/s | 308.91 | 391.60 | 1.03 | 400.14 | +0.4% |
| qwen 4-bit (MLX) | pp2048 | 362.50 tok/s | 306.92 | 411.20 | 0.88 | 362.09 | +0.1% |
| qwen 4-bit (MLX) | tg128 | 17.51 tok/s | 16.06 | 18.36 | 0.95 | 17.44 | +0.4% |
| qwen 4-bit (MLX) | tg_spec_code | 30.42 tok/s | 16.06 | 18.36 | 1.66 | 30.40 | +0.1% |
| qwen 4-bit (MLX) | bandwidth | 256.80 GB/s |  |  |  | 255.60 | +0.5% |
| qwen 4-bit (MLX) | overhead | 0.19% |  |  |  | 0.20 | -0.01 个百分点 |
| qwen IQ3_S | pp512 | 15.96 tok/s | 317.10 |  | 0.05 | 15.87 | +0.6% |
| qwen IQ3_S | pp2048 | 15.93 tok/s | 304.91 |  | 0.05 | 15.89 | +0.3% |
| qwen IQ3_S | tg128 | 15.74 tok/s | 18.15 |  | 0.87 | 15.80 | -0.4% |
| qwen IQ3_S | bandwidth | 178.80 GB/s |  |  |  | 179.40 | -0.3% |
| qwen IQ3_S | overhead | 0.31% |  |  |  | 0.32 | -0.01 个百分点 |
| inkling | pp512 | 131.85 tok/s | 435.26 |  | 0.30 | 131.81 | +0.0% |
| inkling | pp2048 | 127.86 tok/s | 372.62 |  | 0.34 | 127.90 | -0.0% |
| inkling | tg128 | 47.97 tok/s | 35.33 |  | 1.36 | 48.20 | -0.5% |
| inkling | bandwidth | 180.30 GB/s |  |  |  | 181.20 | -0.5% |
| inkling | overhead | 1.53% |  |  |  | 1.52 | +0.01 个百分点 |

llama.cpp 的文件：qwen 4-bit 行为 lmstudio Q4_K_M（m5e 读的是 MLX 4-bit 权重），qwen IQ3_S 行为同一份 ISTA IQ3_S，inkling 行为 ggml-org IQ4_NL。
MLX 列取 T0.9 两次会话所有试验的最大值（bench/baseline.md），本脚本不重跑 MLX；mlx-lm 不支持 Inkling。“相对最快现有实现”除以 llama.cpp 与 MLX 中较大者。
Qwen 的 `m5e bench` 预填充 N − 1 个 token、最后一个走解码，脚本传 N + 1，所以 pp512 / pp2048 正好是 512 / 2048 个 token。
tg_spec_code：`m5e run --temp 0 --no-think -n 256 --spec 2`，代码类提示，MTP 推测解码（k = 2，日志须显示 mtp speculative），相对逐 token 解码的最快现有实现。
qwen IQ3_S 的 pp 是逐 token 处理提示：批量预填充只为 MLX 4-bit 权重实现（T4.1–T4.4），GGUF 路径只有解码内核（T2.9）。
inkling 的 pp 是 T6.6 的批量预填充（[!]，未用矩阵单元）。
回归判据：吞吐比上次低 5% 以上，或提交开销高 1 个百分点以上。
