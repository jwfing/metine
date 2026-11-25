# 回归基准（T7.4）

提交 23e5dcf，2026-11-25 09:51，`python bench/regression.py`。llama.cpp 列取 T0.9 实测（bench/baseline.md）。

| 模型 | 指标 | m5e | llama.cpp | MLX | 相对最快现有实现 | 上次 m5e | 变化 |
|---|---|---|---|---|---|---|---|
| qwen 4-bit (MLX) | pp512 | 403.33 tok/s | 308.91 | 391.60 | 1.03 | 403.43 | -0.0% |
| qwen 4-bit (MLX) | pp2048 | 355.04 tok/s | 306.92 | 411.20 | 0.86 | 342.93 | +3.5% |
| qwen 4-bit (MLX) | tg128 | 17.59 tok/s | 16.06 | 18.36 | 0.96 | 17.58 | +0.1% |
| qwen 4-bit (MLX) | tg_spec_code | 29.46 tok/s | 16.06 | 18.36 | 1.60 | 28.54 | +3.2% |
| qwen 4-bit (MLX) | bandwidth | 257.90 GB/s |  |  |  | 257.70 | +0.1% |
| qwen 4-bit (MLX) | overhead | 0.20% |  |  |  | 0.20 | +0.00 个百分点 |
| qwen IQ3_S | pp512 | 15.68 tok/s | 317.10 |  | 0.05 | 15.28 | +2.6% |
| qwen IQ3_S | pp2048 | 15.98 tok/s | 304.91 |  | 0.05 | 15.73 | +1.6% |
| qwen IQ3_S | tg128 | 15.85 tok/s | 18.15 |  | 0.87 | 15.40 | +2.9% |
| qwen IQ3_S | bandwidth | 180.00 GB/s |  |  |  | 174.80 | +3.0% |
| qwen IQ3_S | overhead | 0.32% |  |  |  | 0.30 | +0.02 个百分点 |
| inkling | pp512 | 320.37 tok/s | 435.26 |  | 0.74 | 318.87 | +0.5% |
| inkling | pp2048 | 300.34 tok/s | 372.62 |  | 0.81 | 300.96 | -0.2% |
| inkling | tg128 | 49.91 tok/s | 35.33 |  | 1.41 | 49.18 | +1.5% |
| inkling | tg_spec_code | 55.35 tok/s | 35.33 |  | 1.57 | 55.35 | +0.0% |
| inkling | bandwidth | 187.60 GB/s |  |  |  | 184.80 | +1.5% |
| inkling | overhead | 1.61% |  |  |  | 1.55 | +0.06 个百分点 |

llama.cpp 的文件：qwen 4-bit 行为 lmstudio Q4_K_M（m5e 读的是 MLX 4-bit 权重），qwen IQ3_S 行为同一份 ISTA IQ3_S，inkling 行为 ggml-org IQ4_NL。
MLX 列取 T0.9 两次会话所有试验的最大值（bench/baseline.md），本脚本不重跑 MLX；mlx-lm 不支持 Inkling。“相对最快现有实现”除以 llama.cpp 与 MLX 中较大者。
Qwen 的 `m5e bench` 预填充 N − 1 个 token、最后一个走解码，脚本传 N + 1，所以 pp512 / pp2048 正好是 512 / 2048 个 token。
tg_spec_code：qwen 行为 `m5e run --temp 0 --no-think -n 256 --spec 2`，代码类提示，MTP 推测解码（k = 2，日志须显示 mtp speculative）；inkling 行为 `m5e run --temp 0 -n 256 --dspark <DSPARK Q8_0 gguf> --spec 2`（默认思考强度，日志须显示 dspark speculative）。都相对逐 token 解码的最快现有实现。
qwen IQ3_S 的 pp 是逐 token 处理提示：批量预填充只为 MLX 4-bit 权重实现（T4.1–T4.4），GGUF 路径只有解码内核（T2.9）。
inkling 的 pp 是 T6.6 的批量预填充（专家与稠密投影用 simdgroup 矩阵乘，未用 `matmul2d`；目标按 PRD 6.1 修订）。
回归判据：吞吐比上次低 5% 以上，或提交开销高 1 个百分点以上。
