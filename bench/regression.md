# 回归基准（T7.4）

提交 85e55b4，2026-11-25 11:45，`python bench/regression.py`。llama.cpp 列取 T0.9 实测（bench/baseline.md）。

| 模型 | 指标 | m5e | llama.cpp | MLX | 相对最快现有实现 | 上次 m5e | 变化 |
|---|---|---|---|---|---|---|---|
| qwen 4-bit (MLX) | pp512 | 388.20 tok/s | 308.91 | 391.60 | 0.99 | 403.33 | -3.8% |
| qwen 4-bit (MLX) | pp2048 | 363.05 tok/s | 306.92 | 411.20 | 0.88 | 355.04 | +2.3% |
| qwen 4-bit (MLX) | tg128 | 17.62 tok/s | 16.06 | 18.36 | 0.96 | 17.59 | +0.2% |
| qwen 4-bit (MLX) | tg_spec_code | 30.57 tok/s | 16.06 | 18.36 | 1.67 | 29.46 | +3.8% |
| qwen 4-bit (MLX) | bandwidth | 258.30 GB/s |  |  |  | 257.90 | +0.2% |
| qwen 4-bit (MLX) | overhead | 0.19% |  |  |  | 0.20 | -0.01 个百分点 |
| qwen IQ3_S | pp512 | 16.11 tok/s | 317.10 |  | 0.05 | 15.68 | +2.7% |
| qwen IQ3_S | pp2048 | 16.01 tok/s | 304.91 |  | 0.05 | 15.98 | +0.2% |
| qwen IQ3_S | tg128 | 16.05 tok/s | 18.15 |  | 0.88 | 15.85 | +1.3% |
| qwen IQ3_S | bandwidth | 182.30 GB/s |  |  |  | 180.00 | +1.3% |
| qwen IQ3_S | overhead | 0.32% |  |  |  | 0.32 | +0.00 个百分点 |
| inkling | pp512 | 319.60 tok/s | 435.26 |  | 0.73 | 320.37 | -0.2% |
| inkling | pp2048 | 300.86 tok/s | 372.62 |  | 0.81 | 300.34 | +0.2% |
| inkling | tg128 | 49.24 tok/s | 35.33 |  | 1.39 | 49.91 | -1.3% |
| inkling | tg_spec_code | 55.44 tok/s | 35.33 |  | 1.57 | 55.35 | +0.2% |
| inkling | bandwidth | 185.10 GB/s |  |  |  | 187.60 | -1.3% |
| inkling | overhead | 1.59% |  |  |  | 1.61 | -0.02 个百分点 |

llama.cpp 的文件：qwen 4-bit 行为 lmstudio Q4_K_M（m5e 读的是 MLX 4-bit 权重），qwen IQ3_S 行为同一份 ISTA IQ3_S，inkling 行为 ggml-org IQ4_NL。
MLX 列取 T0.9 两次会话所有试验的最大值（bench/baseline.md），本脚本不重跑 MLX；mlx-lm 不支持 Inkling。“相对最快现有实现”除以 llama.cpp 与 MLX 中较大者。
Qwen 的 `m5e bench` 预填充 N − 1 个 token、最后一个走解码，脚本传 N + 1，所以 pp512 / pp2048 正好是 512 / 2048 个 token。
tg_spec_code：qwen 行为 `m5e run --temp 0 --no-think -n 256 --spec 2`，代码类提示，MTP 推测解码（k = 2，日志须显示 mtp speculative）；inkling 行为 `m5e run --temp 0 -n 256 --dspark <DSPARK Q8_0 gguf> --spec 2`（默认思考强度，日志须显示 dspark speculative）。都相对逐 token 解码的最快现有实现。
qwen IQ3_S 的 pp 是逐 token 处理提示：批量预填充只为 MLX 4-bit 权重实现（T4.1–T4.4），GGUF 路径只有解码内核（T2.9）。
inkling 的 pp 是 T6.6 的批量预填充（专家与稠密投影用 simdgroup 矩阵乘，未用 `matmul2d`；目标按 PRD 6.1 修订）。
回归判据：吞吐比上次低 5% 以上，或提交开销高 1 个百分点以上。
