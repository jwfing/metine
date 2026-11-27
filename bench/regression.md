# 回归基准（T7.4）

提交 509e081，2026-11-27 14:36，`python bench/regression.py`。llama.cpp 列取 T0.9 实测（bench/baseline.md）。

| 模型 | 指标 | metine | llama.cpp | MLX | 相对最快现有实现 | 上次 metine | 变化 |
|---|---|---|---|---|---|---|---|
| qwen 4-bit (MLX) | pp512 | 401.42 tok/s | 308.91 | 391.60 | 1.03 | 401.19 | +0.1% |
| qwen 4-bit (MLX) | pp2048 | 362.67 tok/s | 306.92 | 411.20 | 0.88 | 362.16 | +0.1% |
| qwen 4-bit (MLX) | tg128 | 17.56 tok/s | 16.06 | 18.36 | 0.96 | 17.48 | +0.5% |
| qwen 4-bit (MLX) | tg_spec_code | 30.48 tok/s | 16.06 | 18.36 | 1.66 | 30.15 | +1.1% |
| qwen 4-bit (MLX) | bandwidth | 257.40 GB/s |  |  |  | 256.30 | +0.4% |
| qwen 4-bit (MLX) | overhead | 0.19% |  |  |  | 0.19 | +0.00 个百分点 |
| qwen IQ3_S | pp512 | 15.99 tok/s | 317.10 |  | 0.05 | 15.48 | +3.3% |
| qwen IQ3_S | pp2048 | 15.95 tok/s | 304.91 |  | 0.05 | 15.83 | +0.8% |
| qwen IQ3_S | tg128 | 15.85 tok/s | 18.15 |  | 0.87 | 15.59 | +1.7% |
| qwen IQ3_S | bandwidth | 179.90 GB/s |  |  |  | 177.00 | +1.6% |
| qwen IQ3_S | overhead | 0.31% |  |  |  | 0.31 | +0.00 个百分点 |
| inkling | pp512 | 1020.02 tok/s | 435.26 |  | 2.34 | 619.44 | +64.7% |
| inkling | pp2048 | 1129.99 tok/s | 372.62 |  | 3.03 | 587.89 | +92.2% |
| inkling | tg128 | 49.19 tok/s | 35.33 |  | 1.39 | 49.15 | +0.1% |
| inkling | tg_spec_code | 57.25 tok/s | 35.33 |  | 1.62 | 55.88 | +2.5% |
| inkling | bandwidth | 184.90 GB/s |  |  |  | 184.70 | +0.1% |
| inkling | overhead | 1.57% |  |  |  | 1.57 | +0.00 个百分点 |

llama.cpp 的文件：qwen 4-bit 行为 lmstudio Q4_K_M（metine 读的是 MLX 4-bit 权重），qwen IQ3_S 行为同一份 ISTA IQ3_S，inkling 行为 ggml-org IQ4_NL。
MLX 列取 T0.9 两次会话所有试验的最大值（bench/baseline.md），本脚本不重跑 MLX；mlx-lm 不支持 Inkling。“相对最快现有实现”除以 llama.cpp 与 MLX 中较大者。
Qwen 的 `metine bench` 预填充 N − 1 个 token、最后一个走解码，脚本传 N + 1，所以 pp512 / pp2048 正好是 512 / 2048 个 token。
tg_spec_code：qwen 行为 `metine run --temp 0 --no-think -n 256 --spec 2`，代码类提示，MTP 推测解码（k = 2，日志须显示 mtp speculative）；inkling 行为 `metine run --temp 0 -n 256 --dspark <DSPARK Q8_0 gguf> --spec 2`（默认思考强度，日志须显示 dspark speculative）。都相对逐 token 解码的最快现有实现。
qwen IQ3_S 的 pp 是逐 token 处理提示：批量预填充只为 MLX 4-bit 权重实现（T4.1–T4.4），GGUF 路径只有解码内核（T2.9）。
inkling 的 pp 是批量预填充（块长 2048；块长 > 4 时专家、> 16 时稠密投影用 `matmul2d`，fp16 激活，见 docs/inkling.md；参数与调参见 docs/chips.md）。
回归判据：吞吐比上次低 5% 以上，或提交开销高 1 个百分点以上。
