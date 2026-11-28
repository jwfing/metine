# 回归基准（T7.4）

提交 ab1f3af 加 T10.6 改动（提交前运行），2026-11-27 21:20，`python bench/regression.py`。llama.cpp 列取 T0.9 实测（bench/baseline.md）。

| 模型 | 指标 | metine | llama.cpp | MLX | 相对最快现有实现 | 上次 metine | 变化 |
|---|---|---|---|---|---|---|---|
| qwen 4-bit (MLX) | pp512 | 458.16 tok/s | 308.91 | 391.60 | 1.17 | 454.70 | +0.8% |
| qwen 4-bit (MLX) | pp2048 | 447.50 tok/s | 306.92 | 411.20 | 1.09 | 419.39 | +6.7% |
| qwen 4-bit (MLX) | tg128 | 17.31 tok/s | 16.06 | 18.36 | 0.94 | 17.36 | -0.3% |
| qwen 4-bit (MLX) | tg_spec_code | 39.77 tok/s | 16.06 | 18.36 | 2.17 | 29.29 | +35.8% |
| qwen 4-bit (MLX) | bandwidth | 253.70 GB/s |  |  |  | 254.60 | -0.4% |
| qwen 4-bit (MLX) | overhead | 0.19% |  |  |  | 0.19 | +0.00 个百分点 |
| qwen IQ3_S | pp512 | 15.63 tok/s | 317.10 |  | 0.05 | 15.15 | +3.2% |
| qwen IQ3_S | pp2048 | 15.62 tok/s | 304.91 |  | 0.05 | 15.58 | +0.3% |
| qwen IQ3_S | tg128 | 15.46 tok/s | 18.15 |  | 0.85 | 15.00 | +3.1% |
| qwen IQ3_S | bandwidth | 175.60 GB/s |  |  |  | 170.30 | +3.1% |
| qwen IQ3_S | overhead | 0.30% |  |  |  | 0.29 | +0.01 个百分点 |
| inkling | pp512 | 1007.35 tok/s | 435.26 |  | 2.31 | 1013.44 | -0.6% |
| inkling | pp2048 | 1112.58 tok/s | 372.62 |  | 2.99 | 1116.25 | -0.3% |
| inkling | tg128 | 49.23 tok/s | 35.33 |  | 1.39 | 48.83 | +0.8% |
| inkling | tg_spec_code | 56.60 tok/s | 35.33 |  | 1.60 | 56.19 | +0.7% |
| inkling | bandwidth | 185.00 GB/s |  |  |  | 183.50 | +0.8% |
| inkling | overhead | 1.56% |  |  |  | 1.57 | -0.01 个百分点 |

llama.cpp 的文件：qwen 4-bit 行为 lmstudio Q4_K_M（metine 读的是 MLX 4-bit 权重），qwen IQ3_S 行为同一份 ISTA IQ3_S，inkling 行为 ggml-org IQ4_NL。
MLX 列取 T0.9 两次会话所有试验的最大值（bench/baseline.md），本脚本不重跑 MLX；mlx-lm 不支持 Inkling。“相对最快现有实现”除以 llama.cpp 与 MLX 中较大者。
Qwen 的 `metine bench` 预填充 N − 1 个 token、最后一个走解码，脚本传 N + 1，所以 pp512 / pp2048 正好是 512 / 2048 个 token。
tg_spec_code：qwen 行为 `metine run --temp 0 --no-think -n 256 --spec 4`，代码类提示，MTP 推测解码（k = 4，T10.6 起；之前为 2；日志须显示 mtp speculative）；inkling 行为 `metine run --temp 0 -n 256 --dspark <DSPARK Q8_0 gguf> --spec 2`（默认思考强度，日志须显示 dspark speculative）。都相对逐 token 解码的最快现有实现。
qwen IQ3_S 的 pp 是逐 token 处理提示：批量预填充只为 MLX 4-bit 权重实现（T4.1–T4.4），GGUF 路径只有解码内核（T2.9）。
inkling 的 pp 是批量预填充（块长 2048；块长 > 4 时专家、> 16 时稠密投影用 `matmul2d`，fp16 激活，见 docs/inkling.md；参数与调参见 docs/chips.md）。
回归判据：吞吐比上次低 5% 以上，或提交开销高 1 个百分点以上。
