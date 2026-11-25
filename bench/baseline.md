# 现有实现基线（T0.9）

本机 M5 Pro 48 GB，GPU 推理。

## llama.cpp（Metal）

源码构建于 `third_party/llama.cpp`，提交 `abca692`。命令：

```
llama-bench -m <gguf> -p 512,2048 -n 128 -fa 1 -r 3 -o md
```

| 模型 | 文件 | 大小 | pp512 | pp2048 | tg128 |
|---|---|---|---|---|---|
| Qwen3.8-27B | lmstudio Q4_K_M | 15.65 GiB | 308.91 ± 0.49 | 306.92 ± 0.09 | 16.06 ± 0.01 |
| Qwen3.8-27B | ISTA GSQ-RCO IQ3_S | 10.95 GiB | 317.10 ± 0.41 | 304.91 ± 2.83 | 18.15 ± 0.00 |
| Inkling 2 Mini | ggml-org IQ4_NL | 16.41 GiB | 435.26 ± 0.03 | 372.62 ± 0.29 | 35.33 ± 0.07 |

## MLX（mlx-lm 0.32.2，MLX 0.32.4）

装在项目内 `.venv`。权重 `mlx-community/Qwen3.8-27B-4bit`（14.97 GiB）。命令：

```
python -m mlx_lm.benchmark --model <dir> -p <512|2048> -g 128 -n <3|5>
```

两次会话分别运行：第 1 次每个配置 3 次试验，第 2 次每个配置 5 次试验。下表为各次试验的范围（最小–最大）与平均。

| 会话 | prompt | prompt_tps 范围 | prompt_tps 平均 | generation_tps 范围 | generation_tps 平均 | peak_memory GB |
|---|---|---|---|---|---|---|
| 1 | 512 | 377.7–380.9 | 379.6 | 17.61–17.63 | 17.62 | 16.40 |
| 1 | 2048 | 407.6–411.2 | 409.4 | 17.45–18.15 | 17.90 | 18.13 |
| 2 | 512 | 380.2–391.6 | 388.8 | 18.30–18.36 | 18.33 | 16.40 |
| 2 | 2048 | 374.9–382.9 | 378.9 | 18.14–18.21 | 18.18 | 18.13 |

两次会话间解码差约 4%，pp2048 差约 8%。“最快现有实现”取所有试验的最大值。

Inkling 2 Mini：mlx-lm 0.32.2 没有 `inkling2_loop` 模型实现，未测。

## BaseRT

未测。v0.5.4 macOS 包已下载并通过 sha256 校验，运行其 CLI 被本机权限系统拒绝，已删除。参考其论文（Qwen3.6-27B，M5 Pro）：tg128 18.1 tok/s，pp2048 497 tok/s。

## 每 token 读取的权重字节

解码只按行取输入嵌入表，不计入；视觉部分与 MTP 层（逐 token 解码不执行）不计入。

| 权重 | 文件总量 | 输入嵌入 | 视觉 | MTP 层 | 每 token 读取 |
|---|---|---|---|---|---|
| MLX 4-bit | 16.054 GB | 0.715 GB | 0.921 GB | 0 | 14.418 GB |
| GGUF Q4_K_M | 16.800 GB | 0.715 GB | 0 | 0.263 GB | 15.822 GB |
| GGUF IQ3_S | 11.761 GB | 0.407 GB | 0 | 0 | 11.353 GB |

MLX 18.36 tok/s 对应约 265 GB/s；llama.cpp Q4_K_M 16.06 tok/s 对应约 254 GB/s。

## 本机最快现有实现

| 指标 | Qwen3.8-27B | Inkling 2 Mini |
|---|---|---|
| 逐 token 解码（4-bit 档） | 18.4 tok/s（MLX，最大 18.36） | 35.3 tok/s（llama.cpp） |
| 逐 token 解码（3.5 bpw 档） | 18.2 tok/s（llama.cpp IQ3_S） | 不适用 |
| 预填充 pp2048 | 411 tok/s（MLX，最大 411.2） | 373 tok/s（llama.cpp） |
