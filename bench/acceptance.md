# 验收（T7.6）

PRD 第 6 节逐条实测，本机 M5 Pro 48 GB，提交 f3eea86 之后的构建。吞吐取 `bench/regression.md`（同一构建的最后一次运行，表中“上次”列是前一次），其余为本条单独测量。“最快现有实现”按 PRD 第 6 节：Qwen 解码 18.4 tok/s（MLX）、Inkling 解码 35.3 tok/s（llama.cpp）。

## Qwen3.8-27B

| 指标 | 目标 | 实测 | 结论 | 来源 |
|---|---|---|---|---|
| 解码，逐 token，4-bit | ≥ 18.4 tok/s | 17.51 tok/s | 未达成 | regression.md tg128（T2.8 [!]） |
| 推测解码，代码类文本 | ≥ 25.8 tok/s | 30.42 tok/s | 达成 | regression.md tg_spec_code（MTP k = 2） |
| 速度优先预设（3.5 bpw） | ≥ 23 tok/s | 15.74 tok/s | 未达成 | regression.md IQ3_S tg128（T2.9 [!]） |
| 预填充（2K 到 4K 提示） | ≥ 520 tok/s | pp2048 362.5、pp4096 321.1 tok/s | 未达成 | regression.md；`m5e bench -p 4097 -n 2`（T4.4 [!]） |
| 相对最快现有实现：逐 token 解码不低于它 | ≥ 18.4（MLX 最好 18.36） | 17.51（0.95 倍） | 未达成 | 同上 |
| 相对最快现有实现：推测解码 ≥ 1.4 倍 | ≥ 25.8 | 30.42（1.66 倍） | 达成 | 同上 |
| GPU 带宽利用率（解码） | ≥ 峰值 90%（303.3 GB/s） | 256.8 GB/s，84.7% | 未达成 | regression.md bandwidth |
| 矩阵乘吞吐（预填充） | ≥ `matmul2d` 峰值 80% | 56–58%（23.8–23.9 / 41.0–42.8 TOPS；ffn_down 21.1 / 38.0） | 未达成 | `build/gemm_q4_bench`（T4.1 [!]） |
| 每 token 提交与同步开销 | < 3% | 0.19% | 达成 | regression.md overhead |
| 加载到可用（热缓存） | ≤ 3 s | 4-bit 0.40 s，IQ3_S 1.91 s（含预热） | 达成 | `m5e serve` 日志 “ready in” |
| 贪心输出与参考一致 | 前 256 个 token | 256/256 与 mlx-lm（fp32）相同 | 达成 | `tests/check_qwen.py gpu 256` |
| GPU 内存占用 | ≤ 24 GB | 4-bit 18.44 GB，IQ3_S 14.62 GB（上下文 32768） | 达成 | `m5e serve` 日志 GPU memory |
| 首 token 延迟（提示缓存命中） | ≤ 200 ms | 完全命中 102 ms；剩 4 个 token 155 ms；剩更多 token 366 ms | 部分达成 | `tests/check_prompt_cache.py`（T4.5 [!]） |

## Inkling 2 Mini

| 指标 | 目标 | 实测 | 结论 | 来源 |
|---|---|---|---|---|
| 解码，逐 token | ≥ 65 tok/s | 47.97 tok/s | 未达成 | regression.md tg128（T6.5 [!]） |
| 推测解码，代码类文本 | ≥ 90 tok/s | 55.35 tok/s（DSpark，草稿长度 2，每轮 2.34 个 token） | 未达成 | regression.md tg_spec_code（`m5e run --temp 0 -n 256 --dspark ... --spec 2`）；T6.7 [!] |
| 预填充（2K 到 4K 提示） | ≥ 2000 tok/s | pp2048 300.0 tok/s（验收时 127.9；T6.6 续改为矩阵乘后重测） | 未达成 | regression.md（T6.6 [!]） |
| 相对最快现有实现：解码 ≥ 1.3 倍 | ≥ 45.9 | 47.97（1.36 倍） | 达成 | regression.md |
| GPU 带宽利用率 | 不适用 | 180.3 GB/s（参考） | — | regression.md |
| 矩阵乘吞吐（预填充） | ≥ `matmul2d` 峰值 80% | 预填充用 simdgroup_matrix，未用 `matmul2d` | 未达成 | docs/inkling.md T6.6 续 |
| 每 token 提交与同步开销 | < 10% | 1.53% | 达成 | regression.md overhead |
| 加载到可用（热缓存） | ≤ 3 s | 0.39 s（含预热） | 达成 | `m5e serve` 日志 |
| 贪心输出与参考一致 | 前 256 个 token | 与 `InklingRef`（同一 m5w 权重）：前 29 个生成 token 相同，第 30 个在近似并列处分叉（参考里两个 token 的 logit 只差 0.083）；按参考的序列逐位置比较，282 个位置 top-1 一致 280 个，另一个分歧也在近似并列处（差 0.0094）。与 llama.cpp（同一 GGUF）：T5.5 为 93–116/256 | 未达成 | `build/inkling_gpu_test models/inkling-2-mini-m5w 256`；T5.5 [!] |
| GPU 内存占用 | ≤ 24 GB | 18.89 GB（上下文 32768） | 达成 | `m5e serve` 日志 |
| 首 token 延迟（提示缓存命中） | ≤ 200 ms | 完全命中 45–48 ms；剩 4 个 token 132 ms | 达成 | `tests/check_prompt_cache.py inkling`（T6.8） |

## 说明

- Qwen 贪心一致性按 A17 用逐 token 路径核对（`check_qwen.py` 走 `qwen_dump` 逐 token 前向）；`m5e run` 默认的 int8 预填充与 fp32 逐 token 的 logits 相差约 1%，部分提示在 256 个 token 内分叉。
- Inkling 的参考：transformers 整模型前向需约 52 GB，超过本机内存（A18）。CPU 参考 `InklingRef` 已逐层对照 transformers（≤ 2.2e-6，T5.4），GPU 路径对照 `InklingRef` 读同一份 m5w。分歧只出现在 MoE 路由或 logits 近似并列的位置（fp16 KV 与不同的求和顺序）。
- 加载时间是页缓存热时 `m5e serve` 从开始加载到预热完成的时间；冷缓存时受 SSD 读 17 GB 权重的速度限制。
- 首 token 延迟“部分达成”：Qwen 的完全命中与剩 ≤ 8 个 token 时 ≤ 200 ms，剩更多 token 时需先预填充（T4.5）。
