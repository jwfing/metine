# 验收（T7.6）

PRD 第 6 节逐条实测，本机 M5 Pro 48 GB，提交 f3eea86 之后的构建。吞吐取 `bench/regression.md`（同一构建的最后一次运行，表中“上次”列是前一次），其余为本条单独测量。“最快现有实现”按 PRD 第 6 节：Qwen 解码 18.4 tok/s（MLX）、Inkling 解码 35.3 tok/s（llama.cpp）。

下面两表按 PRD 第 6 节原目标；来源列里的 [!] 是 PRD 6.1 修订之前的条目状态，修订后这些条目按修订判据复核为 [x]（见文末“按修订目标复核”）。

## Qwen3.8-27B

| 指标 | 目标 | 实测 | 结论 | 来源 |
|---|---|---|---|---|
| 解码，逐 token，4-bit | ≥ 18.4 tok/s | 17.51 tok/s | 未达成 | regression.md tg128（T2.8 [!]） |
| 推测解码，代码类文本 | ≥ 25.8 tok/s | 30.42 tok/s | 达成 | regression.md tg_spec_code（MTP k = 2） |
| 速度优先预设（3.5 bpw） | ≥ 23 tok/s | 15.74 tok/s | 未达成 | regression.md IQ3_S tg128（T2.9 [!]） |
| 预填充（2K 到 4K 提示） | ≥ 520 tok/s | pp2048 362.5、pp4096 321.1 tok/s | 未达成 | regression.md；`metine bench -p 4097 -n 2`（T4.4 [!]） |
| 相对最快现有实现：逐 token 解码不低于它 | ≥ 18.4（MLX 最好 18.36） | 17.51（0.95 倍） | 未达成 | 同上 |
| 相对最快现有实现：推测解码 ≥ 1.4 倍 | ≥ 25.8 | 30.42（1.66 倍） | 达成 | 同上 |
| GPU 带宽利用率（解码） | ≥ 峰值 90%（303.3 GB/s） | 256.8 GB/s，84.7% | 未达成 | regression.md bandwidth |
| 矩阵乘吞吐（预填充） | ≥ `matmul2d` 峰值 80% | 56–58%（23.8–23.9 / 41.0–42.8 TOPS；ffn_down 21.1 / 38.0） | 未达成 | `build/gemm_q4_bench`（T4.1 [!]） |
| 每 token 提交与同步开销 | < 3% | 0.19% | 达成 | regression.md overhead |
| 加载到可用（热缓存） | ≤ 3 s | 4-bit 0.40 s，IQ3_S 1.91 s（含预热） | 达成 | `metine serve` 日志 “ready in” |
| 贪心输出与参考一致 | 前 256 个 token | 256/256 与 mlx-lm（fp32）相同 | 达成 | `tests/check_qwen.py gpu 256` |
| GPU 内存占用 | ≤ 24 GB | 4-bit 18.44 GB，IQ3_S 14.62 GB（上下文 32768） | 达成 | `metine serve` 日志 GPU memory |
| 首 token 延迟（提示缓存命中） | ≤ 200 ms | 完全命中 102 ms；剩 4 个 token 155 ms；剩更多 token 366 ms | 部分达成 | `tests/check_prompt_cache.py`（T4.5 [!]） |

## Inkling 2 Mini

| 指标 | 目标 | 实测 | 结论 | 来源 |
|---|---|---|---|---|
| 解码，逐 token | ≥ 65 tok/s | 47.97 tok/s | 未达成 | regression.md tg128（T6.5 [!]） |
| 推测解码，代码类文本 | ≥ 90 tok/s | 55.35 tok/s（DSpark，草稿长度 2，每轮 2.34 个 token） | 未达成 | regression.md tg_spec_code（`metine run --temp 0 -n 256 --dspark ... --spec 2`）；T6.7 [!] |
| 预填充（2K 到 4K 提示） | ≥ 2000 tok/s | pp2048 300.0 tok/s（验收时 127.9；T6.6 续改为矩阵乘后重测） | 未达成 | regression.md（T6.6 [!]） |
| 相对最快现有实现：解码 ≥ 1.3 倍 | ≥ 45.9 | 47.97（1.36 倍） | 达成 | regression.md |
| GPU 带宽利用率 | 不适用 | 180.3 GB/s（参考） | — | regression.md |
| 矩阵乘吞吐（预填充） | ≥ `matmul2d` 峰值 80% | 预填充用 simdgroup_matrix，未用 `matmul2d` | 未达成 | docs/inkling.md T6.6 续 |
| 每 token 提交与同步开销 | < 10% | 1.53% | 达成 | regression.md overhead |
| 加载到可用（热缓存） | ≤ 3 s | 0.39 s（含预热） | 达成 | `metine serve` 日志 |
| 贪心输出与参考一致 | 前 256 个 token | 与 `InklingRef`（同一 m5w 权重）：前 29 个生成 token 相同，第 30 个在近似并列处分叉（参考里两个 token 的 logit 只差 0.083）；按参考的序列逐位置比较，282 个位置 top-1 一致 280 个，另一个分歧也在近似并列处（差 0.0094）。与 llama.cpp（同一 GGUF）：T5.5 为 93–116/256 | 未达成 | `build/inkling_gpu_test models/inkling-2-mini-m5w 256`；T5.5 [!] |
| GPU 内存占用 | ≤ 24 GB | 18.89 GB（上下文 32768） | 达成 | `metine serve` 日志 |
| 首 token 延迟（提示缓存命中） | ≤ 200 ms | 完全命中 45–48 ms；剩 4 个 token 132 ms | 达成 | `tests/check_prompt_cache.py inkling`（T6.8） |

## 按修订目标复核（PRD 6.1）

上面两表按 PRD 第 6 节原目标。PRD 6.1 下调了下列指标（用户批准），按修订目标复核如下，实测取本节注明的来源（2026-11-25）：regression.md 那次运行的代码即提交 be26f71 的内容（运行时尚未提交，表头记 HEAD 23e5dcf），其余为 be26f71 之后的单独测量。

| 指标 | 修订目标 | 实测 | 结论 | 来源 |
|---|---|---|---|---|
| Qwen 逐 token 解码 4-bit | ≥ 17.4 tok/s | 17.59 tok/s（各次 17.44–17.59） | 达成 | regression.md tg128 |
| Qwen 相对最快现有实现（逐 token） | ≥ 17.4 tok/s（约 0.95 倍） | 0.96 倍 | 达成 | 同上 |
| Qwen 3.5 bpw | ≥ 15.3 tok/s | 15.85 tok/s（各次 15.40–15.85） | 达成 | regression.md IQ3_S tg128 |
| Qwen 预填充 2K–4K | ≥ 315 tok/s | pp2048 355.0，pp4096 321.3（bench/prefill.md 记 318） | 达成 | regression.md；`metine bench -p 4097 -n 2` |
| Qwen 解码带宽利用率 | ≥ 84% | 257.9 GB/s，85.0% | 达成 | regression.md bandwidth |
| Qwen 矩阵乘吞吐 | ≥ `matmul2d` 峰值 55% | 56–58% | 达成 | `build/gemm_q4_bench` |
| Qwen 首 token（缓存命中） | 剩 ≤ 8 个 token ≤ 200 ms；剩 9–32 个 ≤ 400 ms | 105–154 ms；剩 31 个 357 ms | 达成 | `tests/check_prompt_cache.py`（本轮） |
| Inkling 逐 token 解码 | ≥ 49 tok/s | 49.91 tok/s | 达成 | regression.md tg128 |
| Inkling 推测解码，代码类文本 | ≥ 55 tok/s | 55.35 tok/s | 达成 | regression.md tg_spec_code |
| Inkling 预填充 2K–4K | ≥ 285 tok/s | pp2048 300.3，pp4096 288.1 | 达成 | regression.md；`metine bench -p 4096 -n 2` |
| Inkling 矩阵乘吞吐 | 不适用 | simdgroup_matrix | — | docs/inkling.md T6.6 续 |
| Inkling 贪心与参考一致 | 续写 256 个位置，分歧只在近似并列处（差 < 0.1） | 280/282，分歧差 0.083、0.0094 | 达成 | `build/inkling_gpu_test models/inkling-2-mini-m5w 256` |

其余指标（推测解码 Qwen ≥ 25.8、Inkling ≥ 1.3 倍、提交开销、加载时间、Qwen 贪心一致、GPU 内存）未修订，上面两表已记为达成。

## 终验（提交 85e55b4，2026-11-25）

在最终提交上按 PRD 6.1 重跑下表各项（PRD 第 6 节中适用的指标；修订过的按 6.1 的目标，其余按原目标）：

| 指标 | 目标（PRD 6.1） | 实测 | 结论 |
|---|---|---|---|
| Qwen 逐 token 解码 4-bit | ≥ 17.4 tok/s | 17.62 tok/s | 达成 |
| Qwen 相对最快现有实现（逐 token） | ≥ 17.4 tok/s（约 0.95 倍） | 17.62 / 18.36 = 0.96 倍 | 达成 |
| Qwen 推测解码，代码 | ≥ 25.8 tok/s | 30.57 tok/s | 达成 |
| Qwen 3.5 bpw | ≥ 15.3 tok/s | 16.05 tok/s | 达成 |
| Qwen 预填充 2K–4K | ≥ 315 tok/s | pp2048 363.05，pp4096 320.48 tok/s | 达成 |
| Qwen 带宽 / 提交开销 | ≥ 84% / < 3% | 258.3 GB/s（85.2%）/ 0.19% | 达成 |
| Qwen 矩阵乘吞吐 | ≥ 55% | 56–58% | 达成 |
| Qwen 首 token（缓存命中） | 剩 ≤ 8 个 ≤ 200 ms；剩 9–32 个 ≤ 400 ms | 96–155 ms；剩 31 个 360 ms | 达成 |
| Qwen 贪心与 mlx-lm 一致 | 前 256 个 token | 256/256 | 达成 |
| Inkling 逐 token 解码 / 相对 llama.cpp / 提交开销 | ≥ 49 tok/s / ≥ 1.3 倍 / < 10% | 49.24 tok/s / 1.39 倍 / 1.59% | 达成 |
| Inkling 推测解码（DSpark），代码 | ≥ 55 tok/s | 55.44 tok/s | 达成 |
| Inkling 预填充 2K–4K | ≥ 285 tok/s | pp2048 300.86，pp4096 287.63 tok/s | 达成 |
| Inkling 贪心与参考一致 | 分歧只在近似并列处 | 280/282，0 个参考差 ≥ 0.1 的分歧 | 达成 |
| Inkling 首 token（缓存命中） | ≤ 200 ms | 完全命中 53 ms，剩 4 个 token 150 ms | 达成 |
| 加载到可用（热缓存） | ≤ 3 s | Qwen 4-bit 0.49 s，Qwen IQ3_S 1.88 s，Inkling 0.54 s | 达成 |
| GPU 内存 | ≤ 24 GB | Qwen 4-bit 18.44 GB，Qwen IQ3_S 14.62 GB，Inkling 19.30 GB | 达成 |

来源：`python bench/regression.py`（regression.md）、`metine bench -p 4097 / 4096 -n 2`、`build/gemm_q4_bench`、`tests/check_prompt_cache.py qwen` 与 `inkling`、`tests/check_qwen.py gpu 256`、`build/inkling_gpu_test models/inkling-2-mini-m5w 256`、`metine serve` 日志；`tests/check_dspark.py 128 2` 四个提示的推测输出与逐 token 贪心相同。

Inkling 内存比 T7.6 的 18.89 GB 多约 0.41 GB：主要来自 T6.6 续把预填充块长由 128 提到 512（各按块长分配的预填充缓冲变为 4 倍，滑动层 KV 容量随之加大），DSpark 用的 `pfeat`、`plog`、`hlog` 约 40 MB。

## 说明

- Qwen 贪心一致性按 A17 用逐 token 路径核对（`check_qwen.py` 走 `qwen_dump` 逐 token 前向）；`metine run` 默认的 int8 预填充与 fp32 逐 token 的 logits 相差约 1%，部分提示在 256 个 token 内分叉。
- Inkling 的参考：transformers 整模型前向需约 52 GB，超过本机内存（A18）。CPU 参考 `InklingRef` 已逐层对照 transformers（≤ 2.2e-6，T5.4），GPU 路径对照 `InklingRef` 读同一份 m5w。分歧只出现在 MoE 路由或 logits 近似并列的位置（fp16 KV 与不同的求和顺序）。
- 加载时间是页缓存热时 `metine serve` 从开始加载到预热完成的时间；冷缓存时受 SSD 读 17 GB 权重的速度限制。
- 首 token 延迟“部分达成”：Qwen 的完全命中与剩 ≤ 8 个 token 时 ≤ 200 ms，剩更多 token 时需先预填充（T4.5）。
