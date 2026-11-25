# Qwen MTP 头：前向与接受率（T3.1）

权重：`mlx-community/Qwen3.8-27B-MTP-4bit`（1 层全注意力 + fc + 3 个归一化，与主模型共享嵌入和 lm_head），用 `m5e convert <mlx_dir> <out> <mtp_dir>` 并入 `models/qwen3.8-27b-m5w`。

## 前向语义

按 llama.cpp `graph_mtp` 与其 MTP 草稿驱动：

- 位置 q 的输入是 token x_{q+1} 的嵌入和主模型位置 q 的末层归一化隐状态 h_q；`fc(concat(enorm(e), hnorm(h)))` 后接一层全注意力（自带 KV 缓存）和 FFN，再经 MTP 的 `norm` 与主模型 lm_head 出 logits。
- MTP 的 KV 缓存对每个主模型位置追平一次（提示词阶段逐 token 做）。草稿链的第 j 步用上一步 MTP 自己的归一化输出作 h；链写入的 KV 槽在下一步追平时被真实 token 覆盖。
- RoPE 位置取 q（与 vLLM 一致，相对位置与 llama.cpp 相同）。

## 正确性

`tests/check_mtp.py 3`：GPU 与 CPU 参考（`QwenRef::mtp_forward`，MLX 权重反量化为 f32）对 18 个提示 token 追平后起草 3 个 token，主模型下一个 token 与 3 个草稿全部一致；最后一步草稿 logits 最大绝对差 0.0042。

## 接受率

`build/mtp_accept models/qwen3.8-27b-m5w 128 6`：6 个提示（4 个代码、2 个对话，非思考模式），每个贪心生成 128 个 token；每一步主模型出 token 后 MTP 起草 6 个，与主模型之后实际生成的 token 比对前缀。代码类 488 个、对话类 244 个计分步。

main step 56.77 ms, mtp draft step 3.45 ms (from 24 main steps, 762 draft calls with k=6)

| text | k | accepted per step | tokens per verify | est. speedup (verify +3 ms/token) |
|---|---|---|---|---|
| code | 1 | 0.94 | 1.94 | 1.75 |
| code | 2 | 1.78 | 2.78 | 2.26 |
| code | 3 | 2.48 | 3.48 | 2.60 |
| code | 4 | 3.06 | 4.06 | 2.79 |
| code | 5 | 3.53 | 4.53 | 2.89 |
| code | 6 | 3.91 | 4.91 | 2.92 |
| chat | 1 | 0.78 | 1.78 | 1.60 |
| chat | 2 | 1.32 | 2.32 | 1.89 |
| chat | 3 | 1.68 | 2.68 | 2.00 |
| chat | 4 | 1.89 | 2.89 | 1.98 |
| chat | 5 | 1.98 | 2.98 | 1.90 |
| chat | 6 | 2.04 | 3.04 | 1.81 |

说明：

- “tokens per verify” = 1 + 平均接受数（验证时主模型自己的 token 必得）。
- 估计加速 = tokens per verify × 主步时间 ÷（主步时间 + k × MTP 步时间 + k × 3 ms）。每多验证一个 token 加 3 ms 是 PRD 第 4 节的估计，T3.2 实测后重算。
- MTP 一步 3.45 ms，其中 lm_head（0.64 GB）占大头。

## 默认草稿长度

T3.1 时取 k = 4（T3.2 按实测验证成本改为 2，见下文）：代码类估计 2.79 倍（k = 6 为 2.92，多 2 步起草只多约 5%），对话类 1.98 倍（峰值 k = 3 为 2.00）。

# 小批量验证（T3.2）

`QwenGpu::verify(toks, nb)`：nb ≤ 8 个 token 一次前向，权重只读一遍。

- GEMV：`gemv_q4_batch{NB}_*`，批大小是编译期模板参数（运行期循环上界会让累加器数组落到栈上，nb = 2 时每多一个 token 要 122 ms）。每个线程一次处理 8 个权重元素：各 token 的输入片段读进寄存器一次，每行权重读一个 uint、反量化一次后对全部 token 累加。nb = 4 时每个 SIMD 组算 2 行（其余 4 行），降低寄存器压力。
- DeltaNet：`deltanet_fused` 在核内按 token 顺序循环，递归状态整段留在寄存器里，只读写一次；卷积窗口在寄存器里滑动。卷积状态双缓冲按层记录当前槽，不再按位置奇偶选择（批量推进可能是偶数步）。
- 注意力、末层 argmax：沿用单 token 内核，每个 token 一次调度，同类调度之间不加屏障。

## 正确性

`build/batch_test models/qwen3.8-27b-m5w`：40 个 token 的序列，前 24 个逐 token 前向后，把接下来 nb 个 token 一次前向，再逐 token 走 3 步；与全程逐 token 的 logits 比较。nb = 2 到 8 的 `forward_batch` 与 `verify` 全部通过：logits 最大绝对差 ≤ 1.9e-4（logits 范围约 13），argmax 全部一致。

## 验证成本

`build/verify_bench models/qwen3.8-27b-m5w`（位置 64，取 12 次最小值）：

| tokens per forward | ms per forward | ms per extra token |
|---|---|---|
| 1 | 56.34 | - |
| 2 | 65.17 | 8.83 |
| 3 | 79.44 | 11.5 |
| 4 | 109.55 | 17.7 |
| 5 | 128.17 | 17.9 |
| 6 | 152.38 | 19.2 |
| 7 | 194.15 | 22.9 |
| 8 | 235.51 | 25.5 |

nb ≥ 4 后每多一个 token 的成本升到约 17–26 ms：标量 FMA 已接近计算上限（每 token 约 270 亿次乘加），更大的批要靠 T4.1 的矩阵单元 GEMM。

## 按实测成本重选草稿长度

每步成本 = verify(k + 1) + k × 3.45 ms（MTP 起草），产出 = 1 + 平均接受数（T3.1 表）：

| k | 代码 ms/步 | 代码 tok/s | 对话 tok/s |
|---|---|---|---|
| 1 | 68.6 | 28.3 | 25.9 |
| 2 | 86.3 | 32.2 | 26.9 |
| 3 | 119.9 | 29.0 | 22.3 |
| 4 | 142.0 | 28.6 | 20.4 |

默认改为 k = 2。估计未计入 T3.3 的回滚与 MTP 追平成本。
