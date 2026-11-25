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

取 k = 4：代码类估计 2.79 倍（k = 6 为 2.92，多 2 步起草只多约 5%），对话类 1.98 倍（峰值 k = 3 为 2.00）。T3.2 实测验证成本后复核。
