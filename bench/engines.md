# Inkling 2 Mini：metine 与 Atomic Engine、ollama、oMLX 对比

Atomic Engine、ollama、oMLX 的数字来自 2026-11-24 在本机做的三引擎对比（Atomic Engine 仓库的 `.work/engine-compare`），metine 的数字是 2026-11-25 按同一测法补测的（提交 9285dd8 之后，加上本文同一提交里的流式 `usage`）。本机为 Mac mini，M5 Pro，48 GB。

## 方法

- 客户端：Atomic Engine 仓库的 `.work/engine-compare/compare.py`，原样使用。走 `/v1/chat/completions` 流式接口，`temperature=0`、`seed=42`、`max_tokens=256`。
- 短提示词 "Why does ice float?"（20 个 token）。长提示词是 Atomic Engine 仓库的 `docs/atomic-engine-qwen38-context.txt` 加 "Summarize the document above in detail."（3304 个 token，与原测试相同）。
- 先用 "Hi" 预热，然后每个提示词跑 2 次。首 token 时间与解码速度都在客户端计时：解码速度 =（生成 token 数 − 1）÷（首个到末个文本增量的时间）。
- 测 metine 时没有其他推理引擎在运行。
- metine 的服务端没有提示词缓存，两次都完整预填充。原测试中 Atomic 关闭了提示词缓存；ollama 与 oMLX 第二次复用了缓存，所以下表只列它们的第一次首 token。
- 其他三家都用了推测解码（Atomic 为 DSpark，ollama 与 oMLX 为 MTP），`metine serve` 对 Inkling 不做推测解码。metine 的 DSpark 另用 `metine run --temp 0 -n 256 --dspark dspark-Inkling-2-Mini-Q8_0.gguf --spec 2` 测，用的是与 Atomic 相同的 504 MB 草稿文件，取日志中的解码速度（第 1 到最后一个 token）与首 token 时间。

## 结果

| 配置 | 权重 | 短提示词解码 (tok/s) | 长提示词解码 (tok/s) | 长提示词首 token (s) |
|---|---|---|---|---|
| metine serve，不推测 | mtw：稠密 Q8_0，专家原生 NVFP4 / MXFP8，19.5 GB | 50.4 / 50.7 | 47.7 / 47.6 | 3.17 / 3.23 |
| metine run，DSpark 草稿长度 2 | 同上 | 45.0 / 45.0 | 51.9 / 51.7 | 3.28 / 3.39 |
| Atomic Q4_K，20 GiB 预算，DSpark | 16.53 GB | 30.7 / 30.6 | 43.8 / 43.7 | 10.41 / 10.35 |
| Atomic Q4_K，14 GiB 预算，DSpark | 16.53 GB | 25.8 / 26.1 | 35.4 / 35.8 | 11.34 / 11.34 |
| Atomic IQ2_M，14 GiB 预算，DSpark | 8.67 GB | 23.1 / 23.4 | 42.2 / 42.4 | 8.08 / 7.63 |
| ollama（MLX runner，MTP） | nvfp4，20 GB | 24.9 / 25.5 | 42.1 / 42.2 | 6.96 |
| oMLX（MTP） | 19 GB | 33.4 / 34.4 | 34.5 / 36.2 | 3.42 |

- metine 不推测时，短提示词解码是其他三家最快一家（oMLX 33.9）的约 1.5 倍，长提示词是最快一家（Atomic Q4_K 20 GiB，43.75）的约 1.09 倍（都按两次平均）。
- metine 长提示词首 token 3.2 s，与 oMLX（3.42 s）相近，是 Atomic（7.6–11.3 s）与 ollama（6.96 s）的约一半或更少。
- metine 的 DSpark 在短提示词上慢于不推测（每轮平均接受 0.87 个草稿），长提示词上快约 9%（每轮 1.55 个）。
- 短提示词上 metine serve 在第 237 个 token 结束回答，没有生成满 256 个；DSpark 那两次是 251 个。
- 内存：`metine serve` 日志 GPU 内存 21.17 GB（上下文 32768，预填充块长 2048）。原测试中 Atomic IQ2_M 进程常驻约 9 GB，ollama 约 23 GB。

## 差异与限制

- 各家的权重格式不同（见上表“权重”列），只比速度，没有比输出质量。
- 解码速度随输出内容与推测接受率变化；metine 与另外三家不是同一天测的。
- oMLX 成批推送 token（256 个分 52 次），解码数字会略偏高。
- metine 推测解码一行用的是 `metine run` 的日志计时，不是这个客户端。
