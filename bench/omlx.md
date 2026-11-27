# Inkling 2 Mini：metine 与 oMLX 对比

本机 M5 Pro 48 GB，oMLX 0.8.3（`/Applications/oMLX.app`）。各轮都用下面“方法”一节的同一套测法。

## 第三轮：专家分块与路由批量化之后

2026-11-25，metine 提交 83266b6。这一轮之前，专家矩阵乘改为按块分线程组并按块大小选矩阵乘尺寸，稠密投影与路由也改了（见 docs/inkling.md）。

| 指标 | metine | oMLX | metine / oMLX |
|---|---|---|---|
| 预填充，501 个 token | 991–1002 tok/s | 880–893 tok/s | 1.13 |
| 预填充，1937 个 token | 1063–1068 tok/s | 970–1066 tok/s | 1.10 |
| 预填充，3853 个 token | 1068–1070 tok/s | 1052–1059 tok/s | 1.01 |
| 逐 token 解码，长文 | 50.6 / 51.1 tok/s | 35.2 / 35.2 tok/s | 1.45 |
| 逐 token 解码，代码 | 51.0 / 51.1 tok/s | 35.2 / 35.2 tok/s | 1.45 |
| 推测解码，代码提示 | 58.3 / 58.3 tok/s | 42.7 / 45.4 tok/s | 1.32 |
| 推测解码，长文提示 | 44.9 / 44.7 tok/s | 35.3 / 34.0 tok/s | 1.29 |

- 比值按中位数计算（2 次时取平均）。
- metine 预填充在三种长度上都不低于 oMLX（第二轮 0.82–0.87 倍）。3853 个 token 时两边基本相同。
- oMLX 预填充 1937 个 token 的三次里，又是一次约 1066、两次约 971，与第二轮相同。
- oMLX 各项与第二轮持平。metine 逐 token 解码 50.6–51.1，比第二轮的 48.4–49.9 略高，解码路径这一轮没有改。
- metine 推测解码代码提示每轮 2.43 个 token（第二轮 2.34）。块长 > 16 的路由改了求和顺序，DSpark 的提示预填充走这一路径，输出与第二轮不完全相同。
- oMLX 打开 MTP 时日志里有 11 次 `MTP path activated`，`tok/cycle` 在 1.89–5.33 之间；关闭时为 0 次。
- 推测解码这两行，两边的测法与 token 区间不同（见“方法”），比值只作参考。

## 第二轮：预填充优化之后

2026-11-25，metine 提交 2d55718。这一轮之前，预填充的专家、稠密投影、消息门、卷积与注意力都改成了批量矩阵乘或并行内核（见 docs/inkling.md）。

| 指标 | metine | oMLX | metine / oMLX |
|---|---|---|---|
| 预填充，501 个 token | 757–765 tok/s | 852–890 tok/s | 0.86 |
| 预填充，1937 个 token | 846–852 tok/s | 968–1064 tok/s | 0.87 |
| 预填充，3853 个 token | 856–862 tok/s | 1041–1056 tok/s | 0.82 |
| 逐 token 解码，长文 | 48.4 / 49.4 tok/s | 35.3 / 35.2 tok/s | 1.39 |
| 逐 token 解码，代码 | 49.9 / 49.7 tok/s | 35.4 / 35.3 tok/s | 1.41 |
| 推测解码，代码提示 | 56.3 / 56.3 tok/s | 43.6 / 45.9 tok/s | 1.26 |
| 推测解码，长文提示 | 41.4 / 41.8 tok/s | 35.5 / 32.5 tok/s | 1.22 |

- 比值按两边的中位数计算（2 次时取平均）：预填充每种长度 3 次，解码与推测解码各 2 次。
- 预填充与第一轮相比，metine 从 0.29–0.36 倍提高到 0.82–0.87 倍。长提示上差距仍然最大。
- oMLX 预填充 1937 个 token 的三次里，一次是 1064、两次约 970；第一轮是 1048–1065。
- 逐 token 解码两边都与第一轮持平（metine 50.4，oMLX 35.2）。
- 推测解码：metine 的代码提示每轮 2.34 个 token，与第一轮相同。oMLX 关闭 MTP 时日志里没有 `MTP path activated`，打开时有 11 次；`tok/cycle` 在 1.86–5.33 之间，分不出属于哪个提示。
- 推测解码这两行，两边的测法与 token 区间不同（见“方法”），比值只作参考。

## 第一轮

2026-11-25，metine 提交 5feddb0。

| 指标 | metine | oMLX | metine / oMLX |
|---|---|---|---|
| 预填充，501 个 token | 314 tok/s | 875–889 tok/s | 0.36 |
| 预填充，1937 个 token | 312 tok/s | 1048–1065 tok/s | 0.30 |
| 预填充，3853 个 token | 309 tok/s | 1052–1054 tok/s | 0.29 |
| 逐 token 解码 | 50.4 tok/s | 35.2 tok/s | 1.43 |
| 推测解码，代码提示 | 55.2 tok/s | 43.6–46.0 tok/s | 1.23 |
| 推测解码，长文提示 | 41.4 tok/s | 31.8–35.5 tok/s | 1.23 |

- 推测解码两行两边的测法与 token 区间不同（见“方法”），比值只作参考。
- metine 推测解码：DSpark，草稿长度 2；代码提示每轮 2.34 个 token，长文提示每轮 1.74 个。
- oMLX 推测解码：日志显示 MTP 路径与模型自带的 DSpark 草稿（`Inkling 2 DSpark drafter loaded`、`DFlash drafter attached`、`MTP path activated`）。日志里每轮 1.82–2.10 个 token（`tok/cycle`），分不出属于哪个提示；它与 metine 的“每轮 token”是否同口径未核对。
- metine 在长文提示上推测解码慢于逐 token 解码（41.4 对 50.4）。oMLX 在长文提示上推测解码不比逐 token 快，两次相差较大（31.8 与 35.5，逐 token 35.2）。

## 方法

- 预填充与逐 token 解码：两边都走 OpenAI 兼容的 `/v1/chat/completions`，同一个测量脚本，温度 0，非流式。
  - 预填充：每次用不同的随机词提示（避免缓存命中），`max_tokens` 为 1，按整个请求的耗时计算，每种长度 3 次。
  - 逐 token 解码：同一提示（长文：“Write a long, detailed essay about the history of the Roman Empire.”；代码：PRD 的 ISO 8601 提示）分别生成 128 与 256 个 token（代码为 32 与 256），用两次耗时之差除以多出的 token 数，抵消预填充与 HTTP 开销，各 2 次。每次请求都生成满 `max_tokens`（脚本打印的是响应里的 `completion_tokens`，均为 `128->256`、`32->256`）。
- 推测解码：oMLX 用上面的差分法（代码 32 → 256，长文 128 → 256）。metine 服务端不支持 DSpark，用 `metine run --temp 0 -n 256 --dspark <DSPARK Q8_0 gguf> --spec 2`，取日志里第 1 到 255 个 token 的解码速度（不含预填充）。两边的计时路径与 token 区间不同，这一行只作参考。
- metine：`metine serve --models inkling=models/inkling-2-mini-m5w`。
- oMLX：`omlx-cli serve --no-cache --headless --base-path <项目内临时目录>`，模型指向 `~/.omlx/models/inkling-2-mini`。逐 token 解码时在模型设置里关掉 `mtp_enabled`，日志里确认没有 `MTP path activated`。推测解码时打开 `mtp_enabled`，与本机 oMLX 对这个模型的设置相同。

## 差异与限制

- 权重：两边都来自同一份官方权重（oMLX 目录与官方 safetensors 都约 19.5 GB）。oMLX 稠密层是 bf16；专家按 oMLX `patches/inkling2/model.py` 以 MLX 的 `nvfp4`（组 16，U8 存 E4M3 尺度，另有每个专家的 F32 amax）与 `mxfp8`（组 32）读取，4 / 8 bit 码打包进 U32，即原生格式重新打包。metine 的 m5w 稠密层转为 Q8_0，专家保留原生 NVFP4 / MXFP8 字节。
- 每个 token 读的字节：按 A19，metine 约 3.7 GB，稠密层 bf16 时约 5.4 GB，比值约 1.46，与逐 token 解码的 1.43 倍相近。逐 token 解码的差距大部分可以由这个格式差异解释。
- 本文只比速度，没有比输出质量；metine 把稠密层从 bf16 重量化为 Q8_0。
- 解码与推测解码各只测 2 次；oMLX 推测解码在长文提示上两次相差约 11%。
- 本机 oMLX 对这个模型默认开启推测解码；表中 oMLX 的逐 token 数字是关闭后测的。
