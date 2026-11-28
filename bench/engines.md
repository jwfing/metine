# metine 与 ollama、oMLX 端到端对比

本机 Mac mini，M5 Pro，48 GB。三个引擎都走 OpenAI 兼容的流式接口，同一个客户端，同一组提示词，每次只运行一个引擎。

## 2026-11-27：Qwen3.8-27B 与 Inkling 2 Mini

metine 提交 f94be04，oMLX 0.8.3，ollama 0.40.17。

### 方法

- 客户端：Atomic Engine 仓库 `.work/engine-compare/compare.py` 的副本，只删掉读 oMLX 密钥与 Atomic 专用参数两段。流式 `/v1/chat/completions`，`temperature=0`、`seed=42`、`max_tokens=256`。
- 短提示词 "Why does ice float?"；长提示词是 Atomic Engine 仓库的 `docs/atomic-engine-qwen38-context.txt` 加 "Summarize the document above in detail."。先用 "Hi" 预热，每个提示词跑 2 次。
- 首 token 时间与解码速度都在客户端计时：解码速度 =（生成 token 数 − 1）÷（首个到末个文本增量的时间）。
- metine：`metine serve`，默认上下文。Qwen 贪心请求自动用 MTP（草稿长度 2）；Inkling 服务端不推测解码，DSpark 另用 `metine run --temp 0 -n 256 --dspark dspark-Inkling-2-Mini-Q8_0.gguf --spec 2` 测（日志计时）。Qwen 不推测解码一行用 `metine run --spec 0`（日志计时）。
- oMLX：`omlx-cli serve --no-cache --headless --base-path <项目内临时目录>`，两次都完整预填充。Inkling 用 `~/.omlx/models/inkling-2-mini`，默认开 MTP。Qwen 用 `mlx-community/Qwen3.8-27B-4bit`（与 metine 转换的源相同），这份权重没有 MTP 头，默认不推测解码；另测一行在模型设置里打开 `vlm_mtp_enabled`，草稿用 `mlx-community/Qwen3.8-27B-MTP-4bit`（metine 用的同一个 MTP 头）。
- ollama：单独起一个实例（127.0.0.1:11435，模型目录在项目临时目录），拉取官方库的 `inkling-2-mini:latest` 与 `qwen3.8:27b`。在 Mac 上 `qwen3.8:27b` 解析为 MLX runner 的 nvfp4 版本（与 `27b-nvfp4` 同一清单，含 MTP 头），不是 GGUF Q4_K_M。两个模型都默认开推测解码（MTP，自适应草稿长度，最多 7 个）。ollama 第二次请求复用提示词缓存，首 token 只列第一次。

### Qwen3.8-27B

| 配置 | 权重 | 短提示解码 (tok/s) | 长提示解码 (tok/s) | 长提示首 token (s) |
|---|---|---|---|---|
| metine serve，MTP 草稿长度 2 | mtw，MLX 4-bit 重排，15.4 GB | 25.9 / 25.9 | 26.9 / 26.9 | 11.13 / 11.13 |
| metine run，不推测解码 | 同上 | 16.9 / 16.9 | 17.2 / 17.2 | 11.92 / 11.89 |
| oMLX，不推测解码 | MLX 4-bit，15 GB | 17.4 / 17.3 | 17.1 / 17.2 | 9.61 / 9.33 |
| oMLX，MTP（外挂草稿） | 同上 | 25.7 / 29.2 | 27.1 / 27.7 | 8.92 / 9.15 |
| ollama，MTP | nvfp4，18.2 GB | 33.6 / 35.9 | 39.7 / 45.6 | 9.70 |

- 不推测解码时 metine 与 oMLX 解码持平（约 17 tok/s）；同样用 MTP 时两者也接近（metine 25.9–26.9，oMLX 25.7–29.2）。
- ollama 最快：短提示约为 metine 的 1.34 倍，长提示 1.58 倍。它的草稿长度自适应、最多 7 个，接受率 61–82%；metine 固定 2 个。另外它用自己的聊天模板（短提示 15 个 token，metine 与 oMLX 为 57 个），输出内容不同，短提示生成满 256 个，metine 与 oMLX 在第 151–153 个 token 结束。
- 长提示首 token metine 最慢：11.1 s，oMLX 约 9.0–9.5 s，ollama 9.7 s。metine 的 Qwen 预填充（3543 个 token 约 320 tok/s）比 MLX 慢，与 README 中 pp2048 的 0.88 倍大致一致。
- T10.1（全注意力预填充改用 `matmul2d`）后重测 metine：serve MTP 短提示 26.0 / 26.0、长提示 26.3 / 26.3 tok/s，长提示首 token 9.12 / 9.20 s；`run --spec 0` 长提示首 token 9.82 / 9.83 s、解码 17.3 tok/s。
- oMLX MTP 每轮 2.12–2.25 个 token（接受 56–63%）。

### Inkling 2 Mini

| 配置 | 权重 | 短提示解码 (tok/s) | 长提示解码 (tok/s) | 长提示首 token (s) |
|---|---|---|---|---|
| metine serve，不推测解码 | mtw：稠密 Q8_0，专家原生 NVFP4 / MXFP8，17.5 GB | 51.2 / 51.2 | 48.6 / 48.1 | 3.17 / 3.17 |
| metine run，DSpark 草稿长度 2 | 同上 | 44.9 / 44.7 | 52.1 / 52.0 | 3.21 / 3.28 |
| oMLX，MTP | 稠密 bf16，专家原生，19 GB | 33.2 / 32.8 | 34.1 / 36.0 | 3.42 / 3.39 |
| ollama，MTP | nvfp4，20.2 GB | 23.9 / 24.8 | 41.9 / 42.2 | 6.93 |

- metine 不推测解码时短提示约为 oMLX 的 1.55 倍、ollama 的 2.1 倍；长提示 DSpark 52.0，是 ollama（42.0）的 1.24 倍、oMLX（35.0）的 1.49 倍。
- 长提示首 token metine 3.17 s，oMLX 3.4 s，ollama 6.93 s。
- metine DSpark 短提示每轮 1.88 个 token，慢于不推测解码；长提示每轮 2.55 个。ollama 短提示接受率 22–24%，长提示约 60%。
- 与 2026-11-24/25 那一轮相比，ollama 与 oMLX 的数字基本相同。

### 差异与限制

- 各家权重格式不同（见“权重”列），只比速度，没有比输出质量。
- 推测解码的速度随输出内容与接受率变化，各家草稿策略不同。
- oMLX 成批推送 token（每次请求约 30–90 次推送），解码数字略偏高。
- metine 的 `run` 两行用日志计时，不是这个客户端。
- 测 metine 与 oMLX 时，ollama 实例在后台下载模型（只占网络与磁盘）。

## 2026-11-28：Qwen3.8-27B，metine 与 ollama 重测

metine 提交 fdabe6e（T10.1 注意力预填充改用 `matmul2d`、T10.3 预填充全走 int8 GEMM），ollama 0.40.17 同一 `qwen3.8:27b`（nvfp4，MLX runner，含 MTP）。方法同 11-27，先测 metine、再测 ollama，测时没有其他引擎运行。

| 配置 | 短提示解码 (tok/s) | 长提示解码 (tok/s) | 长提示首 token (s) |
|---|---|---|---|
| metine serve，MTP 草稿长度 2 | 25.8 / 25.8 | 26.0 / 26.0 | 9.39 / 9.31 |
| ollama，MTP | 32.7 / 35.0 | 39.4 / 39.3 | 9.80 |

- 首 token：metine 9.35 s，ollama 9.80 s（第二次命中缓存 0.17 s，不计）；11-27 首轮 metine 为 11.1 s。
- 解码：ollama 短提示 1.31 倍、长提示 1.51 倍于 metine。ollama 日志：短提示每轮平均起草 2.1 个、接受 1.4–1.5 个（每轮约 2.45 个 token），长提示每轮起草 2.6–4.6 个、接受 2.3–2.7 个（每轮约 3.3–3.7 个 token）；metine 固定起草 2 个，每轮约 2.2 个 token。
- 按每轮 token 数与速度推算每轮耗时：ollama 短提示约 74 ms（起草约 2 个），长提示约 93 ms（起草约 4.6 个）；metine 起草 2 个、验证 3 个约 86 ms，验证 6 个约 150 ms（T10.2）。差距主要在验证多个 token 的成本随个数增长更慢，其次是聊天模板不同带来的接受率差异（ollama 短提示 15 个 token，metine 57 个）。

## 2026-11-28（三）：Qwen3.8-27B，T10.7 后三家重测

metine 提交 6086b61（T10.6 批量验证改用矩阵单元、T10.7 草稿长度按置信度自适应）。其余同（二）：oMLX 0.8.3 隔离实例，ollama 0.40.17 `qwen3.8:27b`，依次测、每次只运行一个引擎。

| 配置 | 短提示解码 (tok/s) | 长提示解码 (tok/s) | 长提示首 token (s) |
|---|---|---|---|
| metine serve，MTP 自适应 ≤ 7 | 29.2 / 29.2 | 31.5 / 31.5 | 8.29 / 8.30 |
| oMLX，不推测 | 17.3 / 17.3 | 17.1 / 17.1 | 9.35 / 9.56 |
| oMLX，MTP（外挂同一 MTP 头） | 29.6 / 29.6 | 27.8 / 27.7 | 9.27 / 9.74 |
| ollama，MTP | 33.6 / 35.8 | 37.5 / 35.3 | 9.77 |

- 首 token metine 最快。解码：metine 与 oMLX MTP 短提示持平、长提示快 13%；ollama 短提示 1.19 倍、长提示 1.16 倍于 metine。
- ollama 这次长提示每轮平均起草 2.0–2.3 个（最多 3–4 个）、接受 1.6–2.0 个，前两次同一提示第二遍曾到起草 6.2 个、47 tok/s；它的自适应深度随运行变化，长提示数字波动大（35.3–47.0）。

## 2026-11-28（二）：Qwen3.8-27B，metine、oMLX、ollama 重测

metine 提交 18e0ff2（T10.4 GEMM 改写之后），oMLX 0.8.3（隔离实例，模型同 11-27），ollama 0.40.17（`qwen3.8:27b`，nvfp4）。依次测 metine、oMLX 不推测、oMLX MTP、ollama，每次只运行一个引擎。

| 配置 | 短提示解码 (tok/s) | 长提示解码 (tok/s) | 长提示首 token (s) |
|---|---|---|---|
| metine serve，MTP 草稿长度 2 | 25.8 / 25.8 | 26.1 / 26.1 | 8.29 / 8.29 |
| oMLX，不推测 | 17.2 / 17.3 | 17.1 / 17.1 | 9.24 / 9.50 |
| oMLX，MTP（外挂同一 MTP 头） | 29.5 / 29.6 | 27.8 / 28.1 | 9.11 / 9.55 |
| ollama，MTP | 32.8 / 35.7 | 41.7 / 47.0 | 9.57 |

- 首 token：metine 8.29 s，比 11-27 首轮（11.1 s）快 25%，现在三家最快。
- oMLX MTP 每轮 2.12–2.25 个 token（接受 56–63%），与 metine 相近，但解码快 7–15%：同样每轮验证 3 个 token，oMLX 每轮更便宜；另外 oMLX 成批推送 token（256 个约 53 次），数字略偏高。
- T10.6（验证 4 个以上 token 改用半精度权重 × `matmul2d`，MTP 草稿长度改为 4）后重测 metine：短提示 29.1 / 29.0、长提示 28.7 / 28.7 tok/s，长提示首 token 8.34 / 8.38 s，与 oMLX MTP 持平。
- T10.7（草稿长度按置信度自适应、最多 7）后：短提示 29.0 / 29.1、长提示 31.4 / 31.4 tok/s，长提示首 token 8.34 / 8.39 s。
- ollama 长提示第二次（提示词命中缓存）每轮起草 6.2 个、接受 3.65 个，解码 47.0；第一次起草 2.9 个、接受 2.5 个，41.7。短提示每轮约 2.45 个 token。按两次平均，短提示 1.33 倍、长提示 1.70 倍于 metine。

## 2026-11-24/25：Inkling，含 Atomic Engine

Atomic Engine、ollama、oMLX 来自 Atomic Engine 仓库 `.work/engine-compare` 的测试，metine 按同一测法补测（提交 9285dd8 之后）。客户端与提示词同上；oMLX 与 ollama 第二次复用提示词缓存，首 token 只列第一次。

| 配置 | 权重 | 短提示解码 (tok/s) | 长提示解码 (tok/s) | 长提示首 token (s) |
|---|---|---|---|---|
| metine serve，不推测解码 | mtw | 50.4 / 50.7 | 47.7 / 47.6 | 3.17 / 3.23 |
| metine run，DSpark 草稿长度 2 | 同上 | 45.0 / 45.0 | 51.9 / 51.7 | 3.28 / 3.39 |
| Atomic Q4_K，20 GiB 预算，DSpark | 16.53 GB | 30.7 / 30.6 | 43.8 / 43.7 | 10.41 / 10.35 |
| Atomic Q4_K，14 GiB 预算，DSpark | 16.53 GB | 25.8 / 26.1 | 35.4 / 35.8 | 11.34 / 11.34 |
| Atomic IQ2_M，14 GiB 预算，DSpark | 8.67 GB | 23.1 / 23.4 | 42.2 / 42.4 | 8.08 / 7.63 |
| ollama（MLX runner，MTP） | nvfp4，20 GB | 24.9 / 25.5 | 42.1 / 42.2 | 6.96 |
| oMLX（MTP） | 19 GB | 33.4 / 34.4 | 34.5 / 36.2 | 3.42 |
