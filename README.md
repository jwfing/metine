# metine

名字取自 **met**al + **in**ference + **e**ngine，原名 m5e。权重格式 mtw（metine weights，原名 m5w）。

以 Apple M5 Pro（16 核 GPU，48 GB 统一内存）为主的大模型推理引擎，其他有 Metal 4 的 Apple 芯片也能运行（见下文“其他芯片”）。支持 Qwen3.8-27B 与 Inkling 2 Mini。GPU（Metal 4）做全部前向；CPU 只做分词、采样与调度。除系统框架（Metal、Foundation、Accelerate）外没有第三方运行时依赖。

需求见 [PRD.md](./PRD.md)，任务与结论见 [TASKS.md](./TASKS.md)，开发约定见 [agents.md](./agents.md)。

## 构建

需要 Xcode（含 Metal 工具链）与 CMake ≥ 3.28。

```
cmake -S . -B build
cmake --build build -j
```

得到 `build/metine` 与 `build/metine.metallib`（内核在构建时离线编译）。

## 模型

模型放在 `models/`（不进仓库），目录名是 Hugging Face 仓库名把 `/` 换成 `__`，例如：

```
.venv/bin/hf download mlx-community/Qwen3.8-27B-4bit --local-dir models/mlx-community__Qwen3.8-27B-4bit
```

再用 `metine convert` 转成 mtw 目录（权重按 GPU 内核的布局排好、256 字节对齐，加载时直接映射）：

| 模型 | 源权重 | 转换 |
|---|---|---|
| Qwen3.8-27B 4-bit（主路径） | `mlx-community/Qwen3.8-27B-4bit`，MTP 头 `mlx-community/Qwen3.8-27B-MTP-4bit` | `metine convert models/mlx-community__Qwen3.8-27B-4bit models/qwen3.8-27b-mtw models/mlx-community__Qwen3.8-27B-MTP-4bit` |
| Qwen3.8-27B 3.5 bpw | `ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF` 的 IQ3_S | `metine convert models/ISTA-DASLab__Qwen3.8-27B-GSQ-RCO-GGUF/Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf models/qwen3.8-27b-iq3s-mtw models/mlx-community__Qwen3.8-27B-4bit`（第三个参数是同一模型的 HF 配置与分词器目录，MLX 目录即可） |
| Inkling 2 Mini | `thinkingmachines/Inkling-2-Mini`（原生 NVFP4 / MXFP8 专家） | `metine convert models/thinkingmachines__Inkling-2-Mini models/inkling-2-mini-mtw` |
| Inkling DSpark 草稿 | `unsloth/Inkling-2-Mini-GGUF` 的 `dspark-Inkling-2-Mini-Q8_0.gguf` | 不转换，`--dspark` 直接读 GGUF |

Inkling 的稠密矩阵转换时重量化为 Q8_0，专家保留原生字节（docs/inkling.md）。

## 使用

```
metine run -m models/qwen3.8-27b-mtw -p "写一个快速排序" [--no-think] [--temp 0] [-n 512] [--spec 7] [--prompt-cache FILE]
metine run -m models/inkling-2-mini-mtw -p "Explain RAID 5" [--effort low] [--temp 0] [--prompt-cache FILE]
metine run -m models/inkling-2-mini-mtw -p "..." --temp 0 --dspark models/unsloth__Inkling-2-Mini-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf [--spec 2]
metine bench -m <mtw 目录> -p 512 -n 128
metine serve --models inkling=models/inkling-2-mini-mtw,qwen=models/qwen3.8-27b-mtw --port 8080
metine info <gguf | safetensors | 目录>
metine device
metine tune -m models/inkling-2-mini-mtw
```

- `run`：按模型的对话模板包装提示（`--raw` 跳过）。Qwen 有 MTP 头时默认推测解码，`--spec` 是草稿长度上限（默认 7，每轮按草稿置信度自适应）；`--prompt-cache` 保存或复用提示的模型状态：完全命中时首 token 约 0.05–0.1 s；命中后还剩新 token 时，Inkling 在 4 个新 token 时约 0.13–0.18 s，Qwen 剩 ≤ 8 个时约 0.15 s，更多时要先预填充剩余部分（Qwen 几十个 token 约 0.36 s，见 T4.5）。
- `serve`：OpenAI 兼容 `POST /v1/chat/completions`（流式 SSE、`reasoning_content` 单独字段、工具调用），`GET /v1/models`，`GET /health`；一次驻留一个模型，请求的 `model` 不同就切换（约 0.4–0.5 s）。见 [docs/server.md](./docs/server.md)。

## 性能（本机实测，`bench/regression.md`）

| 指标 | metine | llama.cpp | MLX | 相对最快现有实现 |
|---|---|---|---|---|
| Qwen 4-bit 解码 tg128 | 17.3 tok/s（254 GB/s，提交开销 0.20%） | 16.1（Q4_K_M） | 18.4 | 0.94 |
| Qwen 4-bit 推测解码，代码提示（MTP，草稿长度自适应 ≤ 7） | 44.7 tok/s | | | 2.43 |
| Qwen 4-bit 预填充 pp512 / pp2048 | 458 / 448 tok/s | 309 / 307 | 392 / 411 | 1.17 / 1.09 |
| Qwen IQ3_S 解码 tg128 | 16.0 tok/s | 18.2 | | 0.88 |
| Inkling 解码 tg128 | 49.3 tok/s（提交开销 1.6%） | 35.3（IQ4_NL） | 不支持 | 1.40 |
| Inkling DSpark 推测解码，代码提示（草稿长度 2） | 57.1 tok/s | | 不支持 | 1.62 |
| Inkling 预填充 pp512 / pp2048 | 1018 / 1119 tok/s | 435 / 373 | 不支持 | 2.34 / 3.00 |
| Inkling 短提示预填充 pp16 / pp48（专家阈值 4，T9.4） | 169 / 346 tok/s | | 不支持 | |

`python bench/regression.py [--llama]` 重跑 metine 的全部基准（llama.cpp 只在加 `--llama` 时重跑，否则取 T0.9 的数；MLX 不重跑），写入 `bench/regression.md` 与 `.json`，与上次结果比较：吞吐下降超过 5% 或提交开销升高超过 1 个百分点时退出码为 1。

## 与 ollama、oMLX 端到端对比（2026-11-27，`bench/engines.md`）

同一客户端走各家 OpenAI 兼容流式接口，`temperature=0`、`max_tokens=256`；短提示 "Why does ice float?"，长提示约 3300–3500 个 token。数字为两次平均（首 token 不计 ollama 的缓存命中）。oMLX 0.8.3，ollama 0.40.17。

| 模型 | 引擎（推测方式） | 权重 | 短提示解码 tok/s | 长提示解码 tok/s | 长提示首 token |
|---|---|---|---|---|---|
| Qwen3.8-27B | metine（MTP，草稿长度自适应 ≤ 7） | MLX 4-bit 重排，15.4 GB | 29.0 | 31.4 | 8.4 s |
| | metine（不推测解码） | 同上 | 16.9 | 17.3 | 9.8 s |
| | oMLX（不推测解码） | MLX 4-bit，15 GB | 17.3 | 17.1 | 9.4 s |
| | oMLX（MTP，外挂同一 MTP 头） | 同上 | 29.6 | 28.0 | 9.3 s |
| | ollama（MTP，自适应最多 7） | nvfp4，18.2 GB | 34.2 | 44.3 | 9.6 s |
| Inkling 2 Mini | metine（不推测解码） | 稠密 Q8_0 + 专家原生，17.5 GB | 51.2 | 48.4 | 3.2 s |
| | metine（DSpark 草稿长度 2） | 同上 | 44.8 | 52.0 | 3.2 s |
| | oMLX（MTP） | 稠密 bf16 + 专家原生，19 GB | 33.0 | 35.0 | 3.4 s |
| | ollama（MTP） | nvfp4，20.2 GB | 24.4 | 42.0 | 6.9 s |

- Inkling：各项最快的都是 metine（短提示不推测解码，长提示 DSpark）。短提示是 oMLX 的 1.55 倍、ollama 的 2.1 倍；长提示（DSpark）是 ollama 的 1.24 倍、oMLX 的 1.49 倍；首 token 与 oMLX 相近，约为 ollama 的一半。
- Qwen（2026-11-28 三家同一时段重测；metine 一行为随后 T10.7 后重测）：长提示首 token metine 最快（8.4 s，oMLX 9.3–9.4 s，ollama 9.6 s）。解码：不推测时 metine 与 oMLX 持平；批量验证改用矩阵单元（T10.6）、草稿长度按置信度自适应（T10.7）后，metine 短提示与 oMLX 的 MTP 持平、长提示更快（29.0 / 31.4 对 29.6 / 28.0）；ollama 的自适应 MTP 最快（短提示 1.18 倍、长提示 1.41 倍于 metine），但它用自己的聊天模板，输出内容不同。“不推测解码”一行的 metine 仍是 11-27 T10.1 后的数据。
- 各家权重格式不同，只比速度，未比输出质量。

## 其他芯片

- M4、M4 Pro、M5 等有 Metal 4 的芯片复用同一套内核，只在本机（M5 Pro）实测过；其他芯片能否跑满、参数是否最优未验证。构建用了 `-mcpu=native`，请在目标机器上自己构建。
- `metine device` 打印 GPU 家族、是否有神经加速器、核数、内存、推荐工作集上限，以及 `matmul2d` 内核能否建管线。
- 内存：加载时估算 GPU 内存，超过推荐工作集上限就报错退出；Inkling 预填充块长按剩余内存在 2048 / 1024 / 512 中选。Inkling 上下文 32768 时约 21.2 GB、Qwen 4-bit 约 18.4 GB，24 GB 及以下的机器放不下。
- `matmul2d` 内核建不了管线时自动回退到不用张量运算的内核，预填充慢得多（本机 Inkling pp2048 约 150 tok/s）。
- `metine tune -m <inkling mtw 目录>`：在当前机器上实测 Inkling 预填充的切换阈值、稠密内核与块长（约 1 分钟），写入模型目录下的 `tune-<设备>-<核数>c.txt`，之后加载时自动使用。
- 细节与本机数据见 [docs/chips.md](./docs/chips.md)。

## 正确性测试

测试脚本用 `.venv/bin/python` 运行，对照参考实现。Python 环境装在项目内（`uv`，缓存也在项目内）：

```
export UV_PYTHON_INSTALL_DIR=third_party/uv-python UV_CACHE_DIR=.tmp/uv-cache
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python mlx-lm transformers torch tokenizers huggingface_hub numpy safetensors
```

本机所用版本：mlx-lm 0.32.2、mlx 0.32.4、transformers 5.24.1、torch 2.15.0、tokenizers 0.23.3、huggingface_hub 2.4.0。对照 GGUF 的脚本（`check_gguf.py`、`check_inkling.py`、`check_convert.py gguf`）与 `build/llama_dump` 需要先在 `third_party/llama.cpp` 构建 llama.cpp（`build/bin` 下有库时 CMake 才编译 `llama_dump`；`gguf` Python 包取自 `third_party/llama.cpp/gguf-py`），基线对比用其中的 `llama-bench`。

测试：

- `build/kernel_test`：84 个内核单测（各量化格式的 GEMV、注意力、DeltaNet、MoE、采样）。
- Qwen：`tests/check_qwen.py`（对照 mlx-lm）、`check_gguf.py`（对照 llama.cpp）、`check_mtp.py`、`check_spec.py`、`check_prompt_cache.py`、`build/batch_test`。
- Inkling DSpark：`check_dspark.py`（推测输出与逐 token 贪心逐字相同；遇到 logits 近似并列时可能不同，见 docs/inkling.md）。
- Inkling：`check_inkling_layers.py`（对照 transformers 层类）、`check_inkling.py`（对照 llama.cpp）、`check_inkling_mtw.py`、`check_inkling_formats.py`、`build/inkling_moe_test`、`build/inkling_attn_test`、`build/inkling_gpu_test`、`check_prompt_cache.py inkling`。
- 分词与对话模板（含工具）：`check_tokenizer.py qwen|inkling`（对照 transformers）。
- 服务：`check_server.py`。

## 目标修订

PRD 第 6 节的原目标中，Qwen 逐 token 解码（含“不低于最快现有实现”）、3.5 bpw 档、预填充、带宽利用率、矩阵乘利用率、缓存命中首 token，Inkling 解码、推测解码、预填充、矩阵乘利用率、贪心一致性没有达到。按实测上限下调后的目标见 PRD 6.1，逐条复核见 [bench/acceptance.md](./bench/acceptance.md)“按修订目标复核”，全部达成。原目标的差距与原因记在 TASKS.md 各条目下。重新设计列在 TASKS.md M8：按用户决定作为探索项结束，不计入验收，两条的原定速度目标都未达到，实测与结论记在条目下。

## 目录

- `src/`：引擎（`qwen_gpu`、`inkling_gpu`、`gpu.mm` 运行时、`convert`、`server`、分词与模板、CPU 参考 `qwen_ref`、`inkling_ref`）；`src/kernels/*.metal`：GPU 内核。
- `bench/`：基准工具与结果文档（`baseline.md`、`decode.md`、`mtp.md`、`prefill.md`、`regression.md`；与 oMLX 的对比见 `omlx.md`，与 Atomic Engine、ollama、oMLX 的对比见 `engines.md`）。
- `tests/`：单测与对照脚本。`docs/`：Inkling 实现说明、服务说明、多芯片支持（`chips.md`）。
