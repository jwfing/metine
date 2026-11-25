# m5e

只面向一台 Apple M5 Pro（16 核 GPU，48 GB 统一内存）的大模型推理引擎。支持 Qwen3.8-27B 与 Inkling 2 Mini。GPU（Metal 4）做全部前向；CPU 只做分词、采样与调度。除系统框架（Metal、Foundation、Accelerate）外没有第三方运行时依赖。

需求见 [PRD.md](./PRD.md)，任务与结论见 [TASKS.md](./TASKS.md)，开发约定见 [agents.md](./agents.md)。

## 构建

需要 Xcode（含 Metal 工具链）与 CMake ≥ 3.28。

```
cmake -S . -B build
cmake --build build -j
```

得到 `build/m5e` 与 `build/m5e.metallib`（内核在构建时离线编译）。

## 模型

模型放在 `models/`（不进仓库），目录名是 Hugging Face 仓库名把 `/` 换成 `__`，例如：

```
.venv/bin/hf download mlx-community/Qwen3.8-27B-4bit --local-dir models/mlx-community__Qwen3.8-27B-4bit
```

再用 `m5e convert` 转成 m5w 目录（权重按 GPU 内核的布局排好、256 字节对齐，加载时直接映射）：

| 模型 | 源权重 | 转换 |
|---|---|---|
| Qwen3.8-27B 4-bit（主路径） | `mlx-community/Qwen3.8-27B-4bit`，MTP 头 `mlx-community/Qwen3.8-27B-MTP-4bit` | `m5e convert models/mlx-community__Qwen3.8-27B-4bit models/qwen3.8-27b-m5w models/mlx-community__Qwen3.8-27B-MTP-4bit` |
| Qwen3.8-27B 3.5 bpw | `ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF` 的 IQ3_S | `m5e convert models/ISTA-DASLab__Qwen3.8-27B-GSQ-RCO-GGUF/Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf models/qwen3.8-27b-iq3s-m5w models/mlx-community__Qwen3.8-27B-4bit`（第三个参数是同一模型的 HF 配置与分词器目录，MLX 目录即可） |
| Inkling 2 Mini | `thinkingmachines/Inkling-2-Mini`（原生 NVFP4 / MXFP8 专家） | `m5e convert models/thinkingmachines__Inkling-2-Mini models/inkling-2-mini-m5w` |
| Inkling DSpark 草稿 | `unsloth/Inkling-2-Mini-GGUF` 的 `dspark-Inkling-2-Mini-Q8_0.gguf` | 不转换，`--dspark` 直接读 GGUF |

Inkling 的稠密矩阵转换时重量化为 Q8_0，专家保留原生字节（docs/inkling.md）。

## 使用

```
m5e run -m models/qwen3.8-27b-m5w -p "写一个快速排序" [--no-think] [--temp 0] [-n 512] [--spec 2] [--prompt-cache FILE]
m5e run -m models/inkling-2-mini-m5w -p "Explain RAID 5" [--effort low] [--temp 0] [--prompt-cache FILE]
m5e run -m models/inkling-2-mini-m5w -p "..." --temp 0 --dspark models/unsloth__Inkling-2-Mini-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf [--spec 2]
m5e bench -m <m5w 目录> -p 512 -n 128
m5e serve --models inkling=models/inkling-2-mini-m5w,qwen=models/qwen3.8-27b-m5w --port 8080
m5e info <gguf | safetensors | 目录>
```

- `run`：按模型的对话模板包装提示（`--raw` 跳过）。Qwen 有 MTP 头时默认 `--spec 2` 推测解码；`--prompt-cache` 保存或复用提示的模型状态：完全命中时首 token 约 0.05–0.1 s；命中后还剩新 token 时，Inkling 在 4 个新 token 时约 0.13–0.18 s，Qwen 剩 ≤ 8 个时约 0.15 s，更多时要先预填充剩余部分（Qwen 几十个 token 约 0.36 s，见 T4.5）。
- `serve`：OpenAI 兼容 `POST /v1/chat/completions`（流式 SSE、`reasoning_content` 单独字段、工具调用），`GET /v1/models`，`GET /health`；一次驻留一个模型，请求的 `model` 不同就切换（约 0.4–0.5 s）。见 [docs/server.md](./docs/server.md)。

## 性能（本机实测，`bench/regression.md`）

| 指标 | m5e | llama.cpp | MLX | 相对最快现有实现 |
|---|---|---|---|---|
| Qwen 4-bit 解码 tg128 | 17.5 tok/s（257 GB/s，提交开销 0.19%） | 16.1（Q4_K_M） | 18.4 | 0.95 |
| Qwen 4-bit 推测解码，代码提示（MTP k = 2） | 30.4 tok/s | | | 1.66 |
| Qwen 4-bit 预填充 pp512 / pp2048 | 402 / 363 tok/s | 309 / 307 | 392 / 411 | 1.03 / 0.88 |
| Qwen IQ3_S 解码 tg128 | 15.7 tok/s | 18.2 | | 0.87 |
| Inkling 解码 tg128 | 49.0 tok/s（提交开销 1.6%） | 35.3（IQ4_NL） | 不支持 | 1.39 |
| Inkling DSpark 推测解码，代码提示（草稿长度 2） | 55.4 tok/s | | 不支持 | 1.57 |
| Inkling 预填充 pp512 / pp2048 | 319 / 300 tok/s | 435 / 373 | 不支持 | 0.73 / 0.81 |

`python bench/regression.py [--llama]` 重跑 m5e 的全部基准（llama.cpp 只在加 `--llama` 时重跑，否则取 T0.9 的数；MLX 不重跑），写入 `bench/regression.md` 与 `.json`，与上次结果比较：吞吐下降超过 5% 或提交开销升高超过 1 个百分点时退出码为 1。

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
- Inkling DSpark：`check_dspark.py`（推测输出与逐 token 贪心逐字相同）。
- Inkling：`check_inkling_layers.py`（对照 transformers 层类）、`check_inkling.py`（对照 llama.cpp）、`check_inkling_m5w.py`、`check_inkling_formats.py`、`build/inkling_moe_test`、`build/inkling_attn_test`、`build/inkling_gpu_test`、`check_prompt_cache.py inkling`。
- 分词与对话模板（含工具）：`check_tokenizer.py qwen|inkling`（对照 transformers）。
- 服务：`check_server.py`。

## 未达成的目标

TASKS.md 里标 [!] 的条目及原因：

- T2.8 Qwen 逐 token 解码 17.4–17.8 tok/s，未到 18.4（MLX 最好成绩）。
- T2.9 3.5 bpw 档 15.7–16.3 tok/s（T2.9 记 15.9–16.3，回归基准 15.7），未到 23。
- T4.1 `matmul2d` GEMM 吞吐为峰值的 55–58%，未到 80%。
- T4.3 DeltaNet 分块并行预填充未实现。
- T4.4 Qwen pp2048 362 tok/s，未到 520。
- T4.6 推测解码复核：矩阵单元批量验证未落地；MTP k = 2 仍最快（代码 30.4 tok/s），DFlash 未实现。
- T4.5 Qwen 提示缓存只在剩余 ≤ 8 个 token 时首 token ≤ 200 ms。
- T5.5 Inkling 与 llama.cpp 贪心前 256 token 在路由近似并列处分叉。
- T6.5 Inkling 解码 48–50 tok/s，未到 65；每次层访问 10 次调度，未到 ≤ 4。
- T6.6 Inkling 预填充 300 tok/s（simdgroup 矩阵乘），未到 2000，未用 `matmul2d`。
- T6.7 Inkling DSpark 推测解码代码提示 55.4 tok/s（逐 token 49.9–51.3），未到 90；验证多个 token 时用到的专家数成倍增加，接近读权重下限。

## 目录

- `src/`：引擎（`qwen_gpu`、`inkling_gpu`、`gpu.mm` 运行时、`convert`、`server`、分词与模板、CPU 参考 `qwen_ref`、`inkling_ref`）；`src/kernels/*.metal`：GPU 内核。
- `bench/`：基准工具与结果文档（`baseline.md`、`decode.md`、`mtp.md`、`prefill.md`、`regression.md`）。
- `tests/`：单测与对照脚本。`docs/`：Inkling 实现说明、服务说明。
