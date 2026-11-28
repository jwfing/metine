# agents.md

## 项目

`metine`：以本机 Apple M5 Pro（16 核 GPU，48 GB）为主的推理引擎，其他有 Metal 4 的 Apple 芯片也能运行（PRD 5.6）。支持 Qwen3.8-27B 与 Inkling 2 Mini。GPU 为主，CPU 做分词、采样、调度。

需求见 [PRD.md](./PRD.md)，执行清单见 [TASKS.md](./TASKS.md)。

## 技术栈

- C++20 与 Objective-C++（Metal 接口），内核用 MSL（`-std=metal4.0` 起）。
- CMake 构建；着色器构建时用 `xcrun metal` 编译成 metallib。
- Objective-C++ 文件用 `-fobjc-arc`；头文件只暴露 C++ 类型（Metal 对象以 `void *` 持有）。
- GPU 运行时（`src/gpu.mm`）：Metal 4 命令队列、驻留集、参数表按 GPU 地址绑定；缓冲区须在 `begin()` 之前分配。
- Inkling：`metine convert <inkling_dir> <out_dir>` 把原生权重转成 mtw（稠密 Q8_0，专家原生 NVFP4/MXFP8）；`InklingRef`（`src/inkling_ref.cpp`，CPU 参考）读原生、GGUF 或 mtw。`InklingGpu`（`src/inkling_gpu.cpp`）读 mtw 在 GPU 上解码，内核在 `src/kernels/inkling*.metal`、`moe.metal`。DSpark 推测解码：`DsparkGpu`（`src/dspark_gpu.cpp`，内核 `dspark.metal`）直接读 DSPARK Q8_0 GGUF 草稿，与 `InklingGpu` 共用 `Gpu`、嵌入与 unembed，只做贪心。
- 多芯片（docs/chips.md）：`Gpu::device` 是设备档案（`src/gpu.mm`）；加载时检查内存预算；Inkling 预填充参数在 `InkTune`，`metine tune`（`src/tune.cpp`）写模型目录下的调参文件；`matmul2d` 内核建不了管线时回退。测试用环境变量 `METINE_WORKING_SET_GB`、`METINE_NO_TENSOR=1`、`METINE_INK_TUNE`。
- 服务：`metine serve`（`src/server.cpp`），OpenAI 兼容 `/v1/chat/completions`，单模型驻留，按请求的 `model` 切换。请求解析阶段 `METINE_FAIL` 抛 `MetineError`（`metine_throw`），回 400；生成与 GPU 错误仍直接退出。
- 推理后端：`QwenGpu`（`src/qwen_gpu.cpp`，读 `metine convert` 生成的 mtw 目录；源可以是 MLX 4-bit 目录，也可以是 GGUF 加 HF 配置目录）；`QwenRef`（`src/qwen_ref.cpp`，CPU 浮点参考，只用于对照测试）。内核在 `src/kernels/*.metal`，编译成 `build/metine.metallib`。
- 除系统框架（Metal、Foundation、Accelerate）外无第三方运行时依赖。
- 参考与基线：Qwen 主路径（MLX 4-bit 权重）对照 `.venv` 中的 mlx-lm；GGUF 路径对照项目内构建的 llama.cpp（`third_party/`，不进 commit），`tests/llama_dump.cpp` 在 llama.cpp 已构建时才编译。
- Inkling 原生权重对照 transformers：Python 3.12 与依赖装在 `.venv/`，用 `uv` 安装，设 `UV_PYTHON_INSTALL_DIR=third_party/uv-python`、`UV_CACHE_DIR=.tmp/uv-cache`。

## 约定

- 单文件 ≤ 1000 行；注释 ≤ 1 行，非必要不写；无 dead code。
- 错误直接暴露：失败时打印原因并退出，不吞错。
- 模型、第三方源码、venv、临时文件放 `models/`、`third_party/`、`.venv/`、`.tmp/`，不进 commit。
- 只在项目目录内读写。
- 源码在 `src/`，基准工具在 `bench/`，测试脚本在 `tests/`（用 `.venv/bin/python` 运行，对照参考实现）。
- 运行日志写 stderr，前缀 `[metine]`；致命错误用 `METINE_FAIL` 打印原因并退出。
- 每条任务：实现 → review → 勾选 TASKS.md → commit → push。
