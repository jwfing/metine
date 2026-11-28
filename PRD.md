# PRD：以 M5 Pro 为主的 Metal 推理引擎 `metine`

- 日期：2026-11-24
- 状态：草案 v3（v1 为纯 CPU 方案，已废弃；v2 以 GPU 为主；v3（2026-11-27）加多芯片支持，见 5.6、6.2）
- 名字：metine 取自 Metal + inference + engine；2026-11-27 前叫 m5e（M5 engine），文档与提交记录里的旧名指同一个引擎。权重格式原叫 m5w，2026-11-27 改名 mtw（metine weights），已转换的模型把 `model.m5w` 改名为 `model.mtw` 即可，不用重转（加载只认文件名）。
- 配套文档：[TASKS.md](./TASKS.md)、[agents.md](./agents.md)

## 1. 目标

在一台 Mac mini（Apple M5 Pro，48 GB，16 核 GPU）上，把下面两个模型跑到这台机器能达到的最快速度，并且把 GPU 用满：

| 模型 | 类型 | 参数量 | 结构要点 |
|---|---|---|---|
| Qwen3.8-27B | 稠密混合模型 | 27B | 64 层，16 ×（3 层 Gated DeltaNet + 1 层 Gated Attention），hidden 5120 |
| Inkling 2 Mini | 循环式 MoE | 26.4B（每 token 激活 5.4B） | 24 层物理权重，中间 12 层循环 3 遍，128 专家选 8，hidden 2304 |

“最快”按三项指标衡量，优先级从高到低：

1. 解码速度（tok/s，单请求）
2. 预填充速度（tok/s）
3. 首 token 延迟

“把 GPU 用满”的定义：

- 解码阶段，GPU 读权重的速率达到本机实测 GPU 峰值带宽的 90% 以上。
- 预填充阶段，矩阵乘吞吐达到本机实测 `matmul2d` 峰值的 80% 以上。
- 解码循环中 GPU 不因等待 CPU 而空闲（每 token 的提交与同步开销 < 3%）。

不做通用引擎。只支持这两个模型；内核、线程组大小、权重布局按本机实测调。v3 起其他 Apple 芯片也能运行：按设备能力与实测选择预填充路径和参数（5.6），速度只在本机验收。

## 2. 不做的事

- 不支持其他操作系统，不支持没有 Metal 4 的 GPU。
- 不为其他芯片写专用内核：其他芯片复用现有内核，只按能力与实测选路径和参数（5.6）。
- 不用 ANE。
- 不支持这两个模型以外的结构。
- v1 不做视觉输入，只做文本。
- 不做多请求并发批处理。
- 不做训练、微调、量化算法研究。

## 3. 本机硬件事实

以下由本机 `sysctl`、`system_profiler`、Metal API 读出或实测。

| 项目 | 数值 |
|---|---|
| 芯片 | Apple M5 Pro：CPU 15 核（5 + 10），GPU 16 核 |
| 内存 | 48 GB 统一内存，Apple 标称带宽 307 GB/s |
| GPU | Metal 4，Apple10 家族；每个 GPU 核内有一个神经加速器（矩阵乘加单元） |
| GPU 推荐工作集上限 | 40.2 GB |
| 单个 Metal 缓冲区上限 | 30.15 GB |
| 系统 | macOS 27.2.1，SDK 27.2 |
| 工具链 | Xcode 27.2、Metal 工具链 32023.922（离线 `metal` 编译器）、Apple clang 21、cmake |
| CPU 侧带宽（实测） | 约 240 GB/s，4 到 6 线程饱和 |
| CPU 指令集 | NEON、I8MM、SME2（512 位） |

`matmul2d` 峰值吞吐与 GPU 只读带宽已实测（见下）。

### 3.1 性能上限估算

解码时每个 token 要把参与计算的权重读一遍，上限 ≈ 带宽 ÷ 读取量。GPU 只读带宽实测峰值约 300 GB/s（[bench/hw.md](./bench/hw.md)，标称 307 GB/s），下表按 300 GB/s 算。

| 模型与量化 | 每 token 读取量 | 解码上限 |
|---|---|---|
| Qwen3.8-27B，MLX 4-bit（affine，组 64） | 14.42 GB | 约 20.8 tok/s |
| Qwen3.8-27B，GGUF Q4_K_M | 15.82 GB | 约 19.0 tok/s |
| Qwen3.8-27B，3.5 bpw（IQ3_S） | 11.35 GB | 约 26 tok/s |
| Inkling 2 Mini，4 bit 专家 | 约 3 GB | 约 100 tok/s |

预填充受算力限制。本机 `matmul2d` 实测（[bench/gemm.md](./bench/gemm.md)）：fp16 约 26 TFLOP/s，int8×int8 约 48 TOPS，int8×int4 约 41 TOPS。Qwen 每 token 约 54 GFLOP，只算矩阵乘的上限：fp16 约 480 tok/s，int8×int4 约 760 tok/s。Inkling 每 token 约 10.8 GFLOP（5.4B 激活），专家矩阵 M=128 时（gate/up 与 down 按 2:1 加权）fp16 约 18.9 TFLOP/s、int8×int4 约 28.6 TOPS，上限约 1750 tok/s 与 2650 tok/s。

## 4. 调研结论

### 4.1 现有实现在这台机型上的成绩

M5 Pro 48 GB，4-bit，GPU。

| 模型 | 实现 | 解码 tok/s | 预填充 tok/s | 来源 |
|---|---|---|---|---|
| Qwen3.8-27B | MLX | 16.3 | 465（4K） | llmcheck |
| Qwen3.8-27B | LM Studio | 16.8 | 118（4K） | llmcheck |
| Qwen3.8-27B | llama.cpp | 16.5 | — | llmcheck |
| Qwen3.6-27B（上一代，同规模） | BaseRT | 18.1 | 497 | BaseRT 论文 |
| Qwen3.6-27B | MLX | 18.4 | 486 | BaseRT 论文 |
| Qwen3.6-27B | llama.cpp | 15.4 | 385 | BaseRT 论文 |
| Qwen3.6-35B-A3B（MoE，3B 激活） | BaseRT | 110.7 | 2788 | BaseRT 论文 |
| Qwen3.6-35B-A3B | llama.cpp | 63.1 | 1698 | BaseRT 论文 |
| Gemma-4-26B-A4B（MoE，4B 激活） | BaseRT | 85.0 | 3427 | BaseRT 论文 |
| Inkling 2 Mini | llama.cpp | 约 10（硬件不明，Reddit 转述） | — | HN 讨论 |

读这张表得到三个判断：

- **Qwen 的逐 token 解码已经贴近带宽上限**（16.3 到 18.4；Q4_K_M 上限约 19.0，MLX 4-bit 上限约 20.8）。换个更好的内核最多再挤出 10%。要明显更快只能靠推测解码或更低的 bpw。
- **MoE 的解码差距很大**（同一模型 llama.cpp 63、BaseRT 111）。MoE 每 token 读得少，瓶颈在调度和提交开销，这正是专用引擎能赢的地方。Inkling 每 token 有 48 次层访问，这个问题更突出。
- **没有找到 Inkling 2 Mini 在 M5 Pro 上的可靠成绩**，基线要自己测。

### 4.2 M5 GPU 的神经加速器怎么用

| 发现 | 来源 |
|---|---|
| 入口是 Metal 着色语言里的张量接口：`#include <metal_tensor>`，`matmul2d<descriptor, execution_simdgroups<N>>`，结果写入“协作张量”（分布在各线程寄存器里）。旧的 `simdgroup_matrix` 路径不走加速器 | WWDC26 session 330、BaseRT 论文 |
| 元素类型：fp16、bf16、int8、4-bit 整数（macOS 26 起）；fp8、fp4、2-bit 整数和 MX 尺度（macOS 27 起，需要 MSL 4.1）。fp32 作左操作数不加速 | WWDC26、kvad issue #52、Rigel 论文 |
| M5 Pro 实测吞吐：fp16/bf16 约 21 到 30 TFLOP/s，Q8_0 约 16 到 19，普通 ALU 路径约 7.5 | kvad issue #52（20 核 GPU）、LakshyaV、tessl |
| 加速器只对算力受限的矩阵乘有用，对带宽受限的解码没有帮助 | BaseRT 论文、kvad |
| 已知的坑：内层步长要 128 字节对齐；不规则的小块会被拒绝或只有 1.4 到 1.9 倍；SDK 头文件里的部分示例在 macOS 27 上编译不过 | Rigel、kvad |
| 着色器可以在运行时从源码编译，只装命令行工具就行；MSL 4.1 的类型是否也行，没有资料 | LakshyaV |
| 注意力走矩阵单元是否划算有分歧：Rigel 在 M4 Max 上测出更慢，BaseRT 在 M5 上采用了 | Rigel、BaseRT |

本机是 macOS 27.2，所以 fp4 加 MX 尺度的张量类型理论上可用。**Inkling 的官方权重正是原生 NVFP4**，有可能不经重量化直接喂给加速器。这一点要在 M0 验证。

### 4.3 别人的工程做法

| 做法 | 来源 |
|---|---|
| 解码与预填充用两套内核：解码用 SIMD 的 GEMV，预填充用矩阵单元的 GEMM，读同一份权重布局 | BaseRT |
| 4-bit GEMV：每 32 个权重一个 fp16 尺度，一个 SIMD 组算两行输出，32 个线程沿 K 方向分条，寄存器内解包，`simd_sum` 汇总 | LakshyaV |
| MoE：一个内核算完所有被选中专家的投影；gate 和 up 投影融合，SiLU 在累加器上做，省一次回写 | BaseRT |
| 一次前向一个命令缓冲、一个编码器；解码循环零分配 | LakshyaV、BaseRT |
| Metal 4 命令模型：`MTL4CommandBuffer`、参数表、驻留集；融合后每 token 调度数从 273 降到 225；提交加等待的下限约 0.25 ms | tessl |
| 预填充用在线 softmax 的 flash attention | BaseRT |
| 推测解码：llama.cpp 上 MTP 给 Qwen 3.6-35B-A3B 带来 1.13 到 1.31 倍；小模型配独立草稿模型反而变慢（0.36 到 0.83 倍） | llmcheck、LakshyaV |

BaseRT 的引擎是闭源二进制，只能当基线，不能当参考代码。tessl 是开源的（MIT / Apache-2.0），可以参考它的 Metal 4 内核写法。

### 4.4 模型结构摘要

**Qwen3.8-27B**（GGUF 架构名 `qwen35`，mlx-lm 模型名 `qwen3_5`，Apache-2.0）

- hidden 5120，64 层，FFN 中间维 17408（SiLU 门控），词表 248320，输入输出嵌入不共享。
- 全注意力层在第 3、7、…、63 层：24 个 Q 头、4 个 KV 头、head_dim 256，带输出门，RoPE 只作用于 25% 的维度。
- 其余 48 层是 Gated DeltaNet：16 个 key 头、48 个 value 头、头维 128，卷积核 4。这 48 层没有随上下文增长的 KV 缓存，只有固定大小的递归状态。
- 带 1 层 MTP 头，与主模型共享嵌入；社区另有 DFlash 草稿模型。

**Inkling 2 Mini**（GGUF 架构名 `inkling2_loop`，Apache-2.0，另有使用政策）

- hidden 2304，24 层物理权重；第 0–5 层跑 1 遍，第 6–17 层跑 3 遍，第 18–23 层跑 1 遍，共 48 次层访问，每次访问有各自的 KV 缓存和卷积缓存。
- 第 2、3 遍读取上一遍的输出，通过秩 64 的门混入 Q、K、V 和 MoE 输入。
- 注意力：24 个 Q 头、8 个 KV 头、head_dim 128。第 5、11、17、23 层是全注意力，其余是 1024 窗口的滑动注意力。用学习的相对位置偏置和 sink。
- MoE：每层 128 个专家选 8 个，无共享专家，专家中间维 1152，sigmoid 路由。
- 官方权重：前 20 层专家是 NVFP4，后 4 层是 MXFP8。GGUF 版本都重新量化成了 IQ4_NL / Q8_0。
- 带 3 层的 DSpark 草稿模型用于推测解码。

## 5. 方案

### 5.1 总体架构

```
CLI / HTTP 服务（OpenAI 兼容）
        │
   会话层（CPU）：分词、对话模板、采样、提示缓存、推测解码调度
        │
   模型层：qwen35、inkling2_loop 各自手写的调度序列，加载时预编码
        │
   内核层（GPU，MSL）：解码 GEMV、预填充 GEMM（matmul2d）、注意力、DeltaNet、MoE
        │
   运行时：Metal 4 命令提交、驻留集、零拷贝权重缓冲、管线缓存
```

- 语言：C++20 加 Objective-C++（Metal 接口），内核用 MSL。
- 着色器在构建时用 `xcrun metal` 离线编译成 metallib，运行时直接加载，不做运行时编译。
- 权重文件按页对齐，mmap 后用零拷贝方式包成 Metal 缓冲区；超过 30 GB 的张量集合拆成多个缓冲区。
- CPU 只做 GPU 不擅长的事：分词、采样、调度。CPU 的 SME2 不进主路径。

### 5.2 解码

1. **贴着带宽跑的 GEMV 内核**。自有权重格式，按内核需要排好 4-bit 权重和尺度；线程组大小和每行线程数按本机实测调。目标是 GPU 实测峰值带宽的 90% 以上。
2. **推测解码**，这是 Qwen 超过带宽上限的主要手段。MTP 头只有 1 层，起草成本约为主模型的 1/64。验证 k 个草稿 token 只读一遍权重，多出来的计算走神经加速器，按公开吞吐估算每多验证一个 token 只多花约 2 到 3 毫秒，而读一遍权重要约 48 毫秒（14.42 GB ÷ 300 GB/s）。所以加速比约等于每步平均接受的 token 数。
3. **每 token 一个命令缓冲，或多个 token 一个**。贪心解码时把 argmax 放到 GPU 上，连续多步不回读 CPU；采样模式下只回读 top-k 的 logits。
4. **MoE 路由不回读 CPU**。路由内核把选中的专家编号写进缓冲区，后续内核直接按编号取权重，一个内核算完 8 个专家并融合 gate/up。
5. **调度融合**。Inkling 每 token 有 48 次层访问，按现有实现的水平会有几百次调度。把归一化、残差、门控并进相邻的矩阵内核，目标是每次层访问不超过 4 次调度。
6. **速度优先预设**。Qwen 提供 3.5 bpw 档，上限约 25 tok/s。
7. **Inkling 原生 NVFP4**。如果 fp4 张量类型在本机可用，直接用官方权重，免去重量化；否则把 FP4 的 16 个取值映射成整数走自己的内核；再不行退回 GGUF。

### 5.3 预填充

1. `matmul2d` 做全部大矩阵乘，量化权重在内核里解成加速器接受的类型（4-bit 整数或 int8 直接送，或解成 fp16，按实测选）。
2. 块大小按对齐约束固定，避免不规则小块。
3. 全注意力层用分块在线 softmax；走矩阵单元还是 SIMD 路径按实测选。
4. DeltaNet 层用分块并行形式。
5. MoE 预填充：按专家把 token 分组后做 GEMM。
6. 提示缓存和状态快照。Qwen 的 DeltaNet 状态大小固定，快照便宜。

### 5.4 CPU 的角色

- 主路径上：分词、采样、命令编码（加载时预编码，运行时只改参数）。
- 决定（T0.6 实测，[bench/hw.md](./bench/hw.md)）：CPU 不参与起草，也不做 LM head 或 top-k。GPU 与 CPU 同时读内存时总带宽封顶约 290 GB/s，CPU 每读 1 GB/s，GPU 就少约 1 GB/s；起草与 LM head 都要读权重，放到 CPU 上只会拖慢 GPU。CPU 只做不读权重的工作（分词、采样、命令编码）。

### 5.5 正确性

Qwen 主路径以 mlx-lm（同一份 MLX 4-bit 权重）为对照，GGUF 路径以 llama.cpp（同一份 GGUF）为对照，逐层比对激活和最终 logits；Inkling 原生权重路径以 transformers 参考实现为对照。每个内核有 CPU 标量参考实现和随机输入对拍。推测解码要求贪心输出与非推测结果逐 token 一致。

### 5.6 多芯片（v3）

目标：M4、M4 Pro、M5、M5 Pro 及以后有 Metal 4 的芯片都能正确运行，并按芯片选路径与参数；本机速度不退化。下表来自公开资料，未在本机核对；M6 没有可靠资料。

| | M4 | M4 Pro | M5 | M5 Pro（本机） |
|---|---|---|---|---|
| GPU 家族 | Apple9 | Apple9 | Apple10 | Apple10 |
| GPU 神经加速器 | 无 | 无 | 有 | 有 |
| 标称带宽 | 120 GB/s | 273 GB/s | 153 GB/s | 307 GB/s |
| 内存 | 16–32 GB | 24–64 GB | 16–32 GB | 24–64 GB |

- `matmul2d` 在没有神经加速器的 Metal 4 GPU 上也能运行（Rigel 在 M4 Max 上测过），只是不走加速器；所以现有内核都能用，差别在速度。
- 与芯片有关的选择：预填充里 GEMV 与矩阵乘的切换阈值（Inkling 稠密 16、专家 48 个 token）、稠密投影用 `matmul2d` 还是 simdgroup 矩阵、预填充块长（Inkling 2048）。解码只受带宽限制，内核不变。
- 回退：`matmul2d` 内核在某台机器上建不了管线时，自动改走不用张量运算的内核（慢得多，见 TASKS A22）。
- 设备档案：启动时读 GPU 家族、是否有神经加速器、GPU 核数、内存与推荐工作集上限，写进日志。
- 内存预算：加载前估算权重、KV 缓存与预填充缓冲，超过推荐工作集上限就报错退出；内存不够时先降预填充块长。Inkling 现在约 21.2 GB（上下文 32768），24 GB 机器放不下。
- 参数来源：默认值各芯片相同（本机实测值，理由见 TASKS A22）；`metine tune` 在当前机器上实测各候选并写调参文件，加载时读取，覆盖默认值。这样没测过的芯片（如 M6）也按实测选。
- 测试：手头只有本机。用环境变量强制回退、改推荐工作集上限、覆盖调参，在本机验证正确性；其他芯片的速度只能靠真机数据。

## 6. 验收指标

目标值由第 3、4 节的上限和公开成绩推出，不是承诺。

本机基线（T0.9 实测，[bench/baseline.md](./bench/baseline.md)）：

| 指标 | Qwen3.8-27B | Inkling 2 Mini |
|---|---|---|
| 逐 token 解码（4-bit 档） | 18.4 tok/s（MLX）；llama.cpp 16.1 | 35.3 tok/s（llama.cpp） |
| 逐 token 解码（3.5 bpw 档） | 18.2 tok/s（llama.cpp IQ3_S） | 不适用 |
| 预填充 pp2048 | 411 tok/s（MLX）；llama.cpp 307 | 373 tok/s（llama.cpp） |

上表 MLX 数值取两次会话所有试验的最大值。“相对本机最快的现有实现”按上表计算：Qwen 逐 token 解码 ≥ 18.4 tok/s，推测解码 ≥ 25.8 tok/s（1.4 倍）；Inkling 解码 ≥ 46 tok/s（1.3 倍）。BaseRT 未能在本机运行（见 baseline.md），不计入。

Qwen 4-bit 档用 MLX 4-bit 权重（每 token 14.42 GB）。GGUF Q4_K_M 每 token 15.82 GB，按 90% 带宽只有约 17.1 tok/s，低于 MLX 基线，不作为 4-bit 主路径。

| 指标 | Qwen3.8-27B | Inkling 2 Mini |
|---|---|---|
| 解码，逐 token，4-bit | ≥ 18.4 tok/s | ≥ 65 tok/s |
| 解码，开启推测解码，代码类文本 | ≥ 25.8 tok/s | ≥ 90 tok/s |
| 解码，速度优先预设（3.5 bpw，不含推测） | ≥ 23 tok/s | 不适用 |
| 预填充（2K 到 4K 提示） | ≥ 520 tok/s | ≥ 2000 tok/s |
| 相对本机最快的现有实现（MLX、llama.cpp 中最好的，见上表） | 逐 token 解码不低于它；推测解码 ≥ 1.4 倍 | 解码 ≥ 1.3 倍 |
| GPU 带宽利用率（解码） | ≥ 实测峰值的 90% | 不适用（非带宽受限） |
| 矩阵乘吞吐（预填充） | ≥ 实测 `matmul2d` 峰值的 80% | 同左 |
| 每 token 提交与同步开销 | < 3% | < 10% |
| 加载到可用（热缓存） | ≤ 3 秒 | ≤ 3 秒 |
| 贪心输出与参考实现一致 | 前 256 个 token | 前 256 个 token |
| GPU 内存占用 | ≤ 24 GB | ≤ 24 GB |
| 首 token 延迟（提示缓存命中） | ≤ 200 ms | ≤ 200 ms |

预填充目标经 T0.3 实测确认：两者都高于 fp16 路径上限，须走 int8 激活路径才能达到。

### 6.1 修订目标（M0–M7 实测后下调，用户批准）

上表是开工前的估算。M0–M7 实测后，下列指标按实测上限或实测值下调；验收以本节为准，未列出的指标不变。依据见各条的 TASKS.md 记录与 bench/、docs/ 中的实测。重新设计另列为 M8（TASKS.md）。按用户决定，M8 作为探索项结束，不计入验收；各条原定的速度目标、未达到的事实与实测记在条目下。

| 指标 | 原目标 | 修订目标 | 依据 |
|---|---|---|---|
| Qwen 逐 token 解码，4-bit | ≥ 18.4 tok/s | ≥ 17.4 tok/s（MLX 最好成绩 18.36 的 0.95 倍） | GEMV 在依赖链中的耗时与 MLX 相同，余下约 1.8 ms/token 在依赖调度与 DeltaNet 状态读写（bench/decode.md）；实测 17.44–17.83（regression.md 各次与 bench/decode.md） |
| Qwen 相对最快现有实现（逐 token） | 不低于 MLX | ≥ 17.4 tok/s（约 0.95 倍） | 同上 |
| Qwen 速度优先预设（3.5 bpw） | ≥ 23 tok/s | ≥ 15.3 tok/s | 去掉全部屏障的上限 18.3；峰值带宽且零开销才约 23.5（bench/decode.md T2.9）；实测 15.40–16.3（regression.md 各次 15.40–15.85，bench/decode.md 15.9–16.3） |
| Qwen 预填充（2K 到 4K） | ≥ 520 tok/s | ≥ 315 tok/s | `matmul2d` GEMM 实测为峰值 56–58%，DeltaNet 分块并行实测慢于顺序递归（bench/prefill.md）；实测 pp2048 342.9–362.5（regression.md 各次）、pp4096 318.1–321.3 |
| Qwen GPU 带宽利用率（解码） | ≥ 90% | ≥ 84% | 实测 84.4–85.0%（256.1–257.9 GB/s，峰值 303.3） |
| Qwen 矩阵乘吞吐（预填充） | ≥ `matmul2d` 峰值 80% | ≥ 55% | 实测 56–58%（T4.1） |
| Qwen 首 token（提示缓存命中） | ≤ 200 ms | 剩余 ≤ 8 个 token 时 ≤ 200 ms；剩余 9–32 个 token 时 ≤ 400 ms | 剩余部分要先预填充；剩余 31 个 token 实测 356–366 ms（T4.5，`tests/check_prompt_cache.py` 判定） |
| Inkling 逐 token 解码 | ≥ 65 tok/s | ≥ 49 tok/s | 去掉层访问内全部屏障的上限 66.1；实测 49.2–50.4（docs/inkling.md T6.5） |
| Inkling 推测解码，代码类文本 | ≥ 90 tok/s | ≥ 55 tok/s | 验证 3 个 token 用到约 22 个专家，接近读权重下限；峰值带宽下估算上限约 74；实测 55.35–55.5（T6.7） |
| Inkling 预填充（2K 到 4K） | ≥ 2000 tok/s | ≥ 285 tok/s | 原生 NVFP4 的 E4M3 块尺度不能直接喂 `matmul2d`（T0.2），专家用 simdgroup_matrix；实测 pp2048 300、pp4096 288–289 |
| Inkling 矩阵乘吞吐（预填充） | ≥ `matmul2d` 峰值 80% | 不适用（专家与稠密投影用 simdgroup_matrix） | 同上 |
| Inkling 贪心输出与参考一致 | 前 256 个 token | 对照 `InklingRef`（同一 mtw）续写 256 个位置，逐位置 top-1 一致；不一致只允许在近似并列处（参考中这两个 token 的 logit 差 < 0.1，`inkling_gpu_test` 判定） | 与 llama.cpp 的分歧来自不同量化与路由近似并列（T5.5）；实测 282 个位置 280 个一致，2 个分歧处差 0.083、0.0094 |

### 6.2 多芯片（M9，v3）

| 指标 | 目标 |
|---|---|
| 本机速度 | 不低于 v2 最近一次实测（README 与 bench/regression.md），按同一回归脚本判定 |
| 正确性 | 强制回退（`METINE_NO_TENSOR=1`）与 `metine tune` 的各候选参数下，现有正确性测试全部通过 |
| 内存检查 | 放不下时加载前报错，给出估算与上限；能放下时不误报 |
| 其他芯片速度 | 不设目标（没有真机）；有用户数据后再定 |

## 7. 风险与未决问题

| 风险 | 影响 | 应对 |
|---|---|---|
| MSL 4.1 的张量类型（fp4、int4）在本机能否编译并正确运行未验证 | Inkling 原生权重路径、4-bit 直送加速器 | M0 先验证；不行就退到 fp16 / int8 路径 |
| fp16 路径上限（Qwen 约 480 tok/s）低于预填充目标 | 预填充目标须 int8 激活路径才能达到 | T4.1 实现 int8 激活 × 4-bit 权重的分块尺度方案；达不到则按实测下调目标 |
| Qwen 逐 token 解码的提升空间只有约 10% | “最快”主要靠推测解码兑现 | 推测解码提前到 Qwen 解码之后立刻做 |
| MTP 头的接受率未知，量化后可能下降 | 推测解码的实际收益 | 先测接受率；DFlash 草稿模型作备选 |
| DeltaNet 层在推测被拒绝时要回滚递归状态 | 推测解码的实现复杂度 | 验证前保存状态副本，状态大小固定，成本可控 |
| NVFP4 / MXFP8 在检查点里的具体布局未确认 | Inkling 原生权重路径 | 读 safetensors 头和 transformers 源码；退路是 GGUF |
| Inkling 的若干结构细节未确认：归一化位置、短卷积所在层、循环门是否各遍共享 | Inkling 正确性 | 以 transformers `inkling2_loop` 源码为准 |
| 张量接口的已知问题（对齐、切片行为的说法互相矛盾） | 内核开发返工 | M0 用最小样例逐条验证 |
| 推荐工作集上限 40.2 GB，两个模型合计约 34 GB 加缓存 | 不能两个模型同时常驻 | 默认只驻留一个，切换时换驻留集 |
| Qwen 的分词器类型、对话模板正文未取到 | 会话层 | 从 MLX 权重目录的 tokenizer.json 与 chat_template.jinja 读 |
| 其他芯片没有真机，只能在本机模拟它们的选择 | 其他芯片上的速度与参数是否最优未知；个别 `matmul2d` 类型组合（如 int8×int4）在 Apple9 上能否建管线未验证 | 建管线失败直接报错；`metine tune` 在目标机器上实测；收集用户的 `metine tune` 结果 |
| M6 规格未知 | 默认值可能不合适 | 按能力（GPU 家族 ≥ Apple10）而非型号选默认值，再由 `metine tune` 修正 |

## 8. 参考来源

- 模型：[Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)、[unsloth GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF)、[ggml-org GGUF](https://huggingface.co/ggml-org/Qwen3.8-27B-GGUF)、[ISTA-DASLab GSQ-RCO](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF)
- 模型：[thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)、[HF 博客](https://huggingface.co/blog/inkling2mini)、[官方发布](https://thinkingmachines.ai/news/inkling-2-mini/)、[transformers 文档](https://huggingface.co/docs/transformers/v5.24.0/en/model_doc/inkling2_loop)、[ggml-org GGUF](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF)、[unsloth GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)
- Metal 与神经加速器：[WWDC26 session 330](https://developer.apple.com/videos/play/wwdc2026/330/)、[WWDC25 session 262](https://developer.apple.com/videos/play/wwdc2025/262/)、[BaseRT 论文（M5）](https://arxiv.org/html/2607.19438v1)、[BaseRT 论文（前作）](https://arxiv.org/abs/2607.00501)、[basecompute/baseRT](https://github.com/basecompute/baseRT)、[Rigel 论文](https://arxiv.org/pdf/2606.12765)、[kvad issue #52](https://github.com/bisand/kvad/issues/52)、[tessl](https://github.com/bharathvbcr/tessl)、[LakshyaV/llm-inference-engine](https://github.com/LakshyaV/llm-inference-engine)、[lithos-metal](https://github.com/lithos-ai/lithos-metal)、[herbert-rs](https://github.com/xigh/herbert-rs)
- 基准：[llmcheck](https://llmcheck.net/benchmarks)、[heyeduardo](https://heyeduardo.app/blog/apple-silicon-ai-benchmarks-2026)、[Inkling 2 Mini 的 HN 讨论](https://news.ycombinator.com/item?id=50581260)
- CPU 侧（仅作背景）：[llama.cpp issue #26547](https://github.com/ggml-org/llama.cpp/issues/26547)、[arXiv 2511.13450](https://arxiv.org/pdf/2511.13450)
