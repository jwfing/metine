# Qwen 解码性能（T2.8）

模型：`models/qwen3.8-27b-mtw`（MLX 4-bit，每 token 读 14.418 GB 权重）。贪心解码，GPU argmax，每个命令缓冲 16 到 256 步。

## 结果

`build/metine bench -m models/qwen3.8-27b-mtw -p 16 -n 128`，连续两次：

| 指标 | 值 |
|---|---|
| tg128 | 17.80、17.83 tok/s（约 56.1 ms/token） |
| 有效带宽 | 256.7–257.0 GB/s，T0.5 峰值的 84.6%–84.7% |
| 提交、编码与同步开销 | 0.19%（GPU 忙 7166.7 ms，解码墙钟 7180.6 ms） |

同一热状态下交替运行（MLX 0.32.4，mlx-lm 0.32.2，`-p 16 -g 128`）：

| 轮次 | MLX generation_tps | metine tg128 |
|---|---|---|
| 1 | 18.31 | 17.32 |
| 2 | 18.35 | 17.34 |

（这两轮在 T2.8 的优化之前测得；优化后 metine tg128 为 17.80–17.83。）

结论：提交开销达标（< 3%）；tg128 为 17.80–17.83 tok/s，未达到 18.4 的目标，比同状态的 MLX 慢约 3%。

## 本条做的优化

| 改动 | 交替 A/B 结果（ms/token） |
|---|---|
| `deltanet_fused` 每头 512 线程，状态读一次进寄存器、写一次 | 48 层合计 3.8 → 1.7–2.0 ms（单独计时） |
| 融合 RMSNorm 的 Σx² 改为在 GEMV 主循环里按编译期开关累加，不再在开头用线程组屏障先算 | 56.47 → 55.85 |
| 惩罚并进 `topk_partial`（读 logits 时按 seen 标记施加），每 token 少一次调度和屏障 | tg128 17.74–17.81 → 17.80–17.83 |
| 结果向量：`forward_top`、`greedy` 的结果写入预分配的成员向量；`run` 预留输出容量，逐 token 增量解码 | 不影响速度；生成循环不再逐 token 分配或重新解码全文 |

## 剖析：差距在哪里

剖析用 `.tmp` 里的临时副本（逐类去掉内核，结果错误但计时有效；不进提交）。

- GPU 时间就是 token 时间：解码墙钟与 GPU 忙时间相差 0.17%–0.19%，瓶颈在 GPU。
- 去掉所有 GEMV 后剩 1.68 ms/token；去掉 DeltaNet 少约 1.5 ms；注意力（短上下文）与采样内核各约 0.1 ms。
- 各类 GEMV 在依赖链中的耗时与 MLX 的 `quantized_matmul` 依赖链相同（例：down 191 µs 对 187.5 µs，lin_in 175 µs 对 175 µs）。
- 依赖调度的固定代价：同一个 GEMV 前后加屏障后每次多 10–20 µs（Metal 4 屏障与旧接口串行编码器结果相同；可见性选项无影响）。每 token 353 次调度，这部分约 3 ms。

以下尝试经交替 A/B 验证无收益，未采用：

| 尝试 | 结果 |
|---|---|
| 每个 SIMD 组 2 行或 8 行（原 4 行） | 持平或略慢 |
| 常驻网格 GEMV（128/256/512 个线程组循环取行） | 慢 5%–10% |
| 每线程组 8 个 SIMD 组 | 持平 |
| gate/up 按 4 行交错存放 | 持平 |
| DeltaNet 与输入投影 GEMV 重叠（去掉中间屏障估计上限） | 约 0.1–0.2 ms |
| DeltaNet 每头 1024 线程 | 持平 |
| 屏障不刷新缓存（`MTL4VisibilityOptionNone`） | 持平 |

## 剩余差距

约 1.8 ms/token：GEMV 之间的依赖调度空泡与 DeltaNet 状态读写（每 token 约 302 MB）。逐 token 路径上没有找到可行的进一步优化；按 PRD 第 4.1 节，明显超过 MLX 要靠推测解码（M3）把多个 token 的验证合并进同一次权重读取。

# Qwen 3.5 bpw 档解码（T2.9）

模型：`models/qwen3.8-27b-iq3s-mtw`，由 `ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF` 的 IQ3_S 文件转换（逐张量混合 10 种类型，每 token 读 11.353 GB）。

## 正确性

| 检查 | 结果 |
|---|---|
| `tests/check_gguf.py gpu-greedy 256`（GPU argmax，对照 llama.cpp 同一 GGUF） | 256/256 token 一致 |
| `tests/check_gguf.py gpu 16`（逐层与 logits） | 64 层最大相对误差 6.4e-5；logits 最大绝对差 0.0010，argmax 一致 |
| `kernel_test` 每种类型的 GEMV（norm、add）与 embed，对照 CPU 反量化 | 40 项通过，最大相对误差 ≤ 7e-7，embed 逐位一致 |

## 速度

同一热状态交替运行（`metine bench -p 16 -n 128`；`llama-bench -p 0 -n 128`）：

| 轮次 | metine tg128 | llama.cpp tg128 |
|---|---|---|
| 1 | 16.27 | 18.17 |
| 2 | 16.23 | 18.18 |

结论：16.2 tok/s，未达到 23 的目标，比 llama.cpp 慢约 11%。

## 各类型 GEMV 吞吐（`gemv_bench`，同类型全部矩阵连续调度、无屏障）

| 类型 | GB/token | GB/s |
|---|---|---|
| IQ3_S | 3.643 | 259 |
| IQ4_XS | 3.022 | 288 |
| IQ3_XXS | 2.075 | 243 |
| Q4_K | 1.582 | 275 |
| IQ2_S | 0.393 | 209 |
| Q2_K | 0.241 | 79 |
| IQ2_XS | 0.221 | 182 |
| IQ2_XXS | 0.099 | 168 |
| BF16 | 0.047 | 93 |
| IQ1_M | 0.019 | 124 |

## 本条做的优化与尝试

| 改动 | 结果 |
|---|---|
| Q2_K、Q4_K、IQ4_XS 按 uint/uint2/uint4 读权重，输入按 float4 读 | Q4_K 141 → 275 GB/s，Q2_K 35 → 79，各类型合计 61 → 46 ms |
| SwiGLU 从 down 投影的输入里拆成单独的逐元素内核（原先每个 SIMD 组重算 17408 个 exp） | 14.84 → 16.47 tok/s |
| IQ3_S、IQ3_XXS 按 ushort 读 | 持平，未达到 IQ4_XS 的水平 |
| IQ3 码表拷进线程组内存 | 持平，未采用 |
| 每个 SIMD 组 8 行（宿主网格同步调整） | 15.59 tok/s，变慢，未采用 |

## 剩余差距

- 去掉全部屏障（结果错误、只看计时）时为 18.26 tok/s，屏障与依赖空泡约 6.6 ms/token；MLX 4-bit 路径同样测得约 4.6 ms。
- 即使 GEMV 全部达到 T0.5 峰值 303 GB/s，权重读取也要 37.5 ms，加上 DeltaNet、注意力与屏障约 5 ms，上限约 23.5 tok/s；23 tok/s 需要接近峰值的内核。
- 现有逐 token 路径的 GEMV 原位吞吐约 210 GB/s（无屏障 54.8 ms/token），比单独测的 246 GB/s 低；SIMD 组只复用 4 行的输入，输入读取与反量化指令占比高。
