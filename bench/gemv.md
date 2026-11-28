# 4-bit GEMV（T2.2）

内核：`src/kernels/gemv.metal` 的 `gemv_q4`。权重为 `.mtw` 中的 MLX affine 4-bit（组 64），尺度与偏置按组交错（bf16）。每个 SIMD 组算 4 行，每个 lane 每轮读一行的 16 字节（32 个权重），点积按 `s·Σq·x + b·Σx` 计算，行末 `simd_sum`。

正确性：`build/kernel_test gemv` 用随机权重与 CPU double 参考对拍，5 种形状：16480×5120、5120×17408、53×6144（行数不是 4 的倍数）、50×5184（k 是 64 的倍数但不是 1024 的倍数，各 lane 循环次数不同）、7×320（k 小于一轮 1024）。最大相对误差 1.1e-7 到 2.3e-7。前提：k 为 64 的倍数，由 `metine convert` 检查保证。

带宽：`build/gemv_bench models/qwen3.8-27b-mtw <每线程组 SIMD 组数>`。每种矩阵在一个命令缓冲里依次调度各层的同类矩阵（避免同一矩阵留在片上缓存），用 GPU 时间戳计时，3 次取最短。字节数为 `.weight` 加 `.sb`。

| matrix | rows | k | instances | MB each | sg=1 GB/s | sg=2 GB/s | sg=4 GB/s |
|---|---|---|---|---|---|---|---|
| lin_in | 16480 | 5120 | 48 | 47.5 | 291.9 | 288.6 | 287.7 |
| gate_up | 34816 | 5120 | 64 | 100.3 | 292.8 | 292.4 | 292.6 |
| down | 5120 | 17408 | 64 | 50.1 | 293.5 | 293.2 | 291.7 |
| lin_out | 5120 | 6144 | 48 | 17.7 | 290.5 | 291.7 | 292.5 |
| attn_in | 14336 | 5120 | 16 | 41.3 | 289.3 | 291.3 | 291.7 |
| attn_out | 5120 | 6144 | 16 | 17.7 | 286.5 | 288.6 | 285.8 |
| lm_head | 248320 | 5120 | 1 | 715.2 | 290.0 | 290.4 | 290.3 |

结论：所有形状 286 到 294 GB/s，为 T0.5 峰值 303.3 GB/s 的 94% 到 97%，达到 90% 的要求。线程组大小影响在 1% 以内，取每线程组 2 个 SIMD 组（64 线程）。按 291 GB/s，读一遍 Qwen 的 14.42 GB 权重约 49.5 ms。

## FFN 融合（T2.3）

`gemv_q4_swiglu`：每个 SIMD 组读 gate 的 4 行与 up 的对应 4 行（`gate_up` 的第 r 行与第 F+r 行），在寄存器里算 `silu(g)·u` 后只写 F 个结果。GEMV 核心 `gemv_q4_acc` 改为按行号列表累加，`gemv_q4` 与 `gemv_q4_swiglu` 共用。

正确性：`build/kernel_test gemv` 新增 34816×5120 与 106×5184（输出 53 行，非 4 的倍数；k 非 1024 的倍数）两例，误差 1.9e-7 与 1.6e-7；原 5 例在重构后仍通过。

同一次 `build/gemv_bench models/qwen3.8-27b-mtw 2` 运行：

| matrix | rows | k | instances | MB each | us each | GB/s |
|---|---|---|---|---|---|---|
| gate_up（单次 34816 行 GEMV） | 34816 | 5120 | 64 | 100.3 | 341.7 | 293.4 |
| gate_up_swiglu | 17408 | 5120 | 64 | 100.3 | 342.1 | 293.1 |

结论：融合内核读同样的 100.3 MB，带宽与普通 GEMV 相同；每层省一次调度和一次 17408 元素 SiLU 乘法内核，以及 34816 个中间值的写回与回读。

## 融合 RMSNorm 与残差（T2.6）

T2.6 把输入 RMSNorm 并入 GEMV（每个线程组先自算 Σx²，点积用 x⊙w，结果乘 1/rms），把残差加并入 GEMV 输出（`y += Wx`）。`gemv_q4_swiglu` 由带归一化的 `gemv_q4_swiglu_norm` 取代。同一次 `build/gemv_bench models/qwen3.8-27b-mtw 2`：

| matrix | rows | k | instances | MB each | us each | GB/s |
|---|---|---|---|---|---|---|
| gate_up（不带归一化） | 34816 | 5120 | 64 | 100.3 | 342.5 | 292.7 |
| gate_up_swiglu_norm | 17408 | 5120 | 64 | 100.3 | 346.0 | 289.8 |

融合归一化使该矩阵慢约 1%，换来每层少两次调度（独立 RMSNorm）与少一次 5120 元素的写回读回。
