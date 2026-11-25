# matmul2d 实测

## 正确性（`build/tensor_probe`，T0.2）

着色器：`bench/tensor_probe.metal`，构建时 `xcrun -sdk macosx metal -std=metal4.1 -O3` 编译成 metallib。

形状 M=128、N=128、K=256；每个线程组算 64×32 输出，4 个 SIMD 组；右操作数为 N×K 行主序（`transpose_right=true`）；`tensor_inline` 由缓冲区指针加显式步长构造。

| kernel | 左 | 右 | 输出 | max_abs_err | max_abs_ref | 结果 |
|---|---|---|---|---|---|---|
| mm_f16_f16 | half | half | float | 6.61e-06 | 19.9 | OK |
| mm_i8_i8 | int8 | int8 | int32 | 0 | 3.47e+05 | OK |
| mm_f16_i4 | half | int4b_format | float | 1.48e-05 | 191 | OK |
| mm_f16_fp4 | half | metal_fp4_e2m1_format | float | 8.11e-06 | 99.5 | OK |

结论（来自上表）：

- MSL 4.1 在本机离线编译、运行正确。
- int4：有符号，每字节低半字节为偶数下标元素。
- fp4：E2M1，取值 {0, 0.5, 1, 1.5, 2, 3, 4, 6}，第 3 位为符号；每字节低半字节在前。

编写时的编译器与头文件事实：

- fp4、fp8 格式类型只在 `-std=metal4.1` 下定义（metal_config 中 `__METAL_VERSION__ == 410` 段）。
- 格式类型张量的数据指针类型为 `device uchar *`（直接传 `device int4b_format *` 编译报错）。
- `matmul2d` 的 8 位整数只接受 `int8_t`、`uint8_t`（MPPTensorOpsTypes.h；用 `char` 编译报 "Unsupported type"）。

## 吞吐（`build/gemm_bench`，T0.3）

着色器：`bench/gemm_bench.metal`。每个配置在一个命令缓冲里连续调度 10 次，用 GPU 时间戳（`GPUEndTime - GPUStartTime`）除以 10，测 3 次取最小值。右操作数为 N×K（`transpose_right=true`），操作数直接从 device 内存读，不经线程组内存。输入为 [0.25, 0.5) 区间的 fp16 位模式（整数类型按字节解释）。

`sg_f16_f16` 为 `simdgroup_matrix` 对照：每个 SIMD 组算 32×32 输出，8×8 块直接从 device 内存加载，不走神经加速器。

单位：TFLOP/s（整数为 TOPS）。每格取 4 种 tile（64×32/sg4、64×64/sg4、128×64/sg4、128×128/sg8）中的最大值。

| case | mm_f16_f16 | mm_bf16_bf16 | mm_i8_i8 | mm_f16_i8 | mm_f16_i4 | mm_i8_i4 | mm_f16_fp4 | sg_f16_f16 |
|---|---|---|---|---|---|---|---|---|
| qwen ffn_up M=512 | 26.1 | 26.1 | 49.7 | 25.5 | 25.6 | 42.8 | 24.1 | 5.9 |
| qwen ffn_up M=2048 | 26.2 | 26.2 | 48.4 | 24.4 | 24.9 | 41.4 | 22.9 | 5.9 |
| qwen ffn_down M=2048 | 25.0 | 24.9 | 45.9 | 16.6 | 22.4 | 38.0 | 21.7 | 5.9 |
| qwen deltanet_in M=2048 | 26.0 | 26.0 | 48.2 | 24.3 | 25.1 | 41.5 | 23.4 | 5.9 |
| qwen attn_q M=2048 | 25.9 | 25.8 | 48.0 | 24.2 | 24.8 | 41.0 | 22.9 | 5.9 |
| inkling attn_q M=2048 | 26.2 | 26.1 | 49.4 | 25.0 | 25.4 | 44.8 | 23.9 | 5.9 |
| inkling expert M=128 | 17.8 | 17.8 | 31.0 | 17.6 | 17.4 | 27.9 | 15.1 | 3.5 |
| inkling expert M=512 | 24.7 | 24.7 | 47.6 | 24.8 | 24.0 | 40.3 | 21.3 | 5.3 |
| inkling expert_down M=128 | 21.6 | 21.6 | 39.1 | 19.3 | 18.9 | 30.2 | 17.9 | 4.4 |
| inkling expert_down M=512 | 25.0 | 25.1 | 48.2 | 25.3 | 25.0 | 42.8 | 23.9 | 5.6 |

最优 tile：

| case | mm_f16_f16 | mm_bf16_bf16 | mm_i8_i8 | mm_f16_i8 | mm_f16_i4 | mm_i8_i4 | mm_f16_fp4 |
|---|---|---|---|---|---|---|---|
| qwen ffn_up M=512 | 128x128_sg8 | 128x128_sg8 | 128x64_sg4 | 64x64_sg4 | 64x64_sg4 | 64x64_sg4 | 64x64_sg4 |
| qwen ffn_up M=2048 | 128x64_sg4 | 128x64_sg4 | 128x128_sg8 | 64x64_sg4 | 64x64_sg4 | 64x64_sg4 | 64x64_sg4 |
| qwen ffn_down M=2048 | 128x128_sg8 | 128x128_sg8 | 128x128_sg8 | 64x64_sg4 | 128x128_sg8 | 128x128_sg8 | 128x128_sg8 |
| qwen deltanet_in M=2048 | 128x64_sg4 | 128x64_sg4 | 128x128_sg8 | 64x64_sg4 | 64x64_sg4 | 64x64_sg4 | 64x64_sg4 |
| qwen attn_q M=2048 | 128x64_sg4 | 128x64_sg4 | 128x128_sg8 | 64x64_sg4 | 64x64_sg4 | 64x64_sg4 | 64x64_sg4 |
| inkling attn_q M=2048 | 128x64_sg4 | 128x64_sg4 | 128x64_sg4 | 64x64_sg4 | 64x64_sg4 | 64x64_sg4 | 64x64_sg4 |
| inkling expert M=128 | 64x64_sg4 | 64x64_sg4 | 64x64_sg4 | 64x64_sg4 | 64x64_sg4 | 64x64_sg4 | 64x64_sg4 |
| inkling expert M=512 | 64x64_sg4 | 64x64_sg4 | 64x64_sg4 | 64x64_sg4 | 64x64_sg4 | 64x64_sg4 | 64x64_sg4 |
| inkling expert_down M=128 | 64x64_sg4 | 64x64_sg4 | 64x64_sg4 | 64x64_sg4 | 64x64_sg4 | 64x64_sg4 | 64x64_sg4 |
| inkling expert_down M=512 | 64x64_sg4 | 64x64_sg4 | 64x64_sg4 | 64x64_sg4 | 64x64_sg4 | 64x64_sg4 | 64x64_sg4 |

结论：

- fp16 与 bf16 峰值约 26 TFLOP/s；int8×int8 约 48 到 50 TOPS，为 fp16 的约 1.9 倍；int8×int4 约 41 到 45 TOPS。
- 右操作数为 int8、int4、fp4 且左操作数为 fp16 时，吞吐与 fp16×fp16 相同或更低，不更快。
- `simdgroup_matrix` 路径约 5.9 TFLOP/s，`matmul2d` 为其约 4.4 倍。
- 小 M 达不到峰值：Inkling 专家 M=128 时 gate/up 形状 fp16 约 17.8、int8×int4 约 27.9；down 形状 fp16 约 21.6、int8×int4 约 30.2。
- tile：fp16 大矩阵用 128×64/sg4 或 128×128/sg8；带格式类型右操作数时多数形状 64×64/sg4 最好，Qwen ffn_down（K=17408）为 128×128/sg8；64×32/sg4 只有约一半吞吐。
- 只算矩阵乘的预填充上限：Qwen（54 GFLOP/token）fp16 约 480 tok/s，int8×int4 约 760 tok/s；Inkling（10.8 GFLOP/token，专家 M=128，gate/up 与 down 按 2:1 加权）fp16 约 1750 tok/s，int8×int4 约 2650 tok/s。

## 张量接口问题验证（T0.4）

### 正确性（`build/tensor_probe`）

输出缓冲区后追加 4096 个 32 位哨兵值（0xA5A5A5A5），运行后检查是否被改写，用来发现越界写。

| case | kernel | M | N | K | max_abs_err | max_abs_ref | tail_intact | result |
|---|---|---|---|---|---|---|---|---|
| stride 400B (K=200) | mm_f16_f16 | 128 | 128 | 200 | 5.82e-06 | 21.8 | 1 | OK |
| slice | mm_slice_f16 | 128 | 128 | 256 | 5.71e-06 | 21.9 | 1 | OK |
| ragged M=100 N=70 K=96 | mm_slice_f16 | 100 | 70 | 96 | 2.02e-06 | 13.7 | 1 | OK |
| ragged K=80 | mm_slice_f16 | 128 | 128 | 80 | 2e-06 | 13.5 | 1 | OK |
| f16 x fp4 + ue8m0 scales | mm_mx_fp4 | 128 | 128 | 256 | 0.000851 | 6.91e+03 | 1 | OK |

结论：

- 步长对齐：显式步长构造的 `tensor_inline`，行步长 400 字节（非 128 的倍数）结果正确。128 字节对齐只是隐式步长构造函数的编译期约束。
- 切片：对完整张量调用 `slice(k0, row0)` 读写偏移正确，与指针偏移结果一致。
- 不规则尺寸：M、N 不是 tile 的倍数、K 不是 32 的倍数时，`slice` 后的边界处理正确，无越界写。
- 分块尺度：右操作数为 fp4、尺度为 `metal_fp8_ue8m0_format`、块大小 32（沿 K）时结果正确。尺度布局为 `scales[n * (K/32) + k/32]`，取值 2^(e-127)。头文件约束：尺度只能是 ue8m0，块大小只能是 32，带尺度的右操作数须转置。对应 MX 格式；NVFP4（块 16、E4M3 尺度）与 GGUF 的 fp16 尺度不能直接用。

### `execution_simdgroups<N>`（`build/gemm_bench sg_scan`）

固定 64×64 tile，fp16×fp16，单位 TFLOP/s。连续运行 3 次，格内为最大值，括号内为 3 次的范围。

| case | sg1 | sg2 | sg4 | sg8 |
|---|---|---|---|---|
| qwen ffn_up M=512 | 21.8 (20.9–21.8) | 25.7 (25.2–25.7) | 25.3 (24.5–25.3) | 12.9 (12.8–12.9) |
| qwen ffn_up M=2048 | 20.8 (20.2–20.8) | 25.6 (25.4–25.6) | 21.4 (21.1–21.4) | 12.7 (12.6–12.7) |
| qwen ffn_down M=2048 | 15.1 (13.1–15.1) | 23.2 (22.3–23.2) | 14.6 (14.3–14.6) | 8.4 (8.2–8.4) |
| qwen deltanet_in M=2048 | 21.0 (20.4–21.0) | 25.9 (25.4–25.9) | 21.4 (20.9–21.4) | 12.8 (12.7–12.8) |
| qwen attn_q M=2048 | 21.6 (21.2–21.6) | 25.6 (25.4–25.6) | 21.5 (20.8–21.5) | 12.9 (12.7–12.9) |
| inkling attn_q M=2048 | 23.8 (23.6–23.8) | 25.8 (25.7–25.8) | 25.4 (25.2–25.4) | 13.2 (13.1–13.2) |
| inkling expert M=128 | 5.9 (5.7–5.9) | 14.9 (14.8–14.9) | 17.5 (17.2–17.5) | 9.2 (9.2–9.2) |
| inkling expert M=512 | 20.1 (20.0–20.1) | 25.1 (25.1–25.1) | 24.8 (24.7–24.8) | 12.9 (12.9–12.9) |
| inkling expert_down M=128 | 11.4 (11.0–11.4) | 21.0 (20.9–21.0) | 21.6 (21.4–21.6) | 11.3 (11.3–11.3) |
| inkling expert_down M=512 | 25.0 (24.9–25.0) | 24.6 (24.5–24.6) | 25.1 (25.0–25.1) | 13.0 (12.7–13.0) |

结论：

- 64×64 tile 下 sg2 在大矩阵上最好，sg4 在 M=128 的小矩阵上最好；sg8 约为峰值一半。
- 同一会话内 3 次运行的波动多数在 5% 以内（Qwen ffn_down sg1 约 13%）。不同会话间的差异本次未测量，性能结论须重复运行确认。
