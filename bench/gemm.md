# matmul2d 实测

## 正确性（`build/tensor_probe`，T0.2）

着色器：`bench/tensor_probe.metal`，构建时 `xcrun -sdk macosx metal -std=metal4.1 -O3` 编译成 metallib。

形状 M=128、N=128、K=256；每个线程组算 64×32 输出，4 个 SIMD 组；右操作数为 N×K 行主序（`transpose_right=true`）；`tensor_inline` 由缓冲区指针加显式步长构造。

| kernel | 左 | 右 | 输出 | max_abs_err | max_abs_ref | 结果 |
|---|---|---|---|---|---|---|
| mm_f16_f16 | half | half | float | 6.61e-06 | 19.9 | OK |
| mm_i8_i8 | int8 | int8 | int32 | 0 | 3.47e+05 | OK |
| mm_f16_i4 | half | int4b_format | float | 1.72e-05 | 181 | OK |
| mm_f16_fp4 | half | metal_fp4_e2m1_format | float | 7.63e-06 | 116 | OK |

结论（来自上表）：

- MSL 4.1 在本机离线编译、运行正确。
- int4：有符号，每字节低半字节为偶数下标元素。
- fp4：E2M1，取值 {0, 0.5, 1, 1.5, 2, 3, 4, 6}，第 3 位为符号；每字节低半字节在前。

编写时的编译器与头文件事实：

- fp4、fp8 格式类型只在 `-std=metal4.1` 下定义（metal_config 中 `__METAL_VERSION__ == 410` 段）。
- 格式类型张量的数据指针类型为 `device uchar *`（直接传 `device int4b_format *` 编译报错）。
- `matmul2d` 的 8 位整数只接受 `int8_t`、`uint8_t`（MPPTensorOpsTypes.h；用 `char` 编译报 "Unsupported type"）。
