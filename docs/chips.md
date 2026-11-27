# 多芯片支持（M9）

方案与验收见 PRD 5.6、6.2。

## 设备档案（T9.1）

- 启动时读：GPU 家族（Apple7–10）、是否有神经加速器（Apple10 及以上）、GPU 核数（IO 注册表 `AGXAccelerator` 的 `gpu-core-count`）、物理内存、推荐工作集上限。不支持 Metal 4 直接报错。
- `m5e device` 打印档案；启动日志 `[m5e] gpu:` 一行也有。
- 只用于测试的环境变量：`M5E_WORKING_SET_GB=<数字>` 改工作集上限（不能超过物理内存）；`M5E_NO_TENSOR=1` 按 `matmul2d` 内核不可用处理（T9.3）。
- `m5e device` 的 `tensor_kernels` 是实际试建 `matmul2d` 内核管线的结果。

## 内存预算（T9.2）

- Inkling：先分配权重、全注意力 KV 与不随块长变化的缓冲，再按剩余工作集在 2048 / 1024 / 512 中取最大可行的预填充块长；随块长变化的是预填充缓冲（一张表算大小并分配）与滑动层环形 KV（窗口 + 块长）。512 也放不下就报错，给出所需与上限。
- Qwen、DSpark：构造完检查 GPU 内存，超过工作集上限报错。DSpark 在 Inkling 选块长之后才分配，不参与选块长；放不下时报错，不会自动降块长。
- 本机实测（`m5e bench`，上下文 2048 + 128）：估算与分配一致（19.70 / 19.70 GB）。工作集 22 → 2048，19.5 → 1024（18.68 GB），18.5 → 512（18.17 GB），17 → 报错（需要 18.17 GB）。
- 正确性：块长 1024、512 下 `inkling_gpu_test --prefill-vs-step` 600 / 1300 / 2100 个 token 与逐 token 解码下一个 token 相同。默认块长下 `--prefill` 8/8、`check_prompt_cache.py inkling`、`check_dspark.py 128 2` 全部一致；pp2048 1126.6、tg128 50.65 / 50.67 tok/s，与改前相同。

## 预填充参数与回退（T9.3）

- 原来的常量 `kInkPrefill`、`kInkDenseGemv`（稠密、消息门、路由）、`kInkGemv`（专家）改为 `InkTune` 的运行时参数：`chunk`、`dense_gemv`、`attn_scalar`（≤ N 个 token 用逐 token 注意力 `ink_attn_bs`）、`expert_gemv`、`dense_mm`（大块稠密投影用 simdgroup `ink_q8_mm` 而不是 `ink_q8_m2d`）。启动日志打印当前取值。
- 测试用 `M5E_INK_TUNE=key=value,...` 覆盖（值为数字或 `all`；`chunk` 只能是 2048 / 1024 / 512）。
- 默认值各芯片相同。启动时试建 `matmul2d` 内核管线（Inkling：`ink_q8_m2d`、`ink_attn_b`、`moe_gate_up_mm`、`moe_down_mm`；Qwen：`gemm_q4`），任一失败（或 `M5E_NO_TENSOR=1`）就回退：Inkling 全部改走不用张量运算的内核，Qwen 预填充改为 8 行一块的批量 GEMV。回退时如果覆盖参数又要用 `matmul2d`，直接报错。
- 本机速度（pp512 / pp2048 tok/s）：

| 设置 | pp512 | pp2048 |
|---|---|---|
| 默认 | 1013–1021 | 1112–1132 |
| `dense_mm=1` | | 789 |
| `attn_scalar=all` | | 899 |
| `dense_gemv=all` | | 360 |
| `expert_gemv=all` | | 169 |
| `M5E_NO_TENSOR=1`（全部回退） | 169–171 | 149–156 |

  专家改走分组 GEMV 是回退变慢的主因；本机没有更快的非张量专家内核。没有神经加速器的芯片上 `matmul2d` 也能运行，速度未知，所以默认不回退，留给 `m5e tune` 实测。
- 正确性：默认、`M5E_NO_TENSOR=1`、`dense_mm=1`、`attn_scalar=all,expert_gemv=all`、`dense_gemv=all` 下 `inkling_gpu_test --prefill-vs-step` 600 / 2100 个 token 与逐 token 下一个 token 相同；默认与回退下 `--prefill` 8/8。Qwen 回退（8 行批量 GEMV）的贪心输出与逐 token 预填充（`--prefill-chunk 0`）逐字相同。默认下 `check_prompt_cache.py inkling`、`check_dspark.py 128 2` 一致；Qwen pp2047 343.5（改前 333.9）。
