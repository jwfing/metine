# 多芯片支持（M9）

方案与验收见 PRD 5.6、6.2。

## 设备档案（T9.1）

- 启动时读：GPU 家族（Apple7–10）、是否有神经加速器（Apple10 及以上）、GPU 核数（IO 注册表 `AGXAccelerator` 的 `gpu-core-count`）、物理内存、推荐工作集上限。不支持 Metal 4 直接报错。
- `metine device` 打印档案；启动日志 `[metine] gpu:` 一行也有。
- 只用于测试的环境变量：`METINE_WORKING_SET_GB=<数字>` 改工作集上限（不能超过物理内存）；`METINE_NO_TENSOR=1` 按 `matmul2d` 内核不可用处理（T9.3）。
- `metine device` 的 `tensor_kernels` 是实际试建 `matmul2d` 内核管线的结果。

## 内存预算（T9.2）

- Inkling：先分配权重、全注意力 KV 与不随块长变化的缓冲，再按剩余工作集在 2048 / 1024 / 512 中取最大可行的预填充块长；随块长变化的是预填充缓冲（一张表算大小并分配）与滑动层环形 KV（窗口 + 块长）。512 也放不下就报错，给出所需与上限。
- Qwen、DSpark：构造完检查 GPU 内存，超过工作集上限报错。DSpark 在 Inkling 选块长之后才分配，不参与选块长；放不下时报错，不会自动降块长。
- 本机实测（`metine bench`，上下文 2048 + 128）：估算与分配一致（19.70 / 19.70 GB）。工作集 22 → 2048，19.5 → 1024（18.68 GB），18.5 → 512（18.17 GB），17 → 报错（需要 18.17 GB）。
- 正确性：块长 1024、512 下 `inkling_gpu_test --prefill-vs-step` 600 / 1300 / 2100 个 token 与逐 token 解码下一个 token 相同。默认块长下 `--prefill` 8/8、`check_prompt_cache.py inkling`、`check_dspark.py 128 2` 全部一致；pp2048 1126.6、tg128 50.65 / 50.67 tok/s，与改前相同。

## 预填充参数与回退（T9.3）

- 原来的常量 `kInkPrefill`、`kInkDenseGemv`（稠密、消息门、路由）、`kInkGemv`（专家）改为 `InkTune` 的运行时参数：`chunk`、`dense_gemv`、`attn_scalar`（≤ N 个 token 用逐 token 注意力 `ink_attn_bs`）、`expert_gemv`、`dense_mm`（大块稠密投影用 simdgroup `ink_q8_mm` 而不是 `ink_q8_m2d`）。启动日志打印当前取值。
- 测试用 `METINE_INK_TUNE=key=value,...` 覆盖（值为数字或 `all`；`chunk` 只能是 2048 / 1024 / 512）。
- 默认值各芯片相同。启动时试建 `matmul2d` 内核管线（Inkling：`ink_q8_m2d`、`ink_attn_b`、`moe_gate_up_mm`、`moe_down_mm`；Qwen：`gemm_q4`），任一失败（或 `METINE_NO_TENSOR=1`）就回退：Inkling 全部改走不用张量运算的内核，Qwen 预填充改为 8 行一块的批量 GEMV。回退时如果覆盖参数又要用 `matmul2d`，直接报错。
- 本机速度（pp512 / pp2048 tok/s）：

| 设置 | pp512 | pp2048 |
|---|---|---|
| 默认 | 1013–1021 | 1112–1132 |
| `dense_mm=1` | | 789 |
| `attn_scalar=all` | | 899 |
| `dense_gemv=all` | | 360 |
| `expert_gemv=all` | | 169 |
| `METINE_NO_TENSOR=1`（全部回退） | 169–171 | 149–156 |

  专家改走分组 GEMV 是回退变慢的主因；本机没有更快的非张量专家内核。没有神经加速器的芯片上 `matmul2d` 也能运行，速度未知，所以默认不回退，留给 `metine tune` 实测。
- 正确性：默认、`METINE_NO_TENSOR=1`、`dense_mm=1`、`attn_scalar=all,expert_gemv=all`、`dense_gemv=all` 下 `inkling_gpu_test --prefill-vs-step` 600 / 2100 个 token 与逐 token 下一个 token 相同；默认与回退下 `--prefill` 8/8。Qwen 回退（8 行批量 GEMV）的贪心输出与逐 token 预填充（`--prefill-chunk 0`）逐字相同。默认下 `check_prompt_cache.py inkling`、`check_dspark.py 128 2` 一致；Qwen pp2047 343.5（改前 333.9）。

## `metine tune`（T9.4）

- `metine tune -m <inkling_mtw_dir>`：在当前机器上实测，写 `<模型目录>/tune-<设备名>-<核数>c.txt`（一行，格式同 `METINE_INK_TUNE`）。`InklingGpu` 加载时读取并打印来源；优先级：默认值 < 调参文件 < `METINE_INK_TUNE`。内存不够时块长仍会按工作集往下降。
- 测法：4096 个伪随机 token。先在块长上比较 `ink_q8_m2d` 与 `ink_q8_mm`；再依次测稠密、专家、注意力三个阈值：每个规模分别全走 GEMV / 逐 token 注意力与全走矩阵乘，取预填充耗时的最小值（稠密与专家从位置 0 起测 5 次；注意力的耗时随上下文变长，先预填充 1024 个 token 再测 3 次）；阈值取从小到大连续“GEMV 不慢”的最大规模，遇到第一个更慢的规模就停。最后比较 2048 / 1024 / 512 块长预填充 4096 个 token。`matmul2d` 不可用时只测块长，文件名加 `-fallback`。有测试用的环境变量（`METINE_INK_TUNE`、`METINE_NO_TENSOR`、`METINE_WORKING_SET_GB`）时拒绝运行。本机约 71 秒。
- 本机结果：`chunk=2048,dense_gemv=16,attn_scalar=16,expert_gemv=4,dense_mm=0`，与改后的默认值相同。
  - 专家：8 个 token 起矩阵乘更快（32 个 token：GEMV 212.8 ms，矩阵乘 113.8 ms）。原阈值 48 是专家矩阵乘按块分线程组（83266b6）之前定的，已过时；默认值改为 4。
  - 稠密：≤ 16 个 token GEMV 更快，与原默认相同。注意力（位置 1024 之后）：≤ 16 个 token 逐 token 注意力更快（2 个 token 33.5 对 37.8 ms），32 个 token 矩阵乘更快，与原默认相同。只从位置 0 测时两种相差 < 1%，测不出差别。
  - 稠密大块：`ink_q8_m2d` 1796.5 ms，`ink_q8_mm` 2571.6 ms（2048 个 token）。块长：2048 / 1024 / 512 为 1070 / 1025 / 964 tok/s。
- 对比（`metine bench`，两轮交替，tok/s）：

| | pp9 | pp16 | pp33 | pp48 | pp512 | pp2048 |
|---|---|---|---|---|---|---|
| 原默认（专家阈值 48） | 111.6–111.8 | 128.1–128.2 | 148.2 | 161.9–162.0 | 1017.4–1017.7 | 1124.2–1127.5 |
| 调参文件（`attn_scalar=32,expert_gemv=4`，注意力按位置 0 测的版本） | 123.6 | 167.1–169.3 | 257.7–259.9 | 345.3–346.2 | 1022.2 | 1128.5–1132.9 |

- 正确性（默认专家阈值 4）：`--prefill-vs-step` N = 5、9、16、33、48、600 下一个 token 相同；`--prefill` 8/8；`check_prompt_cache.py inkling`、`check_dspark.py 128 2`、`inkling_moe_test` 全部通过。

## 收尾（T9.5）

- README（“其他芯片”一节）、agents.md 写明支持范围、`metine device`、`metine tune` 与测试用环境变量。
- 回归（`python bench/regression.py`，提交 509e081）：全部指标与上次持平或更高，退出码 0。Inkling pp512 / pp2048 1020.0 / 1130.0，tg128 49.19，DSpark 代码提示 57.25；Qwen 4-bit pp512 / pp2048 401.4 / 362.7，tg128 17.56，MTP 30.48；IQ3_S tg128 15.85。`check_server.py` 全部通过。
- 没有其他芯片的真机，其他芯片上的速度与参数是否最优未验证（PRD 6.2 不设目标）。
