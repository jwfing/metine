# Qwen MTP 头：前向与接受率（T3.1）

权重：`mlx-community/Qwen3.8-27B-MTP-4bit`（1 层全注意力 + fc + 3 个归一化，与主模型共享嵌入和 lm_head），用 `metine convert <mlx_dir> <out> <mtp_dir>` 并入 `models/qwen3.8-27b-mtw`。

## 前向语义

按 llama.cpp `graph_mtp` 与其 MTP 草稿驱动：

- 位置 q 的输入是 token x_{q+1} 的嵌入和主模型位置 q 的末层归一化隐状态 h_q；`fc(concat(enorm(e), hnorm(h)))` 后接一层全注意力（自带 KV 缓存）和 FFN，再经 MTP 的 `norm` 与主模型 lm_head 出 logits。
- MTP 的 KV 缓存对每个主模型位置追平一次（提示词阶段逐 token 做）。草稿链的第 j 步用上一步 MTP 自己的归一化输出作 h；链写入的 KV 槽在下一步追平时被真实 token 覆盖。
- RoPE 位置取 q（与 vLLM 一致，相对位置与 llama.cpp 相同）。

## 正确性

`tests/check_mtp.py 3`：GPU 与 CPU 参考（`QwenRef::mtp_forward`，MLX 权重反量化为 f32）对 18 个提示 token 追平后起草 3 个 token，主模型下一个 token 与 3 个草稿全部一致；最后一步草稿 logits 最大绝对差 0.0042。

## 接受率

`build/mtp_accept models/qwen3.8-27b-mtw 128 6`：6 个提示（4 个代码、2 个对话，非思考模式），每个贪心生成 128 个 token；每一步主模型出 token 后 MTP 起草 6 个，与主模型之后实际生成的 token 比对前缀。代码类 488 个、对话类 244 个计分步。

main step 56.77 ms, mtp draft step 3.45 ms (from 24 main steps, 762 draft calls with k=6)

| text | k | accepted per step | tokens per verify | est. speedup (verify +3 ms/token) |
|---|---|---|---|---|
| code | 1 | 0.94 | 1.94 | 1.75 |
| code | 2 | 1.78 | 2.78 | 2.26 |
| code | 3 | 2.48 | 3.48 | 2.60 |
| code | 4 | 3.06 | 4.06 | 2.79 |
| code | 5 | 3.53 | 4.53 | 2.89 |
| code | 6 | 3.91 | 4.91 | 2.92 |
| chat | 1 | 0.78 | 1.78 | 1.60 |
| chat | 2 | 1.32 | 2.32 | 1.89 |
| chat | 3 | 1.68 | 2.68 | 2.00 |
| chat | 4 | 1.89 | 2.89 | 1.98 |
| chat | 5 | 1.98 | 2.98 | 1.90 |
| chat | 6 | 2.04 | 3.04 | 1.81 |

说明：

- “tokens per verify” = 1 + 平均接受数（验证时主模型自己的 token 必得）。
- 估计加速 = tokens per verify × 主步时间 ÷（主步时间 + k × MTP 步时间 + k × 3 ms）。每多验证一个 token 加 3 ms 是 PRD 第 4 节的估计，T3.2 实测后重算。
- MTP 一步 3.45 ms，其中 lm_head（0.64 GB）占大头。

## 默认草稿长度

T3.1 时取 k = 4（T3.2 按实测验证成本改为 2，见下文）：代码类估计 2.79 倍（k = 6 为 2.92，多 2 步起草只多约 5%），对话类 1.98 倍（峰值 k = 3 为 2.00）。

# 小批量验证（T3.2）

`QwenGpu::verify(toks, nb)`：nb ≤ 8 个 token 一次前向，权重只读一遍。

- GEMV：`gemv_q4_batch{NB}_*`，批大小是编译期模板参数（运行期循环上界会让累加器数组落到栈上，nb = 2 时每多一个 token 要 122 ms）。每个线程一次处理 8 个权重元素：各 token 的输入片段读进寄存器一次，每行权重读一个 uint、反量化一次后对全部 token 累加。nb = 4 时每个 SIMD 组算 2 行（其余 4 行），降低寄存器压力。
- DeltaNet：`deltanet_fused` 在核内按 token 顺序循环，递归状态整段留在寄存器里，只读写一次；卷积窗口在寄存器里滑动。卷积状态双缓冲按层记录当前槽，不再按位置奇偶选择（批量推进可能是偶数步）。
- 注意力、末层 argmax：沿用单 token 内核，每个 token 一次调度，同类调度之间不加屏障。

## 正确性

`build/batch_test models/qwen3.8-27b-mtw`：40 个 token 的序列，前 24 个逐 token 前向后，把接下来 nb 个 token 一次前向，再逐 token 走 3 步；与全程逐 token 的 logits 比较。nb = 2 到 8 的 `forward_batch` 与 `verify` 全部通过：logits 最大绝对差 ≤ 1.9e-4（logits 范围约 13），argmax 全部一致。

## 验证成本

`build/verify_bench models/qwen3.8-27b-mtw`（位置 64，取 12 次最小值）：

| tokens per forward | ms per forward | ms per extra token |
|---|---|---|
| 1 | 56.34 | - |
| 2 | 65.17 | 8.83 |
| 3 | 79.44 | 11.5 |
| 4 | 109.55 | 17.7 |
| 5 | 128.17 | 17.9 |
| 6 | 152.38 | 19.2 |
| 7 | 194.15 | 22.9 |
| 8 | 235.51 | 25.5 |

nb ≥ 4 后每多一个 token 的成本升到约 17–26 ms：标量 FMA 已接近计算上限（每 token 约 270 亿次乘加），更大的批要靠 T4.1 的矩阵单元 GEMM。

## 按实测成本重选草稿长度

每步成本 = verify(k + 1) + k × 3.45 ms（MTP 起草），产出 = 1 + 平均接受数（T3.1 表）：

| k | 代码 ms/步 | 代码 tok/s | 对话 tok/s |
|---|---|---|---|
| 1 | 68.6 | 28.3 | 25.9 |
| 2 | 86.3 | 32.2 | 26.9 |
| 3 | 119.9 | 29.0 | 22.3 |
| 4 | 142.0 | 28.6 | 20.4 |

默认改为 k = 2。估计未计入 T3.3 的回滚与 MTP 追平成本。

# 拒绝回滚与贪心推测解码（T3.3）

每一步：验证 [L, d1..dk]（k + 1 个 token 一次前向），按主模型 argmax 逐个比对草稿，接受前 a 个，输出 d1..da 与主模型在第 a 个位置的 token。

- 主模型 KV：位置计数回到 P + a + 1，未接受位置的 KV 由下一步覆盖（注意力只读到当前位置）。
- DeltaNet：递归状态与卷积状态都双缓冲，内核读旧槽写新槽；批量前向时各线性层的输入投影写进本层的历史缓冲。a < k 时对 48 个线性层从旧槽重放前 a + 1 个 token（不写输出）覆盖新槽，层间无依赖，不加屏障。
- MTP：对接受的 a + 1 个位置用主模型隐状态批量追平（同一批量路径），最后一个位置出第 1 个草稿，再链式起草其余 k − 1 个。
- 推测路径只用于贪心且无惩罚（`--temp 0 --presence 0 --repeat 1`）、模型带 MTP 权重时；`metine run` 默认 `--spec 2`，`--spec 0` 关闭。

## 正确性

`tests/check_spec.py 256 2`：3 个提示（代码、英文对话、中文对话），推测与非推测贪心逐 token 一致 256/256。`tests/check_spec.py 128 1,2,4`：k = 1、2、4 全部一致。`metine run` 在 `--spec 0/2/3` 下输出文本逐字节相同。

## 实测速度

`metine run --no-think --temp 0 --presence 0`：

| 提示 | `--spec 0` | `--spec 2` | 每步 token |
|---|---|---|---|
| 代码（ISO 8601 解析函数，256 token） | 17.62 tok/s | 32.63 tok/s | 2.87 |
| 对话（冰箱原理，200 token） | 17.68 tok/s | 26.15 tok/s | 2.36 |

# 采样模式接受规则（T3.4）

MTP 草稿取 argmax，是确定的（草稿分布为单点）。标准推测采样（Leviathan 等，接受概率 min(1, p/q)，拒绝后从 max(0, p − q) 归一化采样）此时化为：

- 以概率 p(d) 接受草稿 d，p 是目标分布（惩罚 → 温度 → top_k → top_p → min_p，A10 的顺序）。
- 拒绝时从 p 去掉 d 后归一化采样，该位置之后的草稿全部作废。
- 全部接受时，从最后一个位置的分布再采一个。

每个位置的分布在 CPU 上由验证前向的 logits 计算（`Sampler::speculate`），惩罚用的已生成集合包含本步此前已接受的草稿。温度 0 时分布是单点，规则退化为“草稿等于带惩罚的 argmax 才接受”，所以贪心带惩罚也走这条路径；贪心无惩罚仍走 GPU argmax 的快速路径。`metine run` 在模型带 MTP 权重时默认 `--spec 2`。

## 正确性

- `build/spec_sampler_test`：40 词的合成 logits、3 个位置、3 组参数（温度 0.8 + top_k 10 + top_p 0.9 + presence 1.0；温度 1.2 + min_p 0.05 + repetition 1.3；温度 0 + presence 2.0），各 40 万次。两个草稿在后续位置的 logits 被抬高，惩罚是否计入已接受草稿会改变后续分布（去掉已接受草稿的惩罚时三组全部失败，总变差 0.18–1.0）。首个输出 token 的经验分布、接受第 1 个草稿后第 2 个 token 的条件分布、再接受第 2 个后第 3 个的条件分布，与逐 token 采样的精确分布的总变差距离都在 4/√n 以内。
- `tests/check_spec_run.py 128`：2 个提示 × 3 种参数（贪心 + presence 1.5；温度 0.001 + top-k 0 + presence 1.5；温度 0.001 + top-k 20 + repetition 1.1），`metine run --spec 2` 与 `--spec 0` 输出逐字节相同。这项测试发现并修复了一个问题：采样模式下生成循环仍在每个 token 后单步前向，推测路径里位置因此多走一步。

## 实测速度

`metine run --no-think`（默认温度 0.7、top_p 0.8、top_k 20、presence 1.5），200 token：

| 提示 | `--spec 0` | `--spec 2` | 每步 token |
|---|---|---|---|
| 代码（ISO 8601，seed 3） | 17.63 tok/s | 30.94 tok/s | 2.73 |
| 对话（冰箱原理，seed 5） | 17.65 tok/s | 24.86 tok/s | 2.27 |

# DFlash 对比与代码类速度（T3.5）

## DFlash 与 MTP：在 llama.cpp 上对比

DFlash 草稿（`ggml-org/Qwen3.8-27B-GGUF` 的 `dflash-Qwen3.8-27B-Q8_0.gguf`，1.9B Q8_0，5 层块扩散，读主模型第 6/20/34/48/62 层输入（GGUF `dflash.target_layers`），块长 8（GGUF `dflash.block_size`，一块最多 7 个草稿））是另一种架构，在 metine 里要整套新前向。先在同一个 llama.cpp（abca692）、同一主模型（`lmstudio-community` Q4_K_M，带 MTP 层）、同一提示上对两种草稿扫描草稿长度（`--spec-draft-n-max`，默认 3），再按 metine 的验证成本估算。

`llama-cli -st -n 256 --temp 0 -ngl 99 --reasoning off -lv 5`，提示“Write a Python function that parses an ISO 8601 date string …”；“每次验证 token”取 llama.cpp 统计行的 `#mean acc len`：

| 草稿 | 最多草稿数 | tok/s | 每次验证 token |
|---|---|---|---|
| 无 | – | 16.0 | 1 |
| MTP | 2 | 26.8 | 2.90 |
| MTP | 4 | 35.4 | 4.25 |
| MTP | 6 | 42.6 | 5.67 |
| MTP | 8 | 28.6 | 6.07 |
| DFlash2 | 3 | 32.5 | 3.74 |
| DFlash2 | 6 | 46.7 | 5.67 |
| DFlash2 | 8 | 49.9 | 6.20 |
| DFlash2 | 12 | 49.7 | 6.20 |
| DFlash2 | 15 | 49.6 | 6.20 |

llama.cpp 上最快的是 DFlash2 长块（8 个草稿，49.9 tok/s，复审重跑得 52.0），比 MTP 最好的一档（6 个，42.6）快约 1.17 倍。

## 在 metine 上保留哪个

收益取决于验证 k + 1 个 token 的成本。metine 现在的批量验证（T3.2 表）：nb = 3 为 79 ms，nb = 7 为 194 ms，nb = 8 为 236 ms（批大小上限 8）。按上表的每次验证 token 估算：

| 方案 | 每步成本 | 每步 token | 估计 tok/s |
|---|---|---|---|
| MTP k = 2（现行） | 79 + 2 × 3.45 = 86 ms | 2.78（T3.1 代码类） | 32 |
| MTP k = 6 | 194 + 6 × 3.45 = 215 ms | 5.67 | 26 |
| DFlash2 7 个草稿（nb = 8） | 236 + 约 14 ms（llama.cpp 实测每次起草 13.8 ms） | 约 6.1 | 24 |

在标量 fp32 批量 GEMV 下，长块验证太贵，DFlash 在 metine 上估计比 MTP k = 2 慢，所以本条保留 MTP。DFlash 的优势要等批量验证便宜（T4.1 矩阵单元 GEMM）后才能兑现：届时复核草稿长度并重新评估 DFlash（T4.6）。

## metine 代码类文本

`metine run --no-think --temp 0 --presence 0 -n 256`（SQL 提示 154 个 token 后自然结束）：

| 提示 | `--spec 0` | `--spec 2` | `--spec 3` |
|---|---|---|---|
| Python ISO 8601 解析 | 17.61 | 30.37 | 28.31 |
| C++ 线程安全 LRU | 17.60 | 30.10 | 27.09 |
| SQL 前 5 名客户 | 16.95 | 31.36 | 29.58 |
| JavaScript debounce | 17.64 | 30.90 | 27.54 |

4 个提示都高于 PRD 定义的 25.8 tok/s（T0.9 最快非推测实现 18.4 的 1.4 倍）；k = 2 最快。

## 与本机最快推测解码的差距

本机现有最快的推测解码是 llama.cpp + DFlash2 长块，同一 ISO 8601 提示约 50–52 tok/s；metine 为 30.4 tok/s，约为其 0.6 倍。差距在验证成本：metine 的批量 GEMV 用 fp32 标量乘加，nb = 2 时每多一个 token 8.8 ms，已接近标量算力上限（每 token 约 270 亿次乘加，约 8.3 ms），所以 k 只能取 2；llama.cpp 的批量矩阵乘用 simdgroup 矩阵，长块验证便宜。

# 复核草稿长度与 DFlash（T4.6）

前提“矩阵单元批量验证”没有落地：T4.1–T4.4 的 `matmul2d` GEMM 只在预填充里用于超过 8 行的段，验证（`verify`、`spec_step`）仍走 nb ≤ 8 的标量批量 GEMV，且预填充路径不出 logits（不跑 lm_head）、不保留逐位置的 DeltaNet 状态，不能直接当验证用。本条在现有实现上复测。

批量验证成本（`build/verify_bench`，位置 64，12 次取最小）：nb = 1–8 依次 56.1、64.7、79.1、106.5、124.7、147.6、196.6、235.2 ms（与 T3.2 相同量级）。同一模型的 GEMM 预填充：16 个 token 一块 154 ms（pp16 103.9 tok/s），32 个 token 160 ms（pp32 199.8 tok/s），8 个 token 走 GEMV（pp8 36.0 tok/s）。

MTP 草稿长度扫描（`metine run --temp 0 --no-think -n 256 --spec k`）：

| 提示 | k = 1 | k = 2 | k = 3 | k = 4 |
|---|---|---|---|---|
| 代码（ISO 8601 解析函数加单测） | 27.32（134 步） | 30.40（95 步） | 27.71（76 步） | 26.82（65 步） |
| 闲聊（罗马帝国简史） | 24.25（147 步） | 23.09（123 步） | 18.83（112 步） | 17.18（105 步） |

代码类 k = 2 最快，保持默认 k = 2（PRD 的推测解码指标按代码类文本）；闲聊在这个提示上 k = 1 比 k = 2 快 5%，复审用另一个闲聊提示（“Give me a brief history of the Roman Empire.”）得 k = 2 更快（27.77 对 26.16），闲聊的 k = 1 与 k = 2 先后随提示变。

DFlash 重估（每次验证的产出取 T3.5 在 llama.cpp 上测的 DFlash2 7 个草稿约 6.1 个 token，起草约 14 ms）：
- 现有标量验证（nb = 8 为 235 ms）：约 6.1 / 0.249 s ≈ 24.5 tok/s，低于 MTP k = 2 的 30.4。
- 若验证改走 GEMM（8 行按不超过 16 行一块的 154 ms 估，不含 8 行的 lm_head 与逐位置状态保存，偏乐观）：约 6.1 / 0.168 s ≈ 36 tok/s，高于 MTP。

结论：DFlash 只有在验证改用矩阵单元后才可能更快，而 DFlash 草稿模型（5 层块扩散，读主模型第 6/20/34/48/62 层输入（GGUF `dflash.target_layers`））与矩阵单元验证（逐行 logits、按位置的 DeltaNet 回滚）都没有实现。保留 MTP k = 2；T4.6 标 [!]（PRD 6.1 修订后按现有验证路径复核为 [x]，DFlash 加矩阵单元验证移到 M8 T8.2）。

# 批量验证改用矩阵单元（T10.6）

`QwenGpu::gemv_batch` 在有 `matmul2d` 且 nb ≥ 4 时：`half_rows`（每行一个线程组，可选 RMSNorm × 权重，输出 half，每 8 个值按 0,4,1,5,2,6,3,7 排列）→ `verify_h4`（`src/kernels/verify.metal`）：每个线程组 32 行、128 线程，K 每段 64；每个线程读 2 个权重字，`(v >> 4e) & 0x000F000F | 0x64006400` 得到两个 half（半字节 e、e + 4），减 1024 后乘尺度加偏置（half2），写进线程组内存，双缓冲、每段一次屏障；`matmul2d`（16 × 32 × 64，half × half，`multiply_accumulate`）跨整个 K 累加，最后一次写出。SwiGLU 模式先把 gate|up 写进 `pf_ffn` 再用 `swiglu_rows`。nb ≤ 3 仍用 T3.2 的 fp32 批量 GEMV（更快：65 / 79 ms）。

`build/verify_bench`（位置 64，12 次取最小）：

| nb | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| T3.2 批量 GEMV | 56 | 65 | 79 | 107 | 125 | 148 | 197 | 235 |
| T10.6 | 56 | 65 | 79 | 86 | 87 | 88 | 89 | 91 |

- 精度：`batch_test` 与逐 token 相比 logits 最大差 1.0e-3 – 1.6e-3（T3.2 为 1.9e-4），argmax 一致；`check_spec.py` k = 2、3、4、5 各 128 个 token、k = 4 256 个 token 与非推测输出一致。
- 拆分：去掉 `matmul2d` 约 70 ms（读权重与解码），去掉解码约 152 ms（fp32 输入时）；输入改 half 后 `matmul2d` 不再是瓶颈。fp32 输入 172 ms；64 × 64 块（18 KB 线程组内存）92–105 ms，32 × 64（9 KB）86–93 ms，每核能并发的线程组数影响大；2 个 SIMD 组更慢。
- 草稿长度扫描（`metine run --temp 0 -n 256 --spec k`，短提示 "Why does ice float?" / 3543 token 长提示）：k = 2 24.9 / 24.5，3 26.4 / 27.4，4 29.3 / 28.9，5 28.0 / 30.1，7 25.8 / 29.2 tok/s。默认改为 4；代码提示（回归基准）29.3 → 39.8 tok/s。

# 草稿长度按置信度自适应（T10.7）

- 置信度：MTP 起草时在 argmax 之后用 `lse_partial`（128 组，在线 max / Σexp）与 `conf_final` 求词表 log-sum-exp，写出草稿 token 的概率 c。三个提示（短问答、3543 token 长文、代码）上限 7 的草稿：c ∈ [0.99, 1] 接受率 0.99，[0.95, 0.99) 0.96，[0.9, 0.95) 0.81，[0.8, 0.9) 0.73，[0.7, 0.8) 0.62，[0.5, 0.7) 0.44，< 0.5 约 0.28（只计前面草稿都被接受的位置）。
- 策略（`QwenGpu::adapt_drafts`）：每轮先起草 2 个；累计概率 P₂ ≥ 0.7 时再用一个命令缓冲起草到上限；验证长度 r = argmax (1 + Σ_{i≤r} P_i) ÷ (3.45 ms × 已起草数 + T_v(r + 1))，T_v 取本机实测（nb = 2–8：65 / 79 / 86 / 87 / 88 / 89 / 91 ms；无 `matmul2d` 时用批量 GEMV 的表）。首轮（`greedy_draft`）固定起草 2 个。
- 参数扫描（上限 7，短 / 长 / 代码提示 tok/s）：

| 首段 | 阈值 | 短 | 长 | 代码 |
|---|---|---|---|---|
| 固定 4（T10.6） | | 29.3 | 28.9 | 39.8 |
| 2 | 0.5 | 28.5 | 31.8 | 45.4 |
| 2 | 0.6 | 28.4 | 32.2 | 46.0 |
| 2 | 0.7（采用） | 29.3 | 31.9 | 45.7 |
| 2 | 0.8 | 28.7 | 31.0 | 45.8 |
| 3 | 0.6 | 28.0 | 31.0 | 45.3 |
| 4 | 0.7 | 29.1 | 31.4 | 44.8 |

- 回归基准代码提示 39.8 → 44.7 tok/s；端到端（serve）短 / 长提示 29.0 / 28.7 → 29.0 / 31.4 tok/s。
