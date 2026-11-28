# Qwen 预填充（M4）

## int8 激活 × 4-bit 权重 GEMM（T4.1）

内核：`src/kernels/gemm.metal` 的 `quant_act` 与 `gemm_q4`。

- 权重：MLX affine 4-bit（组 64，每组 scale、bias）。`matmul2d` 的 int4 是有符号数，mtw 转换时把每个半字节异或 8（存 q − 8），元数据 `q4: xor8`；解码 GEMV、批量 GEMV、嵌入在读权重字时异或回来（`v ^ 0x88888888`），单 token 解码速度不变（tg128 17.73 tok/s）。没有 `q4: xor8` 的旧权重加载时报错，要求重新转换。
- 激活：`quant_act` 每行一个线程组，可选先做 RMSNorm × 权重，再按每 64 个元素一组对称量化成 int8，记录 (scale, 组内量化值之和 × scale)。
- GEMM：每个线程组算 64×64 输出（4 个 SIMD 组，T0.3 中 int8×int4 最好的 tile），沿 K 每 64 个元素调用一次 `matmul2d`（int8 × int4，int32 结果），再在累加器上施加分块尺度：acc += P × (s_w · s_x) + (8 s_w + b_w) × Σx。每 8 组的尺度先放进线程组内存，元素坐标在 K 循环外算好。可选把结果加到输出上（残差）。

## 正确性

- `kernel_test`：随机权重与激活，参考实现用 GPU 量化后的 int8 激活精确重算，128×256×512 与 77×200×1024（不规则尺寸、带 RMSNorm、累加模式）最大相对误差 ≤ 1.9e-7；与浮点激活相比（96×320×5120，带 RMSNorm）为 0.69%，是 int8 激活量化误差。
- `batch_test`：真实权重（第 0 层输入投影 16480×5120），40 行随机隐状态，`gemm_q4` 与逐行 `gemv_q4_norm`（fp32 激活）相比最大绝对差 0.044，输出范围 10.8（0.41%）。

## 吞吐

`build/gemm_q4_bench`（每个形状连续调度 10 次，取 3 次最小值）：

| shape | M | N | K | TOPS | T0.3 int8×int4 peak | ratio |
|---|---|---|---|---|---|---|
| qwen ffn_up M=512 | 512 | 17408 | 5120 | 23.9 | 42.8 | 56% |
| qwen ffn_up M=2048 | 2048 | 17408 | 5120 | 23.9 | 41.4 | 58% |
| qwen ffn_down M=2048 | 2048 | 5120 | 17408 | 21.1 | 38.0 | 55% |
| qwen deltanet_in M=2048 | 2048 | 10240 | 5120 | 23.8 | 41.5 | 57% |
| qwen attn_q M=2048 | 2048 | 6144 | 5120 | 23.8 | 41.0 | 58% |

结论：约 21–24 TOPS，为 T0.3 同形状 int8×int4 峰值的 55%–58%，未达到 80%。

## 差距分析

| 实验（qwen ffn_up M=2048） | TOPS | 占峰值 |
|---|---|---|
| 沿 K 每 64 一次 `matmul2d`，int32 在算子内累加（multiply_accumulate），不读中间结果 | 32.7 | 79% |
| 每 64 读出结果，只做 acc += P × s_w（1 次转换 + 1 次乘加） | 27.0 | 65% |
| 每 64 读出结果，acc += P × (s_w · s_x) | 24.7 | 60% |
| 完整尺度与偏置项（采用） | 23.9 | 58% |

- 分段本身不是瓶颈：只分段、不读中间结果时为 79%。每 64 个 K 读出一次 int32 部分和，张量单元要等结果，向量单元做完尾处理才能发下一段，两者串行；即使尾处理只剩一次乘加也只有 65%。
- MLX 的尺度与偏置按组（64）变化，读出与施加尺度无法省掉：要在算子内跨组累加，权重得改成每行共用一个尺度，会改变数值，不再与 mlx-lm 对应。
- 未采用的尝试：两份部分和交替（下一段与本段尾处理重叠）45%；交替且每段重算坐标 17%；tile 64×64/sg2、128×64、64×128、128×128/sg8、128×128/sg4 分别为 29%、34%、35%、41%、6%。

## 全注意力预填充（T4.2）

内核：`src/kernels/attention.metal`。

- `attn_prep` 加了 token 维（网格 y）：一次调度对一段 M 个 token 做 q/k 的 RMSNorm、RoPE（位置 pos + y），把 K、V 写进 fp16 缓存；输入行步长 `stride`。逐 token 解码时 y = 0，行为不变。
- `attn_prefill`（T10.1 起）：线程组对应 (q 头, 32 行)，按 32 个位置一块走 K、V：QKᵀ（32 × 32，K = 256）与 P·V（32 × 256）用 `matmul2d`（fp32 Q × fp16 K、fp16 P × fp16 V，fp32 累加），每块的因果掩码与在线 softmax 在线程组内存里做。结果乘 sigmoid(gate) 直接写出。T4.2 原版是标量内核：线程组对应 (q 头, 16 行)，每个 SIMD 组逐位置读 K、V，给 4 行做在线 softmax。

## 正确性

`kernel_test`：CPU 参考 `attention_step` 逐 token 计算；`attn_prefill` 37 行（从位置 0 起）最大相对误差 3.4e-4，300 行（缓存里已有 290 个位置）3.7e-4（原标量版 3.3e-4、4.1e-4），容差 2e-3（fp16 KV 缓存）。

## 速度

`build/gemm_q4_bench` 尾部（24 个 q 头、4 个 kv 头、头维 256，从位置 0 起一段）：

| 行数 | 每层 ms | 每 token ms（16 个注意力层） |
|---|---|---|
| 512 | 3.21 | 0.100 |
| 2048 | 44.94 | 0.351 |
| 512（T10.1 `matmul2d`） | 0.81 | 0.025 |
| 2048（T10.1 `matmul2d`） | 8.31 | 0.065 |

pp2048 目标 520 tok/s 对应每 token 1.92 ms，注意力占 0.35 ms。

## DeltaNet 预填充（T4.3）

### 实测：核内顺序递归

`deltanet_fused` 在核内按 token 顺序递归，递归状态整段留在寄存器里，每段只读写一次（T3.2 起已支持任意 nb）。`build/gemm_q4_bench` 尾部，每层 48 个 value 头，每头一个 512 线程的线程组：

| token 数 | 每层 ms | 每 token ms（48 层） |
|---|---|---|
| 512 | 2.09 | 0.196 |
| 2048 | 8.58 | 0.201 |

正确性：`kernel_test` 的 “deltanet_fused 300 tokens/call x2”，与 CPU 参考逐 token 递归相比最大相对误差 5.9e-7。

### 分块并行形式（PRD 4.4 第 4 条）：估算

Gated DeltaNet 的分块形式（块长 C、UT 变换）：每块每头 5 个 C × C × 128 与 3 个 C × 128 × 128 的矩阵乘，C = 64 时每 token 每头约 9 万次乘加，48 头 × 48 层约 0.45 GFLOP/token，与顺序递归运算量同一量级；收益来自矩阵单元。

- 按 T0.3 的 `simdgroup_matrix`（fp16 输入）5.9 TFLOP/s 估算约 0.076 ms/token，比现有 0.20 ms/token 少约 0.12 ms（DeltaNet 时间的约 60%，预填充每 token 时间的约 4%）；块内乘积（KKᵀ、QKᵀ、注意力 × V′、T·(βK)、T·(βV)）不碰跨块状态，可走 `matmul2d` fp16 进一步加速。跨块状态按常见实现保留 fp32，只把 W·S、Q·S 的操作数取半精度；该做法的误差本条未测。单独的 fp32 `simdgroup_matrix` 吞吐本项目未测；全 fp32 的分块内核实测见下一小节。
- T4.3 当时未实现分块形式；后来复做实测慢于顺序递归，未采用（见下一小节）。预填充前向（T4.4）按段调用 `deltanet_fused`（nb = 段长）。

### 分块并行形式：复做实测（T6.6 续之后，未采用）

按门控 delta 规则的块形式（WY 表示，块长 64）实现过一遍：逐通道顺序卷积 → q、k 归一 → 每（头，块）并行算块内衰减累乘、QKᵀ 与 KKᵀ（simdgroup 矩阵乘）、(I + A)⁻¹（块内 64 行顺序前代，原地）、U = T·βV、W = −T·βΓK → 每头按值维分 4 组、各组把 128 × 32 的状态放线程组内存，逐块 Δ = U + W·S、O = (Γ⊙Q)·S + P·Δ、S = Γ_C·S + K̃ᵀ·Δ（全部 fp32 `simdgroup_matrix`，跨块状态与 W·S、Q·S 的操作数都是 fp32，未用半精度）→ 门控 RMS 归一输出。

正确性：与 `deltanet_fused`（顺序递归）从非零状态起比较，300 / 1000 个 token 的输出、末状态、卷积状态最大相对误差 1.3e-6 / 1.8e-6。

耗时（`gemm_q4_bench` 同一次运行，内核删除前，每层 48 个值头；与上表 2.09 / 8.58 ms 的差别是运行间波动）：

| token 数 | 顺序递归 ms/层 | 分块 ms/层 |
|---|---|---|
| 512 | 2.26 | 2.59 |
| 2048 | 8.55 | 9.32 |

第一版（块内前代逐元素读写显存、每头一个线程组扫描）更慢：3.21 / 12.38 ms。分段计时（各段单独提交，含提交开销，有波动）：块内求逆与 U、W 约 1.3 ms，跨块扫描约 0.8 ms，卷积与归一约 0.3–0.9 ms（512 个 token）。块内的 64 步顺序前代带屏障、跨块扫描逐块依赖，加起来不比每 token 一步、状态全在寄存器里的顺序递归快。顺序递归每 token 约 0.2 ms，占 Qwen 预填充每 token 约 2.76 ms 的 7%，即使分块快一倍，pp2048 也只从约 362 升到约 380 tok/s。

实测分块约 0.22 ms/token（9.32 / 2048 × 48），比上面按 fp16 估的 0.076 ms/token 慢约 3 倍。未采用，内核已删除（不留无用代码）；预填充继续用 `deltanet_fused`。

## 预填充前向与批大小扫描（T4.4）

`QwenGpu::prefill(toks, n, next)`：提示按段（`--prefill-chunk`，默认 512，上限 1024）一次前向。每段每层：

- `quant_act`（RMSNorm × 权重后按 64 一组量化成 int8）→ `gemm_q4` 输入投影；
- DeltaNet 层：`deltanet_fused`（nb = 段长，核内顺序递归，T4.3）→ 量化 → `gemm_q4` 输出投影加到残差；
- 注意力层：`attn_prep`（整段写 KV）→ `attn_prefill` → 量化 → 输出投影加到残差；
- FFN：`gemm_q4` gate_up → `quant_act` 的 SwiGLU 模式（读 gate、up 两半）→ `gemm_q4` down 加到残差。
- 带 MTP 时同一段里接着追平 MTP：嵌入 next[i]、`mtp_prep`（按行）、fc 与 MTP 层走同样的 GEMM 路径。
- 只支持 MLX 4-bit 融合矩阵；其他模型（IQ3_S）退回逐 token 前向。`--prefill-chunk 0` 也走逐 token 前向。

## 正确性

- `batch_test`：40 个 token，前 39 个用 prefill（段长 16 与 512）、第 40 个逐 token，与全程逐 token 的 logits 相比最大绝对差 0.113（范围 12.2），argmax 一致。
- `tests/check_spec_run.py 64`：推测与非推测输出逐字节相同（两边都走 prefill，MTP 由 prefill 追平）。
- `metine run --spec 2`，C++ LRU 提示：`--prefill-chunk 0` 与 512 都是 94 次验证、28.4/28.6 tok/s。
- int8 激活改变数值：贪心 256 个 token，`--prefill-chunk 512` 与 0（逐 token fp32 提示）相比，代码提示完全相同，冰箱提示从第 167 字节起不同，中文提示从第 741 字节起不同（A17）。

## 批大小扫描

`metine bench -m models/qwen3.8-27b-mtw -p 2049|4097 -n 1 --prefill-chunk N`：

| 段长 | pp2048 tok/s | pp4096 tok/s |
|---|---|---|
| 128 | 328.65 | – |
| 256 | 344.47 | – |
| 512 | 354.46 | 318.10 |
| 1024 | 357.42 | 318.41 |

结论：pp2048 357 tok/s、pp4096 318 tok/s，未达到 520；高于 llama.cpp（307），低于 MLX（411）。每 token 约 2.8 ms，其中 GEMM 约 2.27 ms（T4.1 约 24 TOPS，峰值的 57%），所以目标取决于 GEMM 吞吐。

## 提示缓存与状态快照（T4.5）

- `QwenGpu::snapshot(tokens, with_mtp)` 把状态拷进主机内存，`write_snapshot(path)` 写文件；`load_state(path, prompt, need_mtp)` 恢复。文件：头（魔数、位置、token 数、是否含 MTP、模型文件字节数），token 序列，再按固定顺序是每个线性层的当前槽号、当前槽的卷积状态与递归状态，每个注意力层（含 MTP 层）每个 kv 头位置 [0, pos) 的 K、V。缓冲区是 CPU 可见的共享内存，直接拷贝。魔数、长度、槽号、模型文件字节数不符时报错；文件不存在（ENOENT）、token 不是提示前缀、需要 MTP 而文件不含 MTP 时记为未命中，其他打开错误报错。DeltaNet 状态不能截断，只有整段前缀可复用。
- `metine run --prompt-cache FILE`：命中时恢复状态，只预填充剩余部分；处理完提示（不含最后一个 token）后拷一份状态到主机内存，生成结束后再写文件，写文件不计入首 token。命中且剩余（含最后一个 token）≤ 8 个且推测开启时，剩余 token 与第一个输出 token 合在一次批量前向里（`forward_batch` → 采样 → `spec_commit` 追平 MTP 并起草），此时不改写缓存文件。
- 预填充段 ≤ 8 行时走批量 GEMV 路径（T3.2），不走 GEMM（GEMM 按 64 行分块，几行时也要付一整块的计算）。
- `metine run`/`bench` 加载模型后先做一次预热前向（含 MTP）再复位：新进程第一次触碰映射的 15 GB 权重约 0.2 s，计入加载而不是首 token。首 token 计时从开始处理提示（含读缓存文件）起，到第一个输出 token。

## 测试

`tests/check_prompt_cache.py`（`--raw` 提示，3691 token 的文档 + 问题，贪心 32 token）：

| 情形 | 恢复 token | 首 token | 输出与不带缓存时 |
|---|---|---|---|
| 未命中（生成后写文件） | 0 | 12089 ms | 相同 |
| 完全命中 | 3691 | 93 ms | 相同 |
| 前缀命中，剩余 4 个 token（合并起步，不改写文件） | 3691 | 151 ms | 相同 |
| 同一前缀再次命中 | 3691 | 150 ms | 相同 |
| 前缀命中，剩余一整段问答（几十个 token） | 3691 | 358 ms | 相同 |

不带缓存时首 token 11677 ms。恢复 3691 个 token 的状态（415 MB 文件，在页缓存里）27 ms。

结论：命中且剩余 ≤ 8 个 token 时首 token ≤ 200 ms；剩余几十个 token 时为 358 ms，超过 200 ms，时间主要在短段 GEMM 预填充（按 64 行分块）。

对话模板下，在用户消息后追加文字时，旧 token 序列末尾的模板 token 不再是前缀，记为未命中；多轮对话的历史轮次才构成前缀。
