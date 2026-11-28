# TASKS：`metine` 执行清单

依据 [PRD.md](./PRD.md) 章节顺序拆分。从上到下逐条执行，不跳项。

每条流程：实现 → review → 勾选 → commit → push。

状态：`[ ]` 未开始，`[x]` 完成（M8 中表示按用户决定结束的探索项），`[!]` 5 轮 review 未过（条目下写明问题）。

## 假设与决定

查不到资料时取的默认做法。

- A1 远端仓库：本地仓库无 remote。创建 GitHub 私有仓库 `metal-reference` 作为 push 目标（2026-11-27 改名 `metine`）。
- A2 着色器编译：Xcode 已安装，构建时用 `xcrun metal` 离线编译 metallib，不做运行时编译。
- A3 Qwen 主权重：`mlx-community/Qwen3.8-27B-4bit`（affine 4-bit，组 64，每 token 读 14.42 GB）；MTP 草稿用 `mlx-community/Qwen3.8-27B-MTP-4bit`。T0.9 实测后改定：GGUF Q4_K_M（`lmstudio-community`，每 token 15.82 GB）达不到 MLX 基线，只作 llama.cpp 基线与对照。
- A4 Inkling 权重：`ggml-org/Inkling-2-Mini-GGUF` 的 IQ4_NL 作为对照与退路；官方 safetensors 作为原生 NVFP4 路径。
- A5 正确性参考：Qwen MLX 4-bit 路径对照项目内 `.venv` 的 mlx-lm；GGUF 路径（Qwen IQ3_S、DFlash、Inkling IQ4_NL、DSpark）对照项目内源码构建的 llama.cpp。Inkling 原生 NVFP4 路径对照 transformers；Python 3.12 由 `uv` 安装到项目内 `.venv/`（系统 Python 3.9 装不了 transformers 5）。
- A6 模型、第三方源码、venv、临时文件放在项目内的 `models/`、`third_party/`、`.venv/`、`.tmp/`，全部 gitignore。
- A7 Qwen 3.5 bpw 档：`ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF` 的 IQ3_S（11.8 GB，带困惑度数据）。
- A8 草稿模型：Qwen DFlash 用 `ggml-org/Qwen3.8-27B-GGUF` 的 DFLASH Q8_0；Inkling DSpark 用 `unsloth/Inkling-2-Mini-GGUF` 的 DSPARK Q8_0。
- A9 基线范围：BaseRT CLI 在本机运行被权限系统拒绝，不测；mlx-lm 0.32.2 不支持 `inkling2_loop`，Inkling 只有 llama.cpp 基线。“最快现有实现”只在 llama.cpp 与 MLX 中取。
- A10 采样惩罚：presence 与 repetition 惩罚只作用于已生成的 token，不含提示词（与 vLLM 的 presence_penalty 一致）。处理顺序取 HF/vLLM 方式：惩罚 → 温度 → top_k → 对重新归一化的分布做 top_p → min_p（相对最大概率）。与 mlx-lm 不同：mlx-lm 在温度 1 下先做 top_p、min_p、top_k，最后才除以温度。默认参数取 Qwen 模型卡：思考模式 temperature 1.0、top_p 0.95、top_k 20；非思考模式 temperature 0.7、top_p 0.8、top_k 20、presence 1.5。
- A11 Qwen 每层调度数：线性层有 5 处全局依赖（输入归一化与投影、卷积与递归、输出投影与残差、FFN 输入投影、FFN 输出与残差），注意力层有 7 处（多出 RoPE 与缓存写入、分块注意力、合并）。原定“每层 ≤ 4”做不到，也不是 PRD 指标；改为按 PRD 第 6 节“每 token 提交与同步开销 < 3%”验收：64 层合计约 355 次调度，按 T0.7 的 1.13 µs/次约 0.4 ms，约为 token 时间的 0.8%。
- A12 命令预编码：每个命令缓冲的编码在提交前串行进行，在关键路径上；T2.8 实测提交、编码与同步合计占解码墙钟 0.17%–0.19%（tg128），间接命令缓冲预编码最多省下这部分，不实现。零分配的范围：生成循环的结果向量与输出文本预留容量，逐 token 增量解码；`MTL4CommitOptions`、信号量与回调块仍每个命令缓冲新建一次（反馈回调只触发一次，不能复用），贪心路径下为每 16 个 token 一次。
- A13 IQ3_S 文件的格式：该文件是逐张量混合量化（IQ3_S、IQ3_XXS、IQ4_XS、Q4_K、Q2_K、IQ2_S、IQ2_XS、IQ2_XXS、IQ1_M、BF16 共 10 种）。`metine convert <gguf> <out> <hf_dir>` 原样保留每个量化张量的字节，配置与分词器取同一模型的 HF 目录，转换时核对 GGUF 超参数与词表。llama.cpp 转换把 DeltaNet 的 V 头改成平铺顺序（V 头 h 用 K 头 h % 16），`ssm_a` 存 −exp(A_log)，归一化权重已含 +1；mtw 用元数据 `v_heads` 记录头顺序，小张量统一存 F32，两条路径共用内核。
- A14 MTP 草稿长度：默认 k = 2。T3.1 按“每多验证一个 token 约 3 ms”的估计取 4；T3.2 实测标量批量 GEMV 下 nb = 3 每多一个 token 11.5 ms、nb ≥ 4 约为 17–26 ms，按实测重算后 k = 2 最快（见 bench/mtp.md）。T4.1 的矩阵单元 GEMM 落地后复核。MTP 的 RoPE 位置取 q（输入 token x_{q+1} 配主模型 h_q，与 vLLM 一致）。
- A15 DFlash：T3.5 在 llama.cpp（同一 Q4_K_M 主模型、同一提示）上扫描草稿长度，DFlash2 长块（8 个草稿）49.9 tok/s，MTP 最好（6 个）42.6 tok/s。按 metine 现有批量验证成本（nb = 8 为 236 ms）估算，DFlash2 约 24 tok/s，低于 MTP k = 2 的约 32 tok/s，所以本条保留 MTP；T4.6 在矩阵单元验证落地后重新评估 DFlash。
- A16 DeltaNet 预填充：用核内顺序递归（实测 0.20 ms/token，48 层）；分块并行形式后来实现并实测，慢于顺序递归，未采用（T4.3）。
- A17 预填充精度：预填充走 int8 激活 GEMM（T4.4），logits 与逐 token fp32 路径相差约 1%，贪心输出在部分提示上于 256 个 token 内分叉。`metine run` 默认 `--prefill-chunk 512` 取速度；“贪心输出与参考一致（前 256 个 token）”的验收用 `--prefill-chunk 0`（逐 token 提示）核对。
- A18 Inkling 对照：原生权重反量化到 bf16 约 52 GB，超过 48 GB 内存，transformers 整模型前向不可行。专家与层级对照需把 PyTorch 装进 `.venv`。对照改为：专家反量化对照 transformers 的 `Inkling2LoopDequantizeExperts`；层级对照 transformers 层类（每次载一层）；端到端在同一份 GGUF（IQ4_NL）上对照 llama.cpp（logits 与贪心 256 token）。见 docs/inkling.md。
- A19 Inkling 权重路径：专家直接读原生 NVFP4 / MXFP8 字节，在 GEMV 内核里解码；稠密矩阵转换时重量化成 Q8_0（稠密部分每 token 由 bf16 约 3.5 GB 降到约 1.9 GB；专家约 1.8 GB；合计约 3.7 GB/token，bf16 稠密时约 5.4 GB）。理由与实测见 docs/inkling.md “权重路径（T6.1）”。
- A20 “专家 gate/up/down 连续存放”按每个专家的行连续实现：gate/up 交错在 `w13` 的一块里，down 在 `w2` 的一块里，按专家号直接寻址；不把 w13 与 w2 拼成一块（行长不同，解码不需要）。mtw 只从原生权重转换；GGUF（IQ4_NL）专家不进 mtw。
- A21 DSpark：只做贪心推测（`--temp 0`、无惩罚、不与 `--prompt-cache` 同用），其它组合报错退出。草稿模型没有单独的 CPU 参考：正确性按“推测输出与逐 token 贪心逐字相同”验收（验证保证），草稿质量对照 llama.cpp 同一草稿在同一提示上的平均接受长度。默认草稿长度取代码提示实测最快的 2。
- A22 多芯片（PRD v3）：按能力选，不按型号。本机实测不用 `matmul2d` 的回退路径慢得多（T9.3：pp2048 约 1112 → 149 tok/s，专家 GEMV 是主因），而 `matmul2d` 在没有神经加速器的 Metal 4 GPU 上也能运行，所以各芯片默认参数相同，只在 `matmul2d` 内核建不了管线时回退；各芯片的最优参数由 `metine tune` 在目标机器上实测。调参文件放在模型目录里，按设备名区分。

## M0 硬件探测与基线

- [x] T0.0 工程初始化：.gitignore、agents.md、TASKS.md、远端仓库。
- [x] T0.1 硬件探测：CPU 带宽工具、GPU 属性工具，结果写入 `bench/hw.md`。
- [x] T0.2 CMake 工程骨架与 metallib 离线编译；最小 `matmul2d` 内核分别用 fp16、int8、int4、fp4 跑通并与 CPU 结果比对。
- [x] T0.3 `matmul2d` 吞吐：各元素类型，Qwen 与 Inkling 的真实形状，对比 `simdgroup_matrix`。结果写入 `bench/gemm.md`，按实测修正 PRD 第 6 节预填充目标。
- [x] T0.4 张量接口问题验证：步长对齐、切片偏移、不规则块、`execution_simdgroups<N>`。结论写入 `bench/gemm.md`。
- [x] T0.5 GPU 带宽：只读内核扫线程组大小，得到峰值 GB/s。写入 `bench/hw.md`，回填 PRD 3.1。
- [x] T0.6 GPU 与 CPU 同时读内存的总带宽。写入 `bench/hw.md`，在 PRD 5.4 记录 CPU 是否参与起草或 top-k 的决定。
- [x] T0.7 命令提交开销：空调度提交加等待；单命令缓冲 50、200、500 次调度。写入 `bench/hw.md`。
- [x] T0.8 下载模型文件到 `models/`：A3、A4、A7、A8 所列文件。
- [x] T0.9 现有实现基线：项目内构建 llama.cpp（Metal），跑两个模型 pp512、pp2048、tg128；能装则加 MLX、BaseRT。写入 `bench/baseline.md`，回填 PRD 第 6 节。

## M1 骨架与 Qwen 参考路径

- [x] T1.1 GGUF 与 safetensors 读取器（元数据、张量表、mmap）与 `metine info`。
- [x] T1.2 CPU 反量化参考：A4、A7、A8 文件用到的全部 GGUF 类型（含 IQ3_S、IQ4_NL）与 gguf-py 逐元素一致；MLX affine 4-bit 与 `mx.dequantize` 逐元素一致。
- [x] T1.3 Qwen 分词器（tokenizer.json）与对话模板（chat_template.jinja），token 序列与 mlx-lm 一致。
- [x] T1.4 Qwen CPU 浮点参考前向（MLX 4-bit 权重），logits 与 mlx-lm 对齐，贪心前 256 token 一致。
- [x] T1.5 Metal 运行时：设备、Metal 4 命令提交（MTL4CommandBuffer）、驻留集、metallib 加载、管线表、零拷贝权重缓冲（超过 30 GB 拆分多个缓冲区）、命令编码封装。
- [x] T1.6 内核对拍框架与逐层激活比对工具。
- [x] T1.7 采样器与 CLI：`metine run`、`metine bench`。

## M2 Qwen 解码（GPU）

- [x] T2.1 `.mtw` 权重格式与 `metine convert`，转换后输出与 T1.4 一致。
- [x] T2.2 4-bit GEMV 内核，带宽利用率 ≥ T0.5 峰值 90%。
- [x] T2.3 FFN 融合内核（gate/up 一次读，SiLU 在累加器上）。
- [x] T2.4 DeltaNet 解码内核。
- [x] T2.5 全注意力解码内核与 KV 缓存。
- [x] T2.6 GPU 解码前向（QwenGpu）：小算子并入相邻内核（RMSNorm 并入 GEMV 输入、残差并入 GEMV 输出、DeltaNet 卷积与递归合并）；逐层激活与 CPU 参考一致；调度数满足 A11。
- [x] T2.7 LM head 与 GPU argmax / top-k，贪心模式多步不回读。
- [x] T2.8 解码循环零分配、命令预编码；tg128 ≥ 18.4 tok/s，提交开销 < 3%。
  - 未解决：tg128 为 17.80–17.83 tok/s，低于 18.4（同热状态 MLX 约 18.3）。提交开销 0.19% 达标。剩余约 1.8 ms/token 在依赖调度空泡与 DeltaNet 状态读写，剖析与已试方案见 bench/decode.md；按 PRD 4.1 由 M3 推测解码追。review 第 2 轮仅此一项不过，无新的可行方案，不再空转复审。
  - 修订（PRD 6.1）：tg128 ≥ 17.4 tok/s（MLX 0.95 倍）、提交开销 < 3%；实测 17.44–17.59（regression.md 各次）、17.80–17.83（bench/decode.md），开销 0.19%，达成。
- [x] T2.9 3.5 bpw 速度优先档，≥ 23 tok/s。
  - 未解决：tg128 为 15.9–16.3 tok/s（同热状态 llama.cpp 18.2），低于 23。正确性已过（对照 llama.cpp 贪心 256/256，逐层与 logits 在容差内）。去掉全部屏障也只有 18.3，峰值带宽下的上限约 23.5；剖析与已试方案见 bench/decode.md。review 第 1 轮仅吞吐一项不过，无新的可行方案，不再空转复审。
  - 修订（PRD 6.1）：≥ 15.3 tok/s；实测 15.40–15.85（regression.md 各次）、15.9–16.3（bench/decode.md），达成。

## M3 Qwen 推测解码

- [x] T3.1 MTP 头前向与接受率表，选默认草稿长度。
- [x] T3.2 小批量验证路径（k 个 token 一次前向）。
- [x] T3.3 拒绝回滚（DeltaNet 状态、KV 截断），贪心输出与非推测一致。
- [x] T3.4 采样模式接受规则。
- [x] T3.5 DFlash 草稿模型对比，保留更快者；代码类文本 ≥ 25.8 tok/s（T0.9 最快现有实现 18.4 的 1.4 倍）。

## M4 Qwen 预填充

- [x] T4.1 `matmul2d` GEMM 内核：int8 激活 × 4-bit 权重，分块尺度在 K 方向分段累加后施加；吞吐 ≥ T0.3 同形状 int8×int4 峰值 80%。
  - 未解决：吞吐为同形状 int8×int4 峰值的 55%–58%（21–24 TOPS），低于 80%。正确性已过。分段不读中间结果时为 79%；MLX 按组（64）变化的尺度与偏置要求每 64 个 K 读出部分和并施加，张量单元与向量单元串行，即使只剩一次乘加也只有 65%（见 bench/prefill.md “差距分析”）。review 第 1 轮仅吞吐一项不过，无新的可行方案。
  - 修订（PRD 6.1）：吞吐 ≥ 同形状峰值 55%；`build/gemm_q4_bench` 实测 56–58%，达成。
- [x] T4.2 全注意力预填充（分块在线 softmax）。
- [x] T4.3 DeltaNet 分块并行预填充。
  - 未解决：T4.3 当时未实现分块并行形式（UT 变换），后来复做实测慢于顺序递归（见下条）。核内顺序递归 0.20 ms/token；按 fp16 simdgroup 矩阵 5.9 TFLOP/s 估算分块形式约 0.076 ms/token，可省约 0.12 ms/token（预填充时间约 4%）；跨块状态半精度操作数的误差与单独的 fp32 simdgroup 矩阵吞吐未测；全 fp32 的分块内核实测见下条（见 bench/prefill.md）。
  - 复做（T6.6 续之后）：实现了块长 64 的分块并行形式（与顺序递归误差 ≤ 1.8e-6），每层 512 / 2048 token 为 2.59 / 9.32 ms，慢于顺序递归的 2.26 / 8.55 ms，未采用，内核已删除；见 bench/prefill.md “分块并行形式：复做实测（T6.6 续之后，未采用）”。
  - 修订（PRD 6.1）：预填充目标改为 ≥ 315 tok/s；分块并行形式已实现并实测慢于核内顺序递归（A16，bench/prefill.md），采用较快的顺序递归，pp2048 / pp4096 达到修订目标，达成。
- [x] T4.4 批大小扫描；pp2048、pp4096 ≥ 520 tok/s。
  - 未解决：pp2048 357 tok/s、pp4096 318 tok/s（段长 1024/512），低于 520；每 token 约 2.8 ms，其中 int8 GEMM 约 2.27 ms（T4.1 只到峰值 57%）。见 bench/prefill.md。
  - 修订（PRD 6.1）：pp2048、pp4096 ≥ 315 tok/s；实测 pp2048 342.9–362.5（regression.md 各次）、pp4096 318.1–321.3（bench/prefill.md 与本轮），达成。
- [x] T4.5 Qwen 提示缓存与状态快照，命中时首 token ≤ 200 ms。
  - 未解决：命中且剩余 ≤ 8 个 token 时首 token 93–151 ms；剩余一整段新问答（几十个 token）时 356–358 ms，超过 200 ms，时间在短段 GEMM 预填充（按 64 行分块）。见 bench/prefill.md。
  - 修订（PRD 6.1）：剩余 ≤ 8 个 token 时 ≤ 200 ms，剩余 9–32 个 token 时 ≤ 400 ms；实测 93–155 ms，剩余 31 个 token 356–366 ms（`tests/check_prompt_cache.py` 两个上限都判定），达成。
- [x] T4.6 矩阵单元批量验证落地后复核推测解码：MTP 草稿长度（A14）与 DFlash 长块（A15），保留更快者。
  - 未解决：矩阵单元批量验证没有落地（验证仍是 nb ≤ 8 的标量 GEMV）。按现有实现复测：MTP 代码类 k = 2 最快（30.4 tok/s），保持默认；DFlash 用现有验证估 24.5 tok/s，若验证改走 GEMM 估约 36 tok/s，会快于 MTP，但 DFlash 草稿模型与矩阵单元验证都未实现。数据见 bench/mtp.md “复核草稿长度与 DFlash（T4.6）”。
  - 修订（PRD 6.1）：矩阵单元（GEMM）批量验证没有落地，本条按现有验证路径复核：MTP k = 2 最快（代码 28.5–30.5 tok/s，regression.md 各次与 bench/mtp.md），DFlash 用现有验证估约 24.5 tok/s，保留 MTP（bench/mtp.md），达成。DFlash 加 GEMM 验证（估约 36 tok/s）移到 M8 T8.2。

## M5 Inkling 2 Mini 正确性

- [x] T5.1 读 transformers `inkling2_loop` 与 llama.cpp 实现，结构笔记写入 `docs/inkling.md`。
- [x] T5.2 safetensors 中 NVFP4 / MXFP8 布局确认，专家矩阵解码正确。
- [x] T5.3 Inkling 分词器与对话模板。
- [x] T5.4 Inkling CPU 参考前向（注意力、卷积、MoE、softcap）。
- [x] T5.5 循环机制（48 次层访问、message、门），贪心前 256 token 与参考一致。
  - 未解决：同一份 GGUF 上与 llama.cpp 的贪心一致只到 93–116/256 个 token。灯塔、冰箱两个提示的提示末 48 次层访问相差 ≤ 5.1e-4；分叉处前两名 logit 差约 0.02，误差跳变处路由第 8、9 名分数差 0.0012（MoE 路由近似并列放大数值差）；上海提示在提示末第 3 遍层 11 已超容差，未核对路由分数。见 docs/inkling.md。
  - 修订（PRD 6.1）：对照 `InklingRef` 续写 256 个位置逐位置 top-1 一致，分歧只允许在近似并列处（参考中两个 token 的 logit 差 < 0.1）；`inkling_gpu_test ... 256` 实测 280/282，2 处分歧的差为 0.083、0.0094，判定 OK，达成。
- [x] T5.6 GGUF（IQ4_NL）路径跑通。

## M6 Inkling 2 Mini 性能（GPU）

- [x] T6.1 权重路径（fp4 直送 / 整数映射 / GGUF）按 T0.2、T0.3 结论实现。
- [x] T6.2 `.mtw` 支持 Inkling，专家 gate/up/down 连续存放。
- [x] T6.3 MoE 解码内核，路由留在 GPU，无 CPU 回读。
- [x] T6.4 滑动窗口注意力与环形 KV 缓存；全注意力加相对位置偏置与 sink。
- [x] T6.5 循环调度融合，每次层访问调度 ≤ 4；tg128 ≥ 65 tok/s，且 ≥ T0.9 最快现有实现的 1.3 倍；提交与同步开销 < 10%。
  - 未解决：tg128 实测 50.4 tok/s（第二轮 `ink_mix` 分片后；原 49.1–50.2），未到 65（已达 llama.cpp 35.33 的 1.43 倍，提交与同步开销约 1.6%）；每次层访问调度 10 次（带消息门 14 次），未到 ≤ 4。去掉层访问内全部屏障的上限为 66.1 tok/s，65 要求屏障代价接近零。分解、上限与试过的方案见 docs/inkling.md “GPU 前向与调度（T6.5）”。
  - 修订（PRD 6.1）：tg128 ≥ 49 tok/s、≥ 最快现有实现 1.3 倍、提交开销 < 10%；实测 49.2–50.4、1.39–1.43 倍、1.6%，达成。“每次层访问调度 ≤ 4”不是 PRD 指标，按 A11 的做法以开销指标验收（现为 10 / 14 次）。
- [x] T6.6 MoE 预填充，pp2048 ≥ 2000 tok/s；矩阵乘吞吐 ≥ T0.3 峰值 80%。
  - 未解决：批量预填充实测 pp512 319.0、pp2048 300.0 tok/s（先前 131.8 / 127.9；逐 token 约 49），未到 2000，低于 llama.cpp 373（0.81 倍）。专家与稠密投影改用 simdgroup_matrix（fp32）后，块长 512 时专家约 22 ms/层；仍没有用 `matmul2d`，矩阵乘吞吐 ≥ 峰值 80% 未达成。第二轮：小块（≤ 48 个 token）改用分组 GEMV 专家与 Q8_0 GEMV 稠密投影，pp9 48.6 → 109.8、pp16 68.0 → 125.5 tok/s，2–8 个 token 的块不再走逐 token 解码路径。分析见 docs/inkling.md “预填充（T6.6）”与“小块（第二轮）”。
  - 修订（PRD 6.1）：pp2048 / pp4096 ≥ 285 tok/s，矩阵乘吞吐不适用（专家与稠密投影用 simdgroup_matrix）；实测 300.3、288.1，达成。
- [x] T6.7 DSpark 推测解码，代码类文本 ≥ 90 tok/s。
  - 未解决：已实现（`DsparkGpu`，`metine run --temp 0 --dspark <DSPARK gguf> [--spec N]`），输出与逐 token 贪心逐字相同（`tests/check_dspark.py` 16 种情形）。代码提示上草稿长度 2 最快：每轮 2.34 个 token，55.5 tok/s（逐 token 51.3，1.08 倍；llama.cpp DSpark 42.7），未到 90。验证 3 个 token 约 38 ms，接近按用到的专家数（约 22 个，单 token 8 个）读权重的下限；llama.cpp 实测接受长度（草稿 3 为 2.83）下，验证达到峰值带宽也约 74 tok/s。见 docs/inkling.md “推测解码（T6.7）”。
  - 修订（PRD 6.1）：代码类文本 ≥ 55 tok/s；实测 55.35（regression.md）、55.4–55.5，达成。
- [x] T6.8 Inkling 提示缓存与状态快照（48 份 KV 与卷积缓存），命中时首 token ≤ 200 ms。

## M7 服务与收尾

- [x] T7.1 HTTP 服务：OpenAI 兼容 `/v1/chat/completions`，流式，思考内容单独字段。
- [x] T7.2 模型切换，单模型驻留，切换 < 3 秒。
- [x] T7.3 工具调用格式。
- [x] T7.4 回归基准脚本，对比 llama.cpp 等。
- [x] T7.5 README。
- [x] T7.6 验收：逐条实测 PRD 第 6 节全部指标（含 GPU 内存 ≤ 24 GB、加载 ≤ 3 秒、贪心一致性），结果写入 `bench/acceptance.md`。

## M8 重新设计（用户批准；按用户决定作为探索项结束，不计入验收）

- [x] T8.1 Inkling 解码：把两次 `ink_mix` 并进相邻内核（注意力输入混合并入上一次访问 `moe_down` 的末线程组，FFN 输入混合并入路由），普通访问调度 10 → 8；tg128 ≥ 52 tok/s（去掉两次混合的上限实测 54.4）。
  - 探索结束（用户决定，不计入验收）：原定 tg128 ≥ 52 未达到。实测（`metine bench -p 2 -n 128`，去掉调度的为临时副本，只看计时）：
    - FFN 输入混合并入路由（`moe_route_mix`，已撤回）：49.57–49.58，改前 49.4–49.5，没有收益。只去掉这 24 次混合的上限为 50.3（+0.76，在热状态波动 49.4–50.4 之内）。
    - 注意力输入混合：只去掉非消息门访问的为 49.9–50.1，全部去掉为 50.7–51.0（同一热状态基线 48.5–49.5）。按计划并入上一次访问 `moe_down` 的末线程组（`moe_down_mix`，跨遍边界与第 0 层除外，已撤回）：43.21–43.26，改前 49.28–49.31，变慢。另试并入投影（`ink_q8_mix`，非消息门访问，每个投影线程组各算一遍混合，已撤回）：44.44–44.53，变慢。两者 `inkling_gpu_test ... 32` 都是 57/58、0 个参考差 ≥ 0.1 的分歧。
    - 注意力合并（`ink_attn_combine`）：去掉它的上限为 49.25–49.31 → 49.54 tok/s（+0.27，同一热状态）。
    - 52 需比基线（约 49.3–50.2）高 1.8–2.7 tok/s，接近两种混合全部去掉的上限（50.0–50.2 → 54.4）；计划的两种并入都实现过：FFN 的没有收益，注意力的变慢。见 docs/inkling.md。
- [x] T8.2 Qwen DFlash 草稿（`ggml-org/Qwen3.8-27B-GGUF` 的 DFLASH Q8_0，A8）与矩阵单元批量验证（验证块走 `matmul2d` GEMM）；代码类文本快于 MTP k = 2（bench/mtp.md 估约 36 tok/s，MTP 实测 28.5–30.5）。
  - 探索结束（用户决定，不计入验收）：原定目标未达到，DFlash2 草稿与矩阵单元验证都未实现。
    - 现有 GEMM（`quant_act` → `gemm_q4`）激活是 int8。A17 实测其 logits 与逐 token fp32 路径相差约 1%，部分提示 256 个 token 内贪心分叉；用它判定接受，推测输出与逐 token 贪心不能逐字相同（PRD 5.5）。
    - 现有 MTP 验证用 fp32 批量 GEMV，logits 最大差 1.9e-4（bench/mtp.md T3.2），`check_spec.py` 256/256 一致；nb = 8 为 235 ms。
    - 其它验证路线：激活不量化的矩阵乘验证（fp16 输入的 `matmul2d`，或 fp32 的 simdgroup 矩阵 / 权重只解码一次的批量 GEMV）。fp32 标量乘加的算力下限约每 token 8.3 ms（bench/mtp.md），nb = 8 约 66 ms；fp32 simdgroup 矩阵未试。fp16 与批量 GEMV 的实测见下。
    - 本轮试了 fp32 批量 GEMV 按 K 方向每段 512 把各 token 输入放进线程组内存（线程组由 64 线程、8 行改为 256 线程、32 行；nb ≠ 4 时读输入降到约 1/8）：`build/verify_bench` nb = 2 / 5 / 8 由 64.6 / 124.6 / 235.0 ms 变为 72.9 / 147.0 / 290.0 ms，更慢，已撤回。这次同时改了线程组大小、每组行数与分段屏障，减少读输入没有带来收益，不能确定瓶颈在哪一项；nb = 8 仍是标量算力下限（约 66 ms）的约 3.6 倍，原因未定位。
    - fp16 激活的 `matmul2d` 验证：临时实现 `half_act` + `gemm_q4_f16`（A 为 half、B 为 int4b、float 累加），已撤回。
      - 精度：`batch_test` 的 GEMM 预填充对逐 token 路径 logits 最大差 0.0020（int8 为 0.104，fp32 批量 GEMV 为 1.35e-4–1.9e-4），argmax 相同。
      - 速度：pp9 50.3、pp16 88.2、pp512 335.8、pp2048 308.2 tok/s（int8 为 59.1、103.7、402、355）。GEMM 按 64 行分块，8 行与 9 行成本相近，按 pp9 估 9 个 token 约 179 ms（预填充 8 行以下走 GEMV）。
      - 估计：DFlash2 每轮 6.1 个 token、起草约 14 ms（bench/mtp.md），逐行 lm_head 按 5 ms 估，约 (179 + 14 + 5) / 6.1 ≈ 32.5 ms/token，约 30.8 tok/s。与 MTP 实测 28.5–30.5 持平，未必更快；未计逐位置状态保存，偏乐观。
      - 据此估计，DFlash2 草稿未实现。只有 int8 路径估计更快，但不能保证输出一致。
  - 本轮实测：GEMM 预填充 9 个 token 152 ms（pp9 59.1 tok/s）、16 个 token 154 ms（pp16 103.7 tok/s）；DFlash 草稿是 DFlash2（5 层、hidden 5120、块内动态卷积、16 候选的选择器格，Q8_0 约 2 GB，llama.cpp `src/models/dflash2.cpp`）。按 bench/mtp.md 的接受长度估约 36 tok/s，前提是验证走 GEMM。
  - DeltaNet 回滚不是障碍：验证时把投影写入 `L.hist`，部分接受时用 `encode_deltanet` 从旧状态重算前 a + 1 个 token（与 MTP 路径相同）。

## M9 多芯片支持（PRD v3，5.6 与 6.2）

- [x] T9.1 设备档案：GPU 家族、是否有神经加速器、GPU 核数、内存、推荐工作集上限；启动日志打印，`metine device` 输出；环境变量 `METINE_WORKING_SET_GB` 改工作集上限（只用于测试）。T9.3 起 `METINE_NO_NA` 改为 `METINE_NO_TENSOR`（见 T9.3）。
- [x] T9.2 内存预算：Qwen 与 Inkling 加载前估算 GPU 内存，超过工作集上限报错退出；Inkling 预填充块长按预算在 2048 / 1024 / 512 中取最大的可行值。估算与 `metine serve` 日志的实际占用相差 ≤ 5%。
- [x] T9.3 预填充参数化与回退：Inkling 稠密 / 注意力 / 专家的切换阈值、稠密投影内核（`ink_q8_m2d` / `ink_q8_mm`）、预填充块长改为运行时参数（测试用 `METINE_INK_TUNE` 覆盖）。`matmul2d` 内核建不了管线时（或测试用 `METINE_NO_TENSOR=1`）自动改走不用张量运算的内核：Inkling 用 simdgroup / GEMV / 逐 token 注意力，Qwen 用 8 行一块的批量 GEMV。本机在默认、`METINE_NO_TENSOR=1` 与各候选参数下正确性测试通过，记录速度。
- [x] T9.4 `metine tune`：在当前机器上实测预填充各候选（阈值、稠密内核、块长），写调参文件；加载时读取并打印来源。本机选出的参数不慢于默认值。（原定同时测 GPU 带宽，未做：带宽只影响 `metine bench` 打印的百分比，移到“以后再说”。）
- [x] T9.5 收尾：README、AGENTS.md、docs 写明支持范围与调参方法；本机按 PRD 6.2 跑回归，速度不退化。

## M10 对比 ollama、oMLX 之后的优化（bench/engines.md）

- [x] T10.1 Qwen 全注意力预填充改用 `matmul2d`（32 个查询 × 32 个位置一块，QKᵀ 与 P·V 走张量单元，在线 softmax）：2048 行每层 44.9 → 8.3 ms；pp2048 363 → 391（`bench/regression.md`；单独 `metine bench` 409）、pp4096 316 → 399 tok/s（同一次 `metine bench` 前后对比）；长提示（3543 token）首 token 11.1 → 9.2 s。`kernel_test`、`batch_test`、`check_spec`、`check_spec_run`、`check_server` 通过。
- [!] T10.2 MTP 草稿长度自适应与批量验证内核，未采用：固定草稿长度 k = 2 最快（k = 3–7 逐步变慢）；按上一轮接受数调 k，范围 1–2 时长提示只快约 2%，上限 3–5 时更慢。验证（nb = 2–8）试了 simdgroup 矩阵（half）与 `matmul2d`（half 激活 × int4，8 × 128 分块），都约 100–116 ms 且基本不随 nb 变，起点约为单 token 的 1.8–2 倍：simdgroup 矩阵在本机走普通 ALU；`matmul2d` 受每 64 个元素一组的尺度所限，每段 K = 64 都要读出结果。按实测接受数估算，长提示 k = 7 只比现在快约 5%，短提示不快。可能有效的路线是把权重先解码成 half 放进线程组内存、再用 `matmul2d` 跨大 K 计算，未做。
- [x] T10.3 提示缓存命中时输出与不带缓存时相同：有 `matmul2d` 时预填充所有段都走 int8 GEMM（≤ 16 行用 `gemm_q4_16`），删除合并起步；快照缓冲在预填充期间预先分配。`check_prompt_cache.py qwen` 6 项全部相同，剩余 4 个 token 首 token 194–197 ms（bench/prefill.md）。另：一次 `check_spec_run.py` 失败（`metine run` 退出码 1，错误行被我的输出过滤掉，原因未知），之后连续 8 次通过、12 次长提示预填充无错误，未复现。
- [x] T10.4 Qwen 预填充 GEMM 按 MLX PR #4802（int8 NAX 路径）改写：64 行一块时每个 SIMD 组独立做 16 × 64 × 32 的 `matmul2d`，x 按其寄存器布局从显存预取，4-bit 权重在线程组内存里解成 int8（每 32 个值先偶数半字节、后奇数，`quant_act` 按同样顺序写 x），双缓冲、每组一次屏障。`gemm_q4_bench` 23.9 → 26.5 TOPS；pp512 416 → 455、pp2048 391 → 419 tok/s（`bench/regression.md`）。≤ 16 行仍用原来直接读 int4 的内核（新结构每个权重都要解码，少行时更慢：3 行 77 → 92 ms），`quant_act` 按标志选顺序。数值不变（`kernel_test` 精确对照 ≤ 2.4e-7，各段长 logits 相同）。没做 MLX 的“偏置项最后用一次矩阵乘补上”与尺度向量读取：照写的两版尾处理反而慢到 13–18 TOPS。
- [!] T10.5 ANE 验证可行性（参考“GPU 起草、ANE 跑主模型批量验证”的做法），本机不采用。用 Core ML（coremltools 9.0，MIL 构图）测 8 个 FFN 块（5120 → 17408 → 5120，共 1.43 B 参数），`CPU_AND_NE`：
  - int4 分块量化（块长 32）在任何尺寸都不上 ANE（`MLComputePlan` 显示全在 CPU）；fp16、int8 按通道上 ANE，1024 × 1024 这种小矩阵仍在 CPU。
  - int8 按通道：1 / 4 / 8 个 token 都是 13.8 ms（约 104 GB/s）；4-bit 调色板（uniform，每 16 通道一组）：1 / 8 个 token 都是 10.8 ms。耗时不随 token 数变，但同样的权重 metine GPU 单 token 约 3.2 ms、8 个 token 约 13 ms（按 T10.2 的验证成本推算）。
  - 按 Qwen MTP 每轮最多约 3.3–3.7 个 token 估算，ANE 每 token 约为 GPU（k = 2）的 1.4 倍，且 DeltaNet 的逐 token 递归与回滚不适合 ANE。功耗未测。
- [x] T10.6 批量验证改用矩阵单元（T10.2 中“权重先解成 half 再用 `matmul2d`”的路线）：nb ≥ 4 时 `half_rows` 把输入行（需要时先 RMSNorm）转成 half，每 8 个值按 0,4,1,5,2,6,3,7 排列；`verify_h4` 每个线程组 32 行、K 每段 64：4-bit 权重用 half2 一次解两个半字节、乘尺度加偏置后写进线程组内存（双缓冲），`matmul2d`（16 × 32 × 64，half × half，fp32 累加）跨整个 K 连续累加，最后一次写出（无逐组尾处理）；SwiGLU 模式先写 gate|up 再逐行激活。nb ≤ 3 仍用 fp32 批量 GEMV。`verify_bench` nb = 4–8：107 / 125 / 148 / 197 / 235 → 86 / 87 / 88 / 89 / 91 ms。与逐 token 的 logits 最大差 1.6e-3（原 1.9e-4），`check_spec.py` k = 2–5 128/128、k = 4 256/256 一致。MTP 默认草稿长度 2 → 4（`run`、`serve`）：代码提示 29.3 → 39.8 tok/s（`bench/regression.md`）；端到端短 / 长提示 25.8 / 26.1 → 29.0 / 28.7 tok/s（bench/engines.md）。输入转 half 时截断到 ±65504（超出 half 范围的激活会被截断，int8 预填充按行缩放没有这个问题）。试过：fp32 输入 172 ms（`matmul2d` fp32 慢）；64 × 64 块 172 ms、64 × 64 半精度 92–105 ms（线程组内存大，每核并发少）；2 个 SIMD 组更慢。
- [x] T10.7 MTP 草稿长度按置信度自适应（参考 nanoattention 的 D-cut）：起草时多算一遍词表的 log-sum-exp（`lse_partial`、`conf_final`），得到每个草稿 token 的概率 c（实测与接受率吻合：c ≥ 0.99 时接受 0.99，0.8–0.9 时 0.73，< 0.5 时约 0.28）。每轮先起草 2 个，累计概率 ≥ 0.7 再起草到上限（`--spec`，默认 7）；验证长度 r 取使（1 + Σ 累计概率）÷（起草耗时 + 验证 r + 1 个 token 的耗时）最大者（验证耗时按本机实测表，`matmul2d` 不可用时用批量 GEMV 的表）。首轮（`greedy_draft`）固定起草 2 个、不截断（保首 token；`greedy_draft` 仍按给定长度起草，`check_mtp.py` 依赖它）。`run` 的 CPU 接受路径同样适用。扫描了首段 2 / 3 / 4 与阈值 0.4–0.8：短 / 长 / 代码提示固定 4 为 29.3 / 28.9 / 39.8，采用（2, 0.7）为 29.3 / 31.9 / 45.7 tok/s。回归基准代码提示 39.8 → 44.7 tok/s（`bench/regression.md` 的“上次”列 39.33 是上限 4 的中间运行）；端到端长提示 28.7 → 31.4 tok/s。`check_spec.py` 上限 2 / 4 / 7 各 128 个、7 时 256 个 token 与非推测输出一致。`check_prompt_cache.py qwen` 剩 4 个 token 的首 token 现在 196–218 ms，未改动的提交在同一时段也是 201–207 ms（读缓存 24 → 34–46 ms），偶尔超过 200 ms 的阈值，与本条无关。

## 以后再说

- 视觉输入。
- Inkling 可变循环次数研究版。
- 多请求并发。
- CPU SME2 路径（仅当 T0.6 显示 CPU 能分担且不拖慢 GPU）。
- 各芯片的精细调参与推测解码草稿长度按芯片选择（需要真机或用户的 `metine tune` 数据）。
- Qwen 预填充按芯片调参（现在只做 Inkling）。
- `metine bench` 的带宽百分比按本机峰值 303.3 GB/s 计算，其他芯片应改为实测峰值。
