# Inkling 2 Mini 结构笔记（T5.1）

来源：transformers 5 `models/inkling2_loop/modeling_inkling2_loop.py`、`configuration_inkling2_loop.py`、`conversion_mapping.py`（`inkling2_loop_text`）、`core_model_loading.py`（`Inkling2LoopDequantizeExperts`、`Inkling2LoopMergeMessageQueries`、`Interleave`）；llama.cpp（abca692）`src/models/inkling2.cpp`、`inkling2-loop.cpp`；`models/thinkingmachines__Inkling-2-Mini/config.json` 与 safetensors 头。只记文本模型，视觉塔不做。

## 尺寸

| 项 | 值 |
|---|---|
| hidden | 2304 |
| 物理层 | 24；层 i 为全注意力当 (i + 1) % 6 == 0（5、11、17、23），其余 20 层为滑动窗口注意力 |
| 注意力头 | q 24、kv 8（两种层相同），头维 128；无 RoPE，位置靠相对位置偏置 |
| 滑动窗口 | 1024（距离 0..1023） |
| 相对位置 | d_rel 16，范围 1024（滑动层取窗口 1024，全注意力层取 rel_extent 1024），超出范围偏置为 0 |
| MoE | 128 个专家，每 token 8 个，专家中间维 1152，无共享专家，路由缩放 8 |
| 卷积 | 核长 4，每层 4 组状态：K、V、注意力输出、FFN 输出 |
| 循环 | 核心层 [6, 18) 共 12 层，3 遍；每 token 层访问 6 + 36 + 6 = 48 次；门秩 64 |
| 残差块 | 每 6 层一块（层号 % 6 == 0 为块边界） |
| 词表 | 201024（嵌入与 unembed 按此存），有效 200058；输出 logits 取前 200058 |
| eps | RMSNorm 1e-6 |

## 一层的数据流（非循环层，transformers 记号）

设层输入 h，`blocks` 为之前各块的起点状态列表。

1. 注意力输入：层 0 直接用 h；其余层 `a = mix(blocks, h, attn_query)`。滑动层 1 个查询（q、k、v 共用），全注意力层 3 个查询（分别给 q、k、v）。
2. 输入归一化：滑动层 `n = RMSNorm(a; attn_norm)`；全注意力层 q、k、v 各自 `RMSNorm(·; q/k/v_input_norm)`。
3. 注意力（见下节）得到 o，再 `o = conv_post_attn(o)`。
4. 块边界（层号 % 6 == 0）：`blocks.append(h)`，残差流从 o 重新开始（r = o）；否则 r = h + o。
5. FFN 输入：`m = mix(blocks, r, mlp_query)`，`m = RMSNorm(m; mlp_norm)`，`f = MoE(m)`，`f = conv_post_mlp(f)`。
6. 输出 r + f。

模型入口：`x = RMSNorm(embed[token]; embed_norm)`。出口：`y = RMSNorm(mix(blocks, h, output_query); norm)`，`logits = softcap30(unembed · y)`，softcap_c(z) = c · tanh(z / c)。

### mix（块注意力残差）

`states = [unorm(b_0), …, unorm(b_{n-1}), unorm(cur)]`，unorm 为不带权重的 RMSNorm（eps 1e-6）。对每个学到的查询向量 q（fp32，长 2304）：`w = softmax(states · q / sqrt(2304))`，输出 `Σ w_j states_j`（输出是归一化后的状态的加权和）。

### 注意力

- `q = Wq n_q`（3072），每头先乘 `q_l2_clip.scale`（24 × 128），再做 L2 截断：`x · min(1, 22.627 / (|x| + 1e-6))`。
- `k = Wk n_k`（1024）→ 卷积（滑动层静态，全注意力层动态）→ 每头 L2 截断（22.627，无 scale）。
- `v = Wv n_v`（1024）→ 卷积 → 每头不带权重的 RMSNorm。
- 全注意力层：q 与相对状态 r 再乘 τ = 1 + 0.1 · log(max((pos + 1) / 8192, 1))。
- 相对位置偏置：`r = Wr n_q`（24 × 16），每头乘 `rel_l2_clip.scale` 后 L2 截断（阈值 8）；偏置 b[h, d] = r_h · proj[:, d]（proj 16 × 1024），d = q_pos − k_pos。
- sink：每头每 token 一个 logit `s = W_sink n_q`（24），只进 softmax 分母，值为 0。
- 分数 `q·k / sqrt(128) + b`，softmax（含 sink）后乘 v；GQA 每 3 个 q 头共享一个 kv 头。
- 输出门：`o = o ⊙ sigmoid(W_gate n_q)`（3072），再 `Wo`（2304 × 3072）。

### 短卷积

- 静态（滑动层的 K、V，及所有层的注意力输出、FFN 输出）：conv1d 权重 [C, 1, 4]，因果，`w[3]` 乘当前 token、`w[0]` 乘 3 步前；`out = (conv(x) + x) / sqrt(5)`。
- 动态（全注意力层的 K、V）：`static_w` [4, C]，下标为回溯距离（0 是当前 token）；每 kv 头另有 4 个 token 相关的抽头 `weight_proj · n`（[8 × 4, 2304]，行号 = 头 × 4 + 回溯距离，距离 0 是当前 token；输入是该投影的输入 n_k 或 n_v），与静态抽头相加；`out = (conv(x) + x) / 3`（sqrt(2·4+1)）。
- 每次层访问（含每一遍循环）有自己的卷积状态与 KV 缓存。

### MoE

- 路由（fp32）：`logits = W_r m`（128），`s = sigmoid(logits)`；按 `s + bias` 取前 8；权重 = 选中的 s 归一化（和 + 1e-20）× 8。
- 专家：`gu = W13 m`（2 × 1152），gate = 前半、up = 后半（检查点里按行交错：偶数行 gate、奇数行 up）；`act = softcap4(gate) · sigmoid(gate) · softcap25(up)`；`out = W2 act`；按路由权重 fp32 累加。

## 循环

- 前段：层 0..5 正常。
- 第 1 遍：层 6..17 正常（与非循环层相同）。
- 第 p 遍（p = 1, 2，即第 2、3 遍）：从前段输出与前段的 `blocks` 重新开始；上一遍的“bank” = 上一遍在前段之后追加的块（去掉核心第一个块边界追加的那个）加上上一遍的最终输出。对核心层 j，`msg = mix(bank, prev_out, message_query[j])` 给 4 个消息（q、k、v、mlp）。
- 带消息的层：注意力输入 a（全注意力层为 3 路）分别过门 `ctrl(x, msg) = (1 − tanh(W_f z)) ⊙ x + tanh(W_g z) ⊙ msg`，`z = W_d [unorm(x); unorm(msg)]`（W_d 64 × 4608 按 bf16 计算，输入先转 bf16；W_f、W_g 2304 × 64 按 fp32 计算；检查点里三者都是 bf16）。滑动层因此 q、k、v 输入不同，各自再 `RMSNorm(attn_norm)`。FFN 输入 m 在 RMSNorm 前同样过 mlp 门。
- 后段：层 18..23 正常，接在最后一遍的输出与 `blocks` 后面。
- 消息查询：检查点 `middle_cycle_cross_pass_queries`（24 × 2304，每层 [q, mlp]）与 `middle_cycle_cross_pass_kv_queries`（每层 [k, v]），合成每层 (q, k, v, mlp)。

## 权重

### safetensors（`thinkingmachines/Inkling-2-Mini`，原生）

| 张量 | 形状 / 类型 | 用途 |
|---|---|---|
| `embed.weight`、`unembed.weight` | [201024, 2304] bf16 | 嵌入、输出 |
| `embed_norm`、`norm` | [2304] bf16 | 嵌入后、输出前 RMSNorm |
| `attn_res.attn_queries.{i}` | [2304] f32；全注意力层（i + 1 = 5、11、17、23）为 [3, 2304] | 层 i + 1 的注意力 mix 查询（全注意力层依次给 q、k、v） |
| `attn_res.mlp_queries.{i}`、`output_query` | [2304] f32 | FFN mix 与输出 mix |
| `layers.i.attn.wq_du / wk_dv / wv_dv / wo_ud / gate_attn / wr_du / attn_sink_proj` | bf16 | q、k、v、o、输出门、相对状态、sink |
| `layers.i.attn.q_l2_clip.scale` [24, 128]、`rel_l2_clip.scale` [24, 16]、`rel_logits_proj.proj` [16, 1024] | bf16 | |
| `layers.i.attn.{k,v}_sconv.weight` [1024, 1, 4] | bf16 | 滑动层静态卷积 |
| `layers.i.attn.{k,v}_sconv.static_w` [4, 1024]、`weight_proj` [32, 2304] | bf16 | 全注意力层动态卷积 |
| `layers.i.attn_sconv`、`mlp_sconv` [2304, 1, 4] | bf16 | 注意力输出、FFN 输出卷积 |
| `layers.i.attn_norm` / `{q,k,v}_input_norm`、`mlp_norm` | bf16 | |
| `layers.i.mlp.gate.weight` [128, 2304] bf16、`gate.bias` [128] f32 | | 路由 |
| `layers.i.mlp.experts.w13_weight`、`w2_weight` | 见下 | 专家 |
| `layers.i.controllers.{attn,k,v,mlp}.{down,forget,gain}_weight` | bf16 | 核心层的消息门（attn 即 q） |

专家格式：

- 层 0..19：NVFP4。`w13_weight` U8 [128, 2304, 1152]（K = 2304，每字节 2 个 E2M1，低半字节是偶数下标），`w13_weight_scale` F8_E4M3 [128, 2304, 144]（每 16 个元素一个），每专家因子 `amax / outer_scale_denominator`（`w13_weight_amax` [128] f32，`…_denominator` [1] f32）。值 = E2M1 × 块尺度 × 专家因子。`w2` 同理，[128, 2304, 576] 与尺度 [128, 2304, 72]。
- 层 20..23：MXFP8。`w13_weight` F8_E4M3 [128, 2304, 2304]，`w13_weight_scale` U8 [128, 2304, 72]（每 32 个元素一个，2^(s − 127)）；`w2` [128, 2304, 1152]。

### GGUF（`ggml-org/Inkling-2-Mini-GGUF`，IQ4_NL，17.6 GB）

架构 `inkling2_loop`，元数据含全部超参数（滑动窗口模式、循环起止与遍数、门秩、softcap、log 缩放、clip 阈值、SITU β 4/25、专家权重缩放 8）。llama.cpp 把 4 组卷积状态放在一个状态缓冲里（通道偏移 0、kv、2kv、2kv + hidden），循环的每一遍占一组额外的“缓存槽”（槽 24..47），权重与物理层共享。

## 每 token 读量估算（解码）

- 注意力（bf16）：每层 Wq 7.1M + Wk 2.4M + Wv 2.4M + Wo 7.1M + gate 7.1M + Wr 0.9M 参数 ≈ 27M，约 54 MB；48 次访问约 2.6 GB。
- 专家：每次访问 8 个专家，NVFP4 每专家 w13 2304 × 2304 × 0.5625 B + w2 2304 × 1152 × 0.5625 B ≈ 4.5 MB，8 个 36 MB；48 次访问约 1.7 GB（MXFP8 层略多）。
- 路由、消息门、unembed（[200058 × 2304] bf16 约 0.92 GB）。
- MXFP8 层（20..23）专家多读约 0.12 GB，路由与消息门约 0.09 GB。
- 合计约 5.4 GB/token；按实测带宽 290 GB/s 上限约 53 tok/s（目标 ≥ 46）。

## 参考实现与对照方案（A18）

- 原生权重反量化到 bf16 约 26B 参数、52 GB（transformers 加载时把专家反量化成模型 dtype），超过本机 48 GB 内存，transformers 整模型前向不可行。下面第 1、2 项需要把 PyTorch 装进 `.venv`。
- 对照分三层：
  1. 专家反量化：用 transformers 的 `Inkling2LoopDequantizeExperts`（需 PyTorch，单个专家几 MB）与 metine 的 NVFP4 / MXFP8 解码逐元素比较。
  2. 层级：用 transformers 的层类，每次只载一层权重（约 2 GB），逐层喂同一隐状态，与 metine CPU 参考逐层比较。
  3. 端到端：metine 跑同一份 GGUF（IQ4_NL）与 llama.cpp 比 logits 与贪心 256 token（T5.5）；原生 NVFP4 路径与 GGUF 路径比 top-1 一致率。

## 专家解码（T5.2）

`src/dequant.cpp`：`fp8_e4m3`（E4M3FN：偏置 7，指数 0 为非规格数 m · 2⁻⁹，0x7F/0xFF 为 NaN）、E2M1 表、`dequant_expert_row(w, scale, factor, row, out)`。row 为展平后的行号（专家 × 行数 + 行）；factor 非空时按 NVFP4 解码（每专家 amax / outer_scale_denominator），为空时按 MXFP8 解码。`dequant_row` 也支持 F8_E4M3 张量。

`tests/check_inkling_dequant.py`：用 transformers 的 `Inkling2LoopDequantizeExperts`（输出取 fp32）对照，层 0、19（NVFP4）与层 20、23（MXFP8）的 w13、w2，专家 0、77、127，每个专家首、中、末三行，共 72 行逐位一致。比对在交错重排之前（检查点行序：w13 偶数行 gate、奇数行 up）。

## 分词器与对话模板（T5.3）

- 分词器：与 Qwen 共用 `Tokenizer`（字节级 BPE）。Inkling 的 `tokenizer.json` 无归一化，预分词为 o200k 风格的正则 + ByteLevel，`merges` 以 `[a, b]` 数组存放，`ignore_merges = true`（整段预分词结果在词表里时直接取该 id，不做合并）；两点已支持。60 个特殊 token 均为 special、无 strip 标志，按最长匹配切出。
- 对话模板：`render_inkling_chat(messages, effort)`，覆盖文本消息：每条消息 `<|message_{user,model,system,tool}|><|content_text|>…<|end_message|>`；助手消息若有思考内容先写 `<|content_thinking|>…<|end_message|>`，正文为空且有思考时不写正文段，助手消息末尾加 `<|content_model_end_sampling|>`；在第一条非 system 消息前插入 `<|message_system|><|content_text|>Thinking effort level: X<|end_message|>`（none 0、minimal 0.1、low 0.2、medium 0.7、high 0.9、xhigh/max 0.99，未指定为 0.9），全是 system 消息时放在末尾。模板没有生成提示段。工具声明与工具调用留到 T7.3。
- `tests/check_tokenizer.py inkling`：228 段文本（含 Inkling 特殊 token、缩写，以及 2 段含 `kwargs`、`yticks`、`について` 等整词 token 的文本：关掉 ignore_merges 时这 2 段编码不同，脚本先断言这一点）编码、解码往返，14 个对话（各档思考强度、只有 system、思考无正文、空正文）渲染与 HF `apply_chat_template` 逐字一致；`tests/check_tokenizer.py`（Qwen）仍全部通过。

## CPU 参考前向（T5.4）

`src/inkling_ref.cpp`（`InklingRef`）：按 token 逐个前向，fp32 计算，权重按行反量化（原生 safetensors 用 `dequant_expert_row` 与 bf16；GGUF 用 `dequant_row`）。同一类同时读原生目录与 GGUF（名称映射见“权重”节）：GGUF 的 conv 已是卷积顺序、全注意力层静态抽头已翻转，`attn_rel_bias` 为转置存放，gate_up 前半 gate、后半 up；原生的 w13 行交错，全注意力层 `static_w` 按回溯距离存放，消息查询由两张表合成 (q, k, v, mlp)。每次层访问（48 个）有自己的 K/V（所有位置，滑动层只读窗口内）与 4 组卷积状态。`visit(li, vi, h, blocks, msgs)` 公开，供逐层对照。

`tests/inkling_dump.cpp`：`run <模型> <logits> <n_gen> [visits]`（逐 token 处理提示、贪心生成）与 `layer <模型> <输入> <输出>`（单次层访问，输入为每个 token 的 h、块状态、可选消息）。

## 正确性

- `tests/check_inkling_layers.py`：用 transformers 的层类（`Inkling2LoopSlidingDecoderLayer` 等，fp32，eager 注意力，因果掩码与相对距离矩阵），每次只载一层原生权重（专家用 `Inkling2LoopDequantizeExperts` + `Interleave` 反量化，`load_state_dict(strict=True)`），7 个 token、随机隐状态、块状态与消息。8 个用例全部通过，最大相对误差 ≤ 2.2e-6：层 0（滑动、块边界、无 mix）、3（滑动）、5（全注意力、动态卷积）、6（循环核心第一遍、块边界）、11（全注意力 + 消息）、14（滑动 + 消息）、20（MXFP8 专家）、23（全注意力、MXFP8）。
- 未覆盖：log 缩放 τ 只在位置 ≥ 8192 时不为 1，测试位置 0..6，τ 恒为 1；滑动窗口下界与相对偏置范围外（距离 ≥ 1024）同样未触及。这三处只经代码对读核对。
- 端到端冒烟：同一对话提示（25 token，effort none），原生与 GGUF 权重贪心 12 个 token 相同：“<|message_model|><|content_thinking|>The user asks for the capital of France, one”。CPU 每 token 约 1–2 s。

## 循环与端到端对照（T5.5）

`tests/check_inkling.py <n> [提示]`：同一份 GGUF（IQ4_NL），llama.cpp（`build/llama_dump`，逐 token 解码，KV 缓存 fp32）与 `InklingRef` 比较提示末位置的 48 次层访问输出（metine 按执行顺序记录，映射到 llama.cpp 的缓存槽：核心层第 2、3 遍为槽 24..47，后段 18..23 最后执行）、logits 与贪心 token。

每次层访问的相对误差按执行顺序分段统计（前段 0–5、核心第 1 遍、第 2 遍、第 3 遍、后段 18–23），容差 5e-3：

| 提示（effort none） | 提示 token | 前段 | 第 1 遍 | 第 2 遍 | 第 3 遍 | 后段 | 提示末 logits 最大差 | 贪心一致 |
|---|---|---|---|---|---|---|---|---|
| 灯塔守护人短篇（默认） | 31 | 7.7e-5 | 2.1e-4 | 4.3e-4 | 2.9e-4 | 5.1e-4 | 0.0049 | 116/256 |
| 冰箱原理 | 27 | 9.6e-5 | 2.7e-4 | 1.4e-4 | 1.2e-4 | 3.1e-4 | 0.0031 | 93/256 |
| 上海三段历史 | 23 | 1.1e-4 | 2.4e-4 | 2.4e-3 | 2.5e-2 | 2.4e-2 | 0.21 | 104/256 |

- 循环机制：灯塔与冰箱两个提示在提示末，48 次层访问（含第 2、3 遍带消息的层）与 llama.cpp 相差均 ≤ 5.1e-4，说明前段、三遍核心、消息 mix 与门、后段与输出 mix 的实现一致。上海提示在提示末就有跳变：前段与第 1 遍 ≤ 2.4e-4，第 2 遍增至 2.4e-3，第一次超过容差在执行顺序第 35 次访问（第 3 遍层 11），第 3 遍最大 2.5e-2；这次跳变未单独核对路由分数。
- 分叉：灯塔提示在第 117 个生成 token 处分叉，此处 llama.cpp 前两名 logit 差 0.023（“ like” 26.069、“ with” 26.046），metine 为 “ with” 26.049、“ like” 26.034。在该上下文（147 token）逐层比较，误差在第 3 遍层 10（槽 40，执行顺序第 34 次访问）从约 5e-4 跳到 1.5e-2；metine 在该访问上第 8、9 名专家的路由分数差只有 0.0012（槽 43 为 8e-5），上游 5e-4 量级的差异足以改变选中的专家。两种实现（llama.cpp Metal 量化矩阵乘与 metine CPU fp32 逐行反量化）的数值差异经路由近似并列放大，贪心输出在约 100 个 token 后分叉。
- 结论：与 llama.cpp 的贪心一致只到 93–116 个 token，未达到 256。

## GGUF 路径（T5.6）

`InklingRef` 直接读 `ggml-org/Inkling-2-Mini-GGUF` 的 IQ4_NL 文件（专家 IQ4_NL / Q8_0，稠密矩阵 Q8_0，归一化与卷积 F32），配置取自 GGUF 元数据（含滑动窗口模式与循环参数的核对），分词器与对话模板用原生目录的 `tokenizer.json` 与 T5.3 的渲染。

- 反量化：`tests/check_dequant.py` 对该文件的 F32、IQ4_NL、Q8_0 张量逐元素与 gguf-py 一致（T1.2）。
- 端到端：T5.5 在该文件上与 llama.cpp 对照（层访问 ≤ 5.1e-4，贪心 93–116/256）。
- 与原生权重：`tests/check_inkling_formats.py 64`：冰箱提示，GGUF 贪心生成 64 个 token，再在这条序列上分别用 GGUF 与原生（NVFP4/MXFP8）权重逐位置取 top-1，一致 61/64；`argmax` 模式的 GGUF 结果与自由贪心序列逐个相同。两份权重量化方式不同（IQ4_NL 由原生权重再量化），通过线取 80%（未见资料给出标准，本项目自定）。

# Inkling GPU（M6）

## 权重路径（T6.1）

依据 T0.2–T0.4：`matmul2d` 的 fp4 只接受 ue8m0、块 32 的 MX 尺度，NVFP4（E4M3、块 16）不能直接喂矩阵单元。解码是读带宽受限的 GEMV，不需要矩阵单元，所以（A19）：

- 专家：直接读原生字节。NVFP4（层 0..19）与 MXFP8（层 20..23）在 GEMV 内核里解码（E4M3 与 E2M1 查表，块尺度与每专家因子在点积后施加），不重量化。预填充的矩阵单元路径另做（T6.6）。
- 稠密矩阵（q、k、v、o、门、相对状态、sink、动态卷积、嵌入、unembed）：原生是 bf16，每 token 48 次层访问约 2.6 GB，加 unembed 0.92 GB；按 PRD 第 3.1 节约 3 GB/token 的预算须压缩。转换时重量化成 Q8_0（每 32 个一组，fp16 尺度；GGUF 版本对稠密矩阵也用 Q8_0），稠密部分降到约 1.9 GB。专家每 token 约 1.8 GB（44 次 NVFP4 访问 1.58 GB，4 次 MXFP8 访问 0.26 GB），合计约 3.7 GB/token，仍高于 3 GB 预算，按 300 GB/s 解码上限约 80 tok/s；稠密保持 bf16 则约 5.4 GB。循环消息门（K = 64）与路由矩阵很小，保持 F32。
- GGUF（IQ4_NL）路径的稠密矩阵本就是 Q8_0、专家是 IQ4_NL / Q8_0，内核已有（T2.9 的逐类型 GEMV，本条加 Q8_0）。

## 内核（本条）

- `moe_gate_up`：网格 y 为 8 个选中专家的槽位，专家号从 GPU 缓冲读（路由不回 CPU）；每个 SIMD 组算 2 个输出（交错存放的 gate、up 两行），直接写 softcap4(g)·σ(g)·softcap25(u)。
- `moe_down`：每行对 8 个槽位按路由权重求和，不用原子操作。
- `gemv_q8_0_{norm,add}`、`embed_q8_0`：加入逐类型 GEMV 族（每 256 个元素 8 个 34 字节块）。

## 测试与实测

- `kernel_test`：NVFP4 与 MXFP8 各一组（16 个专家选 8 个，gate_up 192 × 256、down 256 × 96），对照 CPU 的 `dequant_expert_row` 与双精度累加，最大相对误差 2.7e-7 / 9.7e-6；Q8_0 的 norm、add、embed 四项 ≤ 1.8e-7（embed 逐位一致）。共 83 项全部通过。
- `build/gemm_q4_bench`，真实尺寸（128 个专家选 8 个，gate_up 2304 × 2304，down 2304 × 1152）：

| 格式 | gate_up µs | down µs | 有效带宽 |
|---|---|---|---|
| NVFP4 | 121.0 | 67.7 | 189.9 GB/s |
| MXFP8 | 208.0 | 92.5 | 218.6 GB/s |

## mtw 格式（T6.2）

`metine convert <inkling_dir> <out_dir>` 先用 `InklingRef` 读原生权重（卷积顺序、相对偏置布局、消息查询顺序都已在参考里换好），再原样写出：

- 稠密矩阵按输入分组拼接并量化成 Q8_0（每 32 个一组，fp16 尺度 amax/127，四舍五入）：滑动层 `attn_in` = q、k、v、门、r、sink（同一输入）；全注意力层 `attn_in` = q、门、r、sink，`k_in` = k、动态 k 卷积，`v_in` = v、动态 v 卷积；`attn_out`；`embed`、`unembed`。
- 专家：`w13` / `w2` 的 `.weight`、`.scale` 按原生字节复制，`.factor` 为 F32 的 amax/分母（只 NVFP4 层有）。每个专家的行连续（gate/up 交错在 `w13` 的一块里，down 在 `w2` 的一块里），按专家号直接寻址。
- 其余（归一化、卷积、相对偏置、残差混合查询、路由、消息查询与消息门）为 F32。
- 元数据 `model: inkling2_loop`；Qwen 路径读到它报 `model_type inkling2_loop not supported`。

文件 17.49 GB，转换 19 s。`InklingRef` 可直接读 mtw（按行偏移取拼接矩阵的各部分）。

验证：
- `tests/check_inkling_mtw.py`：Q8_0 尺度与原生 bf16 按同一规则重算逐位一致，量化值按四舍五入（远离零）逐位一致，每个矩阵最大相对误差 ≤ 3.9e-3；48 个专家张量逐字节一致，因子一致。
- `tests/check_inkling_formats.py mtw 64`：在 mtw 贪心生成的 64 个 token 上强制对照，mtw 与原生 top-1 一致 64/64。

## MoE 解码（T6.3）

一次层访问的 MoE 是三个调度，中间两个屏障，路由结果只在 GPU 缓冲里传递（专家号、权重），CPU 不回读：

1. `moe_route`：每个 SIMD 组算一个专家的路由 logit（F32 路由矩阵）与 sigmoid；用原子计数器找出最后完成的线程组，由它做 top-8（分数 + 偏置，相等取小序号，与 `InklingRef::moe` 一致），归一化后乘 route_scale，写专家号与权重，并把计数器清零供下一次用。
2. `moe_gate_up`：每 8 条 lane 负责一行（k = 2304 时每条 lane 正好 18 块），一个 SIMD 组算 4 行（交错的 g、u 各 2 行），直接写激活。
3. `moe_down`：同样每 8 条 lane 一行，一个 SIMD 组 4 行，对 8 个槽位按路由权重累加。

E2M1 与 E4M3 用 fp16 位构造解码（指数、尾数位直接移入 fp16，再乘 2^14 / 2^8，并入块尺度），不查表；T6.1 的常量表在各 lane 下标不同时串行化。

测试：
- `kernel_test`：`moe_route` 构造并列分数，验证并列取小序号、连续两次调度（计数器复位）；把并列规则改成取大序号的变体会失败。NVFP4 / MXFP8 的 gate_up+down 两项误差 ≤ 2.7e-7（MXFP8 的随机尺度改到 2^-15..2^-8，接近真实权重的量级；原先 2^-7..2^0 让激活饱和、放大 fp32 抵消误差）。共 84 项通过。
- `build/inkling_moe_test models/inkling-2-mini-mtw`：24 层 × 3 个随机输入，GPU 的 route + gate_up + down 对照 `InklingRef::moe`：路由 72/72 一致，输出最大相对误差 4.3e-7。

实测（GPU 时间）：

| 测法 | 结果 |
|---|---|
| 48 次访问串成一条命令缓冲（真实层与真实专家，带屏障） | 8.29 ms/token，其中路由 0.85 ms |
| 单个内核，20 次调用轮流取遍 128 个专家，调用间有屏障：NVFP4 | gate_up 98.4 µs，down 64.0 µs，220.6 GB/s |
| 同上：MXFP8 | gate_up 155.4 µs，down 84.7 µs，273.6 GB/s |

专家字节每 token 1.84 GB，8.29 ms 中专家部分约 7.4 ms，约 248 GB/s。T6.1 表里的 190–219 GB/s 是同 8 个专家反复调用、无屏障测的（命中系统缓存，调用可重叠），已改为上面的测法。试过的不采用的方案：每条 lane 连续读 2 块、256 线程线程组、每 SIMD 组 4 个输出、把 8 个槽位拆给两组 lane，在串行链上都不快于现方案。

## 注意力解码（T6.4）

内核在 `src/kernels/inkling_attn.metal`，一次层访问三个调度：

1. `ink_attn_prep`：每个 q 头一个线程组，做 q 的逐元素缩放、L2 截断（22.627）、全注意力层乘 τ；r 同样缩放、截断（8）、乘 τ。每个 kv 头一个线程组，做 k、v 的短卷积（静态权重；全注意力层再加按头的动态权重，系数 1/√(2·5+1)，滑动层 1/√(5+1)），更新卷积历史，k 截断、v 无权 RMS 归一，以 fp16 写入 KV 缓存的第 `pos % cap` 行。
2. `ink_attn_partial`：每个 kv 头 × 每 64 个位置一个线程组，3 个 q 头共用一次 K/V 读取；分数 = q·k/√128 + Σ r·rel_proj[:, pos − t]（距离 < 1024 时），在线 softmax。
3. `ink_attn_combine`：合并各块与 sink logit（sink 只进分母），乘 σ(门)。每块的部分结果为 m、l、两个填充、128 维累加（132 个 float，float4 访问 16 字节对齐）。

KV 缓存：滑动层是环形缓冲（T6.4 时 1024 行；T6.6 起为 1024 + 预填充块长，现为 3072 行），位置 t 存在 t mod 容量，窗口 [pos − 1023, pos] 不冲突；全注意力层 cap = 最大上下文。投影向量按偏移取 q、k、v、门、r、sink、动态卷积（门的偏移须是 4 的倍数）。

测试 `build/inkling_attn_test <model> <positions>`：层 0（滑动）与层 5（全注意力）各跑 N 个位置，投影用随机值（r 放大 3 倍，使截断生效），与 `InklingRef::attend`（从 `visit` 拆出，`visit` 行为不变；mtw 与原生 8/8 一致）逐位置比较。参考在每步后把新写入的 K/V 也舍入到 fp16，余下误差来自当前位置未舍入的一项。

| 位置数 | 滑动层最大相对误差 | 全注意力层最大相对误差 |
|---|---|---|
| 1100（跨过环形缓冲回绕与相对偏置范围 1024） | 6.3e-4 | 1.0e-3 |
| 4096 | 8.0e-4 | 1.1e-3 |

把缓存改成 fp32 做过对照：两层误差 1.5e-6 / 2.6e-6，说明余下误差只来自 fp16 KV。保留 fp16：滑动层 40 次访问每 token 读 KV 160 MB，fp32 翻倍。

耗时（GPU 时间，预热后 200 次平均，位置 4095）：滑动层一次访问 20 µs（KV 4 MB）；全注意力层 57 µs（KV 16 MB，其中合并约 9 µs）。每 token 40 次滑动访问约 0.8 ms。块长从 256 改为 64 后，窗口填满后滑动层的并行线程组从 32 增到 128；合并改为 4 个 SIMD 组分块累加，全注意力 4096 处从 27 µs 降到约 9 µs。

## GPU 前向与调度（T6.5）

`InklingGpu`（`src/inkling_gpu.cpp`）读 mtw，每个 token 一条命令缓冲：嵌入 → 48 次层访问 → 最终混合、归一、unembed（softcap 30）→ GPU 上 argmax（`topk_partial` k = 1 + `argmax_final`），CPU 只读回一个 token。`metine bench -m <inkling_mtw>` 跑它。

状态槽（`slots`，每槽 2304 个 float）：0–3 为块残差（层 0、6、12、18 推入），4 为当前 h，5 为循环前的 h。循环第 2、3 遍开始时，一次调度用上一遍的块 12 与末尾 h 算出 12 层 × 4 路消息（`ink_mix`，网格 (4 × 9) × 12，每路消息 9 个分片），再把槽 5 复制回槽 4。

一次层访问的调度：

| 步骤 | 内核 | 说明 |
|---|---|---|
| 注意力输入混合 | `ink_mix` | 块与当前 h 的 RMS 后按查询做 softmax 加权；层 0 不混合 |
| 消息门（仅循环第 2、3 遍） | `ink_ctrl_down`、`ink_ctrl_apply` | z = W_d·[rms(x), rms(msg)]，再 (1 − tanh(W_f z))·x + tanh(W_g z)·msg |
| 投影 | `ink_q8` | 一次调度算全部投影：按行段选输入与归一权重（滑动层带消息门时 q、k、v 各用自己的输入）；输入先归一后放进线程组内存 |
| 注意力 | `ink_attn_prep`、`ink_attn_partial`、`ink_attn_combine` | T6.4 |
| 输出投影 | `ink_q8` 模式 1 | 后接短卷积与残差，块起点层同时把 h 写入块槽 |
| FFN 输入混合 | `ink_mix` | |
| 消息门（同上） | `ink_ctrl_down`、`ink_ctrl_apply` | |
| 路由 | `moe_route` | 输入在内核里 RMS 归一，线程组 0 写出归一后的向量供 gate_up 用 |
| 专家 | `moe_gate_up`、`moe_down` | down 后接短卷积与残差（加到 h） |

普通访问 10 次调度，带消息门的访问 14 次。

正确性（`build/inkling_gpu_test models/inkling-2-mini-mtw 64 < prompt`，与 `InklingRef` 读同一 mtw 逐位置比较 logits，参考续写自己的贪心 token）：27 个提示 token + 63 个生成位置，top-1 一致 89/90。唯一不一致在位置 55，参考里两个 token 的 logit 只差 0.083（softcap 30 的尺度）。前 10 个位置 logits 最大相对误差 ≤ 2.6e-4；之后个别位置到 0.164，来自路由近似并列处换了专家（用临时日志查过一例：位置 5、第 10 次访问，第 8 与第 9 名专家的分数差 2.2e-6）。

实测（`metine bench -m models/inkling-2-mini-mtw -p 2 -n 128`，三次）：

| 指标 | 结果 |
|---|---|
| tg128 | 49.1–49.9 tok/s（llama.cpp IQ4_NL 35.33 的 1.39–1.41 倍） |
| 每 token 读取 | 3.758 GB（稠密 Q8_0、8/128 专家、路由、实际用到的 unembed 行） |
| 有效带宽 | 185–186 GB/s，峰值 303.3 GB/s 的 61% |
| 提交与同步开销 | 1.55% |

耗时分解（临时按内核名跳过调度测得，每 token 20.2 ms）：稠密 `ink_q8` 约 7.9 ms（约 240 GB/s）；专家 gate_up + down 约 8 ms（约 230 GB/s）；路由约 1.1 ms；`ink_mix` 约 1.7 ms；消息门约 0.9 ms；注意力约 0.4 ms。

试过不采用的：Q8_0 每条 lane 读两块（4 字节对齐的 32 位读）、每 SIMD 组 8 行（更慢，SIMD 组少）；512 线程线程组；把合并并入注意力末线程组（单线程组串行合并 3 个头，注意力从 23 µs 变 33 µs）；`ink_mix` 改单个 256 线程的线程组；把归一放进 gate_up 每个线程组（重复读归一权重，慢 1 ms，改为路由内核写一次）。

未达成：tg128 ≥ 65 tok/s（需 15.4 ms/token，实测约 20.2 ms）；每次访问调度 ≤ 4（现为 10 / 14）。按现有内核带宽（230–240 GB/s）只读权重就要约 15.6 ms，65 tok/s 需要权重读取接近峰值且其余开销接近零。

续（第二轮）：`ink_mix` 原为每个查询一个 1024 线程的线程组，改为每个查询 9 个 256 线程的线程组，各自对整条向量求归约、只写自己的 256 个元素；tg128 50.0–50.2 → 50.4 tok/s。预填充网格已按 token 展开，分片会把归约重复 9 遍（pp512 321 → 304），仍用每个（查询，token）一个 1024 线程的线程组。上限测量（临时副本，结果错误只看计时，不进提交）：去掉两次 `ink_mix` 及其屏障为 54.4 tok/s；去掉层访问内全部屏障为 66.1 tok/s（15.1 ms/token）。屏障与依赖空泡约 4.7 ms/token，`ink_mix` 本身的计算约 0.1 ms。65 tok/s 要去掉几乎全部屏障，现有内核带宽下逐 token 路径达不到。

续（第三轮）：按调度计时（每次调度后等 GPU 完成，临时代码），tg128 51.2 tok/s（19.5 ms/token），GPU 忙碌时间占 98%。每次调用：unembed（489 MB）1.72 ms，约 284 GB/s；滑动层 qkv 投影（约 21 MB）90 µs，约 234 GB/s；输出投影（7.5 MB）39 µs，约 193 GB/s；`moe_gate_up`（8 个专家约 24 MB）106 µs，约 225 GB/s；`moe_down`（约 12 MB）57 µs，约 212 GB/s。大矩阵接近峰值，中小矩阵受启动与收尾限制。试过不采用：`ink_q8` 输入缓存按实际大小用 12 KB 的变体（50.9–51.0）；每 SIMD 组 2 行、每行 16 条 lane（50.0–50.1）；1024 线程线程组（48.9–49.1）。

T8.1（M8）：
- FFN 输入混合并入路由内核（`moe_route_mix`，每个路由线程组各算一遍混合，已撤回），非消息门访问每次少一次调度与屏障。只去掉这 24 次混合的上限为 49.54 → 50.3 tok/s（在热状态波动之内）；并入后 49.57–49.58，与改前相同。推测：省下的屏障时间被路由内核里串行的混合抵掉，未单独计时验证。
- 注意力输入混合的上限（同一热状态，基线 48.5–49.5）：只去掉非消息门访问的为 49.9–50.1，全部去掉为 50.7–51.0。并入投影 `ink_q8` 要让约 270 个线程组各读最多 5 个槽位（估算每次访问多读约 270 × 5 × 2304 × 4 B ≈ 12.4 MB）。
- 去掉注意力合并（`ink_attn_combine`）的上限：49.25–49.31 → 49.54 tok/s（+0.27，同一热状态）。
- 注意力输入混合按计划并入上一次访问 `moe_down` 的末线程组（`moe_down_mix`，64 线程，跨遍边界与第 0 层除外，已撤回）：tg128 49.28–49.31 → 43.21–43.26，变慢，输出正确。
- 注意力输入混合并入投影（`ink_q8_mix`，非消息门访问，约 270 个投影线程组各算一遍混合，已撤回）：tg128 49.28–49.31 → 44.44–44.53，变慢，输出正确。
- 目标 52 需比基线（约 49.3–50.2）高 1.8–2.7 tok/s，接近两种混合全部去掉的上限；计划的两种并入都实现过，FFN 的没有收益，注意力的变慢。按用户决定，T8.1 作为探索项结束，不计入验收。

## 预填充（T6.6）

`InklingGpu::prefill` 每块最多 128 个 token（`kInkPrefill`），一块一条命令缓冲；最后一块之后取最后一个 token 的各状态，接解码路径的最终混合、unembed、argmax。每次层访问的步骤与解码相同，按 token 批量：

- 混合、消息门、路由：网格多一维 token（与解码共用内核，解码时 token 数为 1）。循环第 2、3 遍的消息按每个 token 各算一份。
- 稠密投影 `ink_q8_b`：每个 SIMD 组 4 行 × 8 个 token，权重块读一次、解码一次，乘 8 个 token；归一权重并入权重，平方和按 token 累加。
- 注意力 `ink_attn_prep_b`、`ink_attn_b`：q、r 按 token 并行；k、v 的短卷积按通道在块内逐 token 顺序做。滑动层环形缓冲容量改为 1024 + 块长（当时 128，T6.6 续改为 512，即 1536 行），块内后写的 token 不会覆盖前面 token 仍要读的位置；窗口下界按 1024 算。
- 输出投影与 FFN 之后的短卷积、残差：`ink_res_seq` 每通道一个线程，块内逐 token 顺序做。
- 专家：`moe_group` 按专家把（token，槽位）排成列表；`moe_gate_up_g`、`moe_down_g` 每个专家的权重块只读一次，乘该专家的最多 8 个 token；`ink_res_seq` 按路由权重求和。

正确性：
- `inkling_attn_test 1300`：块长 128 的批量注意力与逐位置路径误差相同（滑动 6.3e-4，全注意力 9.9e-4，对照 `InklingRef::attend`）。
- `inkling_moe_test`：128 个 token 的分组 MoE，每层抽查 8 个 token，共 192 个，全部与 `InklingRef::moe` 一致，最大相对误差 5.3e-7。
- `inkling_gpu_test models/inkling-2-mini-mtw 8 --prefill`：27 个 token 的提示一次预填充，再解码 7 个位置，top-1 与 `InklingRef` 8/8；最后一个提示位置 logits 误差 4.2e-3（逐 token 路径同位置 4.2e-3）。
- `inkling_gpu_test ... N --prefill-vs-step`：N = 27、64、128、129、130、160、192、199、201、256、300、1300 时预填充与逐 token 解码的下一个 token 相同；N = 200 时不同（200004 对 200008），对照 `InklingRef`：两条路径在该处的 logits 误差同量级（0.046 与 0.055），属路由近似并列，所以这个模式不是严格的通过判据；logits 差 0.004–0.25，来自路由近似并列（两条路径对 `InklingRef` 的误差同量级：64 个 token 时 0.065 与 0.037）。

实测（`metine bench -m models/inkling-2-mini-mtw -p N -n 32`）：pp512 131.8 tok/s，pp2048 127.9 tok/s（逐 token 约 49 tok/s；llama.cpp 373 tok/s）。每块 128 个 token 约 1 s，其中分组专家约 0.8 s（每层约 17 ms：gate_up 约 12 ms，down 约 5 ms）。按每 token 64 M 次乘加算，专家部分约 0.94 TFLOPS，是 SIMD fp32 峰值的约 15%，受算力限制，不是带宽。

试过不采用的：专家按 K 方向 128 一段把 8 个 token 的输入放进线程组内存、256 线程线程组（18.1 ms/层，更慢）；simdgroup_matrix（fp16，64 行 × 16 个 token 一块，每 32 个 K 反量化一次）gate_up 只快约 2 ms/层，且激活变 fp16 后误差 3.9e-4。

未达成：pp2048 ≥ 2000 tok/s；矩阵乘吞吐 ≥ T0.3 峰值 80%（本条没有用 `matmul2d`）。原生 NVFP4 的 E4M3 块尺度不能直接喂 `matmul2d`（T0.2），要先在转换时把专家重排成矩阵单元能读的格式（例如 int8 或 fp16 分块），这是下一步。

## 预填充：矩阵乘（T6.6 续）

T6.6 的专家与稠密内核是 SIMD 点积，受算力限制。续做两处，改用 `simdgroup_matrix`（8×8，fp32 累加，fp32 输入）：

- 专家 `moe_gate_up_mm`、`moe_down_mm`（替换 `moe_gate_up_g`、`moe_down_g`）：一个线程组 128 线程，算一个专家的 64 行 × 32 个 token；K 每步 32，每个线程反量化 16 个权重（`block_vals`）进线程组内存，同时取 32 个 token 的输入块，再做 2 × 4 个 8×8 块乘加。块长由 128 提到 512（`kInkPrefill`），每个专家平均约 32 个 token，正好填满一块。
- 稠密投影 `ink_q8_mm`（替换 `ink_q8_b`）：先由 `ink_norm_b` 把每个输入按各自的归一权重写一份归一后的向量，再按权重段各调一次 Q8_0 矩阵乘（64 行 × 32 个 token，K 每步正好一个 Q8_0 块）；输出投影同样处理（不归一）。全注意力层的拼接矩阵段界不是 64 的倍数，所以按段分别调度。
- 块长 512 也使滑动层环形缓冲变为 1024 + 512 = 1536 行（`V.cap`），提示缓存快照随之变大（见 T6.8 一节）。
- 块内只有 1 个 token 时走解码路径（`kInkSmallPrefill`），这一步的 argmax 不记入已生成集合。

正确性：`inkling_moe_test` 512 个 token 分组专家抽查 768 个 token 全部一致（最大相对误差 2.0e-6）；`inkling_gpu_test 8 --prefill` 8/8，最后一个提示位置 logits 误差 7.7e-4；`--prefill-vs-step` N = 5、9、520、600、1300 下一个 token 都相同；`check_prompt_cache.py inkling` 五种情形输出与不缓存逐字相同，剩 4 个 token 的命中首 token 175 ms。

实测：分组专家 512 个 token 每层 21.8 ms（SIMD 版 52.2 ms）。`metine bench`：pp512 319.0、pp2048 300.0、pp4096 288.8 tok/s（T6.6 时 131.8 / 127.9 / 126.0）；解码不变（tg128 49.0）。临时按内核跳过测 1024 个 token：稠密投影改矩阵前约 2.0 s、专家约 2.0 s；改后每块 512 个 token 约 1.7 s，专家约 1.1 s。

试过不采用的：输入改 fp16（21.3 ms/层，误差升到 5e-4）；K 每步 64（24.4 ms/层，线程组内存 24 KB 降低占用）；一个线程组 128 行（21.9 ms/层，无收益）。

小块（第二轮）：块内 token 少时矩阵内核按 32 个 token 一块计算，大部分列是空的。9 个 token 一块时 pp9 为 48.6 tok/s（185 ms），按内核跳过测得专家约 152 ms。改为按块长选内核：
- 专家：块长 ≤ 48（`kInkGemv`）时用分组 GEMV `moe_gate_up_g`、`moe_down_g`（T6.6 的内核，从历史恢复）：每个专家的权重读一次，乘该专家的全部 token（每 8 个一组）。
- 稠密投影：块长 ≤ 16（`kInkDenseGemv`）时用 `ink_q8_gv`：与 `ink_q8_mm` 同参数，读 `ink_norm_b` 归一后的输入，每个 SIMD 组 4 行 × 8 个 token，Q8_0 块解码一次。
- 解码路径只留给 1 个 token 的块（原为 ≤ 8）。

阈值按交替测量取（`metine bench -p N -n 2`）：

| 块长 | 原（矩阵内核；≤ 8 走解码路径） | 专家 GEMV | 专家 GEMV + 稠密 GEMV |
|---|---|---|---|
| 2 | 41.5（批量）/ 约 50（解码路径） | | 65.5 |
| 3 | 约 50（解码路径） | 56.1 | 80.3 |
| 8 | 约 50（解码路径） | 96.4 | 111.7 |
| 9 | 48.6 | 100.3 | 109.8 |
| 16 | 68.0 | 123.9 | 125.5 |
| 32 | 110.4 | 149.0 | 136.1（未采用） |
| 64 | 163.6 | 160.1（未采用） | |

正确性：`inkling_moe_test` 增加 16 个 token 的 GEMV 分组专家，逐 token 全部对照 `InklingRef::moe`，最大相对误差 2.0e-6；`inkling_gpu_test --prefill-vs-step` N = 2、3、9、16、27、48、515、520 下一个 token 都相同；`--prefill` 8/8；`check_prompt_cache.py inkling` 五种情形输出一致，剩 4 个 token 的命中首 token 164 → 146 ms（同一热状态交替）。pp512 与解码不变（319.9；tg128 改前改后交替测同为 49.9，与 T6.5 记的 50.4 之差为热状态漂移）。

DSpark 最长草稿 7 个，验证块最长 8 个 token（pp8 111.7 tok/s，约 71.6 ms）；按每个 token 约 20 ms 的解码，这时平均接受长度要超过约 3.6 才快于逐 token 解码。

## 预填充：专家改用 matmul2d（与 oMLX 对比后）

起因：bench/omlx.md 中 oMLX 的预填充约 1050 tok/s，metine 约 310。按内核类别去掉调度（临时副本，只看计时）测 pp2048（基线 299 tok/s，约 6.85 s）：专家约 4.0 s，混合、消息门与归一约 0.93 s，稠密投影约 0.92 s，注意力约 0.67 s，`ink_res_seq` 约 0.21 s，路由与分组约 0.1 s。

改动：块长 > 48 时专家走 `matmul2d`（M5 神经加速器），激活为 fp16。
- `moe_gather_half`：按 `moe_group` 的专家顺序把 token 输入整理成连续的 half 行（`pxg`），每个专家的行连续。
- `moe_gate_up_mm` / `moe_down_mm`（模板 `moe_mm`）：每个线程组算一个专家的 64 行权重 × 64 个 token；K 每步 64，权重用 `block_vals` 解码成 half 放进线程组内存，左操作数直接从设备内存的整理行读，`matmul2d` 乘加累积到 float。gate_up 的输出按整理顺序写成 half（`pag`），down 直接读，结果按（token，槽位）写回 `ppart`。
- NVFP4 的值（e2m1 × E4M3 尺度）在 fp16 里精确；每个专家的全局因子最后再乘。

实验过程（`inkling_moe_test`，只计专家内核，10 次平均，ms/层）：

| 内核 | 512 个 token | 2048 个 token |
|---|---|---|
| 原 simdgroup fp32（64 行 × 32 个 token） | 21.07 | 64.24 |
| matmul2d，输入搬进线程组内存（最好的块：64 × 64，8 个 SIMD 组） | 11.39 | 35.62 |
| matmul2d，输入预先整理、直接读设备内存（64 × 64，采用） | 9.83 | 28.08 |
| 同上，128 个 token × 32 行 | 14.24 | 34.94 |

输入搬进线程组内存时，按去掉各部分的计时估算，2048 个 token 每层约 13 ms 在输入搬运、约 12 ms 在权重解码、约 13 ms 在矩阵乘与其余；预先整理去掉了输入搬运。采用的版本 2048 个 token 时约 9.3 TFLOPS（原 simdgroup 版约 4.1）。

正确性：
- `inkling_moe_test`：512 与 2048 个 token 的 matmul2d 专家每层抽查 8 个 token，全部对照 `InklingRef::moe`，最大相对误差约 5e-4（fp16 激活，门槛 2e-3）；GEMV 路径仍 ≤ 1e-6（门槛 1e-4）。
- `inkling_gpu_test`：`--prefill` 8/8；`--prefill-vs-step` N = 64、130、300、600、1300 下一个 token 都相同，logits 差 0.04–0.44，与改前同一量级；256 个位置 280/282，0 个参考差 ≥ 0.1 的分歧。
- `check_prompt_cache.py inkling` 五种情形输出一致；`check_dspark.py 128 2` 四个提示一致。

实测（`metine bench -p N -n 2`）：pp512 320 → 488、pp2048 299 → 443、pp4096 288 → 419 tok/s；解码不变（tg128 50.8）。

稠密投影：专家改造后再按类别拆分 pp2048（445 tok/s，约 4.60 s）：专家约 1.79 s，稠密投影约 0.85 s，注意力约 0.61 s，消息门（`ink_ctrl_down` / `ink_ctrl_apply`）约 0.57 s，`ink_res_seq` 约 0.12 s，其余（混合、归一、路由等）约 0.66 s。块长 > 16 时稠密投影改用 `ink_q8_m2d`：64 行 × 64 个 token 一块，K 每步 64，Q8_0 权重块解码成 half（d × q 在 half 里舍入）放进线程组内存，左操作数是 `ink_to_half` 转出的 half 输入（`pnorm_h`、`patt_h`），`matmul2d` 累积到 float。块长 ≤ 16 仍用 `ink_q8_gv`；DSpark 注入的 GEMV / 矩阵乘不变。

正确性：`--prefill` 8/8；`--prefill-vs-step` N = 17、33、64、130、300、600、1300 下一个 token 都相同（logits 差 0.007–0.52）；256 个位置 280/282，0 个参考差 ≥ 0.1 的分歧；`check_prompt_cache.py inkling`、`check_dspark.py 128 2` 全部一致。

实测：pp512 488 → 541、pp2048 443 → 524、pp4096 419 → 491 tok/s；tg128 50.9。

消息门：预填充里 `ink_ctrl_down` / `ink_ctrl_apply` 按 token 各开线程组，每个 token 都重读全部 fp32 门控权重。改为 `ink_ctrl_prep`（每个 token 把 x 与消息各自除以 RMS）→ `ink_gemm_nt`（fp32 simdgroup 矩阵乘，32 × 32 一块）算 Z = U·W_dᵀ → 同一内核算 F = Z·W_fᵀ、G = Z·W_gᵀ → `ink_ctrl_mix` 逐元素 (1 − tanh F)·x + tanh G·msg。精度仍为 fp32，只改求和顺序；解码仍用原内核。实测 pp512 541 → 571、pp2048 524 → 540、pp4096 491 → 504 tok/s；正确性同上（`--prefill` 8/8，`--prefill-vs-step` 7 个长度下一个 token 相同，256 个位置 280/282，提示缓存与 DSpark 测试一致，`inkling_attn_test 1300` OK）。按内核去掉调度来估算消息门的耗时不可靠：它的输出决定后面的路由，去掉后专家的分布与耗时也变了。

消息门的批量矩阵乘在小块上更慢：DSpark 每轮验证 3 个 token 也走批量路径，新流程 4 个阶段比原来 2 个阶段多，`check_dspark.py 128 2` 代码提示由约 60 降到 50.3 tok/s，中文提示由约 43 降到 35.4。改为块长 ≤ 16 时仍用 `ink_ctrl_down` / `ink_ctrl_apply`，恢复到 61.0 / 42.8。

专家内核去掉输出块：gate_up 每个线程组算 32 个中间维度，解码 32 行 gate 与 32 行 up 权重放进两块 32 × 64 的线程组内存，每个 K 步跑两次 `matmul2d`，两个累加器的元素布局相同，直接在寄存器里算 softcap SwiGLU；down 用协作张量的元素下标直接写回。线程组内存由 24 KB 降到 8 KB。`inkling_moe_test`：512 个 token 9.87 → 9.41 ms/层，2048 个 token 27.57 → 27.17。试过不采用：K 每步 128（10.24 / 28.47，更慢）；NVFP4 用 half 运算解码（9.35 / 27.13，几乎不变，且 E4M3 尺度乘 16384 会超出 half 范围）。

预填充块长（`kInkPrefill`）由 512 改为 1024：每个专家平均 token 数加倍，矩阵乘的块更满。滑动层环形缓冲随之变为 1024 + 1024 = 2048 行。快照按这个容量存 KV 行，旧版本在位置 > 1536 时存的提示缓存文件加载时报状态布局不匹配并退出（字节数不同，不会读成错误状态），删掉重建即可。

| 块长 | pp2048 | pp4096 | GPU 内存（`metine serve`，上下文 32768） |
|---|---|---|---|
| 512 | 551 tok/s | 516 tok/s | 19.30 GB |
| 1024（采用） | 590 | 554 | 19.99 GB |
| 2048 | 607 | 569 | 21.17 GB |

正确性（块长 1024）：`inkling_moe_test` OK；`--prefill` 8/8；`--prefill-vs-step` N = 3、9、17、33、64、300、1024、1025、1027、1300、2100 下一个 token 都相同；256 个位置 280/282；`inkling_attn_test 1300`、`check_prompt_cache.py inkling`、`check_dspark.py 128 2` 都通过。

实测：pp512 616、pp2048 588、pp4096 545 tok/s（本节开头为 320 / 299 / 288）；tg128 50.6。

按内核计时（2048 个 token，每次调度后等 GPU 完成，临时代码不进仓库）后，改了三处逐 token 串行或线程组过大的内核：

- 残差卷积：`ink_res_seq` 每个通道一个线程，顺序走完整块的 T 个 token。改为 `ink_res_par`（每个 token × 通道一个线程，前 KC − 1 个 token 读历史）加 `ink_res_hist`（屏障后更新历史与日志）。2048 个 token 335 → 约 68 ms。
- 注意力预处理：`ink_attn_prep_b` 的 k / v 卷积原来在 token 0 的线程组里顺序走全部 token。现在每个 token 各算自己的卷积，历史由 `ink_attn_hist_b` 在屏障后更新，与 `ink_attn_b` 同一阶段。137 → 约 20 ms。
- `ink_mix` 预填充线程组 1024 → 256：266 → 约 103 ms。

卷积数学不变，只改执行顺序。实测 pp512 740、pp2048 701、pp4096 648 tok/s；tg128 49.9。

正确性：`inkling_attn_test 1300`（`inkling_attn_test` 加了 `ink_attn_hist_b` 调度）最大相对误差 9.9e-4；`inkling_moe_test` OK；`--prefill` 8/8；`--prefill-vs-step` 在 N = 3、17、33、130、600、1024、1025、1026、1028、1029、1030、1100、2049、2051、2100、3075 时下一个 token 相同。N = 1027 时不同（200008 对 200004，块长 1024 时这一项原来相同）。logits 差 0.196，改前是 0.219，同一量级；跨块边界的相邻长度都相同。所以按 N = 200 的先例判为路由近似并列。256 个位置 280/282；`check_prompt_cache.py inkling` 与 `check_dspark.py 128 2` 通过（61.6 / 43.3 / 56.1 / 63.3 tok/s）。

### 预填充注意力改用 matmul2d

原来的 `ink_attn_b` 每个线程组处理一个 token 与一个 KV 头，每次只取一个 key，用 `simd_sum` 求点积。按 `inkling_attn_test` 计时，1024 个查询（位置 1024–2047）每层约 12 ms（滑动窗口）与 18 ms（全局）；整段 2048 个 token 约 673 ms。

新内核（块长 > 16 时使用）：

- 线程组为一个查询头 × 32 个 token，128 线程。
- 每次取 32 个 key，直接从 KV 缓存读。
- S = Q·Kᵀ 与 O += P·V 用 `matmul2d`；Q 用 fp32，K、V、P 用 fp16，累加为 fp32。
- 相对位置偏置：r·rel[:, pos − t] 不能写成矩阵乘。对每个 8 行的块，只需要 40 个连续的距离，所以用 8 × 8 simdgroup 矩阵算出 G = R·Rel 的一条带，每个分数只查一次表。
  - `rel_proj` 在加载时复制成两端补零的 `rel_pad`（前 64、后 96 列），带的读取不越界。
  - 距离 ≥ ext 的偏置取 0。
- 在线 softmax 中，每行由 4 个线程同时处理，m、l 与缩放系数放在线程组内存。O 是协作张量，按行乘缩放系数。

KV 缓存容量向上取整到 32 的倍数，32 个 key 的块不会跨过环形缓冲区的末尾。

调优过程（同一测试，滑动窗口层）：

| 版本 | 每层耗时 |
|---|---|
| fp32 simdgroup 8 × 8 分块 | 12.1 ms |
| matmul2d，64 行，偏置逐元素算 | 4.9 ms |
| 偏置改用 G 带 | 4.6 ms |
| softmax 每行多线程并行 | 4.1 ms |
| 32 行（线程组内存减半，一个核能放下多个线程组） | 3.4 ms |
| 偏置从 `rel_pad` 直接读，去掉每块的拷贝与一次屏障 | 2.7 ms |

只算两次 matmul2d、不算 softmax 与偏置时为 0.6 ms，剩下的是标量部分。

其他结果：

- 改用 fp16 Q 后，误差 2.8e-3 超过测试的 2e-3，所以 Q 保留 fp32。
- P 改用 fp32 后，慢 33%，误差几乎不变，所以 P 用 fp16。

块长 ≤ 16（DSpark 验证、小块）仍用原来逐 token 的内核，改名为 `ink_attn_bs`。用新内核时，DSpark 在 1547 个 token 的提示上从 55.7 降到 51.2 tok/s。

实测 pp512 776、pp2048 829、pp4096 805 tok/s；tg128 49.6。

正确性：

- `inkling_attn_test` 在 77、897、1300、2048、2600 个位置通过（2600 时滑动窗口的环形缓冲区会回绕）。测试现在同时跑 1024 块的 `ink_attn_b` 与 16 块的 `ink_attn_bs`。2048 时 `ink_attn_b` 误差 7.6e-4 与 8.2e-4，与原来相同。
- `--prefill-vs-step` 在 N = 3、17、33、600、897、1000、1024、1025、1056、2100 时下一个 token 相同。用的提示换成了 PRD 与 README 的分词。
- `--prefill` 8/8：logits 误差 0.123，同一提示下改前是 0.093。
- `inkling_moe_test` 与 `check_prompt_cache.py inkling` 通过。
- `check_dspark.py`：代码提示与两个长提示在 k = 1、2、3、7 下都逐字相同。“用三段话介绍上海的历史。”在 4 个 k 下都不同。
  - 逐 token 贪心输出与改前逐字相同。分歧在第 105 个生成 token：逐 token 路径的前两名是“苏”与“南”，logits 只差 0.113。
  - DSpark 一次预填充全部 25 个提示 token，逐 token 贪心先预填充 24 个、最后一个走解码，两条路径数值本来就不同。
  - 这一处在改前落在同一边，改后落在另一边，判为近似并列。P 改为 fp32 也一样。

### 专家矩阵乘按 64 个 token 一块分线程组

原来专家内核的网格是（行块，专家），每个线程组按 64 个 token 一段串行走完该专家的全部 token。token 多的专家拖成长尾。

`inkling_moe_test` 2048 个 token 去掉部分计算（临时代码）：完整 28.0 ms/层，不解码权重 19.0，不做矩阵乘 9.6。权重解码减半后，不做矩阵乘的时间只从 9.6 降到 8.4，说明解码不是主要耗时。

改动：`moe_group` 同时写块表（第一个数是块数，之后每块是专家号与在 `list` 中的起点，每块最多 64 个 token）。`moe_gate_up_mm` / `moe_down_mm` 的网格改为（行块，块号），每个线程组只算一块，块数上限 T × 8 / 64 + 128，多出的线程组直接返回。每个 token 的计算与求和顺序不变。

`inkling_moe_test`，ms/层：

| 版本 | 512 个 token | 2048 个 token |
|---|---|---|
| 原（网格按专家） | 9.13 | 27.97 |
| 网格按 64 个 token 的块（采用） | 9.08 | 22.84 |

试过不采用（ms/层，2048 个 token，或 pp2048）：

- 8 个 SIMD 组，4 个解码下一步权重、4 个各自用 `execution_simdgroup` 做矩阵乘，双缓冲：32.0。解码基本被掩盖，但单 SIMD 组矩阵乘本身就要 27.8。
- 同上，矩阵乘按 2 × 2 分块：33.8。
- 下一步权重先读进寄存器，矩阵乘后再解码写入另一块缓冲，每步一次屏障：28.6。
- 每个线程组 128 个 token、两组累加器，解码次数减半：网格按专家时 28.1；网格按块时 26.3，pp2048 807 tok/s。
- 每块 32 个 token：22 → 25.6，pp2048 827 tok/s。
- 每个线程解码 8 个值、连续写线程组内存：29.4。
- E4M3 尺度用位运算代替查表：交替测 pp2048 无差别，保留查表。

实测 pp512 834、pp2048 926、pp4096 887 tok/s（改前 776 / 829 / 805）；tg128 50.3。机器较热时与改前交替测，pp2048 约 790 → 865。

正确性：

- `inkling_moe_test` OK，误差与改前相同。
- `--prefill` 8/8。
- `--prefill-vs-step` 在 N = 17、64、130、300、600、1024、1025、1300、2100、3075 时下一个 token 相同。
- `check_prompt_cache.py inkling` 通过。
- `check_dspark.py 128 2`：上海提示仍是上一节的近似并列，其余一致。这个提示与 DSpark 的验证块都不超过 48 个 token，走 GEMV 专家，不受本改动影响。

### 专家块按大小选矩阵乘、稠密投影与路由

按内核计时（每次调度后等 GPU 完成，临时代码不进仓库）。`metine bench` 的提示是 1000、1001、… 连续的 token 号，不像真实文本，所以改用 README 全文（约 2900 个 token）做提示：总计 3378 ms，专家 1832 ms（gate_up 1183、down 649），`ink_q8_m2d` 489，`ink_attn_b` 344，`ink_mix` 143，`moe_route` 132，`ink_gemm_nt` 110，`ink_res_par` 93。

每 1024 个 token 平均分出 200 个块（下限 128），大部分是各专家不满 64 个 token 的尾块。矩阵乘总是算满 64 行，约 1/3 的专家计算落在空行上。

改动：

- 专家：每块按 token 数选 16、32 或 64 行的 `matmul2d`（`moe_mm<GATE, M>`），同一线程组内分支一致。专家 1832 → 1591 ms。
- `ink_q8_m2d`：去掉 16 KB 的 fp32 输出暂存，直接按协作张量的元素下标写回；Q8_0 解码改为 `packed_char4` 向量读、`half4` 写；每个线程组 128 个 token × 64 行（矩阵乘 128 × 64）。489 → 约 420 ms。
- 路由：块长 > 16 时改为 `ink_norm_b`（RMS 归一乘 `ffn_norm`，写 `pxn`）→ `ink_gemm_nt`（fp32 simdgroup 矩阵乘算全部路由分数）→ `moe_topk_b`（每个 token 一个 SIMD 组做 sigmoid 与 top-8）。原 `moe_route` 每个 token 重读 1.2 MB 路由矩阵。132 → 约 37 ms。top-8 逻辑抽成 `route_topk`，与 `moe_route` 共用；块长 ≤ 16 与解码仍用 `moe_route`。

试过不采用：

- 专家再加 48 行一档：不变。
- 专家块长 128，按大小选 16 / 32 / 64 / 128 行：1591 → 1720 ms。
- 专家每个线程组 128 行权重（gate_up 64 + 64，down 128）：gate_up 1045 → 1150 ms，down 不变。

实测 pp512 1022、pp2048 1056、pp4096 1021 tok/s（改前 834 / 926 / 887）；tg128 50.9。`check_prompt_cache.py inkling` 中约 3990 个 token 的提示不缓存首 token 4730 → 4138 ms。

正确性：

- `inkling_moe_test` OK。
- `--prefill` 8/8，logits 误差 0.048。
- `--prefill-vs-step` 在 N = 17、33、64、130、300、600、1024、1025、1300、2100、3075 时下一个 token 相同（logits 差 0.002–0.39）。路由的求和顺序变了，差值与改前同一量级。
- `check_prompt_cache.py inkling` 通过。
- `check_dspark.py 128 2` 四个提示都一致。上海提示的 25 个 token 预填充改走新的路由，近似并列落回原来一边。

### 块长 2048 与快照只存窗口内的行

块长（`kInkPrefill`）1024 → 2048。与 1024 交替测两轮（每格 3 次）：

| 块长 | pp512 | pp2048 | pp4096 |
|---|---|---|---|
| 1024 | 1023–1027 | 1052–1060 | 992–1030 |
| 2048（采用） | 1017–1027 | 1094–1130 | 1047–1102 |

GPU 内存（`metine serve`，上下文 32768）19.99 → 21.17 GB，仍在 PRD 的 24 GB 以内。滑动层环形缓冲变为 1024 + 2048 = 3072 行。

快照原来按 min(位置, 容量) 存每个 KV 头的行。滑动层只会再读最后 `window` 个位置，所以改为只存这些位置（按环形下标，跨过末尾时分两段）。全局层仍存全部位置。没恢复的行保持原值，只出现在被屏蔽的位置上，与不恢复时一样。超过 1024 个 token 的旧快照文件字节数不同，加载时报状态布局不匹配并退出，删掉重建即可；不超过 1024 个 token 的旧快照格式相同，照常加载。

`check_prompt_cache.py inkling`（约 3990 个 token，环形下标跨过末尾）：完全命中首 token 55 ms（块长 1024，旧快照）→ 66 ms（块长 2048，旧快照）→ 44 ms（只存窗口）；剩 4 个 token 的命中 157 → 199 → 126 ms。输出都与不缓存逐字相同。

正确性：`--prefill` 8/8；`--prefill-vs-step` 在 N = 17、300、1024、1025、2047、2048、2049、2100、3075、4200 时下一个 token 相同；`inkling_attn_test`（改为 2048 个 token 一块）在 2600 与 4100 个位置、`inkling_moe_test` 通过；`check_dspark.py 128 2` 四个提示一致。

## 推测解码（T6.7）

DSpark 草稿模型的结构（`config.json` 的 `mtp_config`，DSPARK Q8_0 GGUF 的元数据，llama.cpp `src/models/dflash.cpp` 与 `src/models/dspark.cpp`）：

- 3 层，hidden 2304，24/8 头，head_dim 128，FFN 9216，RoPE（θ = 1e6），层 0、2 为滑动窗口 1024。
- DFlash 式块草稿（`dflash.cpp` 的 `graph_base`、`build_layers`）：块长 8（锚点 + 7 个 mask 位置），主干一次前向算整块；块内查询看草稿 KV 环与整块。
- 目标特征注入（`dflash.cpp` 的 `build_inject_inp`、`store_inject_kv`、`build_inject`，`target_layer_ids` = [5, 23, 41, 48]）：前三个是目标模型第 5、23、41 次层访问（从 0 计）的输入，48 是最终残差混合与 `output_norm` 之后的输出（llama.cpp `src/models/inkling2-loop.cpp`、`inkling2.cpp`）；每层另有 `ctx_mix`。
- 草稿头（`dspark.cpp` 的 `graph_dspark`，只有这部分在该文件里适用于 Inkling；文件后半是 DSV4 / Mistral 的图）：Inkling2 的 RNN 式 Markov 头（秩 256，`markov_head_type: rnn_hidden`），门控状态随块内位置逐个传递，并读入上一个已确认 token 的目标特征混合（`markov_ctx_mix`、`markov_ctx_norm`）；每个位置的抽样（[均匀数 | 1/温度]）按位置顺序进行，所以头部在块内是顺序的。没有置信度头（GGUF `dflash.has_confidence_head = False`）。
- 草稿 GGUF 没有 `token_embd` 与 `output.weight`，与目标模型共用嵌入和 lm_head。

实现（`src/dspark_gpu.cpp`，内核 `src/kernels/dspark.metal`；`metine run ... --temp 0 --dspark <DSPARK gguf> [--spec N]`，N 为草稿长度，默认 2，最大 7）：
- 只做贪心：要求 `--temp 0`、无惩罚、不用 `--prompt-cache`，否则报错退出（A21）。
- 目标侧取特征：`InklingGpu::feats` 打开时，批量路径在第 5、23、41 次访问（按时间顺序；对应访问槽 5、29、47，`encode_chunk` 的访问槽编号是物理层 0–23 再接第 2、3 遍）开始时把 h 拷进 `pfeat`，块末 `encode_rows_out` 对每一行做最终混合与 `final_norm`，作为第 4 个特征。
- 注入：`dsp_mix` 对每个位置算 3 层各自的 `ctx_mix` 加权和与 Markov 头的 `markov_ctx_mix`，各自 RMS 归一乘权重；`attn_k_ctx` / `attn_v_ctx` 用 Q8_0 GEMV，`dsp_qkv` 对 K 做每头 RMS 归一与 NeoX RoPE，写入草稿 KV（每层 8 头 × 上下文长度，fp16）。最后一行的 Markov 混合存为 f_rnn。
- 草稿块：锚点（未处理的最后一个 token）的嵌入取目标的 Q8_0 嵌入行，乘 `token_embd_norm` 归一；其余位置取 `mask_embd`。3 层：RMS → Q/K/V（Q8_0 GEMV）→ q/k 每头归一与 RoPE（块的 K/V 写入草稿 KV 的块位置，之后被注入覆盖）→ 非因果注意力，键为 [lo, pos0 + 块长)（滑动层 lo = pos0 − 1024）→ 输出投影与残差 → SwiGLU FFN 与残差；`output_norm` 之后用目标的 unembed 算第 1..N 行的 logits。
- Markov 头按位置顺序：joint = [状态, `markov_w1[prev]`, 第 i 行隐状态, f_rnn] 乘 `joint_proj`（bf16）加偏置，门控更新状态，`markov_w2`（bf16，200058 × 256）加偏置作 logits 偏置，加到基础 logits 后 softcap 30，argmax 得第 i 个草稿 token，作为下一步的 prev。每步 5 次调度。
- 验证：目标批量路径一次处理 [锚点, 草稿 1..N]（`encode_verify`），每一行做最终混合、归一、unembed（`ink_q8_gv`）与 argmax。接受最长的一致前缀 a 个，输出这 a 个草稿加目标在第 a 行的 token。
- 拒绝后的状态：位置退回 pos0 + a + 1；KV 后面的行不读、之后覆盖；短卷积历史在验证时按 token 记录输入（`hlog`，前 3 行是验证前的历史），下一轮开始时 `ink_hist_roll` 取第 a + 1 到 a + 3 行恢复。被接受的 a + 1 行特征在下一轮开始时注入草稿 KV。每轮一条命令缓冲：恢复历史 → 注入 → 草稿 → 验证。
- 提示预填充：每块（≤ 512 个 token）都走批量路径并注入，最后一行做 unembed 与 argmax。

正确性（A21）：
- 推测解码的输出与逐 token 贪心逐字相同：`tests/check_dspark.py`，4 个提示（代码、中文、1547 个 token 的长提示覆盖分块注入与草稿滑动窗口、513 个 token 的原始提示覆盖最后一块只有 1 个 token），草稿长度 1、2、3、7，每个 256 个 token，16 种全部相同。
- 草稿本身对照 llama.cpp 的接受长度：同一代码提示、草稿长度 3，metine（默认思考强度）每轮 2.69 个 token，llama.cpp 2.83。llama-cli 加不加 `--reasoning off` 生成文本与统计都相同（165 / 90），都是展开的思考；metine 默认思考强度时生成文本前 327 个字符与之相同，之后因目标量化不同（IQ4_NL 对 Q8_0 + NVFP4）分叉。`--no-think`（effort none）是另一种模板，思考很短，不作对照。按访问槽而不是时间顺序取特征时为 2.13，改正后为 2.69。

实测（代码提示，`--temp 0 -n 256`，默认思考强度；同一会话逐 token 解码 51.3 tok/s）：

| 草稿长度 | 每轮 token | 解码 |
|---|---|---|
| 1 | 1.72 | 50.6 tok/s |
| 2 | 2.34 | 55.5 tok/s |
| 3 | 2.69 | 53.1 tok/s |
| 4 | 3.07 | 52.3 tok/s |
| 5 | 3.19 | 47.3 tok/s |
| 7 | 3.81 | 44.8 tok/s |

`--no-think`（思考很短）时接受率低，草稿长度 3 为每轮 2.35 个 token、46.7 tok/s，低于逐 token 解码；中文提示草稿长度 2 为 1.79、42.6 tok/s；1547 个 token 的长提示（复述上下文）草稿长度 7 为 6.10、67.3 tok/s。

耗时（临时去掉验证测得）：注入、草稿与恢复每轮 4.1 ms（N = 2）、4.9 ms（N = 3）；其余是验证，3 个 token 约 38 ms。3 个 token 平均用到约 22 个不同专家（单 token 8 个），验证接近按这个专家数读权重的下限。代码类 ≥ 90 tok/s 未达成。

接受长度实测（第二轮）：llama.cpp（同一构建）以 IQ4_NL 为目标、DSPARK Q8_0 为草稿，`llama-cli --spec-type draft-dspark -md <dspark gguf> --spec-draft-n-max N -ngld 99 -c 4096 -st -n 256 --temp 0 -ngl 99 --reasoning off`，提示与 Qwen 推测解码相同（“Write a Python function that parses an ISO 8601 date string …”）。不加 `-c` 时按模型最大长度分配 KV，Metal 报内存不足。

| 草稿长度 | 平均接受长度（含目标 token） | 各位置接受率 | llama.cpp 解码 |
|---|---|---|---|
| 0（无草稿） | 1 | | 35.4 tok/s |
| 3 | 2.83 | 0.767、0.611、0.456 | 42.7 tok/s |
| 7 | 3.64 | 0.714、0.600、0.443、0.343、0.214、0.186、0.143 | 35.0 tok/s |

按 metine 实测成本估算（解码约 20 ms/token；验证块用上节“小块”路径，3 个 token 37.4 ms、8 个 71.6 ms，4 个约 45 ms；草稿 3 层 Q8_0 约 0.5 GB 加共用 lm_head 一次约 0.46 GB，按约 5 ms 计）：草稿长度 3 约 (45 + 5) / 2.83 ≈ 17.7 ms/token，约 56 tok/s；草稿长度 7 约 (72 + 5) / 3.64 ≈ 21 ms/token，约 47 tok/s。即使 4 个 token 的验证按峰值带宽 303.3 GB/s 读权重（稠密、路由与 unembed 约 1.9 GB 约 6.3 ms；4 个 token 各独立选 8 / 128 个专家时期望用到 128 × (1 − (120/128)^4) ≈ 29 个，约 6.7 GB 约 22 ms），再加现有屏障代价约 5 ms，合计约 33 ms；草稿长度 3 也只有约 (33 + 5) / 2.83 ≈ 13.4 ms/token，约 74 tok/s。90 tok/s 需 11.1 ms/token，按这组接受率达不到；DSpark 在 metine 上的预期收益约为逐 token 解码的 1.1 倍。

## 提示缓存与命令行（T6.8）

`metine run -m models/inkling-2-mini-mtw -p ...` 走 `InklingGpu`：Inkling 对话模板（`--effort`，`--no-think` 即 effort none），批量预填充提示（除最后一个 token），最后一个 token 走解码；`--temp 0` 用 GPU argmax（`--presence`、`--repeat` 在 GPU 的 top-k 内核里对已生成的 token 生效，与 Qwen 贪心路径相同），其余从读回的 logits 在 CPU 上抽样。加载后先跑一次预热（1 个 token 预填充 + 1 步解码，再复位），把内核管线编译移出首 token 计时。

`--prompt-cache FILE`：
- 快照内容：头（魔数、位置、token 数、模型文件大小）、提示 token、每次层访问的 4 份短卷积历史、KV 缓存已用的行（每个 kv 头前 min(位置, 容量) 行，环形缓冲按原位置布局存取）。983 个 token 实测 197.1 MB；约 3990 个 token 时按布局算约 0.39 GB（滑动层 40 × 1536 行 × 4 KB，全注意力层 8 × 3990 行 × 4 KB，加 3.8 MB 历史；T6.8 时环形缓冲 1152 行，约 0.32 GB）。T6.6 续把环形缓冲由 1152 行改为 1536 行后，旧版本保存的、超过 1152 个 token 的快照读取时报 does not match this model's state layout 退出，需要重新生成；≤ 1152 个 token 的快照仍可读。
- 预填充结束时在内存里拷一份快照，生成结束后再写文件，不占首 token 时间。
- 读取：文件不存在才算未命中（其它打开错误报错退出）；模型文件大小不同、上下文不够、文件被截断或多出字节都报错；缓存的 token 是提示（去掉最后一个）的前缀才用，否则未命中。命中且有新 token 时，预填充剩下的部分，并把更长的前缀写回缓存。

验证（`tests/check_prompt_cache.py inkling`，PRD.md 前 6000 字符作文档，约 3990 个 token，贪心 32 个 token，五种情形输出都与不用缓存逐字相同）：

| 情形 | 恢复 token | 首 token |
|---|---|---|
| 未命中，保存 | 0 | 31745 ms（不用缓存 31683 ms） |
| 完全命中 | 3990 | 49 ms |
| 前缀命中，剩 4 个 token（写回更长前缀） | 3990 | 132 ms |
| 更长前缀完全命中 | 3993 | 48 ms |
| 缓存不再是前缀，未命中 | 0 | 31988 ms |

同一脚本不带参数跑 Qwen，五种情形照旧通过（`eos_ids` 改为兼容标量与数组）。
