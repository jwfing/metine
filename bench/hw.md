# 本机硬件实测

构建：`cmake -S . -B build && cmake --build build`。

## GPU 属性（`build/gpu_info`）

| 项目 | 值 |
|---|---|
| name | Apple M5 Pro |
| architecture | applegpu_g17s |
| unified_memory | 1 |
| recommended_max_working_set_gb | 40.20 |
| max_buffer_length_gb | 30.15 |
| max_threadgroup_memory_bytes | 32768 |
| max_threads_per_threadgroup | 1024,1024,1024 |
| family_apple10 | 1 |
| family_metal4 | 1 |

GPU 核数 16，来自 `system_profiler SPDisplaysDataType`。

## CPU 属性与只读带宽（`build/cpu_bw`）

12 GiB 缓冲区，每线程读自己的分段 3 遍，NEON 128 位加载。先用 15 线程预热一遍，每个配置测 3 次取最大值。QoS 只是调度提示，没有核绑定。

| 项目 | 值 |
|---|---|
| cpu | Apple M5 Pro |
| hw.memsize | 51539607552 |
| hw.perflevel0.physicalcpu | 5 |
| hw.perflevel1.physicalcpu | 10 |
| FEAT_SME2 | 1 |
| FEAT_I8MM | 1 |
| sme_max_svl_b | 64 |

| qos | threads | GB/s |
|---|---|---|
| user-interactive | 1 | 86.4 |
| user-interactive | 2 | 155.5 |
| user-interactive | 3 | 207.4 |
| user-interactive | 4 | 234.2 |
| user-interactive | 5 | 232.2 |
| user-interactive | 6 | 244.2 |
| user-interactive | 8 | 241.6 |
| user-interactive | 10 | 231.1 |
| user-interactive | 12 | 245.1 |
| user-interactive | 15 | 247.4 |
| background | 1 | 88.5 |
| background | 2 | 109.2 |
| background | 3 | 129.1 |
| background | 4 | 137.9 |
| background | 5 | 141.8 |
| background | 6 | 143.7 |
| background | 8 | 144.6 |
| background | 10 | 147.2 |

结论：CPU 侧带宽约 240 GB/s，4 到 6 线程饱和；后台 QoS 约 147 GB/s；单线程约 86 GB/s。

## GPU 只读带宽（`build/gpu_bw`，T0.5）

4 GiB 共享缓冲区；每个线程按网格步长读取 `uint4` 并异或累加。`read_u4_x4` 每轮发出 4 个独立加载。用 GPU 时间戳计时，每个配置 5 次取最短。

| kernel | threads/tg | threadgroups | GB/s |
|---|---|---|---|
| read_u4 | 64 | 64 | 207.3 |
| read_u4 | 64 | 256 | 262.1 |
| read_u4 | 64 | 1024 | 282.9 |
| read_u4 | 64 | 4096 | 288.0 |
| read_u4 | 64 | 16384 | 289.7 |
| read_u4 | 128 | 64 | 286.5 |
| read_u4 | 128 | 256 | 269.2 |
| read_u4 | 128 | 1024 | 285.6 |
| read_u4 | 128 | 4096 | 291.0 |
| read_u4 | 128 | 16384 | 293.4 |
| read_u4 | 256 | 64 | 258.7 |
| read_u4 | 256 | 256 | 280.6 |
| read_u4 | 256 | 1024 | 281.7 |
| read_u4 | 256 | 4096 | 288.5 |
| read_u4 | 256 | 16384 | 292.5 |
| read_u4 | 512 | 64 | 266.3 |
| read_u4 | 512 | 256 | 279.0 |
| read_u4 | 512 | 1024 | 281.6 |
| read_u4 | 512 | 4096 | 293.6 |
| read_u4 | 512 | 16384 | 291.0 |
| read_u4 | 1024 | 64 | 287.9 |
| read_u4 | 1024 | 256 | 290.9 |
| read_u4 | 1024 | 1024 | 294.9 |
| read_u4 | 1024 | 4096 | 300.8 |
| read_u4 | 1024 | 16384 | 302.1 |
| read_u4_x4 | 64 | 64 | 295.7 |
| read_u4_x4 | 64 | 256 | 289.0 |
| read_u4_x4 | 64 | 1024 | 276.4 |
| read_u4_x4 | 64 | 4096 | 292.3 |
| read_u4_x4 | 64 | 16384 | 293.4 |
| read_u4_x4 | 128 | 64 | 292.2 |
| read_u4_x4 | 128 | 256 | 290.3 |
| read_u4_x4 | 128 | 1024 | 286.0 |
| read_u4_x4 | 128 | 4096 | 292.3 |
| read_u4_x4 | 128 | 16384 | 291.1 |
| read_u4_x4 | 256 | 64 | 281.2 |
| read_u4_x4 | 256 | 256 | 293.1 |
| read_u4_x4 | 256 | 1024 | 288.7 |
| read_u4_x4 | 256 | 4096 | 293.6 |
| read_u4_x4 | 256 | 16384 | 292.2 |
| read_u4_x4 | 512 | 64 | 288.0 |
| read_u4_x4 | 512 | 256 | 293.9 |
| read_u4_x4 | 512 | 1024 | 294.9 |
| read_u4_x4 | 512 | 4096 | 290.5 |
| read_u4_x4 | 512 | 16384 | 298.5 |
| read_u4_x4 | 1024 | 64 | 290.6 |
| read_u4_x4 | 1024 | 256 | 291.3 |
| read_u4_x4 | 1024 | 1024 | 294.9 |
| read_u4_x4 | 1024 | 4096 | 301.0 |
| read_u4_x4 | 1024 | 16384 | 303.3 |

结论：GPU 只读带宽峰值约 300 GB/s（表中最大 303.3），为标称 307 GB/s 的约 99%；线程组 1024、线程组数 ≥ 4096 时最高。多数配置在 285 到 300 GB/s。解码 GEMV 的 90% 目标对应约 270 GB/s。

## GPU 与 CPU 同时读（`build/gpu_bw concurrent`，T0.6）

GPU 用 `read_u4_x4`（1024 线程/组，16384 组）在一个命令缓冲里读 4 GiB 缓冲区 40 遍，按 GPU 时间戳算带宽。CPU 线程（user-interactive QoS）先启动 0.2 秒，按 64 MiB 分块循环读另一个 8 GiB 缓冲区；CPU 带宽取 GPU 命令缓冲提交到完成这段时间内读到的字节数。连续运行两次：

| cpu_threads | gpu_GB/s | cpu_GB/s | total_GB/s |
|---|---|---|---|
| 0 | 289.1 / 290.1 | 0.0 / 0.0 | 289.1 / 290.1 |
| 1 | 258.9 / 261.2 | 28.8 / 30.2 | 287.7 / 291.3 |
| 2 | 234.0 / 234.1 | 57.5 / 57.1 | 291.6 / 291.2 |
| 4 | 196.3 / 196.2 | 94.5 / 94.6 | 290.8 / 290.8 |
| 6 | 182.0 / 184.0 | 107.7 / 108.3 | 289.7 / 292.3 |
| 10 | 202.3 / 206.2 | 87.6 / 87.6 | 290.0 / 293.8 |

结论：GPU 与 CPU 同时读时总带宽封顶约 290 GB/s，与 GPU 单独读相同。CPU 读多少，GPU 就少多少。解码阶段 CPU 不应做任何读权重的工作。

## 命令提交开销（`build/dispatch_bench`，T0.7）

内核 `step`：64 个线程组 × 256 线程，每个线程对一个 float 加 1。同一命令缓冲内的调度前后依赖：旧接口用默认串行编码器，Metal 4 接口在相邻调度之间插入 `barrierAfterEncoderStages`。每个配置跑 200 次，丢弃前 50 次预热，取中位数。每个配置结束后核对缓冲区每个元素等于该配置累计调度次数（最多 100000，float 可精确表示），漏执行或并发丢更新都会报错。

- encode_us：CPU 编码一个命令缓冲的时间。
- gpu_us：GPU 执行时间。旧接口取 `MTLCommandBuffer` 的 GPU 时间戳；Metal 4 取提交反馈 `MTL4CommitFeedback` 的 GPU 时间戳，并检查其 `error`。
- wall_us：从开始编码到 CPU 得知完成（`waitUntilCompleted` 或共享事件）的时间。

连续运行 3 次，第 2、3 次结果一致，下表为第 3 次：

| api | dispatches | encode_us | gpu_us | wall_us | wall_us_per_dispatch |
|---|---|---|---|---|---|
| legacy | 1 | 2.5 | 2.0 | 121.2 | 121.21 |
| legacy | 50 | 8.8 | 44.4 | 164.3 | 3.29 |
| legacy | 200 | 25.5 | 173.0 | 303.5 | 1.52 |
| legacy | 500 | 54.2 | 430.8 | 646.2 | 1.29 |
| metal4 | 1 | 2.0 | 1.9 | 110.2 | 110.21 |
| metal4 | 50 | 10.6 | 43.9 | 159.5 | 3.19 |
| metal4 | 200 | 22.9 | 173.5 | 297.5 | 1.49 |
| metal4 | 500 | 54.3 | 429.9 | 635.4 | 1.27 |

第 1 次运行时 legacy 的 gpu_us 偏高（200 次调度 287 µs），推断为 GPU 从空闲状态升频所致；预热 50 次不足以消除首次运行的影响。

结论：

- 一次提交加等待的往返固定成本：旧接口约 120 µs，Metal 4 约 110 µs。
- 有依赖的小调度每次 GPU 时间约 0.86 µs（430 µs / 500）。墙钟边际成本按 200 到 500 次之差计算：旧接口约 1.14 µs/次，Metal 4 约 1.13 µs/次。
- 每 token 调度预算（按墙钟边际成本 1.14 µs/次）：Qwen 一个 token 约 55 ms，3% 为 1.65 ms，扣除一次往返后约 1350 次；Inkling 按 65 tok/s 约 15 ms，10% 为 1.5 ms，约 1220 次。PRD 5.2 第 5 条要求 Inkling 每次层访问不超过 4 次调度，48 次访问合计约 192 次，在预算内。
- 每 token 只等待一次，不在 token 内回读 CPU。
