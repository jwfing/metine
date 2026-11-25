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
