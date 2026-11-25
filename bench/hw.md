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
