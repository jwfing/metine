# AGENTS.md

Instructions for coding agents and contributors.

## Project

mINF (`minf`): a Metal-native LLM inference engine for Apple Silicon, developed on an Apple M5 Pro (16-core GPU, 48 GB). Other Apple chips with Metal 4 also run it ([docs/PRD.md](docs/PRD.md) section 6). Supports Qwen3.8-27B and Inkling 2 Mini. The GPU runs the forward pass; the CPU tokenizes, samples and schedules.

Requirements: [docs/PRD.md](docs/PRD.md). Task checklist: [docs/TASKS.md](docs/TASKS.md).

## Tech stack

- C++20 and Objective-C++ (Metal API); kernels in MSL (`-std=metal4.1`).
- CMake build; shaders are compiled at build time with `xcrun metal` into `build/minf.metallib`.
- Objective-C++ files use `-fobjc-arc`; headers expose only C++ types (Metal objects are held as `void *`).
- GPU runtime (`src/gpu.mm`): Metal 4 command queue, residency sets, argument tables bound by GPU address; buffers must be allocated before `begin()`.
- Weight format: `minf convert` writes `model.mtw` into a model directory (`models/*-mtw`).
- Qwen: `QwenGpu` (`src/qwen_gpu.cpp`) reads the mtw directory; the source is an MLX 4-bit directory, or a GGUF plus HF config directory. `QwenRef` (`src/qwen_ref.cpp`) is a CPU float reference used only by tests. Kernels are in `src/kernels/*.metal`.
- Inkling: `minf convert <inkling_dir> <out_dir>` converts native weights to mtw (dense Q8_0, experts native NVFP4 / MXFP8). `InklingRef` (`src/inkling_ref.cpp`, CPU reference) reads native, GGUF or mtw. `InklingGpu` (`src/inkling_gpu.cpp`) reads mtw; kernels in `src/kernels/inkling*.metal` and `moe.metal`.
- DSpark speculative decoding: `DsparkGpu` (`src/dspark_gpu.cpp`, kernel `dspark.metal`) reads the DSpark Q8_0 GGUF draft directly, shares `Gpu`, embeddings and unembedding with `InklingGpu`, greedy only.
- Multi-chip ([docs/chips.md](docs/chips.md)): `Gpu::device` is the device profile (`src/gpu.mm`); memory budget is checked at load; Inkling prefill parameters live in `InkTune`; `minf tune` (`src/tune.cpp`) writes a tuning file into the model directory; kernels fall back when `matmul2d` pipelines cannot be built. Test overrides: `MINF_WORKING_SET_GB`, `MINF_NO_TENSOR=1`, `MINF_INK_TUNE`.
- DSpine speculative decoding: `DspineGpu` (`src/dspine_gpu.cpp`, kernel `dspine.metal`) reads a converted DSpine mtw draft, takes hidden states captured from 5 Qwen layers, greedy and sampled; `minf run --dspine` and `minf serve --dspine`.
- Server: `minf serve` (`src/server.cpp`), OpenAI-compatible `/v1/chat/completions`, one resident model, switched by the request's `model`. During request parsing `MINF_FAIL` throws `MinfError` (`minf_throw`) and returns 400; generation and GPU errors still exit.
- No third-party runtime dependencies beyond system frameworks (Metal, Foundation, Accelerate, IOKit).
- References and baselines: the Qwen MLX path is checked against mlx-lm in `.venv`; GGUF paths against llama.cpp built in `third_party/` (not committed); `tests/llama_dump.cpp` builds only when llama.cpp is built. Native Inkling weights are checked against transformers.
- Python 3.12 and test dependencies live in `.venv/`, installed with `uv` using `UV_PYTHON_INSTALL_DIR=third_party/uv-python` and `UV_CACHE_DIR=.tmp/uv-cache`.

## Conventions

- Files are at most 1000 lines. Comments are at most one line and only when necessary. No dead code.
- Expose errors: on failure, print the reason and exit. Never swallow errors.
- Models, third-party sources, the venv and temporary files go in `models/`, `third_party/`, `.venv/`, `.tmp/` and are never committed.
- Read and write only inside the project directory.
- Sources in `src/`, benchmark tools in `bench/`, tests in `tests/` (Python scripts run with `.venv/bin/python` and compare against reference implementations).
- Runtime logs go to stderr with the prefix `[minf]`. Fatal errors use `MINF_FAIL`, which prints the reason and exits.
- Documentation is in English, plain and concise. Describe what exists now, not the development history.

## Workflow

For each task: implement, review, tick the item in [docs/TASKS.md](docs/TASKS.md), commit, push.
