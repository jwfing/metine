# Serving benchmark with AIPerf

End-to-end serving performance of mINF, ollama and oMLX on the same Mac, measured with [NVIDIA AIPerf](https://github.com/ai-dynamo/aiperf), an open-source client for OpenAI-compatible streaming endpoints. These are not MLPerf results: the models are not in an MLPerf suite and the runs are not audited.

## Method

- **Client.** AIPerf 0.14.0 from `.venv`, `aiperf profile --endpoint-type chat --streaming`. The same client, prompts and request parameters are used for every engine.
- **Isolation.** The script runs under `caffeinate -i`, so the Mac cannot idle-sleep during a run (a sleep stalls the engine while client timers keep running). One engine runs at a time. `bench/aiperf.sh` stops all engines and checks that their ports are free before starting the next one. Each engine gets one short warm-up request that loads the model; it is not measured.
- **Load.** Concurrency 1 (one user on one Mac). mINF serves one request at a time.
- **Prompts.** AIPerf synthetic prompts from its `coding` corpus (code, shell output, JSON, tracebacks, diffs), so speculative decoding sees realistic text. Each trial uses its own random seed and every request has a distinct prompt, so no request reuses a cached prefix from an earlier one.
- **Lengths.** Input/output tokens 1024/256, 4096/512, 16384/1024 and 32768/1024. Output length is fixed with `max_tokens` plus `ignore_eos: true`; the tables report the server-side token counts from `usage`, which show whether each engine reached the target.
- **Repetitions.** 3 trials per cell, 3 requests per trial. Tables show the mean ± standard deviation of the per-trial averages.
- **Thinking.** `reasoning_effort: "none"`. Qwen then does not think. Inkling has no off switch: effort 0 still writes a short reasoning section, which counts as output tokens on every engine.
- **Sampling.** Each model's `generation_config.json`: Qwen temperature 1.0, top_p 0.95, top_k 20; Inkling temperature 1.0. All three engines decode speculatively with their own MTP setup.
- **Metrics.** TTFT is the time to the first streamed token. Prefill rate is server input tokens / TTFT. Decode rate is 1000 / ITL, where AIPerf's ITL is (request latency − TTFT) / (output tokens − 1), so it does not depend on how an engine groups tokens into stream chunks.

## Engines and weights

| Engine | Version | Qwen3.8-27B | Inkling 2 Mini |
|---|---|---|---|
| mINF | this repository | `models/qwen3.8-27b-mtw` (MLX 4-bit + MTP head), `--ctx 65536 --cache-gb 12` | `models/inkling-2-mini-mtw` (Q8_0 dense, native NVFP4 / MXFP8 experts) |
| ollama | 0.40.17 | `qwen3.8:27b` (nvfp4, MLX runner, MTP), `OLLAMA_CONTEXT_LENGTH=65536` | not run: the official model needs a download; the GGUF fails to load (`unknown model architecture: 'inkling2_loop'`) |
| oMLX | 0.8.3 | `mlx-community/Qwen3.8-27B-4bit` + `Qwen3.8-27B-MTP-4bit` draft | native weights with `mtp.safetensors`, MTP on |

The weights differ in format between engines; ollama's chat template also renders about 40 fewer prompt tokens than the Hugging Face template used by mINF and oMLX.

## Run

```sh
OMLX_API_KEY=<key> bench/aiperf.sh qwen minf ollama omlx
OMLX_API_KEY=<key> bench/aiperf.sh inkling minf omlx
.venv/bin/python bench/aiperf_report.py qwen
.venv/bin/python bench/aiperf_report.py inkling
```

`TRIALS`, `REQUESTS` and `CELLS` override the defaults. oMLX writes its command-line options into `~/.omlx/settings.json`; the script restores the file afterwards.
