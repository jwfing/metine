# Qwen3.8-27B in mINF

This page describes how mINF runs Qwen3.8-27B on the GPU: the weight layout, the decode, verify and prefill paths, MTP speculative decoding, prompt caching, and known limits. Numbers are from a Mac mini M5 Pro (16-core GPU, 48 GB). Full benchmark tables are in [performance.md](./performance.md). The overall engine design is in [architecture.md](./architecture.md).

Source: `src/qwen_gpu.cpp`, `src/qwen_gpu.h`, kernels in `src/kernels/`. The CPU float reference `src/qwen_ref.cpp` is used only by the comparison tests.

## Model structure

| Item | Value |
|---|---|
| Layers | 64: 48 Gated DeltaNet (linear attention) layers and 16 full attention layers (every 4th layer) |
| Hidden size / FFN size | 5120 / 17408 (SwiGLU) |
| Full attention | 24 query heads, 4 KV heads, head dim 256, partial RoPE (25% of dims), sigmoid output gate |
| Gated DeltaNet | 16 key heads, 48 value heads, head dim 128, causal conv kernel 4, fp32 recurrent state |
| Vocabulary | 248320 |
| MTP head | 1 full attention layer + FFN, an `fc` projection and 3 norms; shares the embedding and `lm_head` with the main model |

The MTP head comes from a separate checkpoint (`mlx-community/Qwen3.8-27B-MTP-4bit`) and is merged at conversion time.

## Weights: the mtw format

`minf convert` writes a directory with `config.json`, the tokenizer, the chat template and one `model.mtw` file. Tensors are laid out the way the GPU kernels read them and 256-byte aligned, so loading is a plain memory map.

### MLX 4-bit (main path)

Source: `mlx-community/Qwen3.8-27B-4bit` (affine 4-bit, group 64, one scale and bias per group).

- Projections that read the same input are fused into one matrix: `lin_in` (DeltaNet qkv, z, b, a: 16480 rows), `attn_in` (q with gate, k, v: 14336 rows), `gate_up` (34816 rows).
- Scale and bias are stored interleaved per group as bf16 (`.sb` tensors).
- Every 4-bit nibble is stored XOR 8 (that is, q − 8, a signed int4). This is the signed int4 that `matmul2d` expects, so prefill can feed weights to the tensor units without conversion. Decode and batched GEMV undo it with `v ^ 0x88888888` when they read a word, at no measurable cost. The file records `q4: xor8`. Older files without it are rejected at load time.
- Per token, decode reads 14.418 GB of weights (input embedding rows and the MTP layer are not counted).

### IQ3_S GGUF (3.5 bpw path)

Source: the IQ3_S file from `ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF`. It is a per-tensor mix of 10 quantization types (IQ3_S, IQ3_XXS, IQ4_XS, Q4_K, Q2_K, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_M, BF16).

- `minf convert <gguf> <out> <hf_dir>` keeps each quantized tensor's bytes unchanged. Config and tokenizer come from the HF directory of the same model; the converter checks the GGUF hyperparameters and vocabulary against it.
- llama.cpp stores DeltaNet value heads in tiled order, `ssm_a` as −exp(A_log), and norm weights with the +1 folded in. The mtw metadata `v_heads` records the head order, small tensors are stored as F32, and both paths share the same DeltaNet and attention kernels.
- Decode uses per-type GEMV kernels (`gemv_gguf.metal`). There is no batched prefill for this path: prompts are processed token by token.
- Per token, decode reads 11.353 GB.

The IQ formats and their dequantization tables follow llama.cpp / ggml (MIT, see [licenses/ggml-MIT.txt](../licenses/ggml-MIT.txt)).

## Decode

One token runs as one GPU command sequence with no CPU readback inside the token. In greedy mode the GPU does argmax and runs 16 to 256 steps per command buffer.

- **4-bit GEMV** (`gemv.metal`): each SIMD group computes 4 rows; each lane reads 16 bytes (32 weights) of a row per iteration and computes `s·Σq·x + b·Σx`, then `simd_sum`. 64 threads per threadgroup. In isolation the GEMV reaches 286–294 GB/s on all Qwen shapes, 94–97% of the measured 303.3 GB/s peak.
- **Fusion**: the input RMSNorm is folded into the GEMV (Σx² accumulated in the main loop, result scaled by 1/rms); the residual add is folded into the output (`y += Wx`); gate and up are read together and `silu(g)·u` is computed in registers (`gemv_q4_swiglu_norm`), so only 17408 values are written.
- **DeltaNet** (`deltanet.metal`, `deltanet_fused`): conv and recurrence in one kernel, 512 threads per head; the state is read into registers once and written once per call. About 302 MB of DeltaNet state is read and written per token.
- **Attention** (`attention.metal`): `attn_prep` does q/k RMSNorm, RoPE and writes the fp16 KV cache; `attn_partial` / `attn_combine` split the context across threadgroups.
- **Sampling** (`sample.metal`): `topk_partial` applies presence and repetition penalties while reading logits; `argmax_final` finishes greedy selection on the GPU.

Result: 17.3–17.8 tok/s (tg128) at an effective 254–257 GB/s, 84–85% of peak. Submit, encode and sync overhead is 0.18–0.19% of decode wall time. GPU busy time equals token time, so decode is GPU bound.

Profile of one token: with all GEMVs removed a token takes 1.68 ms; DeltaNet is about 1.5 ms; short-context attention and sampling about 0.1 ms each. Individual GEMV dependency chains take the same time as MLX's `quantized_matmul` chains (for example `down` 191 µs vs 187.5 µs). Each token has 353 dependent dispatches, and a barrier adds 10–20 µs of GPU idle time, about 3 ms per token in total. The remaining gap to MLX, about 1.8 ms per token, is these dependency bubbles plus the DeltaNet state traffic. Tried without gain: 2 or 8 rows per SIMD group, persistent-grid GEMV, 8 SIMD groups per threadgroup, interleaved gate/up rows, overlapping DeltaNet with the input projection, 1024 threads per DeltaNet head, barriers without cache flush.

IQ3_S decode runs at 16.0 tok/s (181 GB/s), versus 18.2 tok/s for llama.cpp on the same file. Per-type GEMV throughput ranges from 79 GB/s (Q2_K) to 288 GB/s (IQ4_XS). With all barriers removed (wrong results, timing only) it reaches 18.3 tok/s, so barriers and dependency bubbles cost about 6.6 ms per token on this path.

## Batched verify

`QwenGpu::verify` runs nb ≤ 8 tokens in one forward pass and reads the weights once. Two GEMV implementations are used:

- **nb ≤ 3: fp32 batched GEMV** (`gemv_batch.metal`, `gemv_q4_batch{NB}_*`). The batch size is a compile-time template parameter (a runtime loop bound pushes the accumulators to the stack). Each thread loads the input slices of all tokens into registers, decodes each weight word once and accumulates for every token.
- **nb ≥ 4: half weights in threadgroup memory + `matmul2d`** (`verify.metal`). `half_rows` converts the input rows to half (optionally after RMSNorm). `verify_h4` processes 32 rows per threadgroup (128 threads), K in steps of 64: each thread decodes two 4-bit weights per half2 operation, applies scale and bias, and writes them into double-buffered threadgroup memory. `matmul2d` (16 × 32 × 64, half × half, fp32 accumulate) accumulates across the whole K and writes the result once, with no per-group tail work. This is possible because the scale and bias are applied while decoding the weights, not on the matmul output.

DeltaNet runs the nb tokens sequentially inside `deltanet_fused` with the state in registers. Attention reads the KV cache once for the whole batch: `attn_prep` writes q grouped by kv head, so the 6 q heads of a kv head times nb tokens form one matrix of at most 48 rows. `attn_partial_mm` gives each threadgroup one kv head and one 256-token chunk, computes QKᵀ and PV with `matmul2d` (64 × 64 blocks, causal mask per token), and writes the same partials as `attn_partial`; `attn_combine` merges them per token. Without `matmul2d` the single-token `attn_partial` runs once per token. Argmax uses the single-token kernels, one dispatch per token.

Cost per forward (`build/verify_bench`, position 64, best of 12):

| Tokens per forward | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| ms | 56 | 65 | 79 | 86 | 87 | 88 | 89 | 91 |

Without `matmul2d` (see [chips.md](./chips.md)) the fp32 batched GEMV is used for all sizes: 107, 125, 148, 197 and 235 ms for nb = 4–8.

Cost per forward at long context (`build/verify_bench models/qwen3.8-27b-mtw 4096 16384 32768`), with one attention dispatch per token and with `attn_partial_mm`:

| Position | nb = 1 | nb = 2, per token / batched | nb = 8, per token / batched |
|---|---|---|---|
| 4096 | 58 | 69 / 69 | 106 / 95 |
| 16384 | 65 | 81 / 79 | 160 / 107 |
| 32768 | 73 | 99 / 93 | 233 / 122 |

## Prefill

`QwenGpu::prefill` processes the prompt in chunks (`--prefill-chunk`, default 512, maximum 1024). Each layer per chunk:

1. `quant_act`: optional RMSNorm, then symmetric int8 quantization per 64-element group, storing the scale and the scaled group sum.
2. `gemm_q4` input projection (int8 activations × 4-bit weights).
3. DeltaNet layers: `deltanet_fused` over the whole chunk. Attention layers: `attn_prep` (writes the chunk's KV) and `attn_prefill`.
4. Output projection added to the residual, then FFN: `gemm_q4` gate_up, `quant_act` in SwiGLU mode, `gemm_q4` down added to the residual.
5. With MTP, the MTP head is brought up to date in the same chunk through the same GEMM path.

### GEMM

The 64-row kernel (`gemm_q4`) follows the structure of the int8 NAX GEMM in MLX PR #4802:

- 4 SIMD groups each own 16 rows × 64 columns and run independent 16 × 64 × 32 int8 × int8 `matmul2d` operations with int32 accumulation.
- Each thread holds its activation fragment in registers (MLX `BaseNAXFrag` layout) and prefetches the next block from device memory. `quant_act` writes x in the matching order.
- All threads read 4-bit weight words and decode them to int8 in threadgroup memory (double-buffered, one barrier per group of 64).
- Per group the tail applies `acc += P·(s_w·s_x) + (8·s_w + b_w)·Σx`. MLX scales and biases change every 64 elements of K, so partial sums must be read out per group; this keeps tensor and vector work partly serialized.

Throughput is 26.5–26.7 TOPS on the FFN up shape, 62% of the 42.8 TOPS int8 × int4 `matmul2d` peak. Chunks of ≤ 16 rows use `gemm_q4_16`, which reads int4 directly in `matmul2d`: the decode-to-threadgroup structure does not amortize with few rows. Both kernels give the same per-row values, so results do not depend on how a prompt is split.

### Attention

`attn_prefill` processes 32 query rows per threadgroup per query head and walks K/V in blocks of 32 positions. QKᵀ (32 × 32, K = 256) and P·V (32 × 256) run on `matmul2d` (fp32 Q × fp16 K, fp16 P × fp16 V, fp32 accumulate); the causal mask and online softmax run in threadgroup memory. At 2048 rows a layer takes 8.31 ms, 0.065 ms per token over the 16 attention layers.

### DeltaNet

Prefill uses the same sequential in-kernel recurrence as decode: the state stays in registers for the whole chunk. It costs about 0.20 ms per token over 48 layers (2.09 ms per layer at 512 tokens, 8.58 ms at 2048).

The chunked parallel form (WY representation, chunk 64, fp32 `simdgroup_matrix`) was implemented and measured. It matched the recurrence to 1.8e-6 but was slower: 2.59 / 9.32 ms per layer at 512 / 2048 tokens, against 2.26 / 8.55 ms for the recurrence in the same run. The 64-step forward substitution inside each chunk and the chunk-to-chunk scan are both sequential and carry barriers, so they do not beat one register-resident step per token. DeltaNet is under 10% of prefill time, so even a 2× faster chunked kernel would add little. The kernel was removed.

### Result

pp512 458 tok/s and pp2048 448 tok/s, against 392 / 411 for MLX and 309 / 307 for llama.cpp (Q4_K_M).

## MTP speculative decoding

### Draft

The MTP input at position q is the embedding of token x(q+1) and the main model's final normalized hidden state h(q): `fc(concat(enorm(e), hnorm(h)))`, then one attention layer with its own KV cache, an FFN, the MTP norm and the shared `lm_head`. RoPE uses position q, as in vLLM. Draft step j uses the MTP's own normalized output as h. One draft step costs 3.45 ms, most of it reading the shared `lm_head`.

### Verify and rollback (greedy)

Each step verifies [last, d1..dk] in one batched forward, compares the drafts against the main model's argmax, accepts the first a, and emits d1..da plus the main model's token at position a.

- **KV cache**: the position counter moves back to P + a + 1; rejected positions are overwritten later.
- **DeltaNet**: recurrent and conv states are double-buffered (kernels read the old slot and write the new one). The batched forward stores each layer's input projections in a history buffer. When a < k, each of the 48 linear layers replays the first a + 1 tokens from the old slot into the new one; the layers are independent, so no barriers are needed.
- **MTP**: the accepted a + 1 positions are fed to the MTP with the main model's hidden states in one batch, and the next drafts are chained from the last one.

Greedy speculative output is tested token-for-token against non-speculative greedy output (`tests/check_spec.py`, draft limits 2, 4 and 7, 128 and 256 tokens). Verify logits differ from the single-token path by up to 1.6e-3 (half activations for nb ≥ 4), so a near-tie could in principle resolve differently.

### Sampling mode

The draft is the MTP argmax, so standard speculative sampling (accept with min(1, p/q)) reduces to: accept draft d with probability p(d) under the target distribution (penalties → temperature → top_k → top_p → min_p), on rejection sample from p with d removed and renormalized, and sample one more token if all drafts are accepted. The distributions are computed on the CPU from the verify logits, and penalties include drafts already accepted in the step. `build/spec_sampler_test` checks the resulting distributions against token-by-token sampling. `minf run` and `minf serve` both use this path when sampling.

### Adaptive draft length

The draft length is chosen per step from draft confidence. This follows the confidence-based truncation ("D-cut") idea from nanoattention.

While drafting, `lse_partial` and `conf_final` compute the vocabulary log-sum-exp and output the draft token's probability c. Measured acceptance by confidence (three prompts, draft limit 7, counting only positions whose earlier drafts were all accepted):

| c | ≥ 0.99 | 0.95–0.99 | 0.90–0.95 | 0.80–0.90 | 0.70–0.80 | 0.50–0.70 | < 0.50 |
|---|---|---|---|---|---|---|---|
| Acceptance | 0.99 | 0.96 | 0.81 | 0.73 | 0.62 | 0.44 | ≈ 0.28 |

Policy (`QwenGpu::adapt_drafts`):

1. Draft 2 tokens.
2. If the cumulative probability P₂ = c₁·c₂ ≥ 0.7, draft up to the limit (`--spec`, default 7) in one more command buffer.
3. Verify r drafts, where r maximizes `(1 + Σ_{i≤r} P_i) / ((3.45 ms + a_d·L) × drafted + T_v(r + 1) + a_v·L)`. T_v is the measured verify cost table above (the fp32 GEMV table when `matmul2d` is unavailable). L is the context length in thousands of tokens; a_d = 0.035 ms is the MTP layer's attention and a_v = 0.9 ms the batched verify attention (0.53 ms per token without `matmul2d`). Long contexts make the fixed verify cost larger, so longer drafts pay off.

The first step after the prompt always drafts 2. Parameter sweep (tok/s on short / long / code prompts):

| First stage | Threshold | Short | Long | Code |
|---|---|---|---|---|
| Fixed 4 | – | 29.3 | 28.9 | 39.8 |
| 2 | 0.5 | 28.5 | 31.8 | 45.4 |
| 2 | 0.6 | 28.4 | 32.2 | 46.0 |
| 2 | 0.7 (used) | 29.3 | 31.9 | 45.7 |
| 2 | 0.8 | 28.7 | 31.0 | 45.8 |
| 3 | 0.6 | 28.0 | 31.0 | 45.3 |
| 4 | 0.7 | 29.1 | 31.4 | 44.8 |

Result: 44.7 tok/s on the regression code prompt (2.43× the fastest non-speculative baseline); 29.2 / 31.5 tok/s end to end through `minf serve` on short / long prompts.

## Prompt cache and state snapshots

`minf run --prompt-cache FILE` saves and restores the full model state.

- **Snapshot**: header (magic, position, token count, MTP flag, model file size), the token sequence, then for each DeltaNet layer the current slot with its conv and recurrent state, and for each attention layer (including MTP) the K/V for positions [0, pos). Buffers are CPU-visible shared memory, so this is a plain copy. The host buffer is allocated and pre-faulted on another thread during prefill.
- **Restore**: a mismatch in magic, sizes, slots or model size is an error. A missing file, a token sequence that is not a prefix of the prompt, or a missing MTP state counts as a miss. DeltaNet state cannot be truncated, so only a whole stored prefix can be reused.
- **Same output**: with `matmul2d`, every prefill chunk goes through the int8 GEMM (≤ 16 rows via `gemm_q4_16`), and per-row values do not depend on chunk size. A cache hit therefore produces the same output as an uncached run. `tests/check_prompt_cache.py` checks this for all cases below.

`tests/check_prompt_cache.py` (the first 6000 characters of docs/PRD.md plus a question, 1725 tokens, greedy, 32 tokens):

| Case | Restored tokens | First token | Output vs uncached |
|---|---|---|---|
| Miss (writes file) | 0 | 4006 ms | Same |
| Full hit | 1725 | 85 ms | Same |
| Prefix hit, 4 new tokens | 1725 | 177 ms | Same |
| Longer prefix, full hit | 1728 | 84 ms | Same |
| No longer a prefix (miss) | 0 | 3994 ms | Same |
| Prefix hit, 31 new tokens | 1725 | 217 ms | Same |

With a 3698-token document the 4-new-token case measured 194–218 ms, so it can exceed 200 ms on long prompts; most of the variation is in reading the cache file (about 24–46 ms). Under a chat template, appending text after a user message changes the template tokens at the end, so only earlier complete turns form a reusable prefix.

## Precision

| Path | Activations | Difference from fp32 single-token path |
|---|---|---|
| Decode | fp32 | Reference. Greedy output matches mlx-lm (fp32) for 256/256 tokens. |
| Verify, nb ≤ 3 | fp32 | Logits max abs diff ≤ 1.9e-4 |
| Verify, nb ≥ 4 | half (clamped to ±65504) | Logits max abs diff 1.0e-3–1.6e-3 |
| Prefill | int8, per 64-element group | Logits differ by about 1% (max abs diff 0.113 on a logit range of 12.2) |

Because of int8 prefill, greedy output after a prompt can diverge from an fp32 token-by-token prompt within 256 tokens on some prompts. `--prefill-chunk 0` processes the prompt token by token in fp32. Half verify activations are clamped to the half range; int8 prefill scales per group and has no such limit.

## Known limits

- Token-by-token decode (17.3–17.8 tok/s) is about 3–6% slower than MLX (18.4 tok/s). The remaining gap is dependency barriers and DeltaNet state traffic.
- IQ3_S decode is about 12% slower than llama.cpp on the same file, and IQ3_S has no batched prefill (about 16 tok/s prompt processing).
- Prefill GEMM reaches 62% of the int8 × int4 `matmul2d` peak. The per-group MLX scales and biases force a readout every 64 elements of K.
- Batched verify is limited to 8 tokens (draft limit 7).
- The DFlash block-diffusion draft model is not implemented; MTP is the only Qwen draft.
- Prompt cache reuse needs an exact token prefix. With 4 new tokens the first token takes about 0.2 s, and dozens of new tokens about 0.28 s.
- No vision input and no concurrent requests.
