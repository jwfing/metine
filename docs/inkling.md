# Inkling 2 Mini

This page covers how mINF runs Inkling 2 Mini (`inkling2_loop`, text only): the model structure, weight conversion, the CPU reference, the GPU decode and prefill paths, DSpark speculative decoding, the prompt cache and the known limits. The overall engine design is in [architecture.md](architecture.md), and cross-engine numbers are in [performance.md](performance.md).

## At a glance

Measured on a Mac mini with an M5 Pro (16-core GPU, 48 GB), `python bench/regression.py`:

| Metric | mINF | llama.cpp (IQ4_NL) | Ratio |
|---|---|---|---|
| pp512 | 1018 tok/s | 435 tok/s | 2.34 |
| pp2048 | 1119 tok/s | 373 tok/s | 3.00 |
| tg128 | 49.3 tok/s | 35.3 tok/s | 1.40 |
| DSpark, code prompt | 57.1 tok/s | 35.3 tok/s (plain decode) | 1.62 |
| Decode bandwidth | 185 GB/s (61% of 303 GB/s peak) | | |
| Submit and sync overhead | 1.58% | | |

Weights: `model.mtw` is 17.49 GB (dense matrices as Q8_0, experts in their native NVFP4 / MXFP8 bytes). Decode reads 3.76 GB per token. GPU memory under `minf serve` with a 32768-token context is 21.17 GB.

## Model structure

| Item | Value |
|---|---|
| Hidden size | 2304 |
| Physical layers | 24. Layer i is full attention when (i + 1) % 6 == 0 (layers 5, 11, 17, 23); the other 20 use sliding-window attention (window 1024) |
| Attention | 24 query heads, 8 KV heads, head dim 128. No RoPE: position comes from a relative position bias (rank 16, range 1024) |
| MoE | 128 routed experts, 8 per token, expert FFN size 1152, no shared expert, routing scale 8 |
| Loop | Core layers [6, 18) run 3 passes. Each token makes 6 + 36 + 6 = 48 layer visits |
| Residual blocks | A new block starts every 6 layers |
| Short convolutions | Kernel 4, on K, V, attention output and FFN output |
| Vocabulary | 201024 rows stored, 200058 valid; logits use the first 200058 |
| Norm eps | RMSNorm 1e-6 |

**Layer data flow.** Input `x = RMSNorm(embed[token])`. Each layer:

1. Attention input `a = mix(blocks, h, attn_query)` (layer 0 uses h directly). Sliding layers use one query for q, k and v; full-attention layers use three.
2. RMSNorm, then attention, then a short convolution on the output.
3. At a block boundary the current h is pushed onto `blocks` and the residual restarts from the attention output. Otherwise it is added to h.
4. FFN input `m = RMSNorm(mix(blocks, r, mlp_query))`, then MoE, then a short convolution, then the residual add.

Output: `logits = softcap30(unembed · RMSNorm(mix(blocks, h, output_query)))`, where softcap_c(z) = c · tanh(z / c).

**Block attention residual (`mix`).** All block starts and the current state are RMS-normalized without weights. A learned fp32 query scores them, `softmax(states · q / sqrt(2304))`, and the output is the weighted sum of the normalized states.

**Attention.** q is scaled per head and L2-clipped (threshold 22.627). k is projected, convolved and L2-clipped. v is projected, convolved and RMS-normalized. Full-attention layers also scale q and the relative state by τ = 1 + 0.1 · log(max((pos + 1) / 8192, 1)). The relative bias is `r_h · proj[:, q_pos − k_pos]` and is 0 beyond the range. Each head has a sink logit that only enters the softmax denominator. The output is gated by `sigmoid(W_gate n)` before `Wo`. GQA shares one KV head across 3 query heads.

**Short convolutions.** Static convolutions compute `(conv(x) + x) / sqrt(5)`. Full-attention K and V use dynamic convolutions: static taps plus 4 token-dependent taps per KV head, then `(conv(x) + x) / 3`. Every layer visit, including each loop pass, has its own convolution state and KV cache.

**MoE.** Routing runs in fp32: `s = sigmoid(W_r m)`, the top 8 are chosen by `s + bias`, and the weights are the chosen s values, renormalized and multiplied by 8. Each expert computes `act = softcap4(gate) · sigmoid(gate) · softcap25(up)`, then `W2 act`.

**Loop passes and messages.** Pass 1 over the core layers is a normal forward pass. Passes 2 and 3 restart from the pre-loop output. For each core layer, 4 messages (q, k, v, mlp) are mixed from the previous pass's blocks and final output. A gate merges each message into the layer input: `ctrl(x, msg) = (1 − tanh(W_f z)) ⊙ x + tanh(W_g z) ⊙ msg`, with `z = W_d [unorm(x); unorm(msg)]` and gate rank 64.

**Native expert formats.** Layers 0–19 use NVFP4: E2M1 values, one E4M3 scale per 16 elements, and a per-expert factor `amax / denominator`. Layers 20–23 use MXFP8: E4M3 values with one power-of-two scale per 32 elements. In the checkpoint, the gate and up rows of `w13` are interleaved.

## Conversion

```
minf convert <inkling_dir> <out_dir>
```

The source must be the native safetensors directory. The converter loads it through `InklingRef`, so convolution order, relative-bias layout and message-query order are already normalized. It then writes `model.mtw` (format summary in [architecture.md](architecture.md#mtw-format)):

- **Dense matrices** are re-quantized to Q8_0 (32 values per block, fp16 scale amax/127, round half away from zero). Matrices that share an input are concatenated: sliding layers store q, k, v, gate, r and sink as one `attn_in`. Full-attention layers store `attn_in` (q, gate, r, sink), `k_in` (k plus dynamic k taps) and `v_in`. `attn_out`, `embed` and `unembed` are also Q8_0.
- **Experts** copy the native `w13` / `w2` weight and scale bytes unchanged, plus an F32 per-expert factor for NVFP4 layers. Each expert's rows are contiguous, so a kernel addresses an expert by its index.
- **Everything else** is stored as F32: norms, convolutions, relative bias, mix queries, router, message queries and gates.
- Metadata includes `model: inkling2_loop`.

Converting takes about 19 s. Q8_0 cuts the dense part from about 3.5 GB to 1.9 GB per token. Experts add about 1.8 GB per token.

## CPU reference and validation

`InklingRef` (`src/inkling_ref.cpp`) processes one token at a time in fp32 and dequantizes weights row by row. It reads the native safetensors, the `ggml-org` IQ4_NL GGUF and mtw. It exposes `visit()` and `attend()`, so tests can compare single layer visits.

Running transformers on the whole model would need about 52 GB at bf16, which is more than the 48 GB machine has. Validation is therefore layered:

| Check | Script | Result |
|---|---|---|
| Expert dequant vs transformers `Inkling2LoopDequantizeExperts` | `tests/check_inkling_dequant.py` | 72 rows (NVFP4 and MXFP8 layers) bit-exact |
| Single layers vs transformers layer classes, one layer loaded at a time | `tests/check_inkling_layers.py` | 8 cases (sliding, full, block boundary, loop with messages, MXFP8), max relative error ≤ 2.2e-6 |
| Tokenizer and chat template vs HF | `tests/check_tokenizer.py inkling` | 228 texts round-trip; 18 dialogs (including tools) match `apply_chat_template` |
| Same GGUF vs llama.cpp | `tests/check_inkling.py` | All 48 visits at the prompt end within 5.1e-4 on two prompts; greedy agrees for 93–116 of 256 tokens |
| mtw vs native weights | `tests/check_inkling_mtw.py`, `check_inkling_formats.py mtw 64` | Q8_0 recomputation bit-exact; top-1 agreement 64/64 |
| GGUF vs native weights | `check_inkling_formats.py 64` | top-1 agreement 61/64 |
| GPU vs `InklingRef` on the same mtw | `inkling_gpu_test ... 256` | 280/282 positions; both mismatches are near ties (logit gaps 0.083 and 0.0094) |

The llama.cpp comparison diverges because of routing near-ties. When the 8th and 9th expert scores differ by about 1e-3, small numeric differences pick different experts and the outputs drift apart. The acceptance criterion is therefore top-1 agreement with `InklingRef`, where a mismatch is allowed only when the reference's top two logits differ by less than 0.1.

## GPU decode

`InklingGpu` (`src/inkling_gpu.cpp`) reads the mtw directory. Each token is one command buffer: embedding, 48 layer visits, the final mix and norm, unembed with softcap 30, then GPU argmax (`topk_partial` + `argmax_final`). The CPU reads back one token id. Routing stays on the GPU: expert ids and weights are passed between kernels in GPU buffers.

Dispatches per layer visit (kernels in `inkling.metal`, `inkling_attn.metal`, `moe.metal`):

| Step | Kernel(s) |
|---|---|
| Attention input mix | `ink_mix` (9 threadgroups per query; skipped for layer 0) |
| Message gate (passes 2 and 3) | `ink_ctrl_down`, `ink_ctrl_apply` |
| All input projections in one dispatch | `ink_q8` (Q8_0 GEMV; input normalized into threadgroup memory) |
| Attention | `ink_attn_prep` (scale, clip, convolution, fp16 KV write), `ink_attn_partial` (64 positions per threadgroup, 3 query heads share one K/V read, online softmax), `ink_attn_combine` (merge, sink, output gate) |
| Output projection | `ink_q8` mode 1, fused with the short convolution and the residual |
| FFN input mix and message gate | `ink_mix`, `ink_ctrl_*` |
| Routing | `moe_route` (one SIMD group per expert; the last threadgroup, found with an atomic counter, does the top 8) |
| Experts | `moe_gate_up` (writes the softcapped activation), `moe_down` (weighted sum over 8 slots, then the convolution and residual) |

That is 10 dispatches per visit, or 14 with message gates. E2M1 and E4M3 are decoded by building fp16 bit patterns, not by table lookup. Block scales and per-expert factors are applied after the dot product. KV caches are fp16. Sliding layers use a ring buffer of window + prefill chunk rows (3072). Full-attention layers hold the whole context.

Performance (`minf bench -m <inkling_mtw> -p 2 -n 128`): 49–50 tok/s, 3.758 GB per token, about 185 GB/s. Per-kernel timing of a 20.2 ms token: dense Q8_0 about 7.9 ms (about 240 GB/s), experts about 8 ms (about 230 GB/s), routing 1.1 ms, `ink_mix` 1.7 ms, message gates 0.9 ms, attention 0.4 ms. Large matrices get close to peak (unembed, 489 MB, at about 284 GB/s). Small and medium matrices are limited by launch and tail effects (190–235 GB/s). Barriers and dependency bubbles cost about 4.7 ms per token. A timing-only build with every in-visit barrier removed reaches 66.1 tok/s, so that is the ceiling for this kernel set. Attempts to fuse the mixes into neighbouring kernels were measured, and none of them was faster.

## Batched prefill

`InklingGpu::prefill` processes the prompt in chunks of up to 2048 tokens, one command buffer per chunk. Every visit runs the same steps as decode, batched over tokens. A chunk of exactly one token takes the decode path. The kernels are in `inkling_prefill.metal` and `moe.metal`.

| Stage | Small chunks | Large chunks |
|---|---|---|
| Dense projections | `ink_q8_gv` (Q8_0 GEMV, 4 rows × 8 tokens per SIMD group) | `ink_norm_b` → `ink_to_half` → `ink_q8_m2d`: `matmul2d`, 128 tokens × 64 rows per threadgroup, Q8_0 decoded to half in threadgroup memory, fp32 accumulation |
| Message gates | `ink_ctrl_down` / `ink_ctrl_apply` | `ink_ctrl_prep` → `ink_gemm_nt` (fp32 simdgroup matrix) → `ink_ctrl_mix` |
| Routing | `moe_route` | `ink_norm_b` → `ink_gemm_nt` → `moe_topk_b` |
| Attention | `ink_attn_bs` (per token) | `ink_attn_b`: one query head × 32 tokens, 32 keys per step, QKᵀ and PV with `matmul2d` (Q staged as fp16 in threadgroup memory; K, V, P fp16), relative bias from an 8×8 simdgroup band G = R·Rel over a zero-padded `rel_pad` |
| Experts | `moe_gate_up_g` / `moe_down_g` (grouped GEMV, each expert's weights read once) | `moe_group` → `moe_gather_half` → `moe_gate_up_mm` / `moe_down_mm` |
| Convolution and residual | `ink_res_par` (one thread per token × channel) + `ink_res_hist`; K/V convolution history via `ink_attn_hist_b` | same |

**Expert matmul.** `moe_group` sorts (token, slot) pairs by expert and writes a block table of at most 64 tokens per block. The grid runs over (row block, token block), so experts that get many tokens do not create a long tail. `moe_gather_half` packs each expert's inputs into contiguous half rows. In `moe_gate_up_mm` a threadgroup covers 32 intermediate rows. It decodes the gate and up weights to half in threadgroup memory (K step 64) and runs two `matmul2d` per step, then applies the softcap SwiGLU in registers. Each block uses 16-, 32- or 64-row tiles depending on its token count. NVFP4 values (E2M1 × E4M3 scale) are exact in fp16. The per-expert factor is applied at the end. With fp16 activations, the maximum relative error against `InklingRef::moe` is about 5e-4.

**Kernel selection.** Thresholds are runtime parameters (`InkTune`; see [chips.md](chips.md)). On a chip with working `matmul2d` the defaults are:

| Parameter | Default | Meaning |
|---|---|---|
| `chunk` | 2048 | Prefill chunk (2048 / 1024 / 512; lowered automatically when memory is short) |
| `dense_gemv` | 16 | Chunks ≤ 16 tokens use GEMV for dense projections, message gates and routing |
| `attn_scalar` | 16 | Chunks ≤ 16 tokens use per-token attention |
| `expert_gemv` | 4 | Chunks ≤ 4 tokens use grouped GEMV experts |
| `dense_mm` | 0 | 1 selects the simdgroup `ink_q8_mm` over `ink_q8_m2d` for large dense chunks |

`minf tune` on the M5 Pro picked exactly these values. The sliding-layer ring buffer is window + chunk rows. A larger chunk fills the expert matmuls better but uses more memory: at a 32768-token context, chunk 1024 needs 19.99 GB and chunk 2048 needs 21.17 GB.

**Performance.** pp512 1018 tok/s, pp2048 1119 tok/s (2.34× and 3.00× llama.cpp IQ4_NL). Against oMLX 0.8.3 on the same machine (server path, random-word prompts), prefill was 1.13× at 501 tokens, 1.10× at 1937 and 1.01× at 3853. End to end with a long prompt, time to first token was 3.17 s for mINF, 3.4 s for oMLX and 6.93 s for ollama ([performance.md](performance.md)). Without `matmul2d`, prefill drops to 169–171 tok/s (pp512) and 149–156 tok/s (pp2048) ([chips.md](chips.md)).

**Correctness.** `inkling_gpu_test --prefill` matches `InklingRef` on 8/8 positions. `--prefill-vs-step` compares the next token after a batched prefill with step-by-step decoding across chunk boundaries (for example N = 17, 300, 1024, 1025, 2047, 2048, 2049, 3075, 4200). They agree except at routing near-ties.

## DSpark speculative decoding

```
minf run -m <inkling_mtw> -p "..." --temp 0 --dspark <DSPARK Q8_0 gguf> [--spec N]
```

`DsparkGpu` (`src/dspark_gpu.cpp`, kernels in `dspark.metal`) reads the DSPARK Q8_0 GGUF draft directly. It shares the `Gpu`, the embedding and the unembed with `InklingGpu`.

- **Draft model.** The DSpark draft is Inkling's MTP head (`mtp.safetensors` in the native release); the GGUF stores it as Q8_0 with the Markov output projection folded into the unembedding. 3 layers, hidden 2304, 24/8 heads of 128, FFN 9216, RoPE θ = 1e6, layers 0 and 2 sliding (window 1024). It drafts a DFlash-style block: an anchor plus mask positions in one forward pass.
- **Target features.** The inputs of visits 5, 23 and 41 (in execution order) and the final normalized output are injected into the draft's KV cache through per-layer context mixes.
- **Draft head.** An RNN Markov head (rank 256) runs position by position inside the block and adds a logit bias before softcap 30 and argmax. The draft has no confidence head.
- **Verification.** One batched target pass over [anchor, drafts] (`encode_verify`) produces softcapped logits and argmax for every row. Greedy accepts the longest matching prefix plus the target's token at the first mismatch. Sampling uses the same speculative sampling as Qwen MTP (`Sampler::speculate`): draft d is accepted with probability p(d), and a rejection samples from p without d. `DsparkGpu::draft_verify` and `commit` split a round so the CPU can decide in between.
- **Rollback.** The position resets and later KV rows are overwritten. Short-convolution history is logged during verification and restored with `ink_hist_roll`. One round is one command buffer: restore, inject, draft, verify.
- **Restrictions.** `minf run --dspark` is greedy only: `--temp 0`, no penalties, no `--prompt-cache`. `--spec` takes 1–7 and defaults to 2. `minf serve --dspark` supports greedy and sampling with draft length 2, and its prompt cache also keeps the draft KV (the last `window` rows for sliding layers).

The output matches plain greedy decoding token for token (`tests/check_dspark.py`, 4 prompts, draft lengths 1, 2, 3, 7). Rare exceptions occur at near-ties, because DSpark prefills every prompt token in one batch while plain greedy decodes the last prompt token alone. On the same code prompt with draft length 3, mINF accepts 2.69 tokens per round and llama.cpp accepts 2.83.

| Case | Tokens per round | Decode |
|---|---|---|
| Code prompt, `--spec 2` (regression) | about 2.4 | 57.1 tok/s (plain 49.3) |
| End-to-end short prompt | 1.88 | 44.9 tok/s (plain serve 51.2) |
| End-to-end long prompt | 2.55 | 52.0 tok/s (plain serve 48.6) |

Gains are small because a verify pass over several tokens touches many more experts: 3 tokens use about 22 distinct experts, against 8 for one token. Even with weights read at peak bandwidth and llama.cpp's acceptance rates, the estimate is about 74 tok/s. In practice the gain is about 1.1× plain decoding, and DSpark is slower on short replies and with `--no-think`.

Cost of one round (`DsparkGpu` timing, synthetic tokens): at position 1024 a plain token takes 20.7 ms, a target pass over 2 / 3 tokens 32.9 / 37.9 ms, and a round with draft length 2 43.3 ms, so a round must yield at least 2.1 tokens to beat plain decoding. At position 32768 the numbers are 25.3, 60.1 / 64.6 and 77.8 ms: `ink_attn_bs`, used for small batches, scans the context in one threadgroup per (kv head, token) and is not split across the context.

Sampling at temperature 1 yields 1.7–1.9 tokens per round, so `minf serve --dspark` is slower than plain decoding in the AIPerf benchmark ([bench/aiperf.md](../bench/aiperf.md)): 37.5 vs 47.8 tok/s at 1K input and 25.7 vs 39.4 tok/s at 32K. The server therefore runs DSpark only when `--dspark` is given.

## Prompt cache

`minf run ... --prompt-cache FILE` saves and restores Inkling state.

- **Contents.** A header (magic, position, token count, model file size), the prompt tokens, the 4 convolution histories of every visit and the used KV rows. Sliding layers store only the last `window` positions (by ring index); full-attention layers store every position.
- **Saving.** The snapshot is copied in memory at the end of prefill and written to disk after generation, so it does not delay the first token.
- **Loading.** A missing file is a miss. Mismatched model size, too small a context, truncation or extra bytes are fatal errors. The cache is used only when its tokens are a prefix of the prompt minus its last token. On a partial hit, the remainder is prefilled and the longer prefix is written back.

`tests/check_prompt_cache.py inkling` uses a prompt of about 3990 tokens. All five cases produce output identical to an uncached run. A full hit gives the first token in 44 ms; a hit with 4 new tokens gives it in 126 ms. Cache files written with a different state layout are rejected with a "does not match this model's state layout" error. Delete and regenerate them.

## Known limits

- Decode makes 10–14 dispatches per visit with barriers between them. The barrier cost (about 4.7 ms per token) caps this design at about 66 tok/s.
- Batched prefill uses fp16 activations in `matmul2d`. Logits differ slightly from the step-by-step fp32 path, and at routing near-ties the next token can differ.
- Greedy output matches llama.cpp only for about 100 tokens on the same GGUF, again because of routing near-ties.
- τ log scaling (positions ≥ 8192) was checked by code review only; the layer tests cover positions 0–6, and the GPU attention tests cover up to 4100 positions.
- DSpark is greedy only, is not available in the server, and helps only when acceptance is high.
- The GPU path needs mtw converted from native safetensors. GGUF experts cannot go into mtw, though `InklingRef` reads GGUF directly.
- The loop count is fixed (3 passes). Vision input is not implemented.
