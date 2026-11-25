import json
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "third_party/llama.cpp/gguf-py"))
from gguf import GGUFReader

MLX = ROOT / "models/mlx-community__Qwen3.8-27B-4bit"
MTP = ROOT / "models/mlx-community__Qwen3.8-27B-MTP-4bit"
GGUF = ROOT / "models/ISTA-DASLab__Qwen3.8-27B-GSQ-RCO-GGUF/Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf"
MODE = sys.argv[1] if len(sys.argv) > 1 else "mlx"
DST = ROOT / ("models/qwen3.8-27b-m5w" if MODE == "mlx" else "models/qwen3.8-27b-iq3s-m5w")


def tensors(files):
    out, meta = {}, {}
    for f in files:
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            h = json.loads(fh.read(n))
        data = np.memmap(f, dtype=np.uint8, mode="r", offset=8 + n)
        for k, v in h.items():
            if k == "__metadata__":
                meta = v
            else:
                b, e = v["data_offsets"]
                out[k] = (v["dtype"], v["shape"], data[b:e], b)
    return out, meta, n


def f32(dtype, raw):
    raw = np.asarray(raw)
    if dtype == "BF16":
        return (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    if dtype == "F32":
        return raw.view(np.float32)
    raise SystemExit(f"unexpected dtype {dtype}")


dst, meta, header_len = tensors([DST / "model.m5w"])
cfg = json.load(open(MLX / "config.json"))["text_config"]
bad = 0
raws, conv, negexp, fused = {}, {}, {}, {}
if MODE == "mlx":
    src, _, _ = tensors(sorted(MLX.glob("model-*.safetensors")))
    mtp, _, _ = tensors([MTP / "model.safetensors"])
    src.update({"mtp." + k: v for k, v in mtp.items()})
    m = "language_model.model."
    fused = {"embed": [m + "embed_tokens"], "lm_head": ["language_model.lm_head"]}
    conv["final_norm"] = m + "norm.weight"
    for i in range(cfg["num_hidden_layers"]):
        p, q = f"{m}layers.{i}.", f"l{i}."
        conv[q + "in_norm"] = p + "input_layernorm.weight"
        conv[q + "post_norm"] = p + "post_attention_layernorm.weight"
        fused[q + "gate_up"] = [p + "mlp.gate_proj", p + "mlp.up_proj"]
        fused[q + "down"] = [p + "mlp.down_proj"]
        if (i + 1) % cfg["full_attention_interval"]:
            a = p + "linear_attn."
            fused[q + "lin_in"] = [a + "in_proj_qkv", a + "in_proj_z", a + "in_proj_b", a + "in_proj_a"]
            fused[q + "lin_out"] = [a + "out_proj"]
            conv.update({q + "conv": a + "conv1d.weight", q + "dt_bias": a + "dt_bias", q + "gnorm": a + "norm.weight"})
            negexp[q + "ssm_a"] = a + "A_log"
        else:
            a = p + "self_attn."
            fused[q + "attn_in"] = [a + "q_proj", a + "k_proj", a + "v_proj"]
            fused[q + "attn_out"] = [a + "o_proj"]
            conv.update({q + "q_norm": a + "q_norm.weight", q + "k_norm": a + "k_norm.weight"})
    a = "mtp.layers.0."
    fused.update({"mtp.fc": ["mtp.fc"], "mtp.gate_up": [a + "mlp.gate_proj", a + "mlp.up_proj"], "mtp.down": [a + "mlp.down_proj"],
                  "mtp.attn_in": [a + "self_attn.q_proj", a + "self_attn.k_proj", a + "self_attn.v_proj"],
                  "mtp.attn_out": [a + "self_attn.o_proj"]})
    conv.update({"mtp.enorm": "mtp.pre_fc_norm_embedding.weight", "mtp.hnorm": "mtp.pre_fc_norm_hidden.weight",
                 "mtp.norm": "mtp.norm.weight", "mtp.in_norm": a + "input_layernorm.weight",
                 "mtp.post_norm": a + "post_attention_layernorm.weight", "mtp.q_norm": a + "self_attn.q_norm.weight",
                 "mtp.k_norm": a + "self_attn.k_norm.weight"})
    want_layout = "grouped"
else:
    reader = GGUFReader(str(GGUF))
    src = {}
    for t in reader.tensors:
        shape = [int(x) for x in reversed(t.shape.tolist())]
        src[t.name] = (t.tensor_type.name, shape, np.asarray(t.data).reshape(-1).view(np.uint8), 0)
    raws = {"embed.weight": "token_embd.weight", "lm_head.weight": "output.weight"}
    conv["final_norm"] = "output_norm.weight"
    for i in range(cfg["num_hidden_layers"]):
        p, q = f"blk.{i}.", f"l{i}."
        conv[q + "in_norm"] = p + "attn_norm.weight"
        conv[q + "post_norm"] = p + "post_attention_norm.weight"
        raws.update({q + "gate.weight": p + "ffn_gate.weight", q + "up.weight": p + "ffn_up.weight",
                     q + "down.weight": p + "ffn_down.weight"})
        if (i + 1) % cfg["full_attention_interval"]:
            raws.update({q + "qkv.weight": p + "attn_qkv.weight", q + "z.weight": p + "attn_gate.weight",
                         q + "beta.weight": p + "ssm_beta.weight", q + "alpha.weight": p + "ssm_alpha.weight",
                         q + "lin_out.weight": p + "ssm_out.weight"})
            conv.update({q + "conv": p + "ssm_conv1d.weight", q + "ssm_a": p + "ssm_a", q + "dt_bias": p + "ssm_dt.bias",
                         q + "gnorm": p + "ssm_norm.weight"})
        else:
            raws.update({q + "q.weight": p + "attn_q.weight", q + "k.weight": p + "attn_k.weight",
                         q + "v.weight": p + "attn_v.weight", q + "attn_out.weight": p + "attn_output.weight"})
            conv.update({q + "q_norm": p + "attn_q_norm.weight", q + "k_norm": p + "attn_k_norm.weight"})
    want_layout = "tiled"

names = set(raws) | set(conv) | set(negexp) | {k + s for k in fused for s in (".weight", ".sb")}
if set(dst) != names:
    print("FAIL tensor names differ:", sorted(set(dst) ^ names)[:5])
    bad += 1
if meta.get("q4") != "xor8":
    print("FAIL q4 metadata", meta.get("q4"))
    bad += 1
if meta.get("v_heads") != want_layout:
    print("FAIL v_heads metadata", meta.get("v_heads"))
    bad += 1
for d, s in raws.items():
    if dst[d][0] != src[s][0] or dst[d][1] != src[s][1] or not np.array_equal(dst[d][2], src[s][2]):
        print("FAIL raw", d)
        bad += 1
for d, s in conv.items():
    got = np.asarray(dst[d][2]).view(np.float32)
    if dst[d][0] != "F32" or dst[d][1] != src[s][1] or not np.array_equal(got, f32(src[s][0], src[s][2])):
        print("FAIL f32 copy", d)
        bad += 1
for d, s in negexp.items():
    got, want = np.asarray(dst[d][2]).view(np.float32), -np.exp(f32(src[s][0], src[s][2]).astype(np.float64))
    if dst[d][0] != "F32" or not np.allclose(got, want, rtol=1e-6, atol=0):
        print("FAIL ssm_a", d)
        bad += 1
for d, parts in fused.items():
    w = np.concatenate([np.asarray(src[p + ".weight"][2]) for p in parts]) ^ np.uint8(0x88)
    sc = np.concatenate([np.asarray(src[p + ".scales"][2]).view(np.uint16).reshape(src[p + ".scales"][1]) for p in parts])
    bi = np.concatenate([np.asarray(src[p + ".biases"][2]).view(np.uint16).reshape(src[p + ".biases"][1]) for p in parts])
    sb = np.stack([sc, bi], axis=-1).reshape(sc.shape[0], -1)
    rows = sum(src[p + ".weight"][1][0] for p in parts)
    ok = (dst[d + ".weight"][1] == [rows, src[parts[0] + ".weight"][1][1]] and np.array_equal(dst[d + ".weight"][2], w)
          and dst[d + ".sb"][1] == list(sb.shape) and np.array_equal(np.asarray(dst[d + ".sb"][2]).view(np.uint16).reshape(sb.shape), sb))
    if not ok:
        print("FAIL fused", d)
        bad += 1
if not ((8 + header_len) % 256 == 0 and all(dst[k][3] % 256 == 0 for k in dst)):
    print("FAIL alignment")
    bad += 1
print(f"{'OK  ' if bad == 0 else 'FAIL'} {MODE}: {len(dst)} tensors: {len(raws)} raw, {len(conv)} f32, {len(negexp)} -exp, "
      f"{len(fused)} fused quantized matrices match the source; layout {meta.get('v_heads')}; 256-byte aligned")
sys.exit(0 if bad == 0 else 1)
