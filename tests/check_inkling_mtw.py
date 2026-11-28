import json
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "models/thinkingmachines__Inkling-2-Mini"
DST = ROOT / "models/inkling-2-mini-mtw"


def tensors(path):
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        h = json.loads(fh.read(n))
    data = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + n)
    meta = h.pop("__metadata__", {})
    return {k: (v["dtype"], v["shape"], data[v["data_offsets"][0]:v["data_offsets"][1]]) for k, v in h.items()}, meta


def bf16(raw):
    return (np.asarray(raw).view(np.uint16).astype(np.uint32) << 16).view(np.float32)


src, _ = tensors(SRC / "model-00001-of-00001.safetensors")
dst, meta = tensors(DST / "model.mtw")
cfg = json.load(open(SRC / "config.json"))["text_config"]
H = cfg["hidden_size"]
bad = 0


def check_q8(name, parts):
    global bad
    dt, shape, raw = dst[name]
    if any(src[p][0] != "BF16" for p in parts):
        raise SystemExit(f"FAIL: {name} sources are not bf16")
    want = np.concatenate([bf16(src[p][2]).reshape(src[p][1]) for p in parts])
    blocks = np.asarray(raw).reshape(-1, 34)
    d = blocks[:, :2].copy().view(np.float16).astype(np.float32)
    q = blocks[:, 2:].view(np.int8).astype(np.float32)
    w = want.reshape(-1, 32)
    amax = np.abs(w).max(axis=1, keepdims=True)
    scaled = w * np.where(amax > 0, np.float32(127.0) / np.maximum(amax, 1e-30), 0)
    ref_q = (np.sign(scaled) * np.floor(np.abs(scaled) + 0.5)).astype(np.float32)
    ok = dt == "Q8_0" and shape == list(want.shape) and np.array_equal(d, (amax / 127).astype(np.float16).astype(np.float32)) and \
        np.array_equal(q, ref_q)
    err = np.abs(q * d - w).max() / max(np.abs(w).max(), 1e-30)
    if not ok:
        bad += 1
    print(f"{'ok ' if ok else 'BAD'} {name:16s} {shape} max rel err {err:.2e}")


g = "model.llm."
for name, srcname in [("embed", g + "embed.weight"), ("unembed", g + "unembed.weight")]:
    check_q8(name, [srcname])
expert_ok = 0
for li in range(cfg["num_hidden_layers"]):
    p, q = f"{g}layers.{li}.attn.", f"l{li}."
    full = (li + 1) % cfg["n_layers_per_attn_res_block"] == 0
    if full:
        check_q8(q + "attn_in", [p + "wq_du.weight", p + "gate_attn.weight", p + "wr_du.weight", p + "attn_sink_proj.weight"])
        check_q8(q + "k_in", [p + "wk_dv.weight", p + "k_sconv.weight_proj"])
        check_q8(q + "v_in", [p + "wv_dv.weight", p + "v_sconv.weight_proj"])
    else:
        check_q8(q + "attn_in", [p + x + ".weight" for x in ["wq_du", "wk_dv", "wv_dv", "gate_attn", "wr_du", "attn_sink_proj"]])
    check_q8(q + "attn_out", [p + "wo_ud.weight"])
    e = f"{g}layers.{li}.mlp.experts."
    for k in ["w13", "w2"]:
        same = np.array_equal(np.asarray(dst[q + k + ".weight"][2]), np.asarray(src[e + k + "_weight"][2])) and \
            np.array_equal(np.asarray(dst[q + k + ".scale"][2]), np.asarray(src[e + k + "_weight_scale"][2])) and \
            dst[q + k + ".weight"][1] == src[e + k + "_weight"][1]
        if e + k + "_weight_amax" in src:
            amax_e = src[e + k + "_weight_amax"]
            amax_v = bf16(amax_e[2]) if amax_e[0] == "BF16" else np.asarray(amax_e[2]).view(np.float32)
            den_e = src[e + k + "_weight_outer_scale_denominator"]
            den = bf16(den_e[2]) if den_e[0] == "BF16" else np.asarray(den_e[2]).view(np.float32)
            same = same and np.allclose(np.asarray(dst[q + k + ".factor"][2]).view(np.float32), amax_v / den[0], rtol=1e-6, atol=0)
        else:
            same = same and q + k + ".factor" not in dst
        expert_ok += same
        bad += not same
print(f"experts byte-identical with factors: {expert_ok}/{2 * cfg['num_hidden_layers']}")
print("metadata", meta)
bad += meta.get("model") != "inkling2_loop"
print("OK" if bad == 0 else f"FAIL ({bad})")
sys.exit(1 if bad else 0)
