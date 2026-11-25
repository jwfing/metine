import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoConfig
from transformers.core_model_loading import Inkling2LoopDequantizeExperts, Interleave
from transformers.models.inkling2_loop import modeling_inkling2_loop as mod

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models/thinkingmachines__Inkling-2-Mini"
FILE = MODEL / "model-00001-of-00001.safetensors"
TMP = ROOT / ".tmp"
T = 7
# (layer, visit, use messages): sliding/full, block boundary, loop pass with messages, NVFP4 and MXFP8 experts
CASES = [(0, 0, False), (3, 3, False), (5, 5, False), (6, 6, False), (11, 29, True), (14, 32, True), (20, 20, False), (23, 23, False)]

cfg = AutoConfig.from_pretrained(str(MODEL)).text_config
cfg._attn_implementation = "eager"
H = cfg.hidden_size


class Fp32Model:
    def get_parameter(self, name):
        return torch.zeros(1, dtype=torch.float32)


def layer_weights(f, li):
    p = f"model.llm.layers.{li}."
    full = cfg.layer_types[li] != "hybrid_sliding"
    names = {"attn.wq_du.weight": "self_attn.q_proj.linear.weight", "attn.wk_dv.weight": "self_attn.k_proj.linear.weight",
             "attn.wv_dv.weight": "self_attn.v_proj.linear.weight", "attn.wo_ud.weight": "self_attn.o_proj.linear.weight",
             "attn.gate_attn.weight": "self_attn.o_proj.gate_proj.weight",
             "attn.wr_du.weight": "self_attn.relative_position_bias.linear.weight", "attn.attn_sink_proj.weight": "self_attn.sink_proj.weight",
             "attn.q_l2_clip.scale": "self_attn.q_proj.norm.scale", "attn.rel_l2_clip.scale": "self_attn.relative_position_bias.norm.scale",
             "attn.rel_logits_proj.proj": "self_attn.relative_position_bias.proj",
             "attn_sconv.weight": "post_attention_convolution.conv1d.weight", "mlp_sconv.weight": "post_mlp_convolution.conv1d.weight",
             "mlp_norm.weight": "post_attention_layernorm.weight", "mlp.gate.weight": "mlp.gate.weight",
             "mlp.gate.bias": "mlp.gate.e_score_correction_bias"}
    if full:
        for x in "kv":
            names[f"attn.{x}_sconv.static_w"] = f"self_attn.{x}_proj.sconv.static_weight"
            names[f"attn.{x}_sconv.weight_proj"] = f"self_attn.{x}_proj.sconv.weight_proj.weight"
        for x in "qkv":
            names[f"{x}_input_norm.weight"] = f"{x}_input_layernorm.weight"
    else:
        for x in "kv":
            names[f"attn.{x}_sconv.weight"] = f"self_attn.{x}_proj.sconv.conv1d.weight"
        names["attn_norm.weight"] = "input_layernorm.weight"
    if cfg.loop_layer_index_start <= li < cfg.loop_layer_index_end:
        for src, dst in [("attn", "q"), ("k", "k"), ("v", "v"), ("mlp", "mlp")]:
            names[f"controllers.{src}.down_weight"] = f"{dst}_message_gate.down_proj.weight"
            names[f"controllers.{src}.forget_weight"] = f"{dst}_message_gate.forget_gate_proj.weight"
            names[f"controllers.{src}.gain_weight"] = f"{dst}_message_gate.message_gate_proj.weight"
    sd = {dst: f.get_tensor(p + src).float() for src, dst in names.items()}
    if li > 0:
        sd["attention_input.query"] = f.get_tensor(f"model.llm.attn_res.attn_queries.{li - 1}").float()
    sd["mlp_input.query"] = f.get_tensor(f"model.llm.attn_res.mlp_queries.{li}").float()
    for which, dst in [("w13", "mlp.experts.gate_up_proj"), ("w2", "mlp.experts.down_proj")]:
        srcs = [p + f"mlp.experts.{which}_weight" + s for s in ["", "_scale", "_amax", "_outer_scale_denominator"]]
        inputs = {s: [f.get_tensor(s)] for s in srcs if s in f.keys()}
        w = Inkling2LoopDequantizeExperts().convert(inputs, srcs, ["w"], model=Fp32Model(), full_layer_name="w")["w"]
        if which == "w13":
            w = Interleave(dim=1).convert({"w": [w]}, ["w"], ["w"])["w"]
        sd[dst] = w.float()
    return sd


def module_for(li):
    sliding = cfg.layer_types[li] == "hybrid_sliding"
    loop = cfg.loop_layer_index_start <= li < cfg.loop_layer_index_end
    cls = {(True, False): mod.Inkling2LoopSlidingDecoderLayer, (False, False): mod.Inkling2LoopFullDecoderLayer,
           (True, True): mod.Inkling2LoopSlidingLoopDecoderLayer, (False, True): mod.Inkling2LoopFullLoopDecoderLayer}[(sliding, loop)]
    return cls(cfg, li).float().eval(), loop


rng = np.random.default_rng(0)
mask = torch.full((T, T), float("-inf")).triu(1)[None, None]
dist = torch.arange(T)[:, None] - torch.arange(T)[None, :]
pos = torch.arange(T)[None]
ok = True
TMP.mkdir(exist_ok=True)
with safe_open(str(FILE), framework="pt") as f, torch.no_grad():
    for li, vi, use_msgs in CASES:
        layer, loop = module_for(li)
        layer.load_state_dict(layer_weights(f, li), strict=True)
        nb = (li + cfg.n_layers_per_attn_res_block - 1) // cfg.n_layers_per_attn_res_block
        h = torch.tensor(rng.normal(0, 1, (1, T, H)), dtype=torch.float32)
        blocks = torch.tensor(rng.normal(0, 1, (1, T, nb, H)), dtype=torch.float32)
        msgs = torch.tensor(rng.normal(0, 1, (1, T, 4, H)), dtype=torch.float32) if use_msgs else None
        kwargs = dict(attention_mask=mask, relative_distance=dist, conv_mask=None, cache=None, position_ids=pos)
        ref = (layer(h, blocks, msgs, **kwargs) if loop else layer(h, blocks, **kwargs))[0].numpy()
        inp, out = TMP / "ink_layer_in.bin", TMP / "ink_layer_out.bin"
        with open(inp, "wb") as fh:
            fh.write(struct.pack("<5i", li, vi, T, nb, int(use_msgs)))
            for t in range(T):
                fh.write(h[0, t].numpy().tobytes())
                fh.write(blocks[0, t].numpy().tobytes())
                if use_msgs:
                    fh.write(msgs[0, t].numpy().tobytes())
        p = subprocess.run([str(ROOT / "build/inkling_dump"), "layer", str(MODEL), str(inp), str(out)], capture_output=True)
        if p.returncode != 0:
            sys.stderr.write(p.stderr.decode()[-2000:])
            raise SystemExit("FAIL: inkling_dump layer")
        got = np.fromfile(out, dtype=np.float32).reshape(T, H)
        inp.unlink()
        out.unlink()
        rel = float(np.max(np.abs(got - ref)) / np.max(np.abs(ref)))
        good = np.isfinite(got).all() and rel < 1e-4
        ok &= good
        kind = ("full" if cfg.layer_types[li] != "hybrid_sliding" else "sliding") + (" loop+msgs" if use_msgs else "")
        print(f"{'OK  ' if good else 'FAIL'} layer {li:2d} ({kind}, {nb} blocks, {T} tokens): max_rel_err={rel:.3g}")
print("OK" if ok else "FAIL")
sys.exit(0 if ok else 1)
