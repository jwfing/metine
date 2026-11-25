import subprocess
import sys
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_layers import compare, read_dump

ROOT = Path(__file__).resolve().parent.parent
NATIVE = ROOT / "models/thinkingmachines__Inkling-2-Mini"
GGUF = ROOT / "models/ggml-org__Inkling-2-Mini-GGUF/Inkling-2-Mini-IQ4_NL.gguf"
TMP = ROOT / ".tmp"
N_GEN = int(sys.argv[1]) if len(sys.argv) > 1 else 256
LAYER_TOL = 5e-3

PROMPT = sys.argv[2] if len(sys.argv) > 2 else "Write a short story about a lighthouse keeper who finds a message in a bottle."

tok = AutoTokenizer.from_pretrained(str(NATIVE))
text = tok.apply_chat_template([{"role": "user", "content": PROMPT}], tokenize=False, reasoning_effort="none")
prompt = tok.encode(text, add_special_tokens=False)
ids = " ".join(map(str, prompt)).encode()
TMP.mkdir(exist_ok=True)
files = {k: TMP / f"inkling_{k}.bin" for k in ("ref_logits", "ref_layers", "got_logits", "got_layers")}


def run(cmd):
    p = subprocess.run(cmd, input=ids, capture_output=True)
    if p.returncode != 0:
        sys.stderr.write(p.stderr.decode()[-3000:])
        raise SystemExit(f"FAIL: {cmd[0]} exited {p.returncode}")
    return [int(x) for x in p.stdout.decode().split()]


ref_ids = run([str(ROOT / "build/llama_dump"), str(GGUF), str(files["ref_logits"]), str(N_GEN), str(files["ref_layers"])])
got_ids = run([str(ROOT / "build/inkling_dump"), "run", str(GGUF), str(files["got_logits"]), str(N_GEN), str(files["got_layers"])])
ref_layers, got_exec = read_dump(files["ref_layers"]), read_dump(files["got_layers"])
# execution order -> llama.cpp cache slot: core passes 2.. use slots 24..47, the tail layers 18..23 run last
order = list(range(18)) + list(range(24, 48)) + list(range(18, 24))
got_layers = np.zeros_like(got_exec)
for e, slot in enumerate(order):
    got_layers[slot] = got_exec[e]
bad = compare(got_layers, ref_layers, LAYER_TOL)
errs = [float(np.max(np.abs(got_exec[e] - ref_layers[slot])) / np.max(np.abs(ref_layers[slot]))) for e, slot in enumerate(order)]
first = next((e for e, x in enumerate(errs) if not x <= LAYER_TOL), None)
stages = [("prelude", 0, 6), ("pass 1", 6, 18), ("pass 2", 18, 30), ("pass 3", 30, 42), ("tail", 42, 48)]
print("per-visit max rel err by stage (execution order): " + ", ".join(f"{n} {max(errs[a:b]):.2g}" for n, a, b in stages)
      + f"; first visit over {LAYER_TOL:g}: {first}")
ref_l, got_l = np.fromfile(files["ref_logits"], np.float32), np.fromfile(files["got_logits"], np.float32)
for f in files.values():
    f.unlink(missing_ok=True)
diff = np.abs(ref_l - got_l)
top2 = np.sort(ref_l)[-2:]
print(f"prompt {len(prompt)} tokens; last prompt position logits: max_abs_diff={diff.max():.4g} mean_abs_diff={diff.mean():.4g} "
      f"argmax ref={ref_l.argmax()} got={got_l.argmax()} ref_top1-top2={top2[1] - top2[0]:.4g}")
match = next((i for i, (a, b) in enumerate(zip(got_ids, ref_ids)) if a != b), min(len(got_ids), len(ref_ids)))
print(f"greedy tokens identical to llama.cpp: {match}/{N_GEN}")
print("text:", repr(tok.decode(got_ids[:60])))
ok = bad is None and ref_l.argmax() == got_l.argmax() and match == N_GEN and len(got_ids) == N_GEN
print("OK" if ok else "FAIL")
sys.exit(0 if ok else 1)
