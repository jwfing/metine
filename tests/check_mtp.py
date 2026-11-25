import subprocess
import sys
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
MLX = ROOT / "models/mlx-community__Qwen3.8-27B-4bit"
MTP = ROOT / "models/mlx-community__Qwen3.8-27B-MTP-4bit"
M5W = ROOT / "models/qwen3.8-27b-m5w"
TMP = ROOT / ".tmp"
K = int(sys.argv[1]) if len(sys.argv) > 1 else 3

tok = AutoTokenizer.from_pretrained(str(M5W))
text = tok.apply_chat_template([{"role": "user", "content": "Name three rivers in Asia."}], add_generation_prompt=True,
                               enable_thinking=False, tokenize=False)
prompt = tok.encode(text, add_special_tokens=False)
TMP.mkdir(exist_ok=True)
ids = " ".join(map(str, prompt)).encode()
ref_l, got_l = TMP / "mtp_ref.bin", TMP / "mtp_gpu.bin"


def run(cmd):
    p = subprocess.run(cmd, input=ids, capture_output=True)
    if p.returncode != 0:
        sys.stderr.write(p.stderr.decode()[-4000:])
        raise SystemExit(f"FAIL: {cmd[1]} exited {p.returncode}")
    return [int(x) for x in p.stdout.decode().split()]


dump = str(ROOT / "build/qwen_dump")
ref = run([dump, "ref-mtp", str(MLX), str(ref_l), str(K), str(MTP)])
got = run([dump, "gpu-mtp", str(M5W), str(got_l), str(K)])
a, b = np.fromfile(ref_l, np.float32), np.fromfile(got_l, np.float32)
ref_l.unlink()
got_l.unlink()
diff = np.abs(a - b)
print(f"prompt {len(prompt)} tokens, k={K}: ref next+drafts={ref} gpu={got}")
print(f"last draft logits: max_abs_diff={diff.max():.4g} mean_abs_diff={diff.mean():.4g} range=[{a.min():.3g},{a.max():.3g}] "
      f"argmax ref={a.argmax()} gpu={b.argmax()}")
print("drafts:", repr(tok.decode(ref[1:])))
ok = ref == got and diff.max() < 0.05 and np.isfinite(b).all()
print("OK" if ok else "FAIL")
sys.exit(0 if ok else 1)
