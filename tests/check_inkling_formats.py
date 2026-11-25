import subprocess
import sys
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
NATIVE = ROOT / "models/thinkingmachines__Inkling-2-Mini"
MODE = sys.argv[1] if len(sys.argv) > 1 else "gguf"
OTHER = ROOT / ("models/ggml-org__Inkling-2-Mini-GGUF/Inkling-2-Mini-IQ4_NL.gguf" if MODE == "gguf" else "models/inkling-2-mini-m5w")
NAME = "GGUF IQ4_NL" if MODE == "gguf" else "m5w (Q8_0 dense)"
DUMP = str(ROOT / "build/inkling_dump")
N = int(sys.argv[2]) if len(sys.argv) > 2 else 64

tok = AutoTokenizer.from_pretrained(str(NATIVE))
text = tok.apply_chat_template([{"role": "user", "content": "Explain how a refrigerator works to a ten-year-old."}], tokenize=False,
                               reasoning_effort="none")
prompt = tok.encode(text, add_special_tokens=False)


def run(cmd, ids):
    p = subprocess.run(cmd, input=" ".join(map(str, ids)).encode(), capture_output=True)
    if p.returncode != 0:
        sys.stderr.write(p.stderr.decode()[-2000:])
        raise SystemExit(f"FAIL: {' '.join(cmd[:2])}")
    return [int(x) for x in p.stdout.decode().split()]


gen = run([DUMP, "run", str(OTHER), str(ROOT / ".tmp/inkling_formats.bin"), str(N)], prompt)
(ROOT / ".tmp/inkling_formats.bin").unlink()
seq = prompt + gen[:-1]
a = run([DUMP, "argmax", str(OTHER)], seq)[len(prompt) - 1:]
b = run([DUMP, "argmax", str(NATIVE)], seq)[len(prompt) - 1:]
same = sum(x == y for x, y in zip(a, b))
print(f"teacher-forced on {len(gen)} {NAME} greedy tokens: {NAME} vs native NVFP4/MXFP8 top-1 agreement {same}/{len(a)}")
print(f"{NAME} greedy text:", repr(tok.decode(gen[:60])))
ok = a == gen and same >= 0.8 * len(a)
print("OK" if ok else "FAIL")
sys.exit(0 if ok else 1)
