import subprocess
import sys
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
M5W = ROOT / "models/qwen3.8-27b-m5w"
TMP = ROOT / ".tmp"
N_GEN = int(sys.argv[1]) if len(sys.argv) > 1 else 256
KS = [int(k) for k in sys.argv[2].split(",")] if len(sys.argv) > 2 else [2]
PROMPTS = [
    "Write a Python function that parses an ISO 8601 date string and returns a datetime, with unit tests.",
    "Explain how a refrigerator works to a ten-year-old.",
    "用三段话介绍上海的历史。",
]

tok = AutoTokenizer.from_pretrained(str(M5W))
TMP.mkdir(exist_ok=True)
dump, logits = str(ROOT / "build/qwen_dump"), str(TMP / "spec_logits.bin")


def run(args, ids):
    p = subprocess.run([dump] + args, input=ids, capture_output=True)
    if p.returncode != 0:
        sys.stderr.write(p.stderr.decode()[-4000:])
        raise SystemExit(f"FAIL: qwen_dump {args[0]} exited {p.returncode}")
    return [int(x) for x in p.stdout.decode().split()], p.stderr.decode()


ok = True
for text in PROMPTS:
    prompt = tok.encode(tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                                enable_thinking=False, tokenize=False), add_special_tokens=False)
    ids = " ".join(map(str, prompt)).encode()
    ref, _ = run(["gpu-greedy", str(M5W), logits, str(N_GEN)], ids)
    for k in KS:
        got, err = run(["gpu-spec", str(M5W), logits, str(N_GEN), str(k)], ids)
        match = next((i for i, (a, b) in enumerate(zip(got, ref)) if a != b), min(len(got), len(ref)))
        stat = [l for l in err.splitlines() if "spec:" in l]
        good = match == N_GEN and len(got) == N_GEN
        ok &= good
        print(f"{'OK  ' if good else 'FAIL'} k={k} {text[:40]!r}: identical {match}/{N_GEN}; {stat[0].split('] ')[-1] if stat else ''}")
Path(logits).unlink(missing_ok=True)
print("OK" if ok else "FAIL")
sys.exit(0 if ok else 1)
