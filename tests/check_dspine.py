import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MTW = ROOT / "models/qwen3.8-27b-mtw"
DRAFT = ROOT / "models/qwen3.8-27b-dspine-mtw"
N_GEN = int(sys.argv[1]) if len(sys.argv) > 1 else 128
BLOCKS = [int(b) for b in sys.argv[2].split(",")] if len(sys.argv) > 2 else [2, 5, 8, 16]
DOC = (ROOT / "docs/PRD.md").read_text()
PROMPTS = [
    ("code", "Write a Python function that parses an ISO 8601 date string and returns a datetime, with unit tests.", BLOCKS),
    ("short", "Explain how a refrigerator works to a ten-year-old.", BLOCKS),
    ("zh", "用三段话介绍上海的历史。", BLOCKS),
    # Longer than the draft's 8192-token window: several prefill chunks and the windowed attention mask.
    ("window", "Document:\n" + (DOC + "\n\n") * 3 + "Summarize this document in five bullet points.", [16]),
]


def run(text, extra):
    cmd = [str(ROOT / "build/minf"), "run", "-m", str(MTW), "-p", text, "--temp", "0", "--presence", "0", "--no-think",
           "-n", str(N_GEN), "--ctx", "40960"] + extra
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        sys.stderr.write(p.stderr[-4000:])
        raise SystemExit(f"FAIL: minf run {' '.join(extra)} exited {p.returncode}")
    return p.stdout, p.stderr


ok = True
for name, text, blocks in PROMPTS:
    ref, _ = run(text, ["--spec", "0"])
    for b in blocks:
        got, err = run(text, ["--dspine", str(DRAFT), "--spec", str(b)])
        prompt = re.search(r"prompt (\d+) tokens", err)
        rate = re.search(r"([0-9.]+) drafts verified and ([0-9.]+) tokens emitted per round", err)
        good = got == ref
        ok &= good
        print(f"{'OK  ' if good else 'FAIL'} max block={b} {name} ({prompt.group(1)} prompt tokens): output {'identical' if good else 'DIFFERS'}, "
              f"{rate.group(1)} drafts verified and {rate.group(2)} tokens emitted per round")
print("OK" if ok else "FAIL")
sys.exit(0 if ok else 1)
