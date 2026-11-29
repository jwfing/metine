import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PORT = 18081
URL = f"http://127.0.0.1:{PORT}"
LOG = ROOT / ".tmp/check_server.log"


def post(body, raw=False):
    req = urllib.request.Request(URL + "/v1/chat/completions", data=body if raw else json.dumps(body).encode(), method="POST")
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def stream(body):
    status, text = post(dict(body, stream=True))
    content, reasoning, finish, usage = "", "", None, None
    assert status == 200 and text.rstrip().endswith("data: [DONE]"), text[-300:]
    for line in text.split("\n"):
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        ev = json.loads(line[6:])
        usage = ev.get("usage") or usage
        if not ev["choices"]:
            continue
        ch = ev["choices"][0]
        content += ch["delta"].get("content", "")
        reasoning += ch["delta"].get("reasoning_content", "")
        finish = ch["finish_reason"] or finish
    return content, reasoning, finish, usage


LOG.parent.mkdir(exist_ok=True)
log = open(LOG, "w")
srv = subprocess.Popen([str(ROOT / "build/minf"), "serve", "--models", "inkling=models/inkling-2-mini-mtw,qwen=models/qwen3.8-27b-mtw",
                        "--port", str(PORT), "--ctx", "8192"], cwd=ROOT, stderr=log, stdout=log)
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'OK  ' if cond else 'FAIL'} {name} {detail}")


try:
    for _ in range(240):
        if "listening" in LOG.read_text():
            break
        time.sleep(0.5)
    models = json.loads(urllib.request.urlopen(URL + "/v1/models").read())
    check("GET /v1/models lists both models", sorted(m["id"] for m in models["data"]) == ["inkling", "qwen"])
    for model, effort in [("inkling", "low"), ("qwen", "low")]:
        body = {"model": model, "messages": [{"role": "user", "content": "What is 17 + 25? Reply with the number."}], "temperature": 0, "max_tokens": 400,
                "reasoning_effort": effort}
        status, text = post(body)
        r = json.loads(text)
        msg = r["choices"][0]["message"]
        check(f"{model}: non-stream answer", status == 200 and "42" in msg["content"] and r["choices"][0]["finish_reason"] == "stop",
              repr(msg["content"][:80]))
        check(f"{model}: reasoning in its own field", len(msg.get("reasoning_content", "")) > 0 and "<" not in msg["content"])
        check(f"{model}: usage counts", r["usage"]["completion_tokens"] > 0 and r["usage"]["prompt_tokens"] > 0)
        c, rs, fin, su = stream(body)
        check(f"{model}: streamed deltas equal the non-stream message", c == msg["content"] and rs == msg.get("reasoning_content", "") and fin == "stop")
        check(f"{model}: no streamed usage unless asked", su is None)
        su = stream(dict(body, stream_options={"include_usage": True}))[3]
        check(f"{model}: streamed usage equals the non-stream usage", su == r["usage"], f"{su} vs {r['usage']}")
    tools = [{"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city",
                                               "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    for model in ["inkling", "qwen"]:
        msgs = [{"role": "user", "content": "What is the weather in Paris right now? Use the tool."}]
        body = {"model": model, "messages": msgs, "tools": tools, "temperature": 0, "max_tokens": 800, "reasoning_effort": "low"}
        status, text = post(body)
        r = json.loads(text)
        ch = r["choices"][0]
        calls = ch["message"].get("tool_calls") or []
        args = json.loads(calls[0]["function"]["arguments"]) if calls else {}
        check(f"{model}: tool call parsed", status == 200 and ch["finish_reason"] == "tool_calls" and calls and calls[0]["function"]["name"] == "get_weather"
              and args.get("city") == "Paris", json.dumps(calls)[:160])
        st = urllib.request.urlopen(urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(dict(body, stream=True)).encode(), method="POST")).read().decode()
        deltas = [c for line in st.split("\n") if line.startswith("data: {") for c in json.loads(line[6:])["choices"][0]["delta"].get("tool_calls", [])]
        merged = {}
        for d in deltas:
            m = merged.setdefault(d["index"], {"name": "", "arguments": ""})
            m["name"] += d.get("function", {}).get("name", "")
            m["arguments"] += d.get("function", {}).get("arguments", "")
        check(f"{model}: streamed tool call equals the non-stream one", [merged[k] for k in sorted(merged)] == [c["function"] for c in calls])
        check(f"{model}: tool call arguments stream in pieces", len(deltas) > 2, f"{len(deltas)} deltas")
        if calls:
            follow = msgs + [{"role": "assistant", "content": ch["message"]["content"], "tool_calls": calls},
                             {"role": "tool", "tool_call_id": calls[0]["id"], "name": "get_weather", "content": "Sunny, 21 degrees Celsius"}]
            status, text = post(dict(body, messages=follow))
            r = json.loads(text)
            check(f"{model}: answer after the tool result", status == 200 and r["choices"][0]["finish_reason"] == "stop" and "21" in (r["choices"][0]["message"]["content"] or ""),
                  repr((r["choices"][0]["message"]["content"] or "")[:80]))
    base = [{"role": "user", "content": "Name three prime numbers."}]
    longer = base + [{"role": "assistant", "content": "2, 3 and 5."}, {"role": "user", "content": "Name three more."}]
    for model, other in [("inkling", "qwen"), ("qwen", "inkling")]:
        req = lambda m: {"model": model, "messages": m, "temperature": 0, "max_tokens": 120, "reasoning_effort": "low"}
        post({"model": other, "messages": base, "max_tokens": 1})
        cold = json.loads(post(req(longer))[1])["choices"][0]["message"]
        post({"model": other, "messages": base, "max_tokens": 1})
        post(req(base))
        post(req([{"role": "user", "content": "Something else entirely."}]))
        n_log = len(LOG.read_text())
        warm = json.loads(post(req(longer))[1])["choices"][0]["message"]
        hit = re.search(r"\((\d+) cached\)", LOG.read_text()[n_log:])
        check(f"{model}: prompt cache hit gives the same reply as a cold prefill", warm == cold and hit and int(hit.group(1)) > 0,
              f"cached {hit.group(1) if hit else None}")
    status, text = post({"model": "qwen", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 5, "temperature": 0.7, "seed": 1})
    check("qwen: sampled request", status == 200 and json.loads(text)["usage"]["completion_tokens"] > 0)
    for name, body, raw in [("bad json", b"{bad", True), ("unknown role", {"messages": [{"role": "x", "content": "a"}]}, False),
                            ("unknown model", {"model": "nope", "messages": [{"role": "user", "content": "a"}]}, False),
                            ("context overflow", {"messages": [{"role": "user", "content": "a"}], "max_tokens": 100000}, False),
                            ("top_p out of range", {"messages": [{"role": "user", "content": "a"}], "max_tokens": 3, "top_p": 2}, False),
                            ("negative seed", {"messages": [{"role": "user", "content": "a"}], "max_tokens": 3, "seed": -1}, False)]:
        status, text = post(body, raw)
        check(f"400 on {name}", status == 400 and "error" in json.loads(text), text[:100])
    for n in range(3, 13):
        status, text = post({"model": "qwen", "messages": [{"role": "user", "content": "Reply with exactly these characters and nothing else: \U0001F99C\U00013000\U00013001\U00013002\U00013003"}],
                             "temperature": 0, "max_tokens": n, "reasoning_effort": "none"})
        if status != 200:
            break
    check("cut multi-byte characters never reach the JSON (max_tokens 3..12)", status == 200, text[:80])
    req = urllib.request.Request(URL + "/v1/chat/completions", method="POST",
                                 data=json.dumps({"model": "qwen", "messages": [{"role": "user", "content": "Write a long story."}], "stream": True,
                                                  "max_tokens": 2000}).encode())
    r = urllib.request.urlopen(req, timeout=60)
    r.read(200)
    r.close()
    t = time.time()
    urllib.request.urlopen(URL + "/health").read()
    check("a dropped stream frees the server", time.time() - t < 15, f"{time.time() - t:.1f} s")
    check("server still alive after bad requests", json.loads(urllib.request.urlopen(URL + "/health").read())["status"] == "ok")
    for model in ["inkling", "qwen", "inkling", "qwen"]:
        status, _ = post({"model": model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 2, "temperature": 0})
        check(f"switch to {model}", status == 200)
    loads = re.findall(r"model (\w+) \(.*\) ready in ([0-9.]+) s, GPU memory ([0-9.]+) GB", LOG.read_text())
    times = [float(t) for _, t, _ in loads]
    mem = {}
    for name, _, gb in loads:
        mem.setdefault(name, []).append(float(gb))
    check("model load and switch under 3 s", len(loads) >= 6 and max(times) < 3.0, f"load times {times}")
    check("one model resident: GPU memory per model does not grow across switches",
          all(max(v) - min(v) < 0.05 for v in mem.values()) and max(max(v) for v in mem.values()) <= 24.0, f"GB per load {mem}")
finally:
    srv.terminate()
    srv.wait()
    log.close()
if ok:
    LOG.unlink()
print("OK" if ok else "FAIL")
sys.exit(0 if ok else 1)
