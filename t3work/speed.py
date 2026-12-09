#!/usr/bin/env python3
"""12/05 静かなときの生成の速さ: 難問 6 番を温度 0・4000 トークンまで、2 回。毎回の前後で GPU の使用量（ほかの仕事が無いか）。 speed.py <tag>"""
import importlib.util, json, re, subprocess, sys, time, urllib.request, pathlib
E = pathlib.Path.home() / 'ai-bench/looped-qwen/eval'
spec = importlib.util.spec_from_file_location('le', E / 'lcb_eval.py'); le = importlib.util.module_from_spec(spec); spec.loader.exec_module(le)
r = [json.loads(l) for l in open(E / 'lcb/test6.jsonl')][6]
def gpu():
    o = subprocess.run(['ioreg', '-l'], capture_output=True, text=True).stdout
    m = re.search(r'"In use system memory"=(\d+)', o); return round(int(m.group(1)) / 2**30, 1) if m else 0
for k in range(2):
    g0 = gpu()
    body = {"model": "x", "messages": [{"role": "system", "content": le.SYS}, {"role": "user", "content": le.prompt(r)}], "temperature": 0, "max_tokens": 4000, "seed": 1}
    rq = urllib.request.Request("http://127.0.0.1:8081/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": "Bearer local-dummy"})
    t = time.time(); d = json.load(urllib.request.urlopen(rq, timeout=1200)); dt = time.time() - t
    n = d["usage"]["completion_tokens"]
    print(f"{sys.argv[1]} rep{k}: {n} tok {dt:.1f}s {n/dt:.1f} tok/s  GPU {g0}→{gpu()} GiB", flush=True)
