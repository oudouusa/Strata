#!/usr/bin/env python3
"""12/05 温度 0・思考ありで 3 題の出力を out.json に（T=2 の新旧ビルドが一字一句同じかを見る用）。 same.py <出力.json>"""
import json, sys, urllib.request
P = ["17×23 はいくつ？", "富士山の高さは何メートル？一言で。", "Write a Python function that returns the n-th Fibonacci number iteratively."]
out = []
for p in P:
    body = {"model": "x", "messages": [{"role": "user", "content": p}], "temperature": 0, "max_tokens": 700, "seed": 1}
    rq = urllib.request.Request("http://127.0.0.1:8081/v1/chat/completions", json.dumps(body).encode(),
                                {"Content-Type": "application/json", "Authorization": "Bearer local-dummy"})
    m = json.load(urllib.request.urlopen(rq, timeout=600))["choices"][0]["message"]
    out.append({"p": p, "reasoning": m.get("reasoning_content") or "", "content": m.get("content") or ""})
    print(p, "|", (m.get("content") or "")[:80].replace("\n", " "), flush=True)
json.dump(out, open(sys.argv[1], "w"), ensure_ascii=False, indent=1)
