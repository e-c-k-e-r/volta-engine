#!/usr/bin/env python3
"""Thinking-mode MATH-500 (hard levels) against a running volta_server: accuracy, generated tokens and speed, greedy.
The problems are MATH-500's level >= --min-level rows drawn with random.Random(0) (datasets server).

  math_ab.py OUT.json [--url http://127.0.0.1:8000] [--n 30] [--max-tokens 20000] [--min-level 5]
"""
import argparse, json, random, re, time, urllib.request


def http(url, body=None, timeout=7200):
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def rows():
    out, off = [], 0
    while True:
        j = http(f"https://datasets-server.huggingface.co/rows?dataset=HuggingFaceH4%2FMATH-500&config=default&split=test&offset={off}&length=100", timeout=60)
        out += [r["row"] for r in j["rows"]]
        off += 100
        if off >= j["num_rows_total"]:
            return out


def boxed(s):
    i = s.rfind("\\boxed{")
    if i < 0:
        return None
    i += 7
    d = 1
    j = i
    while j < len(s) and d:
        d += (s[j] == "{") - (s[j] == "}")
        j += 1
    return s[i:j - 1] if d == 0 else None


def norm(s):
    if s is None:
        return None
    s = s.strip().replace(" ", "").replace("\\!", "").replace("\\,", "").replace("\\left", "").replace("\\right", "")
    s = s.replace("dfrac", "frac").replace("tfrac", "frac").replace("^\\circ", "").replace("^{\\circ}", "").replace("\\$", "").replace("$", "").rstrip(".")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--max-tokens", type=int, default=20000)
    ap.add_argument("--min-level", type=int, default=5)
    a = ap.parse_args()
    data = [r for r in rows() if r["level"] >= a.min_level]
    random.Random(0).shuffle(data)
    data = data[:a.n]
    model = http(a.url + "/v1/models")["data"][0]["id"]
    res, ok, toks, secs = [], 0, 0, 0.0
    for i, r in enumerate(data):
        body = {"model": model, "messages": [{"role": "user", "content": r["problem"] + "\nPut the final answer in \\boxed{}."}], "max_tokens": a.max_tokens,
                "enable_thinking": True, "temperature": 0.0}
        t0 = time.perf_counter()
        j = http(a.url + "/v1/chat/completions", body)
        dt = time.perf_counter() - t0
        text = j["choices"][0]["message"].get("content") or ""
        pred, gold = norm(boxed(text)), norm(r["answer"])
        good = pred is not None and pred == gold
        gen = j["usage"]["completion_tokens"]
        ok += good
        toks += gen
        secs += dt
        res.append({"i": i, "id": r["unique_id"], "gold": gold, "pred": pred, "ok": good, "gen": gen, "s": round(dt, 1), "finish": j["choices"][0].get("finish_reason")})
        print(i, gold, pred, good, gen, round(gen / dt, 1), j["choices"][0].get("finish_reason"), flush=True)
    print(f"accuracy {ok}/{len(data)}  mean generated tokens {toks / len(data):.0f}  tok/s {toks / secs:.1f}")
    json.dump(res, open(a.out, "w"))


if __name__ == "__main__":
    main()
