#!/usr/bin/env python3
"""Thinking-mode GSM8K against a running volta_server: accuracy, generated tokens (reasoning included) and speed per problem, greedy.
The problems are drawn from GSM8K's test split with random.Random(0) (the datasets server, or --cache FILE: a list of rows with question / answer).

  gsm_ab.py OUT.json [--url http://127.0.0.1:8000] [--n 40] [--max-tokens 6000] [--think 1] [--cache FILE]
"""
import argparse, json, random, re, time, urllib.request


def http(url, body=None, timeout=3600):
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def rows():
    out, off = [], 0
    while True:
        j = http(f"https://datasets-server.huggingface.co/rows?dataset=openai%2Fgsm8k&config=main&split=test&offset={off}&length=100", timeout=60)
        out += [r["row"] for r in j["rows"]]
        off += 100
        if off >= j["num_rows_total"]:
            return out


def last_number(s):
    m = re.findall(r"-?\d[\d,]*\.?\d*", s.replace("$", ""))
    return m[-1].replace(",", "").rstrip(".") if m else None


def same(a, b):
    try:
        return abs(float(a) - float(b)) < 1e-6
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--max-tokens", type=int, default=6000)
    ap.add_argument("--think", type=int, default=1)
    ap.add_argument("--cache")
    a = ap.parse_args()
    data = json.load(open(a.cache)) if a.cache else rows()
    random.Random(0).shuffle(data)
    data = data[:a.n]
    model = http(a.url + "/v1/models")["data"][0]["id"]
    res, ok, toks, secs = [], 0, 0, 0.0
    for i, r in enumerate(data):
        gold = r["answer"].split("####")[-1].strip().replace(",", "")
        body = {"model": model, "messages": [{"role": "user", "content": r["question"] + "\nGive the final answer as a number after 'Answer:'."}], "max_tokens": a.max_tokens,
                "enable_thinking": bool(a.think), "temperature": 0.0}
        t0 = time.perf_counter()
        j = http(a.url + "/v1/chat/completions", body)
        dt = time.perf_counter() - t0
        msg = j["choices"][0]["message"]
        text = msg.get("content") or ""
        pred = last_number(text.split("Answer:")[-1]) if "Answer:" in text else last_number(text)
        good = same(pred, gold)
        gen = j["usage"]["completion_tokens"]
        ok += good
        toks += gen
        secs += dt
        res.append({"i": i, "gold": gold, "pred": pred, "ok": good, "gen": gen, "s": round(dt, 1), "finish": j["choices"][0].get("finish_reason"), "text": text[-300:]})
        print(i, gold, pred, good, gen, round(gen / dt, 1), j["choices"][0].get("finish_reason"), flush=True)
    print(f"accuracy {ok}/{len(data)}  mean generated tokens {toks / len(data):.0f}  tok/s {toks / secs:.1f}")
    json.dump(res, open(a.out, "w"))


if __name__ == "__main__":
    main()
