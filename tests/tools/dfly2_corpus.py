#!/usr/bin/env python3
"""Writes the prompt set a DFly2 drafter's calibration capture runs on, in agent_replay_run.py's format (a list of {"seg", "messages"}): public
instruction sets read from the Hugging Face datasets server, none of them the served-speed sets of docs/PERFORMANCE.md (those are GSM8K / MBPP test
splits and 20 chat prompts): GSM8K train and MATH-500 (math), MBPP train / validation and HumanEval (code), alpaca-cleaned and Dolly (instructions
and writing), UltraChat (first turns of conversations). The capture serves them with the drafter's target, so the drafter sees the target's own answers.

  dfly2_corpus.py --out FILE [--per N] [--seed 1] [--cache DIR]
"""
import argparse, json, os, random, time, urllib.parse, urllib.request

API = "https://datasets-server.huggingface.co/rows"


def rows(dataset, config, split, n, cache):
    path = os.path.join(cache, f"{dataset.replace('/', '_')}_{config}_{split}_{n}.json")
    if os.path.exists(path):
        return json.load(open(path))
    out, off = [], 0
    while len(out) < n:
        q = urllib.parse.urlencode(dict(dataset=dataset, config=config, split=split, offset=off, length=min(100, n - len(out))))
        for attempt in range(5):
            try:
                with urllib.request.urlopen(f"{API}?{q}", timeout=60) as r:
                    got = [x["row"] for x in json.loads(r.read())["rows"]]
                break
            except Exception as e:
                time.sleep(2 * (attempt + 1))
                got = None
        if not got:
            break
        out += got
        off += len(got)
    json.dump(out, open(path, "w"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--per", type=int, default=80, help="prompts of each source")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--cache", default="/tmp/dfly2_corpus_cache")
    a = ap.parse_args()
    os.makedirs(a.cache, exist_ok=True)
    rnd = random.Random(a.seed)
    n = a.per
    sets = []
    sets.append(("math", [r["question"] for r in rows("openai/gsm8k", "main", "train", 3 * n, a.cache)]))
    sets.append(("math", [r["problem"] for r in rows("HuggingFaceH4/MATH-500", "default", "test", n, a.cache)]))
    sets.append(("code", [r["text"] + " Write the Python function." for r in rows("google-research-datasets/mbpp", "full", "train", 3 * n, a.cache)]))
    sets.append(("code", [r["prompt"] for r in rows("openai/openai_humaneval", "openai_humaneval", "test", n, a.cache)]))
    sets.append(("instruct", [(r["instruction"] + ("\n\n" + r["input"] if r.get("input") else "")) for r in rows("yahma/alpaca-cleaned", "default", "train", 3 * n, a.cache)]))
    sets.append(("instruct", [(r["instruction"] + ("\n\n" + r["context"] if r.get("context") else "")) for r in rows("databricks/databricks-dolly-15k", "default", "train", 3 * n, a.cache)]))
    sets.append(("chat", [r["prompt"] for r in rows("HuggingFaceH4/ultrachat_200k", "default", "test_sft", 3 * n, a.cache)]))
    out = []
    for seg, texts in sets:
        texts = [t for t in texts if t and 20 < len(t) < 6000]
        rnd.shuffle(texts)
        for t in texts[:n]:
            out.append({"seg": seg, "messages": [{"role": "user", "content": t}]})
    rnd.shuffle(out)
    json.dump(out, open(a.out, "w"))
    from collections import Counter
    print(len(out), dict(Counter(x["seg"] for x in out)))


if __name__ == "__main__":
    main()
