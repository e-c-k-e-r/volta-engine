#!/usr/bin/env python3
# Regenerates tests/data/tokenizer_cases_<model>.json with the reference HF `tokenizers` output for a corpus of
# awkward texts (code, markdown, unicode, whitespace runs, CRLF, digits, contractions, marks, emoji).
#   <venv with tokenizers>/python tests/tools/gen_tokenizer_goldens.py $ENGINE_MODEL_ROOT [qwen3_5 | glm5_next | qwen4_exp | deepseek_v41 | gemma4]
# (the corpus samples the repository sources, so regenerating one model does not touch the others' files when named)
#   <venv with mistral_common>/python tests/tools/gen_tokenizer_goldens.py $ENGINE_MODEL_ROOT nemochonk   (Tekken: mistral_common's Tekkenizer)
import json, os, random, sys

root = sys.argv[1]
only = sys.argv[2] if len(sys.argv) > 2 else None
here = os.path.dirname(os.path.abspath(__file__))
repo = os.path.join(here, "..", "..")
rng = random.Random(1234)

texts = [
    "", " ", "  ", "\n", "\n\n\n", " \n ", "a", " a", "  a", "\ta", "hello world", "Hello, World!", "don't I'll we've THEY'RE it's 'tis",
    "x = 1234567 + 89", "3.14159 2,718 1e-9 0xFF 100%", "multi-step -step --flag -O2 a-b_c", "foo.bar(baz)[0]->qux::quux",
    "line1\r\nline2\r\n\r\nline3\rline4", "tab\tseparated\tvalues\t\t", "trailing spaces   \nnext   ", "   leading", "end   ",
    "日本語のテキスト、これはテストです。", "中文 mixed English 한국어 العربية עברית ไทย", "café naïve façade résumé", "é ä क्ष กิ",
    "emoji \U0001F600\U0001F680 flags \U0001F1FA\U0001F1F8 zwj \U0001F468‍\U0001F469‍\U0001F467", "ＡＢＣ １２３ ０９", "٠١٢٣ ४५६", "x y z　w", "​﻿ zero width", "<|im_start|>user\nhi<|im_end|>",
    "<think>\n\n</think>\n\n", "```python\nfor i in range(10):\n    print(i)\n```", "# Title\n\n- item one\n- item two\n\n> quote", "{\"a\": [1, 2.5, null], \"b\": \"c\"}",
    "...!!!???---===", "'''quoted''' \"double\" `tick`", "a'b'c 'a' ''", "$100 €50 £30 ¥20", "~/.config/app/*.json", "/home/mrq/.claude/jobs/ba50c9cf/tmp/cc_work",
]
files = []
for d in ("src", "inc", "tests", ".agents"):
    for dp, _, fs in os.walk(os.path.join(repo, d)):
        for f in fs:
            if f.endswith((".cpp", ".h", ".cu", ".py", ".md", ".sh", ".txt")):
                files.append(os.path.join(dp, f))
files.sort()
for _ in range(90):
    p = rng.choice(files)
    try:
        data = open(p, encoding="utf-8").read()
    except Exception:
        continue
    if len(data) < 50:
        continue
    a = rng.randrange(0, len(data) - 40)
    texts.append(data[a:a + rng.randrange(20, 400)])
alphabet = " \t\n\r.,;:'\"!?-_/\\()[]{}<>@#$%^&*+=|~`0123456789abcXYZéüñ日本語한ก́‍😀"
for _ in range(60):
    texts.append("".join(rng.choice(alphabet) for _ in range(rng.randrange(1, 60))))

if only == "nemochonk":
    # Tekken encodes special-token strings in text as plain text (the engine's encode splits them out), so texts holding one are left out
    from mistral_common.tokens.tokenizers.tekken import Tekkenizer
    tek = Tekkenizer.from_file(os.path.join(root, "NemoChonk-Nano-95B-A7B-Preview", "tekken.json"))
    specials = [tek.id_to_piece(i) for i in range(tek.num_special_tokens)]
    extra = ["Ünïcödé 日本語 ñ", "HELLOworld CamelCaseWord ABCdef", "1234567 12345 1 12 123 1234", "a/b//c\\n/\\n", "[ARGS] not a token here"]
    keep = [t for t in texts + extra if not any(sp in t for sp in specials)]
    cases = [{"text": t, "ids": tek.encode(t, bos=False, eos=False)} for t in keep]
    with open(os.path.join(repo, "tests", "data", "tokenizer_cases_nemochonk.json"), "w", encoding="utf-8") as f:
        json.dump(cases, f, ensure_ascii=False)
    print("nemochonk", len(cases), "cases", sum(len(c["ids"]) for c in cases), "tokens")
    sys.exit(0)
from tokenizers import Tokenizer
for model, out in (("Qwen3.8-27B-QUASAR-NVFP4", "qwen3_5"), ("GLM-5.3-Flash-exl3-3.05bpw-volta-cal", "glm5_next"), ("Qwen3.8-Flash-Next-NVFP4", "qwen4_exp"),
                   ("/mnt/programs/models/DeepSeek-V4.1-Flash-1017", "deepseek_v41"), ("gemma-4-31b-it-exl3", "gemma4")):
    if only and only != out:
        continue
    tok = Tokenizer.from_file(os.path.join(root, model, "tokenizer.json"))
    extra = []
    if out == "deepseek_v41":   # the rendered prompts of encoding/tests (special tokens, DSML, CJK) and a DSML tool call
        enc = os.path.join(root, model, "encoding", "tests")
        extra = [open(os.path.join(enc, f), encoding="utf-8").read() for f in sorted(os.listdir(enc)) if f.startswith("test_output_")]
        extra.append('summary\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="lookup">\n<｜DSML｜ parameter name="query" string="true">value</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls><｜end▁of▁sentence｜>')
    if out == "gemma4":   # chat turns and tool markers (special tokens), runs of spaces and newlines around them
        extra = ["<bos><|turn>user\nWrite a haiku.<turn|>\n<|turn>model\n", "<|tool_call>call:lookup{query:<|\"|>x<|\"|>}<tool_call|>", "  two  spaces\n\n\nthree"]
    cases = [{"text": t, "ids": tok.encode(t, add_special_tokens=False).ids} for t in texts + extra]
    with open(os.path.join(repo, "tests", "data", "tokenizer_cases_%s.json" % out), "w", encoding="utf-8") as f:
        json.dump(cases, f, ensure_ascii=False)
    print(out, len(cases), "cases", sum(len(c["ids"]) for c in cases), "tokens")
