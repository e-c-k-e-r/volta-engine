#!/usr/bin/env python3
# Regenerates tests/data/chat_template_cases.json: conversations rendered by the reference Jinja2 (transformers'
# environment: sandboxed, trim_blocks, lstrip_blocks, loop controls, json.dumps-based tojson) with the checkpoint
# templates stored next to it. tests/2_parity/test_jinja.cpp renders the same inputs with the engine's interpreter.
#   python3 -I tests/tools/gen_chat_goldens.py
import json, os, sys
import jinja2
import jinja2.ext
import jinja2.exceptions
from jinja2.sandbox import ImmutableSandboxedEnvironment

here = os.path.dirname(os.path.abspath(__file__))
data = os.path.join(here, "..", "data")

def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

def raise_exception(msg):
    raise jinja2.exceptions.TemplateError(msg)

from jinja2 import nodes
from jinja2.ext import Extension

class GenerationTag(Extension):
    """transformers' {% generation %} marker (the assistant tokens of return_assistant_tokens_mask): renders its content"""
    tags = {"generation"}
    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return nodes.CallBlock(self.call_method("_render"), [], [], body).set_lineno(lineno)
    def _render(self, caller):
        return caller()

env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols, GenerationTag])
env.filters["tojson"] = tojson
env.globals["raise_exception"] = raise_exception

TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "Get the weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"},
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city"]}}},
    {"type": "function", "function": {"name": "search", "description": "Web search — returns top results",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "integer", "default": 5}}}}},
]

U = lambda t: {"role": "user", "content": t}
A = lambda t, **k: dict({"role": "assistant", "content": t}, **k)
S = lambda t: {"role": "system", "content": t}
T = lambda t, **k: dict({"role": "tool", "content": t}, **k)
TC = lambda name, args, i=None: dict({"type": "function", "function": {"name": name, "arguments": args}}, **({"id": i} if i else {}))

CONVS = {
    "user": ([U("What is the capital of France?")], None),
    "system_user": ([S("You are terse."), U("Hi")], None),
    "multiturn": ([S("Be helpful."), U("Hi"), A("Hello!", reasoning_content="greet back"), U("Capital of Japan?")], None),
    "unicode": ([U("日本語の質問 — café \U0001F600 \"quoted\" back\\slash")], None),
    "parts": ([{"role": "user", "content": [{"type": "text", "text": "part one "}, {"type": "text", "text": "part two"}]}], None),
    "tools": ([S("Use tools."), U("Weather in Paris?")], TOOLS),
    "tools_nosys": ([U("Weather in Paris?")], TOOLS),
    "toolcall": ([U("Weather in Paris?"),
        A("Let me check.", reasoning_content="need the tool", tool_calls=[TC("get_weather", {"city": "Paris", "unit": "celsius"}, "call_1")]),
        T("18 C, cloudy", tool_call_id="call_1"),
        ], TOOLS),
    "toolcall_final": ([U("Weather in Paris?"),
        A("", reasoning_content="need the tool", tool_calls=[TC("get_weather", {"city": "Paris"}, "call_1")]),
        T("18 C, cloudy", tool_call_id="call_1"),
        A("It is 18 C and cloudy.", reasoning_content="done"),
        U("And Rome?")], TOOLS),
    "parallel": ([U("Weather in Paris and Rome?"),
        A("", reasoning_content="two calls", tool_calls=[TC("get_weather", {"city": "Paris"}, "c1"), TC("get_weather", {"city": "Rome"}, "c2")]),
        T("18 C", tool_call_id="c1"), T("24 C", tool_call_id="c2")], TOOLS),
    "args_types": ([U("search"),
        A("ok", tool_calls=[TC("search", {"query": "a \"b\"\nc", "limit": 3, "opts": {"x": [1, 2.5, None, True]}}, "c1")]),
        T("none", tool_call_id="c1")], TOOLS),
    # results out of call order (templates that pair them back by id sort them), duplicate ids (no reordering)
    "parallel_reordered": ([U("Weather in Paris and Rome?"),
        A("", reasoning_content="two calls", tool_calls=[TC("get_weather", {"city": "Paris"}, "c2"), TC("get_weather", {"city": "Rome"}, "c1")]),
        T("24 C", tool_call_id="c1"), T("18 C", tool_call_id="c2")], TOOLS),
    "parallel_dup_ids": ([U("Weather in Paris and Rome?"),
        A("", tool_calls=[TC("get_weather", {"city": "Paris"}, "c1"), TC("get_weather", {"city": "Rome"}, "c1")]),
        T("18 C", tool_call_id="c1"), T("24 C", tool_call_id="c1")], TOOLS),
    # an agent loop's shape: reasoning in earlier turns, a system message after the first turns (an environment update)
    "agent_later_system": ([S("Be an agent."), U("Weather in Paris?"),
        A("Checking.", reasoning_content="need the tool", tool_calls=[TC("get_weather", {"city": "Paris"}, "call_1")]),
        T("18 C, cloudy", tool_call_id="call_1"),
        S("# Environment update\n - cwd changed"),
        A("It is 18 C.", reasoning_content="answer it"),
        U("And Rome?")], TOOLS),
}

OPTS = [
    {},
    {"enable_thinking": False},
    {"reasoning_effort": "low"},
    {"reasoning_effort": "medium"},
    {"reasoning_effort": "high"},
    {"preserve_thinking": False},
    {"clear_thinking": False},
]

# Qwen4-35B-A3B ships its chat protocol as code (encoding_qwen4.py: pure Python, no tokenizer needed to render a string); its Jinja template
# (tokenizer-compat/chat_template.jinja, stored here) must render the same text. With the checkpoint at QWEN4_DIR (default ~/Documents/models/Qwen4-35B-A3B)
# the cases are checked against the encoder itself.
QWEN4_OPTS = [{}, {"enable_thinking": False}, {"enable_thinking": True}, {"reasoning_effort": "low"}, {"reasoning_effort": "high"},
              {"reasoning_effort": "xhigh"}, {"reasoning_effort": "off"}, {"preserve_thinking": False}]
def qwen4_encoder():
    import importlib.util
    path = os.path.join(os.environ.get("QWEN4_DIR", os.path.expanduser("~/Documents/models/Qwen4-35B-A3B")), "encoding_qwen4.py")
    if not os.path.isfile(path):
        return None
    spec = importlib.util.spec_from_file_location("encoding_qwen4", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["encoding_qwen4"] = mod   # dataclasses look the module up by name
    spec.loader.exec_module(mod)
    return mod.Qwen4ChatEncoder(None)

out = {"templates": {}}
# nemochonk_v15: the template mistral_common generates for NemoChonk's v15 Tekken tokenizer (the engine's built-in MISTRAL template,
# src/loader/mistral_v15_template.inc); tests/tools/check_mistral_template.py checks its renders against mistral_common's own encoder
for name in ("qwen3_5", "glm5_next", "glm5_next_upstream", "gemma4", "gemma4_canonical", "qwen4", "nemochonk_v15"):
    path = os.path.join(data, name + "_chat_template.jinja")
    tpl = env.from_string(open(path, encoding="utf-8").read())
    cases = []
    encoder = qwen4_encoder() if name == "qwen4" else None
    for cname, (messages, tools) in CONVS.items():
        for opts in (QWEN4_OPTS if name == "qwen4" else OPTS):
            for gen in (True, False):
                kw = dict(opts, messages=messages, add_generation_prompt=gen)
                if name == "nemochonk_v15":
                    kw["bos_token"], kw["eos_token"] = "<s>", "</s>"
                    if opts.get("reasoning_effort") == "medium":
                        kw["reasoning_effort"] = "max"   # its efforts are low / high / max
                if name.startswith("gemma4"):
                    kw["bos_token"] = "<bos>"
                    if opts.get("enable_thinking") is False:
                        kw["enable_thinking"] = True   # Gemma 4 thinks only when asked: cover the system-turn <|think|> instead
                if tools:
                    kw["tools"] = tools
                case = {"name": cname, "vars": kw}
                try:
                    case["expected"] = tpl.render(**kw)
                    if encoder is not None:
                        want = encoder.render_string(messages, tools, **{k: v for k, v in kw.items() if k not in ("messages", "tools")})
                        assert want == case["expected"], "qwen4 template and encoder differ: " + cname + " " + str(opts)
                except Exception as e:
                    if isinstance(e, AssertionError):
                        raise
                    case["error"] = str(e)
                cases.append(case)
    out["templates"][name] = cases
with open(os.path.join(data, "chat_template_cases.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False)
print({k: len(v) for k, v in out["templates"].items()}, "cases;",
      sum(1 for v in out["templates"].values() for c in v if "error" in c), "expected errors")
