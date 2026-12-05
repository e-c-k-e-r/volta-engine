"""Independent numpy reference of the looped-core adapter math, written from the published runtimes (Flash-Next: mlx_sidecar.py +
export_mlx_serve_loop.py + loop_math.py; DeepSeek: dsv41_loop/math_ops.py), to write goldens for test_loop_adapter.
It reads the raw checkpoints itself (no engine code) and folds them its own way, so a loader or fold bug in the engine shows as a mismatch.

  python3 -I gen_loop_golden.py qwen <ckpt.safetensors> <ckpt.json> <out.safetensors>
  python3 -I gen_loop_golden.py dsv41 <loop dir> <out.safetensors>
"""
import json
import struct
import sys

import numpy as np

EPS = 1e-6


def read_st(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        base = 8 + n
    header.pop("__metadata__", None)
    raw = np.memmap(path, dtype=np.uint8, mode="r")
    out = {}
    for k, v in header.items():
        assert v["dtype"] == "F32", (k, v["dtype"])
        a, b = v["data_offsets"]
        out[k] = np.frombuffer(raw[base + a: base + b], dtype=np.float32).reshape(v["shape"])
    return out


def write_st(path, tensors, meta):
    header, off = {}, 0
    for k, v in tensors.items():
        v = np.ascontiguousarray(v, dtype=np.float32)
        header[k] = {"dtype": "F32", "shape": list(v.shape), "data_offsets": [off, off + v.nbytes]}
        off += v.nbytes
    header["__metadata__"] = meta
    hb = json.dumps(header).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for v in tensors.values():
            f.write(np.ascontiguousarray(v, dtype=np.float32).tobytes())


def rms(x):
    return np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + EPS)


def clamp(idx, n_slots, max_trained):
    cap = min(n_slots - 1, max_trained)
    return max(0, min(idx, cap))


def pass_indices(p, T, max_passes, max_trained_passes):
    n = max_passes - 1
    mt = max(0, max_trained_passes - 2)
    return clamp(p - 1, n, mt), clamp(T - 1 - p, n, mt)


def loop_cd_global(m, r, omega):
    pushed = m + omega * (m - r)
    return pushed * (rms(m) / rms(pushed))


def loop_cd_stream(m, r, omega, hc):
    m4 = m.reshape(m.shape[0], hc, -1)
    r4 = r.reshape(r.shape[0], hc, -1)
    pushed = m4 + omega * (m4 - r4)
    return (pushed * (rms(m4) / rms(pushed))).reshape(m.shape)


def rms_match(src, ref):
    return src * (rms(ref) / rms(src))


def qwen(ckpt, cfg_path, out):
    w = read_st(ckpt)
    raw = json.load(open(cfg_path))
    cfg = raw["loop_config"]
    hc, H, cs = cfg["hc_count"], cfg["hidden_size"], cfg["core_start"]
    D = hc * H
    alpha = cfg["lora_alpha"]
    mp = cfg["max_passes"]
    mt = cfg.get("max_trained_passes", raw.get("T_max", mp + 1))
    # loop_math.py LoopNextConfig.from_dict defaults for the v3 schema
    s_hat_mode = cfg.get("s_hat_mode", "mul_ref_rms")
    drm = bool(cfg.get("delta_rms_match", False))
    cd_mode = cfg.get("loop_cd_rms_mode", "global")
    rng = np.random.default_rng(7)
    rows = 3
    tensors, cases = {}, []

    def add(name, **arrs):
        for k, v in arrs.items():
            tensors[f"{name}.{k}"] = v

    def entry(p, T):
        pe, re = pass_indices(p, T, mp, mt)
        anchor = rng.standard_normal((rows, D)).astype(np.float32)
        s = (rng.standard_normal((rows, D)) * 1.7).astype(np.float32)
        af = anchor.reshape(rows, hc, H)
        sf = s.reshape(rows, hc, H)
        # raw norm weights are stored 1-centered: the norm multiplies by the raw weight
        ns = sf / rms(sf) * w["workspace_entry.norm_s.weight"].reshape(hc, H)
        na = af / rms(af) * w["workspace_entry.norm_a.weight"].reshape(hc, H)
        s_hat = ns * rms(af) if s_hat_mode == "mul_ref_rms" else rms_match(ns, af)
        cat = np.concatenate([ns.reshape(rows, D), na.reshape(rows, D)], axis=-1)
        delta = (cat @ w["workspace_entry.entry_a"].T) @ w["workspace_entry.entry_b"].T
        gs = w["workspace_entry.g_state_base"] + w["workspace_entry.g_state_pass"][pe] + w["workspace_entry.g_state_rem"][re]
        gm = w["workspace_entry.g_mix_base"] + w["workspace_entry.g_mix_pass"][pe] + w["workspace_entry.g_mix_rem"][re]
        if drm:   # loop_math.py FourStreamWorkspaceEntry, delta_rms_match: tanh(gm) * rms_match(delta, anchor) per stream
            delta = rms_match(delta.reshape(rows, hc, H), af).reshape(rows, D)
            gm = np.tanh(gm)
        o = af.reshape(rows, D) + np.tanh(gs) * (s_hat.reshape(rows, D) - anchor) + gm * delta
        return anchor, s, o

    for T, p in [(2, 1), (3, 1), (3, 2), (12, 11)]:
        a, s, o = entry(p, T)
        name = f"entry_T{T}_p{p}"
        add(name, anchor=a, s=s, out=o)
        cases.append({"name": name, "kind": "entry", "T": T, "pass": p})

    def mixer(step, p, T):
        pfx = f"core_steps.{step}.mixer."
        pe, re = pass_indices(p, T, mp, mt)
        x = rng.standard_normal((rows, D)).astype(np.float32)
        m = (rng.standard_normal((rows, D)) * 0.8).astype(np.float32)
        m4 = m.reshape(rows, hc, H)
        u = (m4 / rms(m4) * w[pfx + "norm.weight"].reshape(hc, H)).reshape(rows, D)
        delta = (u @ w[pfx + "mix_a"].T) @ w[pfx + "mix_b"].T
        g = w[pfx + "gamma"] + w[pfx + "gamma_pass"][pe] + w[pfx + "gamma_rem"][re]
        dk = w[pfx + "delta_kappa"] + w[pfx + "dkappa_pass"][pe] + w[pfx + "dkappa_rem"][re]
        if drm:   # GroupedCrossPassMixer, delta_rms_match: x + tanh(dk) x + tanh(g) rms_match(delta, x) per stream
            x4 = x.reshape(rows, hc, H)
            return x, m, x + np.tanh(dk) * x + np.tanh(g) * rms_match(delta.reshape(rows, hc, H), x4).reshape(rows, D)
        return x, m, x + dk * x + g * delta

    steps = sorted({int(k.split(".")[1]) for k in w if k.startswith("core_steps.") and ".mixer." in k})
    picks = [(steps[0], 2, 1), (steps[-1], 2, 1), (steps[len(steps) // 2], 3, 2)]
    for step, T, p in picks:
        x, m, o = mixer(step, p, T)
        name = f"mixer_s{step}_T{T}_p{p}"
        add(name, x=x, m=m, out=o)
        cases.append({"name": name, "kind": "mixer", "layer": cs + step, "T": T, "pass": p})

    def core_lora(step, sub, p, T):
        base = f"core_steps.{step}.layer.{sub}"
        pe, re = pass_indices(p, T, mp, mt)
        A, B = w[base + ".lora_a"], w[base + ".lora_b"]
        r = A.shape[0]
        gate = 1.0 + w[base + ".pass_delta"][pe] + w[base + ".rem_delta"][re]
        x = rng.standard_normal((rows, A.shape[1])).astype(np.float32)
        return x, (x @ A.T) * gate * (alpha / r) @ B.T

    seen = set()
    for k in w:
        if k.startswith("core_steps.") and k.endswith(".lora_a"):
            step = int(k.split(".")[1])
            sub = k[len(f"core_steps.{step}.layer."):-len(".lora_a")]
            if sub in seen:
                continue
            seen.add(sub)
            if not np.any(w[k[:-1] + "b"]):
                continue   # B = 0: the site adds nothing and the engine does not load it
            for T, p in [(2, 1), (3, 2)]:
                x, o = core_lora(step, sub, p, T)
                name = f"core_{sub.replace('.', '_')}_s{step}_T{T}_p{p}"
                add(name, x=x, out=o)
                cases.append({"name": name, "kind": "lora_core", "site": f"layers.{cs + step}.{sub}", "T": T, "pass": p})

    seen = set()
    for k in w:
        if k.startswith("coda.") and k.endswith(".lora_a"):
            idx = int(k.split(".")[1])
            layer = cfg["core_end"] + idx   # coda.N counts from the first coda layer
            sub = k[len(f"coda.{idx}."):-len(".lora_a")]
            if sub in seen:
                continue
            seen.add(sub)
            A, B = w[k], w[k[:-1] + "b"]
            if not np.any(B):
                continue
            x = rng.standard_normal((rows, A.shape[1])).astype(np.float32)
            o = (x @ A.T) @ B.T * (alpha / A.shape[0])
            name = f"coda_{sub.replace('.', '_')}_l{layer}"
            add(name, x=x, out=o)
            cases.append({"name": name, "kind": "lora_coda", "site": f"layers.{layer}.{sub}"})

    fin = rng.standard_normal((rows, D)).astype(np.float32)
    ref = (fin + 0.3 * rng.standard_normal((rows, D))).astype(np.float32)
    add("cd", final=fin, ref=ref, out=loop_cd_stream(fin, ref, 0.15, hc) if cd_mode == "per_stream" else loop_cd_global(fin, ref, 0.15))
    cases.append({"name": "cd", "kind": "cd", "omega": 0.15})
    write_st(out, tensors, {"cases": json.dumps(cases), "model": "qwen4_exp"})
    print(len(cases), "cases ->", out)


def dsv41(d, out):
    loop = json.load(open(f"{d}/loop.json"))
    hc, H = loop["hc_mult"], loop["hidden"]
    D = hc * H
    trained = loop["passes"]
    scale = loop["lora_scale"]
    entry = read_st(f"{d}/entry.safetensors")
    core = read_st(f"{d}/core/adapter.safetensors")
    coda = read_st(f"{d}/coda/adapter.safetensors")
    rng = np.random.default_rng(11)
    rows = 3
    tensors, cases = {}, []

    def add(name, **arrs):
        for k, v in arrs.items():
            tensors[f"{name}.{k}"] = v

    for T, p in [(2, 1), (3, 1), (3, 2), (6, 4)]:
        slot = min(p, trained - 1)
        pf = f"entry.p{slot}."
        anchor = rng.standard_normal((rows, D)).astype(np.float32)
        s = (rng.standard_normal((rows, D)) * 1.3).astype(np.float32)
        af, sf = anchor.reshape(rows, hc, H), s.reshape(rows, hc, H)
        ns, na = sf / rms(sf), af / rms(af)
        s_hat = ns * (rms(af) / rms(ns))
        delta = np.concatenate([ns, na], axis=-1) @ entry[pf + "a"] @ entry[pf + "b"]
        o = af + np.tanh(entry[pf + "gs"]) * (s_hat - af) + entry[pf + "gm"] * delta
        name = f"entry_T{T}_p{p}"
        add(name, anchor=anchor, s=s, out=o.reshape(rows, D))
        cases.append({"name": name, "kind": "entry", "T": T, "pass": p})

    for part, w, kind in [("core", core, "lora_core"), ("coda", coda, "lora_coda")]:
        seen = set()
        for k in w:
            if not k.endswith(".lora_a"):
                continue
            layer = int(k.split(".")[1])
            sub = k[len(f"blocks.{layer}."):-len(".lora_a")]
            gen = sub.split(".g")[0] if ".g" in sub else sub
            if gen in seen:
                continue
            seen.add(gen)
            A, B = w[k], w[k[:-1] + "b"]
            x = rng.standard_normal((rows, A.shape[0])).astype(np.float32)
            o = (x @ A) @ B * scale
            name = f"{part}_{sub.replace('.', '_')}_l{layer}"
            add(name, x=x, out=o)
            cases.append({"name": name, "kind": kind, "site": f"layers.{layer}.{sub}", "T": 2, "pass": 1})

    fin = rng.standard_normal((rows, D)).astype(np.float32)
    ref = (fin + 0.3 * rng.standard_normal((rows, D))).astype(np.float32)
    add("cd", final=fin, ref=ref, out=loop_cd_stream(fin, ref, 0.3, hc))
    cases.append({"name": "cd", "kind": "cd", "omega": 0.3})
    write_st(out, tensors, {"cases": json.dumps(cases), "model": "deepseek_v41"})
    print(len(cases), "cases ->", out)


if __name__ == "__main__":
    if sys.argv[1] == "qwen":
        qwen(*sys.argv[2:5])
    else:
        dsv41(*sys.argv[2:4])
