"""FP32 numpy reference of NemoChonk (Mistral 5 Nano / Flash) text model, from the vLLM fork's mistral_large5 code.

Usage: <venv with numpy>/python -I ref_nano.py MODEL_DIR OUT_DIR TOKENS_JSON [--gen N] [--tail N] [--snap-mxfp8]  (REF_THREADS: expert decode threads)
Writes OUT_DIR/golden.npz: per-block mixer input of every prompt row (after the block's attention read + norm), the final normed
hidden, the logits of every prompt row, and the greedy continuation.
"""
import json, os, struct, sys, time
import numpy as np
from concurrent.futures import ThreadPoolExecutor
POOL = ThreadPoolExecutor(int(os.environ.get("REF_THREADS", "12")))

E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], np.float32)
LUT2 = np.stack([E2M1[np.arange(256) & 15], E2M1[np.arange(256) >> 4]], -1).astype(np.float32)   # a code byte -> its two values (even one low)
LUT64 = LUT2.view(np.uint64).reshape(256)
with np.errstate(over="ignore"):
    POW2 = np.ldexp(np.float32(1.0), np.arange(256) - 127).astype(np.float32)


class Repo:
    def __init__(self, d):
        idx = json.load(open(os.path.join(d, "consolidated.safetensors.index.json")))["weight_map"]
        self.meta = {}
        for shard in sorted(set(idx.values())):
            p = os.path.join(d, shard)
            with open(p, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                h = json.loads(f.read(n))
            h.pop("__metadata__", None)
            mm = np.memmap(p, dtype=np.uint8, mode="r")
            for k, v in h.items():
                a, b = v["data_offsets"]
                self.meta[k] = (mm, 8 + n + a, 8 + n + b, v["dtype"], v["shape"])
        self.cache = {}

    def has(self, k):
        return k in self.meta

    def get(self, k, keep=True):
        if k in self.cache:
            return self.cache[k]
        mm, a, b, dt, shape = self.meta[k]
        buf = np.asarray(mm[a:b])
        if dt == "BF16":
            out = (buf.view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(shape)
        elif dt == "F32":
            out = buf.view(np.float32).reshape(shape).copy()
        elif dt == "U8":
            out = buf.reshape(shape)
        else:
            raise ValueError(dt)
        if keep and dt != "U8":
            self.cache[k] = out
        return out


def e4m3_round(x):
    a = np.abs(x)
    e = np.floor(np.log2(np.maximum(a, 2.0 ** -9)))
    e = np.maximum(e, -6)
    q = np.round(a / 2.0 ** (e - 3)) * 2.0 ** (e - 3)
    return (np.sign(x) * np.minimum(q, 448.0)).astype(np.float32)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def softplus(x):
    return np.where(x <= 20.0, np.log1p(np.exp(np.minimum(x, 20.0))), x)


def rmsnorm(x, w, eps):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w


def layernorm(x, w, b, eps):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


def relu2c(x, s):
    c = s * np.tanh(x / s)
    return np.maximum(c, 0.0) ** 2


def l2n(x, eps=1e-6):
    return x / np.sqrt((x * x).sum(-1, keepdims=True) + eps)


class Model:
    def __init__(self, d, snap_mxfp8=False):
        self.r = Repo(d)
        p = json.load(open(os.path.join(d, "params.json")))
        self.p = p
        self.D = p["dim"]
        self.eps = p["norm_eps"]
        self.pat = p["hybrid_layer_pattern"]
        self.ecache = {}
        self.snap = snap_mxfp8
        g = p["gdp"]
        self.gh, self.gdk, self.gdv, self.nh = g["n_v_heads"], g["qk_head_dim"], g["v_head_dim"], g["num_householder"]
        self.glb = g["decay"].get("lower_bound")
        self.nq, self.hd = p["n_heads"], p["head_dim"]
        m = p["moe"]
        self.ne, self.topk, self.rscale = m["num_experts"], m["num_experts_per_tok"], m["routed_scale"]
        self.bias_logit = m.get("router_bias_space", "logit") == "logit"
        self.clamp = p.get("squared_relu_tanh_clamp_scale", 16.0)
        ds = p["dsa"]
        self.ih, self.idim, self.itopk, self.ieps = ds["n_heads"], ds["head_dim"], ds["topk"], ds["norm_eps"]
        # blocks: (mixer char, ffn char or '', mixer sublayer index, ffn sublayer index or -1)
        self.blocks = []
        for i, c in enumerate(self.pat):
            if c in "M*":
                self.blocks.append([c, "", i, -1])
            else:
                self.blocks[-1][1] = c
                self.blocks[-1][3] = i

    def w(self, name):
        x = self.r.get(name)
        qs = name.rsplit(".", 1)[0] + ".qscale_weight"
        if self.snap and name.endswith(".weight") and self.r.has(qs):
            s = self.r.get(qs)
            m, n = s.shape
            bm, bn = x.shape[0] // m, x.shape[1] // n
            x = (e4m3_round(x.reshape(m, bm, n, bn) / s[:, None, :, None]) * s[:, None, :, None]).reshape(x.shape)
            self.r.cache[name] = x
        return x

    def lw(self, idx, ffn_idx, suffix):
        # a block's weight: the sublayer's own index first, then the mixer's (MoE weights sit under the mixer's index)
        for i in ([ffn_idx] if ffn_idx >= 0 else []) + [idx]:
            k = f"layers.{i}.{suffix}"
            if self.r.has(k):
                return k
        raise KeyError(f"layers.{idx}/{ffn_idx}.{suffix}")

    def expert(self, li, e, which):
        key = (li, e, which)
        if key in self.ecache:
            return self.ecache[key]
        out = self._expert(li, e, which)
        self.ecache[key] = out
        return out

    def _expert(self, li, e, which):
        wq = self.r.get(f"layers.{li}.experts.{e}.{which}.weight", keep=False)
        sc = self.r.get(f"layers.{li}.experts.{e}.{which}.weight_scale", keep=False)
        vals = np.take(LUT64, np.asarray(wq)).view(np.float32).reshape(wq.shape[0], sc.shape[1], 32)
        return (vals * np.take(POW2, np.asarray(sc))[:, :, None]).reshape(wq.shape[0], -1)

    # state for incremental decoding
    def new_state(self):
        return {"pos": 0, "gdp": {}, "conv": {}, "kv": {}, "ik": {}}

    def read(self, S, logit, w):
        f = sigmoid(self.r.get(logit))
        mix = np.einsum("s,tsd->td", f, S)
        return rmsnorm(mix, self.r.get(w), self.eps)

    def write(self, S, upd, pre):
        wr = 2.0 * sigmoid(self.r.get(pre + ".write_logit"))
        ret = 1.0 - 0.1 * sigmoid(-self.r.get(pre + ".discount.retention_logit"))
        return S * ret[None, :, None] + wr[None, :, None] * upd[:, None, :]

    def gdp(self, li, x, st):
        a = f"layers.{li}.attention."
        H, dk, dv, nh = self.gh, self.gdk, self.gdv, self.nh
        T = x.shape[0]
        q = x @ self.w(a + "wq.weight").T
        k = x @ self.w(a + "wk.weight").T
        v = x @ self.w(a + "wv.weight").T
        z = x @ self.w(a + "wo_gate.weight").T
        qkv = np.concatenate([q, k, v], 1)
        cw = np.concatenate([self.r.get(a + "q_conv1d.weight"), self.r.get(a + "k_conv1d.weight"), self.r.get(a + "v_conv1d.weight")], 0)
        W = cw.shape[1]
        hist = st["conv"].get(li, np.zeros((W - 1, qkv.shape[1]), np.float32))
        full = np.concatenate([hist, qkv], 0)
        out = np.zeros_like(qkv)
        for j in range(W):
            out += full[j:j + T] * cw[:, j][None, :]
        st["conv"][li] = full[-(W - 1):]
        out = out * sigmoid(out)
        q = out[:, :H * dk].reshape(T, H, dk)
        k = out[:, H * dk:H * dk + H * nh * dk].reshape(T, H, nh, dk)
        v = out[:, H * dk + H * nh * dk:].reshape(T, H, nh, dv)
        q = l2n(q) * dk ** -0.5
        k = l2n(k)
        dec = x @ self.w(a + "w_decay.weight").T
        g = -np.exp(self.r.get(a + "decay.A_log"))[None, :] * softplus(dec + self.r.get(a + "decay.dt_bias")[None, :])
        if self.glb is not None:
            g = np.maximum(g, self.glb)
        beta = sigmoid(x @ self.w(a + "w_beta.weight").T).reshape(T, H, nh)
        S = st["gdp"].get(li, np.zeros((H, dv, dk), np.float32))
        o = np.zeros((T, H, dv), np.float32)
        for t in range(T):
            S = S * np.exp(g[t])[:, None, None]
            for j in range(nh):
                kj = k[t, :, j]
                pred = np.einsum("hvk,hk->hv", S, kj)
                delta = (v[t, :, j] - pred) * beta[t, :, j][:, None]
                S = S + np.einsum("hv,hk->hvk", delta, kj)
            o[t] = np.einsum("hvk,hk->hv", S, q[t])
        st["gdp"][li] = S
        zz = z.reshape(T, H, dv)
        y = o * (zz * sigmoid(zz))
        y = rmsnorm(y, self.r.get(a + "o_norm.weight").reshape(H, dv), self.eps).reshape(T, H * dv)
        return y @ self.w(a + "wo.weight").T

    def indexer(self, li, x, st, pos0):
        a = f"layers.{li}.attention.indexer."
        T = x.shape[0]
        qi = layernorm(x, self.r.get(a + "q_input_norm.weight"), self.r.get(a + "q_input_norm.bias"), self.ieps)
        q = (qi @ self.w(a + "wq_b.weight").T).reshape(T, self.ih, self.idim)
        kk = layernorm(x @ self.w(a + "wk.weight").T, self.r.get(a + "k_norm.weight"), self.r.get(a + "k_norm.bias"), self.ieps)
        wts = (x @ self.w(a + "weights_proj.weight").T) * (self.idim ** -0.5 * self.ih ** -0.5)
        K = np.concatenate([st["ik"].get(li, np.zeros((0, self.idim), np.float32)), kk], 0)
        st["ik"][li] = K
        sc = np.einsum("thd,sd->ths", q, K)
        sc = np.einsum("th,ths->ts", wts, np.maximum(sc, 0.0))
        sel = []
        for t in range(T):
            n = pos0 + t + 1
            s = sc[t, :n]
            sel.append(np.arange(n) if n <= self.itopk else np.sort(np.argsort(-s, kind="stable")[: self.itopk]))
        return sc, sel

    def mqa(self, li, x, st, pos0):
        a = f"layers.{li}.attention."
        T = x.shape[0]
        q = (x @ self.w(a + "wq.weight").T).reshape(T, self.nq, self.hd)
        k = x @ self.w(a + "wk.weight").T
        v = x @ self.w(a + "wv.weight").T
        Kc = np.concatenate([st["kv"].get(li, (np.zeros((0, self.hd), np.float32),) * 2)[0], k], 0)
        Vc = np.concatenate([st["kv"].get(li, (np.zeros((0, self.hd), np.float32),) * 2)[1], v], 0)
        st["kv"][li] = (Kc, Vc)
        _, sel = self.indexer(li, x, st, pos0)
        o = np.zeros((T, self.nq, self.hd), np.float32)
        for t in range(T):
            idx = sel[t]
            s = np.einsum("hd,sd->hs", q[t], Kc[idx]) * self.hd ** -0.5
            s = s - s.max(-1, keepdims=True)
            p = np.exp(s)
            p /= p.sum(-1, keepdims=True)
            o[t] = p @ Vc[idx]
        return o.reshape(T, -1) @ self.w(a + "wo.weight").T

    def moe(self, li, fin, sc):
        a = f"layers.{li}."
        T = fin.shape[0]
        logits = sc @ self.r.get(a + "gate.weight").T
        scores = sigmoid(logits)
        bias = self.r.get(a + "router_biases")
        keys = (logits if self.bias_logit else scores) + bias
        lat = sc @ self.w(a + "routed_expert_down_proj.weight").T
        acc = np.zeros((T, lat.shape[1]), np.float32)
        routes = []
        need = sorted({int(e) for t in range(T) for e in np.argsort(-keys[t], kind="stable")[: self.topk]})
        jobs = [(li, e, w) for e in need for w in ("w1", "w2")]
        for k, v in zip(jobs, POOL.map(lambda j: self._expert(*j), jobs)):
            self.ecache[k] = v
        for t in range(T):
            top = np.argsort(-keys[t], kind="stable")[: self.topk]
            wt = scores[t, top]
            wt = wt / wt.sum() * self.rscale
            routes.append(top)
            for e, ww in zip(top, wt):
                h = self.expert(li, e, "w1") @ lat[t]
                acc[t] += ww * (self.expert(li, e, "w2") @ relu2c(h, self.clamp))
        self.ecache.clear()
        routed = rmsnorm(acc, self.r.get(a + "routed_expert_norm.weight"), self.eps) @ self.w(a + "routed_expert_up_proj.weight").T
        sh = relu2c(fin @ self.w(a + "shared_experts.w1.weight").T, self.clamp) @ self.w(a + "shared_experts.w2.weight").T
        return routed + sh, np.array(routes)

    def dense(self, li, fin):
        a = f"layers.{li}.ffn.ffn."
        return relu2c(fin @ self.w(a + "w1.weight").T, self.clamp) @ self.w(a + "w2.weight").T

    def forward(self, tokens, st, trace=None):
        T = len(tokens)
        self.t0 = time.time()
        pos0 = st["pos"]
        emb = self.r.get("tok_embeddings.weight", keep=False)
        x = np.asarray(emb[np.array(tokens)], np.float32)
        S = np.repeat(x[:, None, :], 3, 1)
        if "S" in st:
            pass
        for bi, (mc, fc, mi, fi) in enumerate(self.blocks):
            ac = f"layers.{mi}.attention_connection."
            xin = self.read(S, ac + "reader.read_logit", f"layers.{mi}.attention_norm.weight")
            if trace is not None:
                trace.setdefault("block_in", []).append(xin.copy())
            sc = None
            if fc == "E":
                sc = self.read(S, self.lw(mi, fi, "shortcut_moe_reader.read_logit"), self.lw(mi, fi, "shortcut_moe_pre_norm.weight"))
            y = self.gdp(mi, xin, st) if mc == "M" else self.mqa(mi, xin, st, pos0)
            if trace is not None:
                trace.setdefault("mixer_out", []).append(y.copy())
            S = self.write(S, y, ac + "writer")
            if fc:
                fpre = self.lw(mi, fi, "ffn_connection.reader.read_logit").rsplit(".reader.", 1)[0]
                fin = self.read(S, fpre + ".reader.read_logit", self.lw(mi, fi, "ffn_norm.weight"))
                if fc == "E":
                    upd, routes = self.moe(mi if self.r.has(f"layers.{mi}.gate.weight") else fi, fin, sc)
                    if trace is not None:
                        trace.setdefault("routes", []).append(routes)
                else:
                    upd = self.dense(fi, fin)
                if trace is not None:
                    trace.setdefault("ffn_out", []).append(upd.copy())
                S = self.write(S, upd, fpre + ".writer")
            if T > 1:
                print(f"  block {bi} {mc}{fc} {time.time() - self.t0:.1f}s", flush=True)
        h = rmsnorm(np.einsum("s,tsd->td", sigmoid(self.r.get("wide_residual_readout.read_logit")), S), self.r.get("norm.weight"), self.eps)
        st["pos"] += T
        out = self.r.get("output.weight", keep=False)
        logits = np.empty((T, out.shape[0]), np.float32)
        for c in range(0, out.shape[0], 16384):
            logits[:, c:c + 16384] = h @ np.asarray(out[c:c + 16384], np.float32).T
        return h, logits


def main():
    d, outd, tokf = sys.argv[1:4]
    gen = int(sys.argv[sys.argv.index("--gen") + 1]) if "--gen" in sys.argv else 8
    m = Model(d, snap_mxfp8="--snap-mxfp8" in sys.argv)
    tokens = json.load(open(tokf))
    os.makedirs(outd, exist_ok=True)
    st = m.new_state()
    trace = {}
    t0 = time.time()
    h, logits = m.forward(tokens, st, trace)
    print(f"prefill {len(tokens)} tokens {time.time() - t0:.1f}s", flush=True)
    out = []
    nxt = int(np.argmax(logits[-1]))
    for i in range(gen):
        out.append(nxt)
        t0 = time.time()
        _, lg = m.forward([nxt], st)
        nxt = int(np.argmax(lg[-1]))
        print(f"gen {i} tok {out[-1]} {time.time() - t0:.1f}s", flush=True)
    lse = np.log(np.exp(logits - logits.max(-1, keepdims=True)).sum(-1)) + logits.max(-1)
    nll = [float(lse[i] - logits[i, tokens[i + 1]]) for i in range(len(tokens) - 1)]
    # --tail N: keep the traces and logits of the last N rows only (long prompts), every position's NLL and argmax
    tail = int(sys.argv[sys.argv.index("--tail") + 1]) if "--tail" in sys.argv else len(tokens)
    sl = slice(len(tokens) - tail, len(tokens))
    np.savez(os.path.join(outd, "golden.npz"), tokens=np.array(tokens), gen=np.array(out), h=h[sl], logits=logits[sl],
             block_in=np.stack(trace["block_in"])[:, sl], mixer_out=np.stack(trace["mixer_out"])[:, sl], ffn_out=np.stack(trace["ffn_out"])[:, sl],
             routes=np.stack(trace["routes"])[:, sl], nll=np.array(nll), argmax=np.argmax(logits, -1))
    print("gen", out)
    print("mean nll", float(np.mean(nll)))


if __name__ == "__main__":
    main()
