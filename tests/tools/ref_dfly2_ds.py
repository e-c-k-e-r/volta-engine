#!/usr/bin/env python3
"""Reference forward of the DeepSeek-V4.1-Flash DFly2 drafter (AngelSlim/DS-V4.1-Flash-DFly2-B6) on the CPU, in FP32, with the checkpoint's real
weights (the MXFP4 experts decoded on demand) and seeded synthetic target inputs. Written from the vLLM implementation (PR 70137: nvidia/dfly.py,
ops/dfly.py) and the engine's own trunk conventions (YaRN table, sqrt-softplus routing, SwiGLU limit on routed and shared experts); the spec the
engine's drafter is checked against, and the writer of the golden file the parity test reads.

The target side is replaced by seeded inputs: the last committed row's final-norm hidden, and for each paired target layer its context KV: the
selected compressed entries (index_topk rows) followed by the sliding window (the last sliding_window positions), 512 wide, stored as the cache
holds them (RoPE already applied to the last 64 dims). The shared embedding and LM head come from the original checkpoint (--target-dir, which
holds embed.weight and head.weight in BF16).

usage: ref_dfly2_ds.py --draft DIR --target-dir DIR --out FILE [--anchor-pos 5000] [--seed 1]
Run with CUDA_VISIBLE_DEVICES= (it must not touch the GPUs).
"""
import argparse, json, math, os, sys
import torch
from safetensors import safe_open
from safetensors.torch import save_file

torch.set_grad_enabled(False)
E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float32)


class Repo:
    def __init__(self, d):
        self.d = d
        idx = os.path.join(d, "model.safetensors.index.json")
        if os.path.exists(idx):
            self.map = json.load(open(idx))["weight_map"]
        else:
            self.map = {}
            for f in sorted(os.listdir(d)):
                if f.endswith(".safetensors"):
                    with safe_open(os.path.join(d, f), framework="pt") as s:
                        self.map.update({k: f for k in s.keys()})
        self.files = {}

    def get(self, name, dtype=torch.float32):
        f = self.map[name]
        if f not in self.files:
            self.files[f] = safe_open(os.path.join(self.d, f), framework="pt", device="cpu")
        return self.files[f].get_tensor(name).to(dtype)

    def mxfp4(self, base):
        """[n, k] FP32 from `base`.weight (I8, two e2m1 codes a byte, the even value in the low nibble) and `base`.scale (E8M0 per 32 along k)."""
        c = self.get(base + ".weight", torch.uint8)
        s = self.get(base + ".scale", torch.float32)   # E8M0 bytes arrive as float: 2^(e - 127) is exactly what the dtype means
        lo, hi = (c & 15).long(), (c >> 4).long()
        v = torch.stack([E2M1[lo], E2M1[hi]], -1).flatten(1)
        return v * s.repeat_interleave(32, dim=1)


def rms(x, w, eps):
    x = x.float()
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * (w.float() if w is not None else 1.0)


def mhc_pre_delayed(residual, fn, scale, base, rms_eps, pre_eps, sk_eps, post_mult, iters, pre_mix):
    n = residual.shape[1]
    x = residual.flatten(1).float()
    mixes = (x @ fn.t()) * torch.rsqrt(x.square().mean(-1, keepdim=True) + rms_eps)
    pre = torch.sigmoid(mixes[:, :n] * scale[0] + base[:n]) + pre_eps
    post = torch.sigmoid(mixes[:, n:2 * n] * scale[1] + base[n:2 * n]) * post_mult
    comb = mixes[:, 2 * n:].view(-1, n, n) * scale[2] + base[2 * n:].view(1, n, n)
    comb = torch.softmax(comb, dim=-1) + sk_eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + sk_eps)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + sk_eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + sk_eps)
    inp = residual[:, 0] if pre_mix is None else (pre_mix.unsqueeze(-1) * residual).sum(dim=1)
    return post.unsqueeze(-1), comb, inp, pre


def mhc_post(x, residual, post, comb):
    return torch.einsum("...ij,...ih->...jh", comb, residual) + post * x.unsqueeze(-2)


class Rope:
    """DeepSeek YaRN over the last 64 dims of a 512-wide head, interleaved pairs (is_neox_style=False); the engine's rope_table()."""

    def __init__(self, dim, theta, orig, factor, beta_fast, beta_slow):
        half = dim // 2
        f = 1.0 / theta ** (torch.arange(half, dtype=torch.float32) * 2 / dim)
        corr = lambda rot: dim * math.log(orig / (rot * 2 * math.pi)) / (2 * math.log(theta))
        low, high = max(math.floor(corr(beta_fast)), 0), min(math.ceil(corr(beta_slow)), dim - 1)
        ramp = ((torch.arange(half, dtype=torch.float32) - low) / max(high - low, 1e-3)).clamp(0, 1)
        smooth = 1 - ramp
        self.freqs = f / factor * (1 - smooth) + f * smooth
        self.dim = dim

    def __call__(self, x, pos, inverse=False):
        """x [T, ..., 512], pos [T]: rotates the last `dim` entries."""
        a = pos.float().view(-1, *([1] * (x.dim() - 2)), 1) * self.freqs
        cos, sin = a.cos(), a.sin() * (-1 if inverse else 1)
        t = x[..., -self.dim:]
        e, o = t[..., 0::2], t[..., 1::2]
        r = torch.stack([e * cos - o * sin, e * sin + o * cos], -1).flatten(-2)
        return torch.cat([x[..., :-self.dim], r], -1)


def attend(q, keys, scale, sink, bias=None, allowed=None):
    """One latent head shared by all: q [T, H, 512], keys [K, 512] (values are the keys), sink [H] a null key, bias [H, K] -> [T, H, 512]."""
    logits = torch.einsum("thd,kd->thk", q, keys) * scale
    if bias is not None:
        logits = logits + bias.unsqueeze(0)
    if allowed is not None:
        logits = logits.masked_fill(~allowed.unsqueeze(1), float("-inf"))
    total = torch.logaddexp(torch.logsumexp(logits, -1, keepdim=True), sink.view(1, -1, 1))
    return torch.einsum("thk,kd->thd", torch.exp(logits - total), keys)


def swiglu(gate, up, limit):
    gate = gate.clamp(max=limit)
    up = up.clamp(min=-limit, max=limit)
    return torch.nn.functional.silu(gate) * up


class Drafter:
    def __init__(self, repo, cfg):
        self.r = repo
        t = cfg["text_config"]
        self.t, self.dc = t, cfg["dfly_config"]
        self.H, self.D, self.hd = t["num_attention_heads"], t["hidden_size"], t["head_dim"]
        self.eps = t["rms_norm_eps"]
        self.nl = len(self.dc["target_kv_layers"])
        self.rope = Rope(t["qk_rope_head_dim"], self.dc["rope"]["theta"], self.dc["rope"]["original_seq_len"], self.dc["rope"]["factor"],
                         self.dc["rope"]["beta_fast"], self.dc["rope"]["beta_slow"])
        self.scale = self.hd ** -0.5
        g = repo.get
        self.L = []
        for i in range(self.nl):
            p = f"model.layers.{i}."
            self.L.append(dict(
                hc={k: g(p + f"hc_{k}") for k in ("attn_fn", "attn_base", "attn_scale", "ffn_fn", "ffn_base", "ffn_scale")},
                attn_norm=g(p + "attn_norm.weight"), ffn_norm=g(p + "ffn_norm.weight"),
                wq_a=g(p + "attn.wq_a.weight"), q_norm=g(p + "attn.q_norm.weight"), wq_b=g(p + "attn.wq_b.weight"),
                wkv=g(p + "attn.wkv.weight"), kv_norm=g(p + "attn.kv_norm.weight"), sink=g(p + "attn.attn_sink"),
                wo_a=g(p + "attn.wo_a.weight"), wo_b=g(p + "attn.wo_b.weight"),
                gate=g(p + "ffn.gate.weight"), bias=g(p + "ffn.gate.bias"),
                sh=[g(p + f"ffn.shared_experts.{n}.weight") for n in ("w1", "w3", "w2")]))
        a = "model.hidden_correction.attention."
        self.fus = {k: g(f"model.mtp_fusion.{k}") for k in ("enorm.weight", "hnorm.weight", "gate", "eh_proj.weight")}
        self.final_norm = g("model.final_norm.weight")
        self.hc = {k: g(f"model.hidden_correction.{k}.weight") for k in ("hidden_norm", "embed_norm", "gate_proj", "up_proj", "down_proj")}
        self.ac = {k: g(a + k) for k in ("q_in.weight", "q_norm.weight", "wq_b.weight", "kv_in.weight", "kv_norm.weight", "wo_a.weight", "wo_b.weight",
                                         "attn_sink", "block_sink", "block_rel_bias", "block_gate.weight", "block_gate_bias")}

    def project(self, read, pos, wo_a, wo_b):
        """inverse RoPE on the read heads, the grouped output projection (o_groups groups of heads, o_lora_rank each), wo_b."""
        read = self.rope(read, pos, inverse=True)
        G, R = self.t["o_groups"], self.t["o_lora_rank"]
        grouped = read.reshape(read.shape[0], G, -1)
        mid = torch.einsum("tgd,grd->tgr", grouped, wo_a.view(G, R, -1))
        return mid.flatten(1) @ wo_b.t()

    def moe(self, i, x):
        w, t = self.L[i], self.t
        scores = torch.nn.functional.softplus(x @ w["gate"].t()).sqrt()
        k = t["num_experts_per_tok"]
        ids = torch.topk(scores + w["bias"], k, dim=-1).indices
        wt = scores.gather(1, ids)
        wt = wt / wt.sum(-1, keepdim=True) * t["routed_scaling_factor"]
        lim = t["swiglu_limit"]
        out = torch.zeros_like(x)
        cache = {}
        for b in range(x.shape[0]):
            for j in range(k):
                e = int(ids[b, j])
                if e not in cache:
                    p = f"model.layers.{i}.ffn.experts.{e}."
                    cache[e] = [self.r.mxfp4(p + n) for n in ("w1", "w3", "w2")]
                g, u, d = cache[e]
                out[b] += wt[b, j] * (swiglu(x[b] @ g.t(), x[b] @ u.t(), lim) @ d.t())
        sg, su, sd = w["sh"]
        return out + swiglu(x @ sg.t(), x @ su.t(), lim) @ sd.t(), ids

    def backbone(self, emb, ctx_kv, pos, trace):
        """emb [B, D] (row 0 fused), ctx_kv[i] [Wn, 512] the paired layer's context rows, pos [B] the rows' positions."""
        B, t = emb.shape[0], self.t
        res = emb.unsqueeze(1).expand(-1, t["hc_mult"], -1).contiguous()
        pre = None
        args = (t["hc_eps"], t["hc_eps"], 2.0, t["hc_sinkhorn_iters"])
        for i, w in enumerate(self.L):
            post, comb, inp, pre_a = mhc_pre_delayed(res, w["hc"]["attn_fn"], w["hc"]["attn_scale"], w["hc"]["attn_base"], self.eps, *args, pre)
            x = rms(inp, w["attn_norm"], self.eps)
            q = (rms(x @ w["wq_a"].t(), w["q_norm"], self.eps) @ w["wq_b"].t()).view(B, self.H, self.hd)   # no per-head Q norm in the drafter
            kv = rms(x @ w["wkv"].t(), w["kv_norm"], self.eps)
            q, kv = self.rope(q, pos), self.rope(kv, pos)
            keys = torch.cat([ctx_kv[i], kv], 0)                                                          # the block is bidirectional (causal_block false)
            read = attend(q, keys, self.scale, w["sink"])
            attn = self.project(read, pos, w["wo_a"], w["wo_b"])
            res = mhc_post(attn, res, post, comb)
            trace[f"l{i}.attn"] = attn.clone()
            post2, comb2, inp2, pre_f = mhc_pre_delayed(res, w["hc"]["ffn_fn"], w["hc"]["ffn_scale"], w["hc"]["ffn_base"], self.eps, *args, pre_a)
            ffn, ids = self.moe(i, rms(inp2, w["ffn_norm"], self.eps))
            res = mhc_post(ffn, res, post2, comb2)
            pre = pre_f
            trace[f"l{i}.ffn"] = ffn.clone()
            trace[f"l{i}.route"] = ids.to(torch.int32)
        return rms((pre.unsqueeze(-1) * res).sum(dim=1), self.final_norm, self.eps)

    def draft(self, anchor_tok, tgt_hidden, E, head, ctx_kv, anchor_pos, trace):
        B = self.dc["block_size"]
        pos = anchor_pos + torch.arange(B)
        a_emb = E[anchor_tok].float()
        f = self.fus
        fused = a_emb + f["gate"] * (torch.cat([rms(a_emb, f["enorm.weight"], self.eps), rms(tgt_hidden, f["hnorm.weight"], self.eps)], -1) @ f["eh_proj.weight"].t())
        emb = E[torch.full((B,), self.dc["mask_token_id"])].float()
        emb[0] = fused
        trace["fused"] = fused.clone()
        hid = self.backbone(emb, ctx_kv, pos, trace)
        trace["backbone"] = hid.clone()

        ac, hc = self.ac, self.hc
        src = self.dc["attentive_correction"]["source_layer"] % self.nl
        ctx = ctx_kv[src]
        norm_in = lambda h, e: torch.cat([rms(h, hc["hidden_norm"], self.eps), rms(e, hc["embed_norm"], self.eps)], -1)
        block_kv = torch.zeros(B, self.hd)
        block_kv[0] = self.rope(rms(norm_in(hid[0], a_emb).unsqueeze(0) @ ac["kv_in.weight"].t(), ac["kv_norm.weight"], self.eps), pos[:1])[0]
        prev, toks, out_h = a_emb, [], [hid[0]]
        for s in range(1, B):
            comb = norm_in(hid[s], prev).unsqueeze(0)
            delta = (torch.nn.functional.silu(comb @ hc["gate_proj"].t()) * (comb @ hc["up_proj"].t())) @ hc["down_proj"].t()
            ps = pos[s:s + 1]
            q = (rms(comb @ ac["q_in.weight"].t(), ac["q_norm.weight"], self.eps) @ ac["wq_b.weight"].t()).view(1, self.H, self.hd)
            q = self.rope(q, ps)
            block_kv[s] = self.rope(rms(comb @ ac["kv_in.weight"].t(), ac["kv_norm.weight"], self.eps), ps)[0]
            ctx_read = attend(q, ctx, self.scale, ac["attn_sink"])                                    # read-only context, the correction's own sink
            bias = ac["block_rel_bias"][:, s - torch.arange(s + 1)]
            blk = attend(q, block_kv[: s + 1], self.scale, ac["block_sink"], bias=bias)
            g = torch.tanh(comb @ ac["block_gate.weight"].t() + ac["block_gate_bias"][:, s].view(1, -1))
            read = ctx_read + g.unsqueeze(-1) * blk
            attn = self.project(read, ps, ac["wo_a.weight"], ac["wo_b.weight"])
            h = hid[s].unsqueeze(0) + delta + attn
            out_h.append(h[0])
            tok = int(torch.argmax(head(h)[0]))
            toks.append(tok)
            prev = E[tok].float()
        trace["block_kv"] = block_kv.clone()
        trace["corrected"] = torch.stack(out_h)
        return toks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", required=True)
    ap.add_argument("--target-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--anchor-pos", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    if torch.cuda.is_available():
        sys.exit("CUDA is visible: run with CUDA_VISIBLE_DEVICES= (the GPUs belong to other jobs)")
    cfg = json.load(open(os.path.join(a.draft, "config.json")))
    d = Drafter(Repo(a.draft), cfg)
    trepo = Repo(a.target_dir)
    E = trepo.get("embed.weight", torch.bfloat16).float()
    Hd = trepo.get("head.weight", torch.bfloat16).float()
    head = lambda h: h @ Hd.t()

    g = torch.Generator().manual_seed(a.seed)
    t, dc = cfg["text_config"], cfg["dfly_config"]
    W = t["index_topk"] + t["sliding_window"]
    anchor = int(torch.randint(1000, 100000, (1,), generator=g))
    tgt_hidden = torch.randn(t["hidden_size"], generator=g)
    ctx_kv = [rms(torch.randn(W, t["head_dim"], generator=g), None, 1e-6) for _ in range(d.nl)]
    trace = {}
    toks = d.draft(anchor, tgt_hidden, E, head, ctx_kv, a.anchor_pos, trace)
    print("anchor", anchor, "draft tokens", toks)
    out = {k: v.contiguous() for k, v in trace.items()}
    out.update(anchor=torch.tensor([anchor], dtype=torch.int32), anchor_pos=torch.tensor([a.anchor_pos], dtype=torch.int32),
               tokens=torch.tensor(toks, dtype=torch.int32), tgt_hidden=tgt_hidden, **{f"ctx_kv{i}": ctx_kv[i] for i in range(d.nl)})
    save_file(out, a.out, metadata={"block_size": str(dc["block_size"]), "seed": str(a.seed)})


if __name__ == "__main__":
    main()
