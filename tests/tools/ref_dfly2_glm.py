#!/usr/bin/env python3
"""Reference forward of the GLM-5.3-Flash DFly2 drafter (AngelSlim/GLM-5.3-Flash-DFly2-B6) on the CPU, in FP32, with the checkpoint's real weights
and synthetic target inputs. Written from the vLLM implementation (PR 70843: dfly.py, dfly_speculator.py) and its mHC reference ops; it is the
spec the engine's drafter is checked against, and it writes the golden file the parity test reads.

The target side is replaced by seeded inputs: the last committed row's final-norm hidden, the latent rows of the three paired target layers,
and each paired layer's selection of that row. The shared embedding comes from the target checkpoint; the shared LM head is replaced by the
embedding table itself (logits = h @ E^T), so no quantized head is needed: the parity test supplies the same stand-in.

usage: ref_dfly2_glm.py --draft DIR --embed-dir DIR --out FILE [--ctx 4000] [--seed 1] [--slots 6]
Run with CUDA_VISIBLE_DEVICES= (it must not touch the GPUs).
"""
import argparse, json, os, sys
import torch
from safetensors import safe_open
from safetensors.torch import save_file

torch.set_grad_enabled(False)


class Repo:
    def __init__(self, d):
        self.d = d
        self.map = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
        self.files = {}

    def get(self, name, dtype=torch.float32):
        f = self.map[name]
        if f not in self.files:
            self.files[f] = safe_open(os.path.join(self.d, f), framework="pt", device="cpu")
        return self.files[f].get_tensor(name).to(dtype)


def rms(x, w, eps):
    x = x.float()
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * (w.float() if w is not None else 1.0)


# ---- mHC (vllm/model_executor/kernels/mhc/torch.py, in FP32 throughout) ----------------------------------------------------------------------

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


# ---- attention pieces ------------------------------------------------------------------------------------------------------------------------

class Mla:
    """NoPE latent attention of one layer: q (q_a -> norm -> q_b), absorbed through kv_b_proj's nope half, values through its v half."""

    def __init__(self, cfg, kv_b):
        self.H = cfg["num_attention_heads"]
        self.P = cfg["qk_nope_head_dim"]
        self.V = cfg["v_head_dim"]
        self.L = cfg["kv_lora_rank"]
        w = kv_b.view(self.H, self.P + self.V, self.L)
        self.w_uk = w[:, :self.P, :]                  # [H, P, L]
        self.w_uv = w[:, self.P:, :].transpose(1, 2)  # [H, L, V]
        self.scale = self.P ** -0.5

    def q_lat(self, q):   # [B, H*P] -> [B, H, L]
        return torch.einsum("bhp,hpl->bhl", q.view(-1, self.H, self.P), self.w_uk)

    def attend(self, q, keys, allowed=None, bias=None, sink=None):
        """q [B, H*P]; keys [B, K, L] (per-row key rows) or [K, L]; allowed [B, K] bool; bias [H, K] or [B, H, K]; sink [H] adds a null key."""
        ql = self.q_lat(q)
        if keys.dim() == 2:
            logits = torch.einsum("bhl,kl->bhk", ql, keys) * self.scale
        else:
            logits = torch.einsum("bhl,bkl->bhk", ql, keys) * self.scale
        if bias is not None:
            logits = logits + (bias.unsqueeze(0) if bias.dim() == 2 else bias)
        if allowed is not None:
            logits = logits.masked_fill(~allowed.unsqueeze(1), float("-inf"))
        total = torch.logsumexp(logits, dim=-1, keepdim=True)
        if sink is not None:
            total = torch.logaddexp(total, sink.view(1, -1, 1))
        p = torch.exp(logits - total)
        read = torch.einsum("bhk,kl->bhl", p, keys) if keys.dim() == 2 else torch.einsum("bhk,bkl->bhl", p, keys)
        return read

    def values(self, read):   # [B, H, L] -> [B, H*V]
        return torch.einsum("bhl,hlv->bhv", read, self.w_uv).reshape(read.shape[0], -1)


def swiglu(gate, up, limit):
    if limit is not None:
        gate = gate.clamp(max=limit)
        up = up.clamp(min=-limit, max=limit)
    return torch.nn.functional.silu(gate) * up


# ---- the drafter -----------------------------------------------------------------------------------------------------------------------------

class Drafter:
    def __init__(self, repo, cfg):
        self.r, self.cfg = repo, cfg
        self.dc = cfg["dflash_config"]
        self.nl = cfg["num_hidden_layers"]
        self.eps = cfg["rms_norm_eps"]
        self.limit = cfg.get("swiglu_limit")
        self.L = {}
        for i in range(self.nl):
            p = f"model.layers.{i}."
            g = lambda n, dt=torch.float32: repo.get(p + n, dt)
            self.L[i] = dict(
                hc={k: g(f"hc_{k}") for k in ("attn_fn", "attn_base", "attn_scale", "ffn_fn", "ffn_base", "ffn_scale")},
                in_ln=g("input_layernorm.weight"), post_ln=g("post_attention_layernorm.weight"),
                q_a=g("self_attn.q_a_proj.weight"), q_a_ln=g("self_attn.q_a_layernorm.weight"), q_b=g("self_attn.q_b_proj.weight"),
                kv_a=g("self_attn.kv_a_proj_with_mqa.weight"), kv_a_ln=g("self_attn.kv_a_layernorm.weight"),
                mla=Mla(cfg, g("self_attn.kv_b_proj.weight")), o=g("self_attn.o_proj.weight"),
                gate=g("mlp.gate.weight"), bias=g("mlp.gate.e_score_correction_bias"),
                sh=[g(f"mlp.shared_experts.{n}_proj.weight") for n in ("gate", "up", "down")])
        a = "model.hidden_correction.attention."
        g = lambda n: repo.get(n)
        self.fus = dict(eh=g("model.mtp_fusion.eh_proj.weight"), en=g("model.mtp_fusion.enorm.weight"), hn=g("model.mtp_fusion.hnorm.weight"),
                        gate=g("model.mtp_fusion.gate"))
        self.final_norm = g("model.final_norm.weight")
        self.hc = dict(hn=g("model.hidden_correction.hidden_norm.weight"), en=g("model.hidden_correction.embed_norm.weight"),
                       gate=g("model.hidden_correction.gate_proj.weight"), up=g("model.hidden_correction.up_proj.weight"),
                       down=g("model.hidden_correction.down_proj.weight"))
        self.ac = dict(q_in=g(a + "q_in.weight"), q_a_ln=g(a + "q_a_layernorm.weight"), q_b=g(a + "q_b_proj.weight"),
                       kv_in=g(a + "kv_in.weight"), kv_a_ln=g(a + "kv_a_layernorm.weight"), o=g(a + "o_proj.weight"),
                       sink=g(a + "block_sink"), rel=g(a + "block_rel_bias"), gate=g(a + "block_gate.weight"), gate_b=g(a + "block_gate_bias"),
                       mla=Mla(cfg, g(a + "kv_b_proj.weight")))

    # the MoE of draft layer i on rows x [B, D]: sigmoid scores, top-k of score + bias, normalized weights times the routed scale, the shared expert
    def moe(self, i, x):
        w = self.L[i]
        scores = torch.sigmoid(x @ w["gate"].t())
        k = self.cfg["num_experts_per_tok"]
        ids = torch.topk(scores + w["bias"], k, dim=-1).indices
        wt = scores.gather(1, ids)
        if self.cfg["norm_topk_prob"]:
            wt = wt / wt.sum(-1, keepdim=True)
        wt = wt * self.cfg["routed_scaling_factor"]
        out = torch.zeros_like(x)
        cache = {}
        for b in range(x.shape[0]):
            for j in range(k):
                e = int(ids[b, j])
                if e not in cache:
                    p = f"model.layers.{i}.mlp.experts.{e}."
                    cache[e] = [self.r.get(p + n + "_proj.weight") for n in ("gate", "up", "down")]
                g, u, d = cache[e]
                out[b] += wt[b, j] * (swiglu(x[b] @ g.t(), x[b] @ u.t(), self.limit) @ d.t())
        sg, su, sd = w["sh"]
        lim = self.limit if self.cfg.get("shared_expert_swiglu_clamp", True) else None
        out = out + swiglu(x @ sg.t(), x @ su.t(), lim) @ sd.t()
        return out, ids

    def backbone(self, emb, tgt_lat, hist, block_pos0, trace):
        """emb [B, D] (row 0 fused). tgt_lat[i] [N, L] latent rows of paired layer i; hist [Hn] its selected positions (same for every layer)."""
        B = emb.shape[0]
        res = emb.unsqueeze(1).expand(-1, self.cfg["hc_mult"], -1).contiguous()
        pre = None
        h = self.cfg
        args = (h["hc_eps"], h["hc_eps"], 2.0, h["hc_sinkhorn_iters"])
        for i in range(self.nl):
            w = self.L[i]
            hc = w["hc"]
            # attention sublayer: its input is the previous sublayer's pre-mix collapse of the streams (the first reads stream 0)
            post, comb, inp, pre_a = mhc_pre_delayed(res, hc["attn_fn"], hc["attn_scale"], hc["attn_base"], self.eps, *args, pre)
            x = rms(inp, w["in_ln"], self.eps)
            q = rms(x @ w["q_a"].t(), w["q_a_ln"], self.eps) @ w["q_b"].t()
            lat = rms((x @ w["kv_a"].t())[:, :h["kv_lora_rank"]], w["kv_a_ln"], self.eps)   # the block rows' own latents
            keys = torch.cat([tgt_lat[i][hist], lat], 0)                                   # [Hn + B, L]
            Hn = hist.numel()
            allowed = torch.zeros(B, Hn + B, dtype=torch.bool)
            allowed[:, :Hn] = True
            allowed[:, Hn:] = torch.tril(torch.ones(B, B, dtype=torch.bool))                 # causal in the block
            read = w["mla"].attend(q, keys, allowed)
            attn = w["mla"].values(read) @ w["o"].t()
            res = mhc_post(attn, res, post, comb)
            trace[f"l{i}.attn"] = attn.clone()
            # ffn sublayer
            post2, comb2, inp2, pre_f = mhc_pre_delayed(res, hc["ffn_fn"], hc["ffn_scale"], hc["ffn_base"], self.eps, *args, pre_a)
            y = rms(inp2, w["post_ln"], self.eps)
            ffn, ids = self.moe(i, y)
            res = mhc_post(ffn, res, post2, comb2)
            pre = pre_f
            trace[f"l{i}.ffn"] = ffn.clone()
            trace[f"l{i}.route"] = ids.to(torch.int32)
        coll = (pre.unsqueeze(-1) * res).sum(dim=1)
        return rms(coll, self.final_norm, self.eps)

    def draft(self, anchor_tok, tgt_hidden, E, tgt_lat, hist, head, trace):
        B = self.dc["block_size"]
        a_emb = E[anchor_tok].float()
        f = self.fus
        fused = a_emb + f["gate"] * (torch.cat([rms(a_emb, f["en"], self.eps), rms(tgt_hidden, f["hn"], self.eps)], -1) @ f["eh"].t())
        emb = E[torch.full((B,), self.dc["mask_token_id"])].float()
        emb[0] = fused
        trace["fused"] = fused.clone()
        hid = self.backbone(emb, tgt_lat, hist, 0, trace)
        trace["backbone"] = hid.clone()

        ac, hc = self.ac, self.hc
        mla = ac["mla"]
        H = self.cfg["num_attention_heads"]
        keys = torch.zeros(B, self.cfg["kv_lora_rank"])
        src = self.dc["attentive_source_layer"] if "attentive_source_layer" in self.dc else self.dc["hidden_correction"]["attentive"]["source_layer"] % self.nl
        ctx = tgt_lat[src][hist]
        norm_in = lambda h, e: torch.cat([rms(h, hc["hn"], self.eps), rms(e, hc["en"], self.eps)], -1)
        keys[0] = rms(norm_in(hid[0], a_emb) @ ac["kv_in"].t(), ac["kv_a_ln"], self.eps)
        prev, toks, out_h = a_emb, [], [hid[0]]
        for s in range(1, B):
            inp = norm_in(hid[s], prev).unsqueeze(0)
            delta = (torch.nn.functional.silu(inp @ hc["gate"].t()) * (inp @ hc["up"].t())) @ hc["down"].t()
            keys[s] = rms(inp @ ac["kv_in"].t(), ac["kv_a_ln"], self.eps)[0]
            q = rms(inp @ ac["q_in"].t(), ac["q_a_ln"], self.eps) @ ac["q_b"].t()
            ctx_out = mla.values(mla.attend(q, ctx))                                        # context: read-only, the history selection
            back = s - torch.arange(s + 1)
            bias = ac["rel"][:, back]                                                     # [H, s+1] distance back from the slot
            read = mla.attend(q, keys[: s + 1], bias=bias, sink=ac["sink"])
            gate = torch.tanh(inp @ ac["gate"].t() + ac["gate_b"][:, s].view(1, -1))      # [1, H]
            blk = mla.values(read * gate.unsqueeze(-1))
            attn = (ctx_out + blk) @ ac["o"].t()
            h = hid[s].unsqueeze(0) + delta + attn
            out_h.append(h[0])
            tok = int(torch.argmax(head(h)[0]))
            toks.append(tok)
            prev = E[tok].float()
        trace["block_keys"] = keys.clone()
        trace["corrected"] = torch.stack(out_h)
        return toks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", required=True)
    ap.add_argument("--embed-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ctx", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    if torch.cuda.is_available():
        sys.exit("CUDA is visible: run with CUDA_VISIBLE_DEVICES= (the GPUs belong to other jobs)")
    cfg = json.load(open(os.path.join(a.draft, "config.json")))
    repo = Repo(a.draft)
    d = Drafter(repo, cfg)
    erepo = Repo(a.embed_dir)
    en = next(n for n in erepo.map if n.endswith("embed_tokens.weight"))
    E = erepo.get(en, torch.bfloat16).float()

    g = torch.Generator().manual_seed(a.seed)
    D, Lr = cfg["hidden_size"], cfg["kv_lora_rank"]
    dc = d.dc
    N, K = a.ctx, cfg["index_topk"] + cfg.get("index_kpool", 1) - 1
    anchor = int(torch.randint(1000, 100000, (1,), generator=g))
    tgt_hidden = torch.randn(D, generator=g)
    tgt_lat = {i: rms(torch.randn(N, Lr, generator=g), None, 1e-6) for i in range(d.nl)}   # normalized latent rows, as the cache holds them
    hist = torch.sort(torch.randperm(N, generator=g)[:min(K, N)]).values
    head = lambda h: torch.cat([h @ E[j:j + 20000].t() for j in range(0, E.shape[0], 20000)], -1)

    trace = {}
    toks = d.draft(anchor, tgt_hidden, E, tgt_lat, hist, head, trace)
    print("anchor", anchor, "draft tokens", toks)
    out = {k: v.contiguous() for k, v in trace.items()}
    out.update(anchor=torch.tensor([anchor], dtype=torch.int32), tokens=torch.tensor(toks, dtype=torch.int32), tgt_hidden=tgt_hidden,
               hist=hist.to(torch.int32), **{f"tgt_lat{i}": tgt_lat[i] for i in tgt_lat})
    save_file(out, a.out, metadata={"block_size": str(dc["block_size"]), "seed": str(a.seed), "ctx": str(N)})


if __name__ == "__main__":
    main()
