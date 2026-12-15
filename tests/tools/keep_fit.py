"""Per-request expert prediction (KEEP, arXiv 2611.36547) fitted and checked offline on route_rows dumps.

A run of test_ppl --prompts DIR with route_rows=<file> (scoring, packed scoring or the packed calibration replay) writes every routed block's rows
with their slots and positions (<file>), markers naming the session each slot holds, and the sessions' assistant-turn spans (<file>.sessions). Every assistant turn of a session is one sample: its prompt is every row before the turn (prefilled, all experts), its
decode rows are the turn's tokens but the last (each row's input is a token the model generated). Per MoE layer:
  r = the prompt rows' expert counts / (K * prompt rows)                       (the prefill's activation rate, the predictor's input)
  s = the decode rows' routing weights summed per expert, normalised to 1        (the decode importance the kept set should cover)
  T = argmin sum ||sqrt(s) - r T||^2 + lam ||T||^2                               (one E x E ridge regression a layer, on the train sessions)
The kept set of a sample is the top N = E (1 - sparsity) experts of r T. On the held-out sessions (every 10th, test_ppl's --select hold)
this prints the share of the decode rows' routing weight (mass) and of their (row, k) picks inside the kept set, for KEEP and for three
other choices: the prompt's own top N (prefill frequency), one static top N a layer (the train decode weight), and the oracle (the
turn's own top N, an upper bound). Union: the experts that two held-out requests' kept sets need together, as a share of E.

  keep_fit.py --experts E --dumps a.bin b.bin ... [--hold-dumps c.bin ...] [--sparsity 0.5,0.65,0.75] [--out predictors.bin]   (--out: the engine's option keep file)
"""
import argparse, os, sys
import numpy as np


def read_sessions(path):
    out = {}
    for line in open(path + '.sessions'):
        v = [int(x) for x in line.split()]
        out[v[0]] = (v[1], [(v[i], v[i + 1]) for i in range(2, len(v), 2)])
    return out


def read_routes(path, meta):
    """Per session of the dump: ids [L, P, K] int16 (-1 where no row was recorded) and weights [L, P, K] float32. Records {layer, rows, K, -2}
    carry each row's slot and position; markers {-1, slot, session, 0} name the session a slot holds from then on."""
    raw = np.fromfile(path, dtype=np.uint8)
    recs, off, L, K = [], 0, 0, 0
    while off < raw.size:
        h = np.frombuffer(raw[off:off + 16].tobytes(), dtype=np.int32)
        off += 16
        if h[0] == -1:
            recs.append(('m', int(h[1]), int(h[2])))
            continue
        assert h[3] == -2, f'{path}: not a route_rows record at byte {off - 16}'
        layer, m, k = int(h[0]), int(h[1]), int(h[2])
        slot = np.frombuffer(raw[off:off + 2 * m].tobytes(), dtype=np.int16); off += 2 * m
        pos = np.frombuffer(raw[off:off + 4 * m].tobytes(), dtype=np.int32); off += 4 * m
        ids = np.frombuffer(raw[off:off + 2 * m * k].tobytes(), dtype=np.int16).reshape(m, k); off += 2 * m * k
        w = np.frombuffer(raw[off:off + 2 * m * k].tobytes(), dtype=np.float16).reshape(m, k); off += 2 * m * k
        recs.append(('r', layer, slot, pos, ids, w))
        L, K = max(L, layer + 1), k
    cur, out = {}, {}
    for r in recs:
        if r[0] == 'm':
            cur[r[1]] = r[2]
            continue
        _, layer, slot, pos, ids, w = r
        for sl in np.unique(slot):
            si = cur.get(int(sl))
            if si is None or si not in meta:
                continue
            sel = slot == sl
            if si not in out:
                n = meta[si][0]
                out[si] = (np.full((L, n, K), -1, np.int16), np.zeros((L, n, K), np.float32))
            I, W = out[si]
            p = pos[sel]
            ok = p < I.shape[1]
            I[layer, p[ok]] = ids[sel][ok]
            W[layer, p[ok]] = w[sel][ok]
    return out, L, K


def samples(dumps, E, hold_dumps=()):
    """(hold, prompt rows, r [L, E], s [L, E], decode picks [L, D, K] or None, kind) per assistant turn. Without hold_dumps every 10th session of
    each dump is held out (test_ppl --select hold's rule); with them, the dumps train and hold_dumps hold out."""
    out = []
    for path, forced in [(p, None) for p in dumps] + [(p, True) for p in hold_dumps]:
        meta = read_sessions(path)
        routes, L, K = read_routes(path, meta)
        for si, (I, W) in sorted(routes.items()):
            hold = (si % 10 == 0) if forced is None and not hold_dumps else bool(forced)
            for a, e in meta[si][1]:
                d0, d1 = a, min(e - 1, I.shape[1])
                if a < 1 or d1 - d0 < 4 or (I[:, d0:d1] >= 0).sum() < 4:
                    continue
                r = np.zeros((L, E), np.float32)
                s = np.zeros((L, E), np.float32)
                for l in range(L):   # (layers without routes, a model's dense layers: all zero)
                    ip = I[l, :a].ravel().astype(np.int64)
                    idd, wd = I[l, d0:d1].ravel().astype(np.int64), W[l, d0:d1].ravel()
                    c = np.bincount(ip[ip >= 0], minlength=E)[:E].astype(np.float32)
                    r[l] = c / max(c.sum(), 1.0)   # the prompt rows' activation rate (counts over all routes)
                    s[l] = np.bincount(idd[idd >= 0], weights=wd[idd >= 0], minlength=E)[:E]
                    s[l] /= max(s[l].sum(), 1e-12)
                out.append((hold, a, r, s, I[:, d0:d1].astype(np.int64) if hold else None, os.path.basename(path).split('.')[0]))
    return out, L, K


def topn(scores, n):
    return np.argpartition(-scores, n - 1, axis=-1)[..., :n]


def coverage(kept, s, picks, E):
    """Mass and pick shares inside kept ([L, N]) of one sample, averaged over the layers that route."""
    routed = s.sum(1) > 0
    mask = np.zeros((kept.shape[0], E), bool)
    np.put_along_axis(mask, kept, True, axis=1)
    mass = (s * mask).sum(1)[routed].mean()
    p = picks.reshape(picks.shape[0], -1)
    inside = np.take_along_axis(mask, np.maximum(p, 0), axis=1)[routed]
    return mass, inside.mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dumps', nargs='+', required=True)
    ap.add_argument('--hold-dumps', nargs='*', default=[], help='dumps whose sessions are all held out (then --dumps only train)')
    ap.add_argument('--experts', type=int, required=True, help='routed experts a layer (Qwen4-35B-A3B 256)')
    ap.add_argument('--sparsity', default='0.5,0.65,0.75')
    ap.add_argument('--lam', default='1e-3,1e-2,1e-1,1,10')
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    E = a.experts
    data, L, K = samples(a.dumps, E, a.hold_dumps)
    tr = [d for d in data if not d[0]]
    ho = [d for d in data if d[0]]
    print(f'{len(data)} turns ({len(tr)} train, {len(ho)} held out), {L} layers, {E} experts, top {K}')
    R = np.stack([d[2] for d in tr], 1)      # [L, n, E]
    S = np.sqrt(np.stack([d[3] for d in tr], 1))
    # lambda by a split of the train turns (every 5th as validation), relative to the mean diagonal of R^T R
    def fit(Rl, Sl, lam):
        G = Rl.T @ Rl
        return np.linalg.solve(G + lam * np.trace(G) / E * np.eye(E), Rl.T @ Sl)
    n = R.shape[1]
    va = np.arange(n) % 5 == 0
    LR = [l for l in range(L) if R[l].sum() > 0]   # the layers that route (not a model's dense layers)
    sp = [float(x) for x in a.sparsity.split(',')]
    N0 = int(round(E * (1 - sp[0])))
    best = None
    for lam in [float(x) for x in a.lam.split(',')]:
        m = 0.0
        for l in LR:
            T = fit(R[l, ~va], S[l, ~va], lam)
            pred = R[l, va] @ T
            kept = topn(pred, N0)
            sv = np.stack([tr[i][3][l] for i in np.nonzero(va)[0]])
            m += np.take_along_axis(sv, kept, 1).sum(1).mean() / len(LR)
        print(f'  lambda {lam:g}: validation mass at sparsity {sp[0]} {m:.4f}')
        if best is None or m > best[1]:
            best = (lam, m)
    lam = best[0]
    T = np.stack([fit(R[l], S[l], lam) if l in LR else np.zeros((E, E)) for l in range(L)])   # [L, E, E] (dense layers: zero)
    static = np.stack([np.stack([d[3][l] for d in tr]).mean(0) for l in range(L)])
    if a.out:
        # the engine's predictor file (option keep): int32 magic 'KEEP', version 1, layers, experts, then float32 [layers][experts][experts]
        with open(a.out, 'wb') as f:
            np.array([0x5045454b, 1, L, E], np.int32).tofile(f)
            T.astype(np.float32).tofile(f)
        print(f'wrote {a.out} (lambda {lam:g})')
    rng = np.random.default_rng(0)
    for spars in sp:
        N = int(round(E * (1 - spars)))
        res = {k: [0.0, 0.0, 0.0] for k in ('KEEP', 'prefill top-N', 'static top-N', 'oracle')}
        by_len = {}
        by_kind = {}
        for hold, plen, r, s, picks, kind in ho:
            wgt = picks.shape[1]
            kk = {'KEEP': topn(np.einsum('le,lef->lf', r, T), N), 'prefill top-N': topn(r + 1e-9 * static, N),
                  'static top-N': topn(static, N), 'oracle': topn(s, N)}
            for k, kept in kk.items():
                mass, pk = coverage(kept, s, picks, E)
                res[k][0] += mass * wgt
                res[k][1] += pk * wgt
                res[k][2] += wgt
                if k in ('KEEP', 'static top-N'):
                    t = by_kind.setdefault(kind, {}).setdefault(k, [0.0, 0.0])
                    t[0] += mass * wgt; t[1] += wgt
                if k == 'KEEP':
                    b = '<512' if plen < 512 else '512-4K' if plen < 4096 else '>=4K'
                    t = by_len.setdefault(b, [0.0, 0.0, 0])
                    t[0] += mass * wgt; t[1] += wgt; t[2] += 1
        print(f'sparsity {spars:.2f} (keep {N} of {E}), held-out decode rows weighted:')
        for k, (m_, p_, w_) in res.items():
            print(f'  {k:14s} mass {m_ / w_:.4f}  picks {p_ / w_:.4f}')
        print('  KEEP mass by prompt length: ' + ', '.join(f'{b} {t[0] / t[1]:.4f} ({t[2]} turns)' for b, t in sorted(by_len.items())))
        print('  mass by kind (KEEP / static): ' + ', '.join(f'{kd} {v["KEEP"][0] / v["KEEP"][1]:.3f}/{v["static top-N"][0] / v["static top-N"][1]:.3f}' for kd, v in sorted(by_kind.items())))
        keeps = [topn(np.einsum('le,lef->lf', d[2], T), N) for d in ho]
        u = []
        for _ in range(min(400, len(ho) * (len(ho) - 1) // 2)):
            i, j = rng.choice(len(ho), 2, replace=False)
            mi = np.zeros((L, E), bool); np.put_along_axis(mi, keeps[i], True, 1)
            np.put_along_axis(mi, keeps[j], True, 1)
            u.append(mi[LR].sum(1).mean() / E)
        print(f'  union of two held-out requests\' kept sets: {np.mean(u):.3f} of the experts (min {np.min(u):.3f}, max {np.max(u):.3f})')


if __name__ == '__main__':
    main()
