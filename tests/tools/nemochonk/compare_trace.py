"""Compare an engine trace (trace_layers records: int32 tag, rows, cols, f32 flag, then the data) with the numpy golden.
  tags 100+b mixer input (block_in[b]), 200+b mixer update (mixer_out[b]), 300+b shared / dense FFN update, 400+b routed update
  (ffn_out[b] = 300+b (+ 400+b)), 900 final normed hidden (h)
Usage: python compare_trace.py TRACE GOLDEN.npz"""
import sys, struct, numpy as np

recs = {}
with open(sys.argv[1], "rb") as f:
    while True:
        h = f.read(16)
        if len(h) < 16:
            break
        tag, m, cols, f32 = struct.unpack("<4i", h)
        n = m * cols
        a = np.frombuffer(f.read(n * (4 if f32 else 2)), np.float32 if f32 else np.float16).astype(np.float32).reshape(m, cols)
        recs.setdefault(tag, []).append(a)
g = np.load(sys.argv[2])


def rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def cos(a, b):
    return float((a * b).sum() / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30))


nb = g["block_in"].shape[0]
fi = 0
worst = 0.0
for b in range(nb):
    row = []
    if 100 + b in recs:
        e = recs[100 + b][0]
        r = rel(e, g["block_in"][b])
        worst = max(worst, r)
        row.append(f"in {r:.2e}")
    if 200 + b in recs:
        row.append(f"mix {rel(recs[200 + b][0], g['mixer_out'][b]):.2e}")
    if 300 + b in recs:
        e = recs[300 + b][0] + (recs[400 + b][0] if 400 + b in recs else 0)
        row.append(f"ffn {rel(e, g['ffn_out'][fi]):.2e}")
        fi += 1
    print(f"block {b:2d} " + "  ".join(row))
if 900 in recs:
    e = recs[900][0]
    w = g["h"][-e.shape[0]:]   # a prefill keeps only its last rows' hidden
    print(f"final h ({e.shape[0]} rows) rel {rel(e, w):.2e} cos {cos(e, w):.6f}")
print(f"worst block-input rel {worst:.2e}")
