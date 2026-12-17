"""Compare the last rows of a chunked prefill trace (test_nemochonk trace_layers on a long prompt) with a ref_nano.py --tail golden.
Usage: python compare_tail.py TRACE GOLDEN.npz LAST_CHUNK_ROWS"""
import sys, struct, numpy as np

last_rows = int(sys.argv[3])
recs = {}
with open(sys.argv[1], "rb") as f:
    while True:
        h = f.read(16)
        if len(h) < 16:
            break
        tag, m, cols, f32 = struct.unpack("<4i", h)
        a = np.frombuffer(f.read(m * cols * (4 if f32 else 2)), np.float32 if f32 else np.float16).astype(np.float32).reshape(m, cols)
        if m == last_rows:   # the prefill's last chunk
            recs[tag] = a
g = np.load(sys.argv[2])
tail = g["block_in"].shape[1]


def rel(a, b):
    return np.linalg.norm(a - b, axis=1) / np.linalg.norm(b, axis=1)


for b in range(g["block_in"].shape[0]):
    if 100 + b not in recs:
        continue
    r = rel(recs[100 + b][-tail:], g["block_in"][b])
    if b % 4 == 3 or b == g["block_in"].shape[0] - 1:
        print(f"block {b:2d} in: median {np.median(r):.2e} max {r.max():.2e}")
