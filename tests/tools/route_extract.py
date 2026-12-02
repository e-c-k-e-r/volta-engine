#!/usr/bin/env python3
"""Copies the records of a route dump (route_dump: {layer, rows, first position, K}, expert ids int32 [rows][K], router input rows FP16 [rows][hidden],
and <dump>.w with the routing weights FP32 [rows][K] in the same record order) that have a given K and at most --max-rows rows, up to --cap rows a layer.
A GLM DFly2 capture writes the drafter's records (K = 3, six rows) among the target's prefill chunks (K = 8, 512 rows); the quantizer wants the drafter's
alone.

  route_extract.py --src DUMP --out DUMP2 --hidden 4096 --k 3 [--max-rows 16] [--cap 60000]
"""
import argparse, os, struct


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hidden", type=int, required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--max-rows", type=int, default=16)
    ap.add_argument("--stride", type=int, default=1, help="keep every N-th record of a layer (the whole run, not its first part)")
    ap.add_argument("--cap", type=int, default=0, help="rows a layer (0: all)")
    a = ap.parse_args()
    f, w = open(a.src, "rb"), open(a.src + ".w", "rb")
    fo, wo = open(a.out, "wb"), open(a.out + ".w", "wb")
    rows_by_layer, nrec, kept, seen = {}, {}, 0, 0
    while True:
        h = f.read(16)
        if len(h) < 16:
            break
        layer, m, pos, k = struct.unpack("4i", h)
        body = f.read(m * k * 4 + m * a.hidden * 2)
        wb = w.read(m * k * 4)
        seen += 1
        if k != a.k or m > a.max_rows:
            continue
        nrec[layer] = nrec.get(layer, 0) + 1
        if (nrec[layer] - 1) % a.stride or ( a.cap and rows_by_layer.get(layer, 0) >= a.cap ):
            continue
        rows_by_layer[layer] = rows_by_layer.get(layer, 0) + m
        fo.write(h + body)
        wo.write(wb)
        kept += 1
    print(f"{seen} records, kept {kept}, rows by layer {rows_by_layer}")


if __name__ == "__main__":
    main()
