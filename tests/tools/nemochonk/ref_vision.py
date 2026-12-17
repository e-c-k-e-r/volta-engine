"""FP32 numpy reference of Mistral 5 Nano's image path (the Pixtral encoder, the 2x2 patch merger and the vision-language adapter), with
mistral_common's own preprocessing (needs mistral_common and opencv in the interpreter).

  python ref_vision.py MODEL_DIR IMAGE GOLDEN_DIR [--prep-only] [--bf16]

GOLDEN_DIR (test_nemochonk_vision reads it): image (a copy of IMAGE), meta.txt (patch rows, patch columns, merged rows, merged columns, hidden),
tokens.i32 (the image's [IMG] / [IMG_BREAK] / [IMG_END] ids), patches.f32 (the processed pixels as patches in merge-block order, each channel,
y, x) and unless --prep-only emb32.f32 (the adapter's rows, one per [IMG] token, row-major over the merged grid)."""
import os, shutil, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ref_nano import Repo  # noqa: E402


BF16 = False   # --bf16: every projection's and norm's output rounded to BF16, as the model runs (the noise floor of a row)


def bf(x):
    if not BF16:
        return x
    u = np.ascontiguousarray(x, np.float32).view(np.uint32)
    u = ((u.astype(np.uint64) + 0x7FFF + ((u >> 16) & 1)) >> 16 << 16).astype(np.uint32)
    return u.view(np.float32)


def rmsnorm(x, w, eps=1e-5):
    return bf(x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w)


def gelu_tanh(x):
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)))


def prepare(model_dir, image_path):
    from PIL import Image
    from mistral_common.tokens.tokenizers.image import ImageConfig, ImageEncoder, SpecialImageIDs
    from mistral_common.protocol.instruct.chunk import ImageChunk
    import json
    p = json.load(open(os.path.join(model_dir, "params.json")))["vision_encoder"]
    enc = ImageEncoder(ImageConfig(image_patch_size=p["patch_size"], max_image_size=p["max_image_size"], spatial_merge_size=p["spatial_merge_size"]),
                       SpecialImageIDs(img=p["image_token_id"], img_break=p["image_break_token_id"], img_end=p["image_end_token_id"]))
    e = enc(ImageChunk(image=Image.open(image_path)))
    return p, np.asarray(e.tokens, np.int32), np.asarray(e.image, np.float32)


def rope_tables(gh, gw, hd, theta):
    freqs = 1.0 / (theta ** (np.arange(0, hd, 2, dtype=np.float64) / hd))   # hd / 2 frequencies
    h = np.arange(gh)[:, None] * freqs[None, 0::2]
    w = np.arange(gw)[:, None] * freqs[None, 1::2]
    ang = np.concatenate([np.repeat(h[:, None, :], gw, 1), np.repeat(w[None, :, :], gh, 0)], -1)   # [gh, gw, hd / 2]
    return np.cos(ang).reshape(gh * gw, -1).astype(np.float32), np.sin(ang).reshape(gh * gw, -1).astype(np.float32)


def rope(x, c, s):   # x [n, heads, hd]: the pairs (2i, 2i + 1) rotated by angle i
    a, b = x[..., 0::2], x[..., 1::2]
    out = np.empty_like(x)
    out[..., 0::2] = a * c[:, None, :] - b * s[:, None, :]
    out[..., 1::2] = a * s[:, None, :] + b * c[:, None, :]
    return out


def main():
    global BF16
    BF16 = "--bf16" in sys.argv
    model_dir, image_path, out_dir = sys.argv[1:4]
    p, tokens, pixels = prepare(model_dir, image_path)
    ps, D, H, ms = p["patch_size"], p["hidden_size"], p["num_attention_heads"], p["spatial_merge_size"]
    hd = D // H
    C, Hpx, Wpx = pixels.shape
    gh, gw = Hpx // ps, Wpx // ps
    os.makedirs(out_dir, exist_ok=True)
    shutil.copyfile(image_path, os.path.join(out_dir, "image" + os.path.splitext(image_path)[1]))
    with open(os.path.join(out_dir, "meta.txt"), "w") as f:
        f.write(f"{gh} {gw} {gh // ms} {gw // ms} 3072\n")
    tokens.astype(np.int32).tofile(os.path.join(out_dir, "tokens.i32"))
    mb = pixels.reshape(C, gh // ms, ms, ps, gw // ms, ms, ps).transpose(1, 4, 2, 5, 0, 3, 6).reshape(gh * gw, C * ps * ps)
    mb.astype(np.float32).tofile(os.path.join(out_dir, "patches.f32"))
    if "--prep-only" in sys.argv:
        return
    repo = Repo(model_dir)
    g = lambda k: repo.get(k, keep=False).astype(np.float32)
    # patches [gh * gw, C * ps * ps] in raster order, each (c, y, x)
    patches = pixels.reshape(C, gh, ps, gw, ps).transpose(1, 3, 0, 2, 4).reshape(gh * gw, C * ps * ps)
    x = patches @ g("vision_encoder.patch_conv.weight").reshape(D, -1).T
    x = rmsnorm(x, g("vision_encoder.ln_pre.weight"))
    c, s = rope_tables(gh, gw, hd, p["rope_theta"])
    n = x.shape[0]
    for l in range(p["num_hidden_layers"]):
        pre = f"vision_encoder.transformer.layers.{l}."
        h = rmsnorm(x, g(pre + "attention_norm.weight"))
        q = bf(rope(bf(h @ g(pre + "attention.wq.weight").T).reshape(n, H, hd), c, s))
        k = bf(rope(bf(h @ g(pre + "attention.wk.weight").T).reshape(n, H, hd), c, s))
        v = bf(h @ g(pre + "attention.wv.weight").T).reshape(n, H, hd)
        att = np.empty_like(q)
        for hh in range(H):
            sc = q[:, hh] @ k[:, hh].T / np.sqrt(hd)
            sc -= sc.max(1, keepdims=True)
            pr = np.exp(sc)
            pr /= pr.sum(1, keepdims=True)
            att[:, hh] = pr @ v[:, hh]
        x = bf(x + bf(bf(att.reshape(n, D)) @ g(pre + "attention.wo.weight").T))
        h = rmsnorm(x, g(pre + "ffn_norm.weight"))
        a = bf(h @ g(pre + "feed_forward.w1.weight").T)
        mlp = bf((a / (1.0 + np.exp(-a))) * bf(h @ g(pre + "feed_forward.w3.weight").T))
        upd = bf(mlp @ g(pre + "feed_forward.w2.weight").T)
        x = bf(x + upd)
        print(f"layer {l}: rms {np.sqrt(np.mean(x * x)):.4f}, max |x| {np.abs(x).max():.1f}, max |mlp| {np.abs(mlp).max():.1f}, max |update| {np.abs(upd).max():.1f}",
              flush=True)
    x = rmsnorm(x, g("pre_mm_projector_norm.weight"))
    # F.unfold( [D, gh, gw], 2, stride 2 ): a merged token's features channel-major, then (row, column) in the 2 x 2 cell
    mh, mw = gh // ms, gw // ms
    cells = x.reshape(mh, ms, mw, ms, D).transpose(0, 2, 4, 1, 3).reshape(mh * mw, D * ms * ms)
    y = cells @ g("patch_merger.merging_layer.weight").T
    y = gelu_tanh(y @ g("vision_language_adapter.w_in.weight").T) @ g("vision_language_adapter.w_out.weight").T
    y.astype(np.float32).tofile(os.path.join(out_dir, "emb32.f32"))
    print(f"{mh} x {mw} merged tokens, embeds rms {np.sqrt(np.mean(y * y)):.4f}")


if __name__ == "__main__":
    main()
