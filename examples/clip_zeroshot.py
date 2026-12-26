#!/usr/bin/env python3
"""CLIP ViT-B/32 zero-shot image classification & image-to-image search on A733 NPU.

The image encoder runs on the NPU (int16). Label text embeddings are precomputed offline (CLIP text labels
are static in real deployments); you can pass your own --text-vecs .npz with 'labels' and 'vecs' arrays.
"""
import argparse

import cv2
import numpy as np

from _common import ROOT, bench, load_engine

MEAN_C = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD_C = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def clip_pre(bgr):
    h, w = bgr.shape[:2]
    s = 224 / min(h, w)
    r = cv2.resize(bgr, (int(round(w * s)), int(round(h * s))))
    rh, rw = r.shape[:2]
    crop = r[(rh - 224) // 2:(rh - 224) // 2 + 224, (rw - 224) // 2:(rw - 224) // 2 + 224]
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.transpose((rgb - MEAN_C) / STD_C, (2, 0, 1))[None]


def encode_image(eng, path):
    im = cv2.imread(path)
    if im is None:
        raise FileNotFoundError(path)
    out, mean_ms, med_ms = bench(eng, {"pixel_values": clip_pre(im)}, loops=20)
    v = list(out.values())[0].reshape(-1)
    v = v / (np.linalg.norm(v) + 1e-12)
    return v, mean_ms, med_ms


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=str(ROOT / "models/clip_vision"))
    ap.add_argument("--text-vecs", default=str(ROOT / "assets/clip_text_vecs.npz"))
    ap.add_argument("--images", nargs="+", default=[
        str(ROOT / "assets/imgs/bus.jpg"),
        str(ROOT / "assets/imgs/zidane.jpg"),
        str(ROOT / "assets/imgs/group1.JPEG"),
        str(ROOT / "assets/imgs/group2.JPEG"),
        str(ROOT / "assets/imgs/ocr_synth.jpg"),
        str(ROOT / "assets/imgs/ocr_11.jpg"),
    ])
    ap.add_argument("--query-image", default=None, help="if set, run image-to-image retrieval against --images")
    ap.add_argument("--lib", default=None)
    args = ap.parse_args()

    eng = load_engine(args.model, args.lib)
    onm = eng.manifest["model_output_names"][0]

    if args.query_image:
        qv, qms, _ = encode_image(eng, args.query_image)
        cand_vecs, cand_ms = [], []
        for p in args.images:
            v, ms, _ = encode_image(eng, p)
            cand_vecs.append(v); cand_ms.append(ms)
        sims = np.stack(cand_vecs) @ qv
        order = np.argsort(-sims)
        print(f"Image-to-image search query={args.query_image} (encode {qms:.2f}ms/query image, mean {np.mean(cand_ms):.2f}ms):")
        for i in order:
            print(f"  {sims[i]:.4f}  {args.images[i]}")
        return

    npz = np.load(args.text_vecs)
    labels = [str(x) for x in npz["labels"].tolist()]
    tvecs = np.asarray(npz["vecs"], dtype=np.float32)
    tvecs = tvecs / np.linalg.norm(tvecs, axis=1, keepdims=True)

    print(f"CLIP ViT-B/32 zero-shot with {len(labels)} candidate labels (image encoder on NPU):")
    for p in args.images:
        out, mean_ms, med_ms = bench(eng, {"pixel_values": clip_pre(cv2.imread(p))}, loops=20)
        v = out[onm].reshape(-1)
        v = v / (np.linalg.norm(v) + 1e-12)
        sims = tvecs @ v
        top = np.argsort(-sims)[:3]
        top_str = ", ".join(f"'{labels[i]}'({sims[i]:.3f})" for i in top)
        print(f"  {p} [mean {mean_ms:.2f}ms / med {med_ms:.2f}ms] -> {top_str}")


if __name__ == "__main__":
    main()
