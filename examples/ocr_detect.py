#!/usr/bin/env python3
"""PP-OCRv4 mobile text-region detection on Allwinner A733 NPU (uint8, 1 NBG, 480x480).

This demo runs the DBNet text-line detector on NPU and draws bounding quadrilaterals.
(The SVTR recognition head is not included here; see README for why.)
"""
import argparse

import cv2
import numpy as np

from _common import ROOT, bench, load_engine


def det_pre(bgr, size=480):
    h, w = bgr.shape[:2]
    s = size / float(max(h, w))
    nh, nw = int(round(h * s)), int(round(w * s))
    r = cv2.resize(bgr, (nw, nh))
    canvas = np.full((size, size, 3), 127, dtype=np.uint8)
    canvas[:nh, :nw] = r
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = (rgb - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array([0.229, 0.224, 0.225], dtype=np.float32)
    return np.transpose(x, (2, 0, 1))[None], s


def get_text_quads(prob, thresh=0.3, box_thresh=0.5, unclip=1.35):
    bw = (prob > thresh).astype(np.uint8)
    contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    quads = []
    for c in contours:
        if cv2.contourArea(c) < 20:
            continue
        box = cv2.boxPoints(cv2.minAreaRect(c))
        xs = np.clip(box[:, 0].astype(int), 0, prob.shape[1] - 1)
        ys = np.clip(box[:, 1].astype(int), 0, prob.shape[0] - 1)
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        if x1 - x0 < 4 or y1 - y0 < 4:
            continue
        if float(prob[y0:y1, x0:x1].mean()) < box_thresh:
            continue
        c0 = box.mean(axis=0)
        b2 = (c0 + (box - c0) * unclip).astype(np.float32)
        sxy = b2.sum(axis=1)
        sxy_d = b2[:, 0] - b2[:, 1]
        ordered = np.array([b2[np.argmin(sxy)], b2[np.argmax(sxy_d)], b2[np.argmax(sxy)], b2[np.argmin(sxy_d)]], dtype=np.float32)
        quads.append(ordered)
    return sorted(quads, key=lambda b: (round(float(b[:, 1].mean()) / 20.0), float(b[:, 0].min())))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=str(ROOT / "models/ocr_det"))
    ap.add_argument("--image", default=str(ROOT / "assets/imgs/ocr_11.jpg"))
    ap.add_argument("--loops", type=int, default=20)
    ap.add_argument("--save", default="ocr_det_result.jpg")
    ap.add_argument("--lib", default=None)
    args = ap.parse_args()

    eng = load_engine(args.model, args.lib)
    im = cv2.imread(args.image)
    if im is None:
        raise FileNotFoundError(args.image)
    h0, w0 = im.shape[:2]
    x, s = det_pre(im, 480)
    onm = eng.manifest["model_output_names"][0]
    out, mean_ms, med_ms = bench(eng, {"x": x}, args.loops)
    prob = out[onm].reshape(480, 480)
    quads = get_text_quads(prob)

    print(f"PP-OCRv4 text detection on {args.image} ({w0}x{h0}): mean={mean_ms:.2f}ms median={med_ms:.2f}ms, {len(quads)} text regions")
    for i, q in enumerate(quads):
        orig = (q / s).astype(int)
        cv2.polylines(im, [orig.reshape(-1, 1, 2)], True, (0, 0, 255), 2)
        print(f"  region {i:02d}: center=({int(orig[:,0].mean())},{int(orig[:,1].mean())})")

    cv2.imwrite(args.save, im)
    print(f"Saved text-detection overlay to {args.save}")


if __name__ == "__main__":
    main()
