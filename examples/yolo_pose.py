#!/usr/bin/env python3
"""YOLOv8n-pose 17-keypoint human pose estimation on Allwinner A733 NPU (uint8, 1 NBG)."""
import argparse

import cv2
import numpy as np

from _common import ROOT, bench, letterbox, load_engine, nms_xyxy

KP_NAMES = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder",
            "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip",
            "left_knee", "right_knee", "left_ankle", "right_ankle"]
SKELETON = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
            (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=str(ROOT / "models/pose"))
    ap.add_argument("--image", default=str(ROOT / "assets/imgs/zidane.jpg"))
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--loops", type=int, default=30)
    ap.add_argument("--save", default="pose_result.jpg")
    ap.add_argument("--lib", default=None)
    args = ap.parse_args()

    eng = load_engine(args.model, args.lib)
    im = cv2.imread(args.image)
    if im is None:
        raise FileNotFoundError(args.image)
    h0, w0 = im.shape[:2]
    canvas, s = letterbox(im, 640)
    x = np.transpose(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0, (2, 0, 1))[None]

    onm = eng.manifest["model_output_names"][0]
    out, mean_ms, med_ms = bench(eng, {"images": x}, args.loops)
    yp = out[onm][0]
    bp, cp, kp = yp[:4].T, yp[4], yp[5:]
    m = cp >= args.conf
    persons = []
    if m.any():
        kb = np.stack([bp[m, 0] - bp[m, 2] / 2, bp[m, 1] - bp[m, 3] / 2, bp[m, 0] + bp[m, 2] / 2, bp[m, 1] + bp[m, 3] / 2], axis=1) / s
        orig = np.where(m)[0]
        for k in nms_xyxy(kb, cp[m], 0.45):
            col = orig[k]
            kpts = kp[:, col].reshape(17, 3).copy()
            kpts[:, 0] /= s
            kpts[:, 1] /= s
            persons.append((float(cp[col]), kpts, kb[k]))
    persons.sort(key=lambda p: -p[0])

    print(f"YOLOv8n-pose on {args.image}: latency mean={mean_ms:.2f}ms median={med_ms:.2f}ms, {len(persons)} persons")
    for pi, (sc, kpts, box) in enumerate(persons[:5]):
        print(f"  person {pi}: score={sc:.3f}, 17 keypoints decoded, box={[round(float(v),1) for v in box]}")
        p1, p2 = (int(box[0]), int(box[1])), (int(box[2]), int(box[3]))
        cv2.rectangle(im, p1, p2, (220, 200, 0), 1)
        # Note: kps confidence shares the coarse uint8 scale of keypoint xy coordinates, so draw skeleton directly
        for a, b in SKELETON:
            cv2.line(im, (int(kpts[a, 0]), int(kpts[a, 1])), (int(kpts[b, 0]), int(kpts[b, 1])), (0, 200, 255), 2)
        for xk, yk, ck in kpts:
            cv2.circle(im, (int(xk), int(yk)), 3, (0, 0, 255), -1)
    cv2.imwrite(args.save, im)
    print(f"Saved pose visualization to {args.save}")


if __name__ == "__main__":
    main()
