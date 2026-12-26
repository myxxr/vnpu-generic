#!/usr/bin/env python3
"""YOLOv8n object detection on Allwinner A733 NPU (uint8, 1 NBG)."""
import argparse

import cv2
import numpy as np

from _common import COCO_NAMES, ROOT, bench, letterbox, load_engine, nms_xyxy


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=str(ROOT / "models/yolov8n"))
    ap.add_argument("--image", default=str(ROOT / "assets/imgs/bus.jpg"))
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--loops", type=int, default=30)
    ap.add_argument("--save", default="yolo_result.jpg")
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
    y = out[onm][0]
    boxes_c, cls_scores = y[:4].T, y[4:].T
    cid = np.argmax(cls_scores, axis=1)
    cf = cls_scores[np.arange(len(cls_scores)), cid]
    m = cf >= args.conf
    b, c, f = boxes_c[m], cid[m], cf[m]
    xyxy = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], axis=1) / s
    xyxy[:, [0, 2]] = np.clip(xyxy[:, [0, 2]], 0, w0)
    xyxy[:, [1, 3]] = np.clip(xyxy[:, [1, 3]], 0, h0)

    dets = []
    for cl in np.unique(c):
        idx = np.where(c == cl)[0]
        for k in idx[nms_xyxy(xyxy[idx], f[idx], args.iou)]:
            dets.append((int(c[k]), float(f[k]), xyxy[k]))
    dets.sort(key=lambda d: -d[1])

    print(f"YOLOv8n on {args.image} ({w0}x{h0}): latency mean={mean_ms:.2f}ms median={med_ms:.2f}ms, {len(dets)} objects")
    for cl, sc, box in dets:
        name = COCO_NAMES[cl] if cl < len(COCO_NAMES) else str(cl)
        print(f"  {name:15s} {sc:.3f}  box={[round(float(v), 1) for v in box]}")
        p1 = (int(box[0]), int(box[1]))
        p2 = (int(box[2]), int(box[3]))
        cv2.rectangle(im, p1, p2, (0, 220, 0), 2)
        cv2.putText(im, f"{name} {sc:.2f}", (p1[0], max(20, p1[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 0), 2)
    cv2.imwrite(args.save, im)
    print(f"Saved annotated image to {args.save}")


if __name__ == "__main__":
    main()
