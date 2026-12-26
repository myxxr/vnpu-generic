#!/usr/bin/env python3
"""SCRFD-2.5G + MobileFaceNet 1:N face recognition gate on Allwinner A733 NPU.

Note: InsightFace pretrained weights (buffalo_s family) are licensed for non-commercial research use only.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from _common import bench, load_engine, nms_xyxy

REF_ALIGN = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                      [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float64)


def scrfd_pre(img):
    h, w = img.shape[:2]
    nh, nw = (640, int(640 * w / h)) if h / w > 1.0 else (int(640 * h / w), 640)
    r = cv2.resize(img, (nw, nh))
    c = np.zeros((640, 640, 3), dtype=np.uint8)
    c[:nh, :nw] = r
    blob = (cv2.cvtColor(c, cv2.COLOR_BGR2RGB).astype(np.float32) - 127.5) / 128.0
    return np.transpose(blob, (2, 0, 1))[None], float(nh) / h


def scrfd_detect(fd_eng, out_dict, th=0.35):
    om = {n: np.asarray(out_dict[n]) for n in fd_eng.manifest["model_output_names"]}
    scores_all = sorted([v.reshape(-1) for v in om.values() if v.shape[-1] == 1], key=lambda a: -a.size)
    bboxes_all = sorted([v.reshape(-1, 4) for v in om.values() if v.shape[-1] == 4], key=lambda a: -a.shape[0])
    kps_all = sorted([v.reshape(-1, 10) for v in om.values() if v.shape[-1] == 10], key=lambda a: -a.shape[0])
    sl, bl, kl = [], [], []
    for idx, st in enumerate([8, 16, 32]):
        sc, bb, kp = scores_all[idx], bboxes_all[idx], kps_all[idx]
        h = w = 640 // st
        centers = np.stack(np.mgrid[:h, :w][::-1], axis=-1).astype(np.float32).reshape(-1, 2)
        centers = np.stack([centers] * 2, axis=1).reshape(-1, 2) * st
        pos = np.where(sc >= th)[0]
        cp = centers[pos]
        if len(pos):
            sl.append(sc[pos])
            bl.append(np.stack([cp[:, 0] - bb[pos, 0] * st, cp[:, 1] - bb[pos, 1] * st,
                                cp[:, 0] + bb[pos, 2] * st, cp[:, 1] + bb[pos, 3] * st], axis=-1))
            kl.append(np.stack([cp[:, i % 2] + kp[pos, i] * st for i in range(10)], axis=-1))
    if not sl:
        return np.zeros((0, 5)), np.zeros((0, 5, 2))
    sc = np.concatenate(sl); bb = np.concatenate(bl); kp = np.concatenate(kl)
    keep = nms_xyxy(bb, sc, 0.4)
    return np.hstack([bb[keep], sc[keep, None]]), kp[keep]


def align_face(bgr, lmk):
    src = np.asarray(lmk, np.float64).reshape(5, 2)
    A = np.zeros((10, 4))
    bv = np.zeros(10)
    A[0::2, 0] = src[:, 0]; A[0::2, 1] = -src[:, 1]; A[0::2, 2] = 1.0
    A[1::2, 0] = src[:, 1]; A[1::2, 1] = src[:, 0]; A[1::2, 3] = 1.0
    bv[0::2] = REF_ALIGN[:, 0]; bv[1::2] = REF_ALIGN[:, 1]
    a, b, tx, ty = np.linalg.lstsq(A, bv, rcond=None)[0]
    M = np.array([[a, -b, tx], [b, a, ty]], dtype=np.float32)
    return cv2.warpAffine(bgr, M, (112, 112), borderValue=0.0)


def extract_vec(fr_eng, aligned_bgr):
    rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    x = np.transpose((rgb - 127.5) / 127.5, (2, 0, 1))[None]
    v = list(fr_eng.run({"input.1": x}).values())[0].reshape(-1)
    return v / (np.linalg.norm(v) + 1e-12)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--det", default=None)
    ap.add_argument("--rec", default=None)
    ap.add_argument("--gallery", default=None)
    ap.add_argument("--image", action="append", help="image(s) to recognize; defaults to group1.JPEG and group2.JPEG")
    ap.add_argument("--save", default=None)
    ap.add_argument("--lib", default=None)
    args = ap.parse_args()

    ROOT = Path(__file__).resolve().parent.parent
    det_dir = args.det if args.det else str(ROOT / "models/face_det")
    rec_dir = args.rec or str(ROOT / "models/face_rec")
    gal_dir = Path(args.gallery or (ROOT / "assets/faces"))
    images = args.image or [str(ROOT / "assets/imgs/group1.JPEG"), str(ROOT / "assets/imgs/group2.JPEG")]

    fd_eng = load_engine(det_dir, args.lib)
    fr_eng = load_engine(rec_dir, args.lib)

    gallery_names, gallery_vecs = [], []
    for p in sorted(gal_dir.glob("*")):
        if p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        im = cv2.imread(str(p))
        if im is None:
            continue
        f, scale = scrfd_pre(im)
        det, kps = scrfd_detect(fd_eng, fd_eng.run({"input.1": f}), th=0.2)
        if len(det) == 0:
            print(f"[warn] no face found in {p}, skipping")
            continue
        areas = (det[:, 2] - det[:, 0]) * (det[:, 3] - det[:, 1])
        i = int(np.argmax(areas))
        gallery_vecs.append(extract_vec(fr_eng, align_face(im, kps[i] / scale)))
        gallery_names.append(p.stem)
    if not gallery_names:
        raise RuntimeError(f"No gallery faces loaded from {gal_dir}")
    gmat = np.array(gallery_vecs)
    print(f"Enrolled {len(gallery_names)} people: {gallery_names}")

    for fn in images:
        im = cv2.imread(fn)
        if im is None:
            print(f"[warn] cannot read {fn}")
            continue
        f, scale = scrfd_pre(im)
        out, det_ms, _ = bench(fd_eng, {"input.1": f}, loops=20)
        det, kps = scrfd_detect(fd_eng, out, th=0.35)
        # keep up to top 16 faces by area
        if len(det):
            order = np.argsort((det[:, 2] - det[:, 0]) * (det[:, 3] - det[:, 1]))[::-1][:16]
            det, kps = det[order], kps[order]
        print(f"\n{fn}: detected {len(det)} faces, det mean={det_ms:.2f}ms")
        rec_ms_total = 0.0
        for i in range(len(det)):
            crop = align_face(im, kps[i] / scale)
            import time
            t0 = time.perf_counter()
            v = extract_vec(fr_eng, crop)
            rec_ms_total += (time.perf_counter() - t0) * 1000
            sims = gmat @ v
            b = int(np.argmax(sims))
            x1, y1, x2, y2 = [int(t) for t in det[i, :4]]
            print(f"  face {i}: -> {gallery_names[b]} (sim={sims[b]:.3f}, det_conf={det[i][4]:.3f}, box={[x1,y1,x2,y2]})")
            cv2.rectangle(im, (x1, y1), (x2, y2), (0, 220, 0), 2)
            cv2.putText(im, f"{gallery_names[b]} {sims[b]:.2f}", (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 0), 2)
        if len(det):
            print(f"  recognition total for {len(det)} faces: {rec_ms_total:.1f}ms ({rec_ms_total/len(det):.2f}ms/face)")
        save_p = args.save or f"face_gate_result_{Path(fn).stem}.jpg"
        cv2.imwrite(save_p, im)
        print(f"  saved {save_p}")


def ROOT_DET():
    return str(Path(__file__).resolve().parent.parent / "models/face_det")


if __name__ == "__main__":
    main()
