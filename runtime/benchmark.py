#!/usr/bin/env python3
"""Model-agnostic benchmark & FP32-accuracy check for vnpu GraphEngine.

Expects in model_dir:
  manifest.json, constants.npz, nbg/*.nb, cal_inputs.npz, expected_outputs.npz (optional)
"""
import argparse
import time
from pathlib import Path

import numpy as np

from engine import GraphEngine


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    n = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / n) if n > 0 else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model_dir")
    ap.add_argument("--lib", default=None)
    ap.add_argument("--loops", type=int, default=10)
    ap.add_argument("--classify", action="store_true", help="also report top-1 argmax agreement vs FP32")
    ap.add_argument("--pool", default="none", choices=["none", "last"], help="use last row (row -1) for sentence-embedding cosine")
    args = ap.parse_args()

    t0 = time.time()
    eng = GraphEngine(args.model_dir, lib_path=args.lib)
    print(f"[vnpu] loaded {len(eng.subs)} NBG subgraphs in {time.time()-t0:.2f}s")

    d = Path(args.model_dir)
    m_inputs = eng.manifest["model_inputs"]
    npz_obj = np.load(str(d / "cal_inputs.npz"))
    num_samples = int(npz_obj[m_inputs[0]["name"]].shape[0])
    samples = []
    for s in range(num_samples):
        feeds = {}
        for m_in in m_inputs:
            nm = m_in["name"]
            arr = npz_obj[nm][s]
            if m_in.get("dtype") == "int64":
                arr = arr.astype(np.int64)
            if m_in.get("shape") and all(int(d) > 0 for d in m_in["shape"]) and arr.size == int(np.prod(m_in["shape"])):
                arr = arr.reshape(tuple(m_in["shape"]))
            feeds[nm] = arr
        samples.append(feeds)

    expected = np.load(str(d / "expected_outputs.npz")) if (d / "expected_outputs.npz").is_file() else None
    out_names = eng.manifest["model_output_names"]

    # warmup + accuracy on first few samples
    n_check = min(4, len(samples))
    cos_list = []
    for s in range(n_check):
        t_run = time.perf_counter()
        outs = eng.run(samples[s])
        dt = time.perf_counter() - t_run
        if expected is not None:
            exp = {n: expected[f"{n}__{s}"] for n in out_names}
            if args.pool == "last":
                outs_c = {n: np.asarray(outs[n])[..., -1, :] if np.asarray(outs[n]).ndim >= 2 else outs[n] for n in out_names}
                # handle [1, seq, hidden] -> row seq-1 is hidden[-1]; use [-2]? explicit:
                outs_c = {n: (np.asarray(outs[n])[0, -1] if np.asarray(outs[n]).ndim == 3 else (np.asarray(outs[n])[-1] if np.asarray(outs[n]).ndim == 2 else np.asarray(outs[n]))) for n in out_names}
                exp_c = {n: (np.asarray(exp[n])[0, -1] if np.asarray(exp[n]).ndim == 3 else (np.asarray(exp[n])[-1] if np.asarray(exp[n]).ndim == 2 else np.asarray(exp[n]))) for n in out_names}
            else:
                outs_c, exp_c = outs, exp
            cs = [cosine(outs_c[n], exp_c[n]) for n in out_names]
            cos_list.extend(cs)
            if args.classify:
                t1 = [int(np.argmax(np.asarray(outs[n]).ravel())) == int(np.argmax(np.asarray(exp[n]).ravel())) for n in out_names]
                print(f"  top1_match={t1}")
            print(f"sample {s}: time={dt*1000:.1f}ms cosine_vs_FP32={['%.6f' % c for c in cs]}")
        else:
            print(f"sample {s}: time={dt*1000:.1f}ms out_shapes={[list(outs[n].shape) for n in out_names]}")
    if cos_list:
        print(f"Overall cosine mean={np.mean(cos_list):.6f} min={np.min(cos_list):.6f}")

    # timing loop (alternate samples)
    ts = []
    for i in range(args.loops):
        t_run = time.perf_counter()
        eng.run(samples[i % len(samples)])
        ts.append((time.perf_counter() - t_run) * 1000.0)
    print(f"[vnpu] latency over {args.loops} runs: mean={np.mean(ts):.2f}ms median={np.median(ts):.2f}ms min={np.min(ts):.2f}ms")


if __name__ == "__main__":
    main()
