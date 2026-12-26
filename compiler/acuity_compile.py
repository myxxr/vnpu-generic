#!/usr/bin/env python3
"""Parallel ACUITY NBG compiler for vnpu subgraph bundles.

Run inside Allwinner's ACUITY 6.30.22 environment (Docker image ubuntu-npu:v2.0.10.2 or chroot).
Reads build_jobs.json from a bundle directory produced by build_pipeline.py, compiles each
subgraph ONNX in parallel into int16 (dynamic_fixed_point) or uint8 (asymmetric_affine) NBGs
placed under <bundle>/nbg/.

Usage:
  python3 acuity_compile.py --bundle bundle --workers 6 --iterations 8
"""
import argparse
import json
import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--iterations", type=int, default=8)
    ap.add_argument("--qtype", default=None, choices=["int16", "uint8"])
    args = ap.parse_args()

    bundle = Path(args.bundle).resolve()
    spec = json.loads((bundle / "build_jobs.json").read_text())
    qtype = args.qtype or spec.get("qtype", "int16")
    target = spec.get("target", "VIP9000NANODI_PLUS_PID0X1000003B")
    nbg_dir = bundle / "nbg"
    nbg_dir.mkdir(exist_ok=True)
    jobs_root = bundle / "jobs"
    jobs_root.mkdir(exist_ok=True)

    acuity = os.environ.get("ACUITY_PATH", "/root/acuity-toolkit-whl-6.30.22/bin")
    viv_sdk = os.environ.get("VIV_SDK", "/root/Vivante_IDE/VivanteIDE5.11.0/cmdtools")
    pegasus_py = os.path.join(acuity, "pegasus.py")
    if not os.path.isfile(pegasus_py):
        pegasus_py = "/usr/local/acuity_command_line_tools/pegasus.py"

    env = dict(os.environ)
    env.update({
        "ACUITY_PATH": acuity, "VIV_SDK": viv_sdk,
        "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "VSIMULATOR_SHADER_CORE_COUNT": "1", "VSIMULATOR_CONFIG": target, "OMP_NUM_THREADS": "2",
    })
    peg = ["python3", pegasus_py]

    quantizer, qarg = ("dynamic_fixed_point", "int16") if qtype == "int16" else ("asymmetric_affine", "uint8")

    def run_one(j):
        jid = j["id"]
        t0 = time.time()
        jd = jobs_root / jid
        if jd.exists():
            shutil.rmtree(jd)
        jd.mkdir(parents=True)
        shutil.copy(j["onnx"], jd / "model.onnx")
        # place calibration .npy files in jd/calib and dataset.txt in jd root
        csrc = Path(j["calib_dir"])
        (jd / "calib").mkdir()
        for f in (csrc / "calib").glob("*.npy"):
            os.symlink(str(f.resolve()), str(jd / "calib" / f.name))
        shutil.copy(csrc / "dataset.txt", jd / "dataset.txt")
        iters = min(args.iterations, int(j["n_cal"]))

        def step(args_list, logname):
            with open(jd / logname, "w") as lf:
                return subprocess.run(peg + args_list, env=env, cwd=str(jd), stdout=lf, stderr=subprocess.STDOUT).returncode

        rc = step(["import", "onnx", "--model", "model.onnx", "--inputs", " ".join(j["inputs"]),
                   "--input-size-list", j["input_size_str"], "--outputs", " ".join(j["outputs"]),
                   "--output-model", "m.json", "--output-data", "m.data"], "import.log")
        if rc != 0:
            return (jid, "FAIL_import", str(jd / "import.log"))
        rc = step(["generate", "inputmeta", "--model", "m.json", "--input-meta-output", "im.yml"], "meta.log")
        if rc != 0:
            return (jid, "FAIL_meta", str(jd / "meta.log"))

        # normalize inputmeta and align port shapes with saved .npy shapes
        yml = yaml.safe_load((jd / "im.yml").read_text())
        ports = yml["input_meta"]["databases"][0]["ports"]
        if len(ports) != len(j["inputs"]):
            return (jid, "PORT_COUNT_MISMATCH", f"{len(ports)} vs {len(j['inputs'])}")
        for p, shp in zip(ports, j["npy_shapes"]):
            p["category"] = "undefined"
            if isinstance(p.get("preprocess"), dict):
                p["preprocess"]["reverse_channel"] = False
                p["preprocess"]["scale"] = 1.0
        (jd / "im.yml").write_text(yaml.safe_dump(yml, sort_keys=False))

        rc = step(["quantize", "--model", "m.json", "--model-data", "m.data", "--device", "CPU",
                   "--with-input-meta", "im.yml", "--rebuild", "--model-quantize", "m.quantize",
                   "--quantizer", quantizer, "--qtype", qarg, "--iterations", str(iters), "--batch-size", "1"], "quant.log")
        if rc != 0:
            return (jid, "FAIL_quant", str(jd / "quant.log"))
        rc = step(["export", "ovxlib", "--model", "m.json", "--model-data", "m.data",
                   "--model-quantize", "m.quantize", "--with-input-meta", "im.yml", "--pack-nbg-unify",
                   "--optimize", target, "--viv-sdk", viv_sdk, "--dtype", "quantized",
                   "--batch-size", "1", "--output-path", str(jd / "build_wksp" / "out")], "export.log")
        if rc != 0:
            return (jid, "FAIL_export", str(jd / "export.log"))
        nb = jd / "build_wksp_nbg_unify" / "network_binary.nb"
        if not nb.is_file():
            found = list(jd.rglob("network_binary.nb"))
            if not found:
                return (jid, "NO_NBG", str(jd / "export.log"))
            nb = found[0]
        shutil.copy(nb, nbg_dir / f"{jid}.nb")
        sz = nb.stat().st_size
        shutil.rmtree(jd, ignore_errors=True)
        return (jid, "OK", sz, round(time.time() - t0, 1))

    t_start = time.time()
    ok, fails = 0, []
    tasks = spec["jobs"]
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for r in ex.map(run_one, tasks):
            if r[1] == "OK":
                ok += 1
            else:
                fails.append(r)
            done = ok + len(fails)
            if done % args.workers == 0 or r[1] != "OK":
                print(f"[{done}/{len(tasks)}] ok={ok} fail={len(fails)} last={r} elapsed={time.time()-t_start:.0f}s", flush=True)

    if fails:
        print("FAILED JOBS:", fails)
        raise SystemExit(1)
    mb = sum(p.stat().st_size for p in nbg_dir.glob("*.nb")) / 1e6
    print(f"ACUITY_COMPILE_SUCCESS: {ok} NBGs ({mb:.1f} MB) in {time.time()-t_start:.0f}s -> {nbg_dir}")


if __name__ == "__main__":
    main()
