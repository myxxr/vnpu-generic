#!/usr/bin/env python3
"""vnpu PC build pipeline: auto-partition an ONNX model for hybrid NPU+CPU execution.

Splits into contiguous topological NPU segments (between CPU boundary ops) and CPU float32 ops.
CPU boundary ops include non-NPU operators and, in residual_hybrid policy, RMSNorm blocks and
residual Add joins. Because segments are contiguous runs in topological node order, the linear
unit schedule is provably cycle-free.

Usage:
  python3 build_pipeline.py --model model.onnx --cal-inputs cal_inputs.npz --out-dir bundle \
      [--policy auto|greedy|residual_hybrid] [--max-cal 8] [--qtype int16]
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from onnx_partition import NPU_OPS, Partitioner, simplify_onnx, infer_shapes_slim


def make_ort_session(model_proto, work_dir: Path, tag: str):
    import os
    import shutil
    import tempfile
    import onnxruntime as ort
    # onnx 1.12 external-data save can corrupt weights when external_data fields / shared buffers exist.
    # Use a fresh temp dir per session, clear external_data metadata, and save inline when < 1.4GB.
    tdir = tempfile.mkdtemp(prefix=f"vnpu_ort_{tag}_")
    p = Path(tdir) / f"{tag}.onnx"
    m = copy.deepcopy(model_proto)
    for t in m.graph.initializer:
        t.ClearField("external_data")
        t.data_location = TensorProto.DEFAULT
    try:
        if m.ByteSize() < 1_400_000_000:
            onnx.save_model(m, str(p), save_as_external_data=False)
        else:
            onnx.save_model(m, str(p), save_as_external_data=True, all_tensors_to_one_file=True,
                            location=f"{tag}_weights.bin", size_threshold=1024)
        del m
        so = ort.SessionOptions()
        so.intra_op_num_threads = 8
        sess = ort.InferenceSession(str(p), sess_options=so, providers=["CPUExecutionProvider"])
    finally:
        shutil.rmtree(tdir, ignore_errors=True)
    return sess


def feed_for_rank(arr, rank: int, dtype):
    a = np.asarray(arr, dtype=dtype)
    if a.ndim == rank - 1:
        a = np.expand_dims(a, 0)
    return a


def npy_shape_for(shape):
    if len(shape) >= 3 and shape[0] == 1:
        return tuple(shape[1:])
    return tuple(shape)


def attrs_from_node(n) -> dict:
    def conv(v):
        if isinstance(v, (bytes, bytearray)):
            return v.decode("utf-8", errors="ignore")
        if hasattr(v, "item") and callable(getattr(v, "item")):
            try:
                return v.item()
            except Exception:
                pass
        if isinstance(v, (list, tuple)) or (hasattr(v, "__len__") and not isinstance(v, str)):
            try:
                return [conv(x) for x in list(v)]
            except Exception:
                pass
        return v

    out = {}
    for a in n.attribute:
        if a.name == "value":
            if getattr(a, "t", None) is not None:
                arr = numpy_helper.to_array(a.t)
                if arr.size <= 4:
                    out["fill_value"] = arr.reshape(-1).tolist()[0]
            continue
        val = conv(onnx.helper.get_attribute_value(a))
        if isinstance(val, (int, float, str, list)):
            out[a.name] = val
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--cal-inputs", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--policy", default="auto", choices=["auto", "greedy", "residual_hybrid"])
    ap.add_argument("--max-cal", type=int, default=8)
    ap.add_argument("--qtype", default="int16", choices=["int16", "uint8"])
    args = ap.parse_args()

    t0 = time.time()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "sg_models").mkdir(exist_ok=True)

    cal_npz = np.load(args.cal_inputs)
    model_raw = onnx.load(args.model)
    DT_MAP = {TensorProto.INT64: ("int64", np.int64), TensorProto.INT32: ("int32", np.int32),
              TensorProto.BOOL: ("bool", np.bool_), TensorProto.FLOAT16: ("float16", np.float16)}
    orig_model_inputs_tmp = []
    onnx_rank_map = {}
    for vi in model_raw.graph.input:
        t = vi.type.tensor_type
        dt_s, np_dt = DT_MAP.get(t.elem_type, ("float32", np.float32))
        orig_model_inputs_tmp.append((vi.name, dt_s, np_dt))
        onnx_rank_map[vi.name] = len(vi.type.tensor_type.shape.dim)
    sample_feeds_tmp = {}
    for nm, dt_s, np_dt in orig_model_inputs_tmp:
        sample_feeds_tmp[nm] = feed_for_rank(cal_npz[nm][0], onnx_rank_map[nm], np_dt)
    print("simplifying ONNX ...", flush=True)
    pm, init_map = simplify_onnx(model_raw, sample_feeds=sample_feeds_tmp)
    del model_raw
    part = Partitioner(pm, init_map)
    N = len(part.nodes)

    orig_model_inputs = []
    for vi in pm.graph.input:
        t = vi.type.tensor_type
        dtype, np_dt = DT_MAP.get(t.elem_type, ("float32", np.float32))
        if vi.name in cal_npz:
            shape = list(feed_for_rank(cal_npz[vi.name][0], len(t.shape.dim), np_dt).shape)
        else:
            shape = [d.dim_value for d in t.shape.dim]
        orig_model_inputs.append({"name": vi.name, "shape": shape, "dtype": dtype})
    in_names = [m["name"] for m in orig_model_inputs]
    n_cal_total = int(cal_npz[in_names[0]].shape[0])
    n_cal = min(args.max_cal, n_cal_total)
    cal_feeds = []
    for k in range(n_cal):
        f = {}
        for m_in in orig_model_inputs:
            arr = cal_npz[m_in["name"]][k]
            np_dt = {"int64": np.int64, "int32": np.int32, "bool": np.bool_, "float16": np.float16}.get(m_in["dtype"], np.float32)
            f[m_in["name"]] = feed_for_rank(arr, onnx_rank_map.get(m_in["name"], arr.ndim), np_dt)
        cal_feeds.append(f)

    residual_idx = part.find_residual_adds()
    print(f"simplified nodes={N}, residual Add joins detected={len(residual_idx)}", flush=True)

    policy_used = args.policy
    auto_stats = {}
    if policy_used == "auto":
        extra_names = list({part.nodes[i].output[0] for i in residual_idx})
        if extra_names:
            m_ref_extra = copy.deepcopy(pm)
            for nm in extra_names:
                m_ref_extra.graph.output.append(helper.make_tensor_value_info(nm, TensorProto.FLOAT, None))
            sess_res = make_ort_session(m_ref_extra, out / "ref_tmp", "res_stats")
            max_abs, max_ratio = 0.0, 0.0
            for f in cal_feeds[:4]:
                res = sess_res.run(extra_names, f)
                for arr in res:
                    a = np.abs(arr.astype(np.float64))
                    max_abs = max(max_abs, float(a.max()))
                    rms = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2))) + 1e-8
                    max_ratio = max(max_ratio, float(a.max()) / rms)
            del sess_res
        else:
            max_abs, max_ratio = 0.0, 0.0
        auto_stats = {"residual_max_abs": round(max_abs, 3), "max_over_rms": round(max_ratio, 2)}
        policy_used = "residual_hybrid" if (residual_idx and max_abs > 1500.0) else "greedy"
        print(f"AUTO policy -> {policy_used} (stats={auto_stats})", flush=True)
    else:
        print(f"policy specified -> {policy_used}", flush=True)

    # Label NPU vs CPU
    is_npu = [n.op_type in NPU_OPS for n in part.nodes]
    for i, n in enumerate(part.nodes):
        # dynamic-shape Reshape/Slice stay on CPU
        if n.op_type == "Mul":
            for u in n.input:
                if u in part.init_map and np.asarray(part.init_map[u]).size <= 4:
                    if float(np.max(np.abs(part.init_map[u]))) > 1e5:
                        is_npu[i] = False
        if n.op_type == "Reshape" and (len(n.input) < 2 or n.input[1] not in part.init_map):
            is_npu[i] = False
        if n.op_type == "Slice" and any(t and t not in part.init_map for t in n.input[1:]):
            is_npu[i] = False
    # Exact element types from slim shape inference (weight data_type fields are preserved)
    elem_type_map = {}
    try:
        m_inf = infer_shapes_slim(pm)
        for vi in m_inf.graph.value_info:
            if vi.type.HasField("tensor_type") and vi.type.tensor_type.elem_type:
                elem_type_map[vi.name] = vi.type.tensor_type.elem_type
        del m_inf
    except Exception as e:
        print("elem type infer warning:", e)
    non_float_types = {TensorProto.INT32, TensorProto.INT64, TensorProto.BOOL, TensorProto.UINT8, TensorProto.INT8}
    non_float_t = set(t for t, et in elem_type_map.items() if et in non_float_types)
    for t, arr in part.init_map.items():
        if np.asarray(arr).dtype not in (np.float32, np.float16):
            non_float_t.add(t)
    for vi in list(pm.graph.input):
        if vi.type.HasField("tensor_type") and vi.type.tensor_type.elem_type in non_float_types:
            non_float_t.add(vi.name)
    for i, n in enumerate(part.nodes):
        if n.op_type in ("Shape", "Gather", "Equal", "Less", "Greater", "And", "Or", "Not", "NonZero", "ArgMax", "ArgMin"):
            is_npu[i] = False
        if any(t and t not in part.init_map and t in non_float_t for t in n.input) or any(o in non_float_t for o in n.output):
            is_npu[i] = False

    # Keep output-formatting Concat nodes (feeding model outputs via Transpose/Reshape/etc.) on CPU so
    # heterogeneous outputs (e.g. YOLO box coords in [0,640] + class probs in [0,1]) get separate quant scales.
    out_anc = set(part.out_names)
    for _ in range(4):
        for i, n in enumerate(part.nodes):
            if n.output and n.output[0] in out_anc and n.op_type in ("Transpose", "Reshape", "Squeeze", "Unsqueeze", "Flatten"):
                for t in n.input:
                    if t:
                        out_anc.add(t)
    n_cpu_tail_concat = 0
    for i, n in enumerate(part.nodes):
        if n.op_type in ("Concat", "Softmax") and n.output and n.output[0] in out_anc and is_npu[i]:
            is_npu[i] = False
            n_cpu_tail_concat += 1
    if n_cpu_tail_concat:
        print(f"kept {n_cpu_tail_concat} output Concat/Softmax nodes on CPU (independent quant scales + FP32 probs)", flush=True)

    rms_groups = []
    rms_first_of = {}  # first node index -> group dict
    rms_member_set = set()
    if policy_used == "residual_hybrid":
        # Keep main hidden-dim RMSNorm (dim>=256) on CPU FP32; small per-head norms (e.g. q/k norm of dim 128) stay on NPU
        rms_groups = [g for g in part.match_rmsnorms() if int(np.asarray(g["weight"]).size) >= 256]
        for g in rms_groups:
            first = min(g["nodes"])
            rms_first_of[first] = g
            for idx in g["nodes"]:
                is_npu[idx] = False
                rms_member_set.add(idx)
        for idx in residual_idx:
            is_npu[idx] = False
        print(f"residual_hybrid: RMSNorm groups={len(rms_groups)}, residual adds={len(residual_idx)}", flush=True)

    # Identify pure input-preprocessing CPU nodes (only depend on model graph inputs/constants/other hoisted nodes).
    # Hoisting them to the start of the schedule is provably acyclic and prevents tiny mask-only NBGs and 4D cut points.
    hoisted = set()
    model_input_set = set(in_names)
    changed_h = True
    while changed_h:
        changed_h = False
        for idx in range(N):
            if is_npu[idx] or idx in hoisted or idx in rms_member_set:
                continue
            n = part.nodes[idx]
            ok = True
            for t in n.input:
                if not t or t in part.init_map:
                    continue
                if t in model_input_set:
                    continue
                p = part.prod.get(t)
                if p is not None and p in hoisted:
                    continue
                ok = False
                break
            if ok:
                hoisted.add(idx)
                changed_h = True

    def make_cpu_unit_spec(idx):
        n = part.nodes[idx]
        in_spec = []
        for t in n.input:
            if not t:
                in_spec.append(None)
            elif t in part.init_map:
                in_spec.append({"const_name": t})
            else:
                in_spec.append(t)
        return {"kind": "cpu", "op": n.op_type, "inputs": in_spec, "outputs": list(n.output), "attrs": attrs_from_node(n)}

    units = []
    node_to_unit = {}
    # Emit hoisted CPU nodes first in topological node order
    for idx in sorted(hoisted):
        uid = len(units)
        units.append(make_cpu_unit_spec(idx))
        node_to_unit[idx] = uid
    if hoisted:
        print(f"hoisted {len(hoisted)} pure input-preprocessing CPU nodes to graph start", flush=True)

    # Then scan remaining non-hoisted nodes in topological order
    i = 0
    while i < N:
        if i in node_to_unit:
            i += 1
            continue
        if i in rms_first_of:
            g = rms_first_of[i]
            uid = len(units)
            units.append({
                "kind": "cpu_rms", "input_t": g["input"], "output_t": g["output"],
                "w_arr": g["weight"], "eps": g["eps"],
            })
            for idx in g["nodes"]:
                node_to_unit[idx] = uid
            i += 1
            continue
        if not is_npu[i]:
            uid = len(units)
            units.append(make_cpu_unit_spec(i))
            node_to_unit[i] = uid
            i += 1
            continue
        # NPU run: allow merging across ALREADY-HOISTED nodes (they are already scheduled at the front!)
        comp = []
        j = i
        while j < N and ((is_npu[j] and j not in node_to_unit and j not in rms_first_of) or (j in hoisted)):
            if is_npu[j] and j not in node_to_unit:
                comp.append(j)
            j += 1
        uid = len(units)
        units.append({"kind": "npu", "comp": comp})
        for idx in comp:
            node_to_unit[idx] = uid
        i = j

    cons_map = {}
    from collections import defaultdict
    cons_map = defaultdict(list)
    for idx, n in enumerate(part.nodes):
        for inp in n.input:
            if inp:
                cons_map[inp].append(idx)

    # Populate exact shapes and types via slim shape inference (large weight payloads omitted)
    type_map = {}
    try:
        m_inf = infer_shapes_slim(pm)
        for vi in m_inf.graph.value_info:
            dims = [d.dim_value for d in vi.type.tensor_type.shape.dim]
            if dims and all(d > 0 for d in dims):
                part.shape_map[vi.name] = dims
            if vi.type.HasField("tensor_type"):
                type_map[vi.name] = copy.deepcopy(vi.type)
        del m_inf
    except Exception as e:
        print("slim shape inference warning:", e, flush=True)

    all_tnames = set(t for i, n in enumerate(part.nodes) if is_npu[i] for t in n.input if t)
    all_tnames |= set(o for n in part.nodes for o in n.output)
    missing_sh = [t for t in all_tnames if t not in part.shape_map and t not in part.init_map]
    if missing_sh:
        probe_m = copy.deepcopy(pm)
        for nm in missing_sh:
            vi_new = helper.make_tensor_value_info(nm, TensorProto.FLOAT, None)
            if nm in type_map:
                vi_new.type.CopyFrom(type_map[nm])
            probe_m.graph.output.append(vi_new)
        probe_s = make_ort_session(probe_m, out / "ref_tmp", "shape_probe")
        vals = probe_s.run(missing_sh, cal_feeds[0])
        for nm, arr in zip(missing_sh, vals):
            part.shape_map[nm] = list(arr.shape)
        del probe_s
        print(f"filled {len(missing_sh)} missing shapes via typed ORT probe", flush=True)

    sg_meta = []
    all_boundary_inputs = set()
    consts = {}
    const_name_to_key = {}

    def c_key(t: str) -> str:
        if t not in const_name_to_key:
            ck = f"const_{len(consts):05d}"
            consts[ck] = part.init_map[t]
            const_name_to_key[t] = ck
        return const_name_to_key[t]

    final_nodes = []
    for u in units:
        if u["kind"] == "cpu_rms":
            wk = f"const_{len(consts):05d}"
            consts[wk] = np.asarray(u["w_arr"], dtype=np.float32)
            final_nodes.append({
                "kind": "cpu", "op": "RMSNorm",
                "inputs": [u["input_t"], {"c": wk}],
                "outputs": [u["output_t"]],
                "attrs": {"eps": u["eps"]},
            })
        elif u["kind"] == "cpu":
            mapped_in = []
            for x in u["inputs"]:
                if isinstance(x, dict):
                    mapped_in.append({"c": c_key(x["const_name"])})
                else:
                    mapped_in.append(x)
            final_nodes.append({"kind": "cpu", "op": u["op"], "inputs": mapped_in, "outputs": u["outputs"], "attrs": u["attrs"]})
        else:
            comp = u["comp"]
            comp_set = set(comp)
            sg_id = f"sg{len(sg_meta):03d}"
            ext_in = []
            for idx in comp:
                for t in part.nodes[idx].input:
                    if not t or t in part.init_map or part.prod.get(t) in comp_set:
                        continue
                    if t not in ext_in:
                        ext_in.append(t)
            ext_out = []
            for idx in comp:
                for t in part.nodes[idx].output:
                    if not t:
                        continue
                    if t in part.out_names or any(c not in comp_set for c in cons_map.get(t, [])):
                        if t not in ext_out:
                            ext_out.append(t)
            for t in ext_in:
                all_boundary_inputs.add(t)

            rename = {t: f"vn_in_{j}" for j, t in enumerate(ext_in)}
            rename.update({t: f"vn_out_{k}" for k, t in enumerate(ext_out)})
            sub_nodes = []
            alias_cnt = 0
            used_consts = set()
            extra_scalar_consts = {}
            for idx in comp:
                n = part.nodes[idx]
                ni = onnx.NodeProto()
                ni.op_type = n.op_type
                ni.name = f"n{idx}"
                for a in n.attribute:
                    ni.attribute.append(copy.deepcopy(a))
                seen_slot = set()
                for inp in n.input:
                    r = rename.get(inp, inp)
                    # keep original tensor inputs without inserting nodes inside LayerNorm chains
                    seen_slot.add(r)
                    ni.input.append(r)
                    if r in part.init_map:
                        used_consts.add(r)
                for o in n.output:
                    ni.output.append(rename.get(o, o))
                sub_nodes.append(ni)

            in_vi, in_shapes, size_list = [], [], []
            for j, t in enumerate(ext_in):
                S = part.shape_map.get(t)
                if S is None:
                    raise RuntimeError(f"missing shape for boundary input {t}")
                if len(S) >= 2 and S[0] == 1:
                    ac_s = list(S)
                    size_list.append(",".join(str(d) for d in S[1:]))
                else:
                    ac_s = [1] + list(S)
                    size_list.append(",".join(str(d) for d in S))
                in_vi.append(helper.make_tensor_value_info(f"vn_in_{j}", TensorProto.FLOAT, ac_s))
                in_shapes.append(ac_s)
            out_vi, out_shapes = [], []
            for k, t in enumerate(ext_out):
                S = part.shape_map.get(t)
                out_vi.append(helper.make_tensor_value_info(f"vn_out_{k}", TensorProto.FLOAT, S))
                out_shapes.append(S)

            sub_g = helper.make_graph(sub_nodes, sg_id, in_vi, out_vi)
            for c in sorted(used_consts):
                if c in extra_scalar_consts:
                    sub_g.initializer.append(numpy_helper.from_array(extra_scalar_consts[c], name=c))
                else:
                    sub_g.initializer.append(numpy_helper.from_array(part.init_map[c], name=c))
            sub_m = helper.make_model(sub_g, opset_imports=list(pm.opset_import))
            sub_m.ir_version = pm.ir_version
            onnx.checker.check_model(sub_m)
            onnx.save_model(sub_m, str(out / "sg_models" / f"{sg_id}.onnx"), save_as_external_data=False)

            sg_meta.append({
                "id": sg_id, "nb": f"nbg/{sg_id}.nb",
                "inputs": ext_in, "input_shapes": in_shapes, "input_size_str": "#".join(size_list),
                "outputs": ext_out, "output_shapes": out_shapes, "num_inputs": len(ext_in),
            })
            final_nodes.append({"kind": "npu", "id": sg_id})

    print(f"built {len(sg_meta)} NPU subgraphs, total scheduled units={len(final_nodes)}", flush=True)

    # ORT FP32 reference for boundary calibration tensors & expected model outputs
    print("running ORT FP32 reference for boundary calibration...", flush=True)
    ref_m = copy.deepcopy(pm)
    existing_out_names = {o.name for o in ref_m.graph.output}
    et_map_ref = {}
    for vi in list(pm.graph.value_info) + list(pm.graph.input):
        if vi.type.HasField("tensor_type") and vi.type.tensor_type.elem_type:
            et_map_ref[vi.name] = vi.type.tensor_type.elem_type
    boundary_list = sorted(t for t in all_boundary_inputs if t not in part.init_map)
    for nm in boundary_list:
        if nm not in existing_out_names:
            ref_m.graph.output.append(helper.make_tensor_value_info(nm, et_map_ref.get(nm, TensorProto.FLOAT), None))
    sess = make_ort_session(ref_m, out / "ref_tmp", "ref_full")
    del ref_m

    out_names = list(part.out_names)
    ref_out_names = out_names + boundary_list
    expected = {}
    cal_dir_root = out / "calibs"
    cal_dir_root.mkdir(exist_ok=True)
    for s in sg_meta:
        (cal_dir_root / s["id"] / "calib").mkdir(parents=True, exist_ok=True)
        s["calib_dir"] = str(cal_dir_root / s["id"])

    for k, f in enumerate(cal_feeds):
        results = sess.run(ref_out_names, f)
        if k < min(4, len(cal_feeds)):
            for j, nm in enumerate(out_names):
                expected[f"{nm}__{k}"] = results[j]
        res_map = dict(zip(ref_out_names, results))
        for s in sg_meta:
            lines_file = s["calib_dir"] + "/dataset.txt"
            rels = []
            for j, tname in enumerate(s["inputs"]):
                arr = np.asarray(res_map[tname], dtype=np.float32)
                ns = npy_shape_for(s["input_shapes"][j])
                if int(np.prod(ns)) != arr.size:
                    raise RuntimeError(f"{s['id']} in{j} size mismatch: {ns} vs {arr.shape}")
                arr_r = arr.reshape(ns)
                fn = f"{s['id']}_in{j}_{k:03d}.npy"
                np.save(cal_dir_root / s["id"] / "calib" / fn, arr_r)
                rels.append(f"calib/{fn}")
            with open(lines_file, "a" if k > 0 else "w") as lf:
                lf.write(" ".join(rels) + "\n")

    np.savez(str(out / "constants.npz"), **consts)
    np.savez(str(out / "cal_inputs.npz"), **{m["name"]: cal_npz[m["name"]][:n_cal] for m in orig_model_inputs})
    np.savez(str(out / "expected_outputs.npz"), **expected)

    manifest = {
        "version": 1, "policy": policy_used, "policy_stats": auto_stats, "qtype": args.qtype,
        "num_subgraphs": len(sg_meta), "model_inputs": orig_model_inputs,
        "model_output_names": out_names,
        "subgraphs": [{k: s[k] for k in ("id", "nb", "inputs", "input_shapes", "outputs", "output_shapes")} for s in sg_meta],
        "nodes": final_nodes,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")

    jobs = {
        "target": "VIP9000NANODI_PLUS_PID0X1000003B", "qtype": args.qtype,
        "jobs": [
            {
                "id": s["id"], "onnx": str(out / "sg_models" / f"{s['id']}.onnx"),
                "inputs": [f"vn_in_{j}" for j in range(s["num_inputs"])], "input_size_str": s["input_size_str"],
                "outputs": [f"vn_out_{k}" for k in range(len(s["outputs"]))],
                "calib_dir": s["calib_dir"], "n_cal": n_cal,
                "npy_shapes": [list(npy_shape_for(sh)) for sh in s["input_shapes"]],
            }
            for s in sg_meta
        ],
    }
    (out / "build_jobs.json").write_text(json.dumps(jobs, indent=1), encoding="utf-8")
    import shutil
    shutil.rmtree(str(out / "ref_tmp"), ignore_errors=True)
    print(f"PIPELINE_DONE policy={policy_used} npu_subgraphs={len(sg_meta)} total_units={len(final_nodes)} time={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
