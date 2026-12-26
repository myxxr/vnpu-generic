#!/usr/bin/env python3
"""Generic ONNX auto-partitioner for vnpu (NPU subgraphs + CPU float32 fallback ops).

Works on fixed-shape ONNX graphs (batch 1). Supports two node policies plus automatic selection:
  - "greedy": merge all NPU-friendly operators into maximal connected NPU subgraphs.
  - "residual_hybrid": keep residual Add joins and RMSNorm blocks on CPU FP32, run the segments
    between them (Linear projections, attention matmuls, SwiGLU, etc.) on the NPU.
  - "auto": run FP32 reference on calibration samples and inspect residual join activation
    magnitudes. Large outlier residuals (like LLMs) switch to residual_hybrid; normal encoders
    (like BERT/MiniLM) use greedy whole-graph NPU fusion.

Outputs a build plan + subgraph ONNXs + calibration datasets + constants for the board engine.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

NPU_OPS = {
    "Conv", "MatMul", "Gemm", "Add", "Mul", "Sub", "Div", "Relu", "Sigmoid", "Tanh",
    "Softmax", "ReduceMean", "Sqrt", "Transpose", "Reshape", "Concat", "Slice",
    "Squeeze", "Unsqueeze", "AveragePool", "GlobalAveragePool", "MaxPool", "Clip",
    "Neg", "Abs", "Exp", "Erf", "Identity", "LayerNormalization", "Gelu",
    "LeakyRelu", "BatchNormalization", "PRelu", "ConvTranspose", "HardSigmoid", "Resize",
    "Split", "Flatten",
}


def attrs_of(node) -> dict:
    out = {}
    for a in node.attribute:
        val = onnx.helper.get_attribute_value(a)
        if isinstance(val, bytes):
            out[a.name] = val.decode("utf-8", errors="ignore")
        elif isinstance(val, (int, float, str, list)):
            out[a.name] = val
    return out


def eval_const_op(op: str, vals: list, attrs: dict):
    if op == "Constant":
        return numpy_helper.to_array(attrs["value"])
    if op == "Shape": return np.array(vals[0].shape, dtype=np.int64)
    if op == "Identity": return vals[0]
    if op == "Gather": return np.take(vals[0], np.asarray(vals[1], dtype=np.int64), axis=int(attrs.get("axis", 0)))
    if op == "Unsqueeze":
        axes = attrs.get("axes")
        if axes is None and len(vals) > 1: axes = np.asarray(vals[1]).tolist()
        x = vals[0]
        for ax in sorted([int(a) for a in axes]):
            x = np.expand_dims(x, axis=ax)
        return x
    if op == "Squeeze":
        axes = attrs.get("axes")
        if axes is None and len(vals) > 1: axes = np.asarray(vals[1]).tolist()
        return np.squeeze(vals[0], axis=tuple(int(a) for a in axes)) if axes is not None else np.squeeze(vals[0])
    if op == "Concat": return np.concatenate(vals, axis=int(attrs.get("axis", 0)))
    if op == "Slice":
        starts, ends = attrs.get("starts"), attrs.get("ends")
        axes, steps = attrs.get("axes"), attrs.get("steps")
        if len(vals) > 1: starts = np.asarray(vals[1]).tolist()
        if len(vals) > 2: ends = np.asarray(vals[2]).tolist()
        if len(vals) > 3 and vals[3] is not None: axes = np.asarray(vals[3]).tolist()
        if len(vals) > 4 and vals[4] is not None: steps = np.asarray(vals[4]).tolist()
        if axes is None: axes = list(range(len(starts)))
        if steps is None: steps = [1] * len(starts)
        sl = [slice(None)] * vals[0].ndim
        for s, e, ax, st in zip(starts, ends, axes, steps):
            e_i = None if e >= 2147483647 else int(e)
            sl[int(ax)] = slice(int(s), e_i, int(st))
        return vals[0][tuple(sl)]
    if op == "Add": return vals[0] + vals[1]
    if op == "Sub": return vals[0] - vals[1]
    if op == "Mul": return vals[0] * vals[1]
    if op == "Div": return vals[0] // vals[1] if np.issubdtype(vals[0].dtype, np.integer) and np.issubdtype(vals[1].dtype, np.integer) else vals[0] / vals[1]
    if op == "Cast":
        m = {1: np.float32, 6: np.int64, 7: np.int32, 9: np.bool_, 10: np.float16}
        return vals[0].astype(m.get(int(attrs.get("to", 1)), np.float32))
    if op == "Reshape":
        sh = [int(d) for d in np.asarray(vals[1]).tolist()]
        x = vals[0]
        sh = [x.shape[i] if d == 0 else d for i, d in enumerate(sh)]
        return np.reshape(x, tuple(sh))
    raise ValueError(op)


FOLD_OPS = {"Shape", "Gather", "Unsqueeze", "Squeeze", "Concat", "Slice", "Add", "Sub", "Mul", "Div", "Cast", "Identity", "Reshape"}


def infer_shapes_slim(model_proto):
    """Run ONNX shape inference on a slim copy without large raw weight bytes (avoids protobuf 2GB limit)."""
    import copy as _c
    m2 = _c.deepcopy(model_proto)
    # Clear stale value_info so shape inference never conflicts with pre-fold elem_type declarations
    m2.graph.ClearField("value_info")
    for t in m2.graph.initializer:
        if t.ByteSize() > 65536:
            for fld in ("raw_data", "float_data", "int32_data", "int64_data", "double_data", "uint64_data"):
                t.ClearField(fld)
    m2 = onnx.shape_inference.infer_shapes(m2, strict_mode=False)
    return m2


def simplify_onnx(model, sample_feeds=None):
    """Inline Constant nodes, constant-fold pure shape expressions, run DCE."""
    try:
        m_inf = infer_shapes_slim(model)
        model.graph.ClearField("value_info")
        for vi in m_inf.graph.value_info:
            model.graph.value_info.append(vi)
        del m_inf
    except Exception as e:
        print("pre-fold infer_shapes warning:", e)
    graph = model.graph
    init_map = {i.name: numpy_helper.to_array(i) for i in graph.initializer}
    nodes = []
    alias_map = {}

    def resolve_alias(t: str) -> str:
        seen = set()
        while t in alias_map and t not in seen:
            seen.add(t)
            t = alias_map[t]
        return t

    # First pass: inline Constant; second pass: bypass identity Cast(float->float)
    float_inits = {k for k, v in init_map.items() if v.dtype == np.float32}
    float_inputs = {vi.name for vi in list(graph.input) + list(graph.value_info) if vi.type.HasField("tensor_type") and vi.type.tensor_type.elem_type == TensorProto.FLOAT}
    for n in graph.node:
        if n.op_type == "Constant":
            t_attr = [a.t for a in n.attribute if a.name == "value"][0]
            init_map[n.output[0]] = numpy_helper.to_array(t_attr)
            float_inits.add(n.output[0])

    for n in graph.node:
        if n.op_type == "Constant":
            continue
        if n.op_type == "Identity":
            alias_map[n.output[0]] = resolve_alias(n.input[0])
            continue
        if n.op_type == "Cast" and int(attrs_of(n).get("to", 0)) == 1:
            src = resolve_alias(n.input[0])
            # only bypass known float32 tensors; int64/bool -> float32 casts stay on CPU
            if src in float_inits or src in float_inputs:
                alias_map[n.output[0]] = src
                continue
        nodes.append(n)
    for n in nodes:
        for idx_in, inp in enumerate(list(n.input)):
            if inp:
                n.input[idx_in] = resolve_alias(inp)
    for vi in graph.output:
        vi.name = resolve_alias(vi.name)

    # Sanitize extreme negative additive mask constants (e.g. -3.4e38 finfo.min) to -1e4:
    # exp(x - 1e4) == 0 for normal logits, and keeps int16 DFP fixed-point scales of scores healthy.
    for k in list(init_map.keys()):
        arr = init_map[k]
        if isinstance(arr, np.ndarray) and arr.dtype.kind == "f" and arr.size and float(arr.min()) < -1e5:
            init_map[k] = np.where(arr < -1e4, -10000.0, arr).astype(arr.dtype)


    # Collect known static tensor shapes before folding (Shape(x) is constant for static shapes)
    pre_shapes = {}
    for vi in list(graph.input) + list(graph.value_info) + list(graph.output):
        if vi.type.HasField("tensor_type") and vi.type.tensor_type.shape is not None:
            dims = [d.dim_value for d in vi.type.tensor_type.shape.dim]
            if dims and all(d > 0 for d in dims):
                pre_shapes[vi.name] = dims
    for k, arr in init_map.items():
        pre_shapes[k] = list(arr.shape)

    # For Shape nodes with symbolic dims (dim_param strings), evaluate them with ORT on sample 0
    unresolved_shape_outs = [
        n.output[0] for n in nodes if n.op_type == "Shape" and len(n.input) == 1 and n.input[0] not in pre_shapes
    ]
    if unresolved_shape_outs and sample_feeds:
        import copy as _copy
        import onnxruntime as _ort
        try:
            pm_sh = _copy.deepcopy(model)
            existing = {o.name for o in pm_sh.graph.output}
            all_sh_outs = list(dict.fromkeys(n.output[0] for n in nodes if n.op_type == "Shape" and len(n.input) == 1))
            for nm in all_sh_outs:
                if nm not in existing:
                    pm_sh.graph.output.append(helper.make_tensor_value_info(nm, TensorProto.INT64, None))
            import tempfile, os as _os
            tdir = tempfile.mkdtemp(prefix="vnpu_shape_")
            tpath = _os.path.join(tdir, "shape_model.onnx")
            onnx.save_model(pm_sh, tpath, save_as_external_data=True, all_tensors_to_one_file=True, location="w.bin", size_threshold=1024)
            so = _ort.SessionOptions()
            so.intra_op_num_threads = 4
            sess_sh = _ort.InferenceSession(tpath, sess_options=so, providers=["CPUExecutionProvider"])
            import shutil as _sh
            _sh.rmtree(tdir, ignore_errors=True)
            all_outs = sess_sh.run(all_sh_outs, sample_feeds)
            for nm, arr in zip(all_sh_outs, all_outs):
                init_map[nm] = np.asarray(arr, dtype=np.int64)
                pre_shapes[nm] = list(init_map[nm].shape)
            del sess_sh
        except Exception as e:
            print("ORT Shape fold fallback warning:", e)

    for _ in range(15):
        changed = False
        new_nodes = []
        for n in nodes:
            in_names = [x for x in n.input if x]
            folded = False
            # Shape(x) only depends on static shape of x, not x's numeric value
            if n.op_type == "Pow" and len(n.input) == 2 and n.input[1] in init_map and float(np.asarray(init_map[n.input[1]]).reshape(-1)[0]) == 2.0:
                x_in = n.input[0]
                del n.input[:]
                n.input.extend([x_in, x_in])
                n.op_type = "Mul"
            if n.op_type == "Shape" and len(n.input) == 1 and n.input[0] in pre_shapes:
                try:
                    init_map[n.output[0]] = np.array(pre_shapes[n.input[0]], dtype=np.int64)
                    pre_shapes[n.output[0]] = list(init_map[n.output[0]].shape)
                    changed = True
                    folded = True
                except Exception:
                    pass
            elif n.op_type == "Shape" and len(n.input) == 1 and n.output[0] in init_map:
                folded = True
                changed = True
            elif n.op_type in FOLD_OPS and in_names and all(x in init_map for x in in_names):
                try:
                    vals = [init_map[x] for x in in_names]
                    res = np.asarray(eval_const_op(n.op_type, vals, attrs_of(n)))
                    init_map[n.output[0]] = res
                    pre_shapes[n.output[0]] = list(res.shape)
                    changed = True
                    folded = True
                except Exception:
                    pass
            if not folded:
                new_nodes.append(n)
        nodes = new_nodes
        if not changed:
            break

    # Normalize integer shape/axes/range input slots to int64 for strict ORT validation
    prod_tmp = {o: n for n in nodes for o in n.output}
    extra_casts = []
    def norm_i64(tname):
        if not tname:
            return tname
        if tname in init_map:
            arr = init_map[tname]
            if arr.dtype != np.int64:
                init_map[tname] = arr.astype(np.int64)
            return tname
        p = prod_tmp.get(tname)
        if p is not None and p.op_type == "Shape":
            return tname
        nt = tname + f"_vn_i64_{len(extra_casts)}"
        cn = helper.make_node("Cast", [tname], [nt], name=f"vn_cast_i64_{len(extra_casts)}", to=TensorProto.INT64)
        extra_casts.append(cn)
        return nt
    for n in nodes:
        if n.op_type == "Reshape" and len(n.input) >= 2:
            n.input[1] = norm_i64(n.input[1])
        elif n.op_type in ("Unsqueeze", "Squeeze") and len(n.input) >= 2:
            n.input[1] = norm_i64(n.input[1])
        elif n.op_type == "Range" and len(n.input) == 3:
            for k in range(3):
                n.input[k] = norm_i64(n.input[k])
    nodes.extend(extra_casts)
    graph.ClearField("value_info")

    # Exact ORT-based constant folding for pure-constant subgraphs (Where/Equal/Range/Concat/Shape/Slice/etc.)
    # Eliminates hand-written shape-expression emulation discrepancies.
    FOLD2_OPS = {"Where", "Equal", "ConstantOfShape", "Range", "Less", "LessOrEqual", "Greater", "GreaterOrEqual",
                 "And", "Or", "Not", "Cast", "Concat", "Unsqueeze", "Squeeze", "Slice", "Gather", "Reshape",
                 "Add", "Sub", "Mul", "Div", "Pow", "Neg", "Shape", "Identity", "Expand", "Tile", "ReduceMean"}
    for _pass in range(8):
        cand = []
        known = set(init_map.keys())
        for n in nodes:
            if n.op_type in FOLD2_OPS and all((not t) or (t in known) for t in n.input):
                cand.append(n)
                for o in n.output:
                    if o:
                        known.add(o)
        if not cand:
            break
        try:
            import onnxruntime as _ort
            import tempfile as _tmp, shutil as _sh, os as _os
            cset = set(id(n) for n in cand)
            cand_outs_all = {o for n in cand for o in n.output if o}
            init_names = sorted({t for n in cand for t in n.input if t and t in init_map and t not in cand_outs_all})
            init_list = [numpy_helper.from_array(np.asarray(init_map[t]), name=t) for t in init_names]
            out_names_cand = list(dict.fromkeys(o for n in cand for o in n.output if o))
            probe_g = helper.make_graph(list(cand), "probe", [], [], initializer=init_list)
            pm_sh = helper.make_model(probe_g, opset_imports=list(model.opset_import))
            pm_sh.ir_version = model.ir_version
            m_inf_tmp = onnx.shape_inference.infer_shapes(pm_sh, strict_mode=False)
            vimap = {vi.name: vi.type.tensor_type.elem_type for vi in m_inf_tmp.graph.value_info if vi.type.HasField("tensor_type")}
            pm_sh.graph.ClearField("value_info")
            for o in out_names_cand:
                et = vimap.get(o) or TensorProto.INT64
                pm_sh.graph.output.append(helper.make_tensor_value_info(o, et, None))
            sm = pm_sh
            tdir = _tmp.mkdtemp(prefix="vnpu_fold_")
            try:
                tp = _os.path.join(tdir, "fold.onnx")
                onnx.save_model(sm, tp, save_as_external_data=False)
                sess_f = _ort.InferenceSession(tp, providers=["CPUExecutionProvider"])
                outs_f = sess_f.run(out_names_cand, {})
                del sess_f
            finally:
                _sh.rmtree(tdir, ignore_errors=True)
            for o, arr in zip(out_names_cand, outs_f):
                init_map[o] = np.asarray(arr)
                pre_shapes[o] = list(np.asarray(arr).shape)
            nodes = [n for n in nodes if id(n) not in cset]
        except Exception as e:
            print(f"ORT exact const-fold pass warning: {type(e).__name__}: {str(e)[:200]}", flush=True)
            break

    # Post-fold sanitize: ORT exact folding may have produced fresh -inf / -3.4e38 mask constants
    for k in list(init_map.keys()):
        arr = init_map[k]
        if isinstance(arr, np.ndarray) and arr.dtype.kind == "f" and arr.size and float(arr.min()) < -1e5:
            init_map[k] = np.where(arr < -1e4, -10000.0, arr).astype(arr.dtype)

    # DCE starting from graph outputs
    prod = {}
    for i, n in enumerate(nodes):
        for o in n.output:
            prod[o] = i
    needed = set(o for o in (x.name for x in graph.output))
    keep = [False] * len(nodes)
    stack = list(needed)
    seen_t = set(stack)
    while stack:
        t = stack.pop()
        idx = prod.get(t)
        if idx is None or keep[idx]:
            continue
        keep[idx] = True
        for inp in nodes[idx].input:
            if inp and inp not in seen_t:
                seen_t.add(inp)
                stack.append(inp)
    nodes = [n for n, k in zip(nodes, keep) if k]

    used_init = set()
    for n in nodes:
        for inp in n.input:
            if inp in init_map:
                used_init.add(inp)
    new_g = helper.make_graph(nodes, graph.name, list(graph.input), list(graph.output), value_info=list(graph.value_info))
    new_m = helper.make_model(new_g, opset_imports=list(model.opset_import))
    new_m.ir_version = model.ir_version
    for name in sorted(used_init):
        new_m.graph.initializer.append(numpy_helper.from_array(init_map[name], name=name))
    # For initializers that are only consumed by Reshape shape slots etc. they are included above.
    # Shape inference on folded model:
    try:
        m_inf2 = infer_shapes_slim(new_m)
        new_m.graph.ClearField("value_info")
        for vi in m_inf2.graph.value_info:
            new_m.graph.value_info.append(vi)
        del m_inf2
    except Exception as e:
        print("infer_shapes warning:", e)
    return new_m, init_map


class Partitioner:
    def __init__(self, model, init_map):
        self.m = model
        self.nodes = list(model.graph.node)
        self.init_map = dict(init_map)
        # include model initializers present in graph
        for i in model.graph.initializer:
            self.init_map[i.name] = numpy_helper.to_array(i)
        self.prod = {}
        for i, n in enumerate(self.nodes):
            for o in n.output:
                self.prod[o] = i
        self.shape_map = {}
        for vi in list(model.graph.input) + list(model.graph.value_info) + list(model.graph.output):
            dims = [d.dim_value for d in vi.type.tensor_type.shape.dim] if vi.type.HasField("tensor_type") else []
            if dims and all(d > 0 for d in dims):
                self.shape_map[vi.name] = dims
        for k, arr in self.init_map.items():
            self.shape_map[k] = list(arr.shape)
        self.in_names = [x.name for x in model.graph.input]
        self.out_names = [x.name for x in model.graph.output]

    def consumers_map(self):
        cons = defaultdict(list)
        for i, n in enumerate(self.nodes):
            for inp in n.input:
                if inp:
                    cons[inp].append(i)
        return cons

    def depends_on(self, src_t: str, anc_t: str) -> bool:
        """Does tensor src_t's computation (transitively) depend on anc_t?"""
        stack = [src_t]
        seen = set()
        steps = 0
        while stack and steps < 50000:
            t = stack.pop()
            if t == anc_t:
                return True
            if t in seen:
                continue
            seen.add(t)
            p = self.prod.get(t)
            if p is not None:
                for inp in self.nodes[p].input:
                    if inp:
                        stack.append(inp)
            steps += 1
        return False

    def find_residual_adds(self) -> list:
        """Identify true residual-stream joins x + f(x) (Pre-LN and Post-LN transformers)."""
        def has_reducemean_anc(t: str) -> bool:
            frontier = [t]
            seen = set()
            for _ in range(6):
                nxt = []
                for x in frontier:
                    if x in seen:
                        continue
                    seen.add(x)
                    pp = self.prod.get(x)
                    if pp is not None:
                        nn = self.nodes[pp]
                        if nn.op_type == "ReduceMean":
                            return True
                        nxt.extend(y for y in nn.input if y and y not in self.init_map)
                frontier = nxt
            return False

        def skip_ok(t: str) -> bool:
            if t in self.in_names and "mask" not in t.lower():
                return True
            p = self.prod.get(t)
            if p is None:
                return False
            op = self.nodes[p].op_type
            if op in ("Add", "Mul", "Sub", "LayerNormalization"):
                sh = self.shape_map.get(t)
                if sh and len(sh) >= 2 and sh[-1] >= 16 and has_reducemean_anc(t):
                    return True
            return False

        in_stream = set(t for t in self.in_names if "mask" not in t.lower())
        # collect all normalization output tensors once
        for n in self.nodes:
            for o in n.output:
                if o and skip_ok(o):
                    in_stream.add(o)
        out = []
        for i, n in enumerate(self.nodes):
            if n.op_type == "Add" and len(n.input) == 2 and n.input[0] and n.input[1]:
                # exclude bias-add inputs from being treated as branch when other is constant
                a, b = n.input
                for skip, branch in ((a, b), (b, a)):
                    if skip in in_stream and branch not in self.init_map and self.depends_on(branch, skip):
                        out.append(i)
                        in_stream.add(n.output[0])
                        break
        return out

    def match_rmsnorms(self) -> list:
        """Recognize decomposed RMSNorm chains and group them into single CPU ops."""
        groups = []
        used_nodes = set()
        n_in_init = self.init_map
        for yi, ny in enumerate(self.nodes):
            if ny.op_type != "Mul" or len(ny.input) != 2:
                continue
            # find weight constant input (1D vector)
            w_idx = None
            for k in (0, 1):
                t = ny.input[k]
                if t in n_in_init and n_in_init[t].ndim == 1 and n_in_init[t].size > 8:
                    w_idx = k
            if w_idx is None:
                continue
            w_arr = n_in_init[ny.input[w_idx]]
            xn = ny.input[1 - w_idx]
            m2 = self.prod.get(xn)
            if m2 is None or self.nodes[m2].op_type != "Mul":
                continue
            ins = self.nodes[m2].input
            div_idx = None
            for k in (0, 1):
                p = self.prod.get(ins[k])
                if p is not None and self.nodes[p].op_type in ("Div", "Reciprocal"):
                    div_idx = k
            if div_idx is None:
                continue
            div_node = self.nodes[self.prod[ins[div_idx]]]
            sqrt_t = div_node.input[1] if div_node.op_type == "Div" else div_node.input[0]
            sp = self.prod.get(sqrt_t)
            if sp is None or self.nodes[sp].op_type != "Sqrt":
                continue
            sqrt_in = self.nodes[sp].input[0]
            ap = self.prod.get(sqrt_in)
            eps = 1e-6
            add_node = None
            rm_t = None
            if ap is not None and self.nodes[ap].op_type == "Add":
                add_node = self.nodes[ap]
                for u in add_node.input:
                    if u in n_in_init and np.asarray(n_in_init[u]).size == 1:
                        eps = float(np.asarray(n_in_init[u]).reshape(-1)[0])
                    else:
                        rm_t = u
            else:
                rm_t = sqrt_in
            rp = self.prod.get(rm_t)
            if rp is None or self.nodes[rp].op_type != "ReduceMean":
                continue
            rm_node = self.nodes[rp]
            sq_t = rm_node.input[0]
            mp = self.prod.get(sq_t)
            if mp is None or self.nodes[mp].op_type != "Mul":
                continue
            sq_node = self.nodes[mp]
            x_t = sq_node.input[0] if sq_node.input[0] == sq_node.input[1] else None
            if x_t is None:
                continue
            # verify x_t reaches xn's other operand
            other_m2_in = ins[1 - div_idx]
            if other_m2_in != x_t:
                continue
            # build group
            grp = {mp, rp}
            if add_node is not None:
                grp.add(ap)
            grp.update({sp, self.prod[ins[div_idx]], m2, yi})
            if not (grp & used_nodes):
                used_nodes |= grp
                groups.append({
                    "nodes": sorted(grp),
                    "input": x_t,
                    "output": ny.output[0],
                    "weight": w_arr.astype(np.float32).copy(),
                    "eps": eps,
                })
        return groups

    def residual_stats(self, cal_feeds: list, residual_idx: list) -> dict:
        import onnxruntime as ort
        extra_names = list({self.nodes[i].output[0] for i in residual_idx})
        m = copy.deepcopy(self.m)
        for nm in extra_names:
            m.graph.output.append(helper.make_tensor_value_info(nm, TensorProto.FLOAT, None))
        so = ort.SessionOptions()
        so.intra_op_num_threads = 8
        sess = ort.InferenceSession(m.SerializeToString(), sess_options=so, providers=["CPUExecutionProvider"])
        max_abs = 0.0
        max_rms_ratio = 0.0
        for feeds in cal_feeds[:4]:
            res = sess.run(extra_names, feeds)
            for arr in res:
                a = np.abs(arr)
                max_abs = max(max_abs, float(a.max()))
                rms = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2))) + 1e-8
                max_rms_ratio = max(max_rms_ratio, float(a.max()) / rms)
        return {"residual_max_abs": max_abs, "max_over_rms": max_rms_ratio, "count": len(extra_names)}
