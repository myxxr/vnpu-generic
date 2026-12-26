"""vnpu generic graph engine for Allwinner A733 / Vivante VIP9000 NPU.

Pure numpy + ctypes (no torch, no onnxruntime needed on the board).
Executes a manifest produced by the vnpu PC compiler:
  - "npu" nodes: pre-compiled NBG subgraphs on the NPU (auto quantization/dequant at boundaries).
  - "cpu" nodes: float32 ONNX/RMSNorm ops evaluated via numpy.
"""
from __future__ import annotations

import ctypes
import json
from pathlib import Path

import numpy as np

FP32, FP16, UINT8, INT8, INT16 = 0, 1, 2, 3, 5
Q_NONE, Q_DFP, Q_AFFINE = 0, 1, 2

_ONNX_TO_NP = {
    1: np.float32, 2: np.uint8, 3: np.int8, 6: np.int64, 7: np.int32,
    9: np.bool_, 10: np.float16, 11: np.float64,
}


class NpuNetwork:
    def __init__(self, lib: ctypes.CDLL, nb_path: Path):
        self.lib = lib
        self.ctx = lib.vn_load(str(nb_path).encode())
        if not self.ctx:
            raise RuntimeError(f"vn_load failed for {nb_path}")
        self.info = json.loads(lib.vn_info_json(self.ctx).decode())
        self._in_views = []
        self._out_views = []
        for spec in self.info["inputs"]:
            ptr = lib.vn_in_ptr(self.ctx, len(self._in_views))
            arr_t = (ctypes.c_uint8 * spec["bytes"]).from_address(ptr)
            self._in_views.append(np.ctypeslib.as_array(arr_t))
        for spec in self.info["outputs"]:
            ptr = lib.vn_out_ptr(self.ctx, len(self._out_views))
            arr_t = (ctypes.c_uint8 * spec["bytes"]).from_address(ptr)
            self._out_views.append(np.ctypeslib.as_array(arr_t))

    def feed(self, idx: int, arr: np.ndarray) -> None:
        spec = self.info["inputs"][idx]
        fmt, qf, fp, scale, zp = spec["fmt"], spec["qf"], spec["fp"], spec["scale"], spec["zp"]
        x = np.asarray(arr, dtype=np.float32).ravel()
        if x.size != spec["count"]:
            raise ValueError(f"input {idx} size {x.size} != expected {spec['count']}")
        if fmt == INT16:
            if qf == Q_DFP:
                q = np.clip(np.rint(x * float(2.0 ** fp)), -32768, 32767).astype("<i2")
            elif qf == Q_AFFINE:
                q = np.clip(np.rint(x / scale + zp), -32768, 32767).astype("<i2")
            else:
                q = np.clip(np.rint(x), -32768, 32767).astype("<i2")
            self._in_views[idx][:] = np.frombuffer(q.tobytes(), dtype=np.uint8)
        elif fmt == FP16:
            # clamp huge mask constants (e.g. -1e38) to finite FP16 values to avoid -inf corruption on NPU
            xc = np.clip(np.asarray(arr, dtype=np.float32).ravel(), -60000.0, 60000.0)
            raw = xc.astype("<f2").tobytes()
            self._in_views[idx][:] = np.frombuffer(raw, dtype=np.uint8)
        elif fmt == FP32:
            raw = np.asarray(arr, dtype="<f4").ravel().tobytes()
            self._in_views[idx][:] = np.frombuffer(raw, dtype=np.uint8)
        elif fmt == INT8:
            s = float(2.0 ** fp) if qf == Q_DFP else scale
            q = np.clip(np.rint(x * (1.0 / s) if qf != Q_NONE else x) + (zp if qf == Q_AFFINE else 0), -128, 127).astype(np.int8)
            self._in_views[idx][:] = q.view(np.uint8)
        elif fmt == UINT8:
            s = float(2.0 ** fp) if qf == Q_DFP else scale
            q = np.clip(np.rint(x * (1.0 / s) if qf != Q_NONE else x) + (zp if qf == Q_AFFINE else 0), 0, 255).astype(np.uint8)
            self._in_views[idx][:] = q
        else:
            raise RuntimeError(f"unsupported input fmt {fmt}")

    def read(self, idx: int, logical_shape=None) -> np.ndarray:
        spec = self.info["outputs"][idx]
        fmt, qf, fp, scale, zp = spec["fmt"], spec["qf"], spec["fp"], spec["scale"], spec["zp"]
        raw = self._out_views[idx]
        if fmt == INT16:
            q = np.frombuffer(raw.tobytes(), dtype="<i2").astype(np.float32)
            out = q / float(2.0 ** fp) if qf == Q_DFP else (q - zp) * scale
        elif fmt == FP16:
            out = np.frombuffer(raw.tobytes(), dtype="<f2").astype(np.float32)
        elif fmt == FP32:
            out = np.frombuffer(raw.tobytes(), dtype="<f4").astype(np.float32).copy()
        elif fmt == INT8:
            q = raw.view(np.int8).astype(np.float32)
            out = (q - zp) * scale if qf == Q_AFFINE else q / float(2.0 ** fp)
        elif fmt == UINT8:
            out = (raw.astype(np.float32) - zp) * scale if qf == Q_AFFINE else raw.astype(np.float32)
        else:
            raise RuntimeError(f"unsupported output fmt {fmt}")
        if logical_shape is not None and int(np.prod(logical_shape)) == out.size:
            out = out.reshape(tuple(logical_shape))
        return out

    def run(self) -> None:
        if self.lib.vn_run(self.ctx) != 0:
            raise RuntimeError("vn_run failed")


class GraphEngine:
    def __init__(self, model_dir: str | Path, lib_path: str | Path | None = None):
        self.dir = Path(model_dir)
        manifest_path = self.dir / "manifest.json"
        if not manifest_path.is_file():
            manifest_path = self.dir / "model_dir" / "manifest.json"
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        so = Path(lib_path) if lib_path else self.dir / "libvnpu.so"
        if not so.is_file():
            so = Path(__file__).resolve().parent / "libvnpu.so"
        self.lib = ctypes.CDLL(str(so))
        self.lib.vn_load.argtypes = [ctypes.c_char_p]
        self.lib.vn_load.restype = ctypes.c_void_p
        self.lib.vn_info_json.argtypes = [ctypes.c_void_p]
        self.lib.vn_info_json.restype = ctypes.c_char_p
        self.lib.vn_in_ptr.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.lib.vn_in_ptr.restype = ctypes.c_void_p
        self.lib.vn_out_ptr.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.lib.vn_out_ptr.restype = ctypes.c_void_p
        self.lib.vn_run.argtypes = [ctypes.c_void_p]
        self.lib.vn_free.argtypes = [ctypes.c_void_p]

        self.subs = {s["id"]: s for s in self.manifest["subgraphs"]}
        self.nets = {}
        for s in self.manifest["subgraphs"]:
            self.nets[s["id"]] = NpuNetwork(self.lib, self.dir / s["nb"])
        npz = np.load(str(self.dir / "constants.npz"))
        self.consts = {k: npz[k] for k in npz.files}

    def _resolve_inputs(self, node: dict, tensors: dict) -> list[np.ndarray]:
        out = []
        for item in node["inputs"]:
            if isinstance(item, dict) and "c" in item:
                out.append(self.consts[item["c"]])
            else:
                out.append(tensors[item])
        return out

    def run(self, feeds: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        tensors = dict(feeds)
        for m_in in self.manifest.get("model_inputs", []):
            nm = m_in["name"]
            shp = m_in.get("shape")
            if nm in tensors and shp and all(int(d) > 0 for d in shp):
                arr = tensors[nm]
                if tuple(arr.shape) != tuple(shp) and int(np.prod(shp)) == arr.size:
                    tensors[nm] = arr.reshape(tuple(shp))
        for node in self.manifest["nodes"]:
            if node["kind"] == "npu":
                s = self.subs[node["id"]]
                net = self.nets[node["id"]]
                for k, tname in enumerate(s["inputs"]):
                    net.feed(k, tensors[tname])
                net.run()
                for k, tname in enumerate(s["outputs"]):
                    tensors[tname] = net.read(k, s["output_shapes"][k])
            else:
                vals = self._resolve_inputs(node, tensors)
                outs = exec_cpu_op(node["op"], vals, node.get("attrs", {}))
                if not isinstance(outs, (list, tuple)):
                    outs = [outs]
                for name, val in zip(node["outputs"], outs):
                    tensors[name] = val
        names = self.manifest["model_output_names"]
        return {n: tensors[n] for n in names}


def exec_cpu_op(op: str, vals: list[np.ndarray], attrs: dict):
    if op == "Add": return vals[0] + vals[1]
    if op == "Sub": return vals[0] - vals[1]
    if op == "Mul": return vals[0] * vals[1]
    if op == "Div": return vals[0] / vals[1]
    if op == "Pow": return np.power(vals[0], vals[1])
    if op == "Maximum": return np.maximum(vals[0], vals[1])
    if op == "Minimum": return np.minimum(vals[0], vals[1])
    if op == "Neg": return -vals[0]
    if op == "Abs": return np.abs(vals[0])
    if op == "Sqrt": return np.sqrt(vals[0])
    if op == "Exp": return np.exp(vals[0])
    if op == "Relu": return np.maximum(vals[0], 0.0)
    if op == "LeakyRelu": return np.where(vals[0] >= 0, vals[0], vals[0] * float(attrs.get("alpha", 0.01)))
    if op == "Celu":
        a = float(attrs.get("alpha", 1.0))
        x = vals[0]
        return np.maximum(0.0, x) + np.minimum(0.0, a * (np.exp(x / a) - 1.0))
    if op == "HardSigmoid":
        return np.clip(float(attrs.get("alpha", 0.2)) * vals[0] + float(attrs.get("beta", 0.5)), 0.0, 1.0)
    if op == "BatchNormalization":
        x, s, b, m, v = vals[:5]
        eps = float(attrs.get("epsilon", 1e-5))
        shp = [1, x.shape[1]] + [1] * (x.ndim - 2)
        return (x - m.reshape(shp)) / np.sqrt(v.reshape(shp) + eps) * s.reshape(shp) + b.reshape(shp)
    if op == "InstanceNormalization":
        x, s, b = vals[:3]
        eps = float(attrs.get("epsilon", 1e-5))
        mean = np.mean(x, axis=[2, 3], keepdims=True) if x.ndim == 4 else np.mean(x, axis=-1, keepdims=True)
        var = np.mean((x - mean) ** 2, axis=[2, 3], keepdims=True) if x.ndim == 4 else np.mean((x - mean) ** 2, axis=-1, keepdims=True)
        shp = [1, x.shape[1]] + [1] * (x.ndim - 2)
        return (x - mean) / np.sqrt(var + eps) * s.reshape(shp) + b.reshape(shp)
    if op == "Sigmoid": return 1.0 / (1.0 + np.exp(-vals[0]))
    if op == "Tanh": return np.tanh(vals[0])
    if op == "Identity": return vals[0]
    if op == "Clip":
        lo = float(vals[1]) if len(vals) > 1 else attrs.get("min", -np.inf)
        hi = float(vals[2]) if len(vals) > 2 else attrs.get("max", np.inf)
        return np.clip(vals[0], lo, hi)
    if op == "Softmax":
        axis = int(attrs.get("axis", -1))
        x = vals[0]
        m = np.max(x, axis=axis, keepdims=True)
        e = np.exp(x - m)
        return e / np.sum(e, axis=axis, keepdims=True)
    if op == "RMSNorm":
        x, w = vals[0], vals[1]
        eps = float(attrs.get("eps", 1e-6))
        v = np.mean(x * x, axis=-1, keepdims=True, dtype=np.float32)
        return (x * (1.0 / np.sqrt(v + eps))) * w
    if op == "LayerNormalization":
        x = vals[0]
        scale = vals[1]
        bias = vals[2] if len(vals) > 2 and vals[2] is not None else 0.0
        axis = int(attrs.get("axis", -1))
        eps = float(attrs.get("eps", 1e-5))
        mean = np.mean(x, axis=axis, keepdims=True)
        var = np.mean((x - mean) ** 2, axis=axis, keepdims=True)
        return (x - mean) / np.sqrt(var + eps) * scale + bias
    if op == "MatMul":
        return np.matmul(vals[0], vals[1])
    if op == "Gemm":
        a, b = vals[0], vals[1]
        if attrs.get("transA", 0): a = np.swapaxes(a, -2, -1)
        if attrs.get("transB", 0): b = np.swapaxes(b, -2, -1)
        res = float(attrs.get("alpha", 1.0)) * np.matmul(a, b)
        if len(vals) > 2 and vals[2] is not None:
            res = res + float(attrs.get("beta", 1.0)) * vals[2]
        return res
    if op == "Transpose":
        perm = attrs.get("perm")
        return np.transpose(vals[0], axes=perm) if perm is not None else np.transpose(vals[0], axes=list(reversed(range(vals[0].ndim))))
    if op == "Reshape":
        shape = [int(d) for d in np.asarray(vals[1]).tolist()]
        x = vals[0]
        shape = [x.shape[i] if d == 0 else d for i, d in enumerate(shape)]
        return np.reshape(x, tuple(shape))
    if op == "Concat":
        return np.concatenate(vals, axis=int(attrs.get("axis", 0)))
    if op == "Unsqueeze":
        axes = attrs.get("axes")
        if axes is None and len(vals) > 1:
            axes = np.asarray(vals[1]).tolist()
        x = vals[0]
        return np.expand_dims(x, axis=tuple(int(a) for a in axes))
    if op == "Squeeze":
        axes = attrs.get("axes")
        if axes is None and len(vals) > 1:
            axes = np.asarray(vals[1]).tolist()
        return np.squeeze(vals[0], axis=tuple(int(a) for a in axes)) if axes is not None else np.squeeze(vals[0])
    if op == "Slice":
        starts = attrs.get("starts")
        ends = attrs.get("ends")
        axes = attrs.get("axes")
        steps = attrs.get("steps")
        if len(vals) > 1 and vals[1] is not None:
            starts = np.asarray(vals[1]).tolist()
        if len(vals) > 2 and vals[2] is not None:
            ends = np.asarray(vals[2]).tolist()
        if len(vals) > 3 and vals[3] is not None:
            axes = np.asarray(vals[3]).tolist()
        if len(vals) > 4 and vals[4] is not None:
            steps = np.asarray(vals[4]).tolist()
        if axes is None:
            axes = list(range(len(starts)))
        if steps is None:
            steps = [1] * len(starts)
        ndim = vals[0].ndim
        sl = [slice(None)] * ndim
        for s, e, ax, st in zip(starts, ends, axes, steps):
            ax = int(ax) % ndim
            s_i = None if s <= -2147483648 else int(s)
            e_i = None if (e >= 2147483647 or e == 9223372036854775807) else int(e)
            sl[ax] = slice(s_i, e_i, int(st))
        return vals[0][tuple(sl)]
    if op == "Gather":
        axis = int(attrs.get("axis", 0))
        return np.take(vals[0], np.asarray(vals[1], dtype=np.int64), axis=axis)
    if op == "Shape":
        return np.array(vals[0].shape, dtype=np.int64)
    if op == "Cast":
        return vals[0].astype(_ONNX_TO_NP.get(int(attrs.get("to", 1)), np.float32))
    if op == "Expand":
        return np.broadcast_to(vals[0], tuple(int(d) for d in np.asarray(vals[1]).tolist())).copy()
    if op in ("ReduceMean", "ReduceSum"):
        axes = attrs.get("axes")
        keepdims = bool(attrs.get("keepdims", 1))
        if len(vals) > 1 and vals[1] is not None:
            axes = np.asarray(vals[1]).tolist()
        axes_t = tuple(int(a) for a in axes) if axes is not None else None
        if op == "ReduceMean":
            return np.mean(vals[0], axis=axes_t, keepdims=keepdims)
        return np.sum(vals[0], axis=axes_t, keepdims=keepdims)
    if op == "Flatten":
        x = vals[0]
        axis = int(attrs.get("axis", 1)) % (x.ndim + 1) if x.ndim > 0 else 0
        axis = min(axis, x.ndim)
        left = int(np.prod(x.shape[:axis])) if axis > 0 else 1
        right = int(np.prod(x.shape[axis:])) if axis < x.ndim else 1
        return x.reshape(left, right)
    if op == "ArgMax":
        axis = int(attrs.get("axis", -1))
        keepdims = bool(attrs.get("keepdims", 1))
        r = np.argmax(vals[0], axis=axis)
        return (np.expand_dims(r, axis=axis) if keepdims else r).astype(np.int64)
    if op == "ArgMin":
        axis = int(attrs.get("axis", -1))
        keepdims = bool(attrs.get("keepdims", 1))
        r = np.argmin(vals[0], axis=axis)
        return (np.expand_dims(r, axis=axis) if keepdims else r).astype(np.int64)
    if op == "Log": return np.log(vals[0])
    if op == "Floor": return np.floor(vals[0])
    if op == "Ceil": return np.ceil(vals[0])
    if op == "Size": return np.array(vals[0].size, dtype=np.int64)
    if op == "Range":
        s, l, d = [float(np.asarray(v).reshape(-1)[0]) for v in vals[:3]]
        out = np.arange(s, l, d, dtype=np.float32)
        return out.astype(np.int64) if all(v == int(v) for v in (s, l, d)) else out
    if op == "ReduceL2":
        axes = attrs.get("axes")
        keepdims = bool(attrs.get("keepdims", 1))
        if len(vals) > 1 and vals[1] is not None:
            axes = np.asarray(vals[1]).tolist()
        axes_t = tuple(int(a) for a in axes) if axes is not None else None
        return np.sqrt(np.sum(vals[0] ** 2, axis=axes_t, keepdims=keepdims))
    if op == "Resize":
        x = vals[0]
        sizes, scales = None, None
        if len(vals) > 3 and vals[3] is not None and np.asarray(vals[3]).size:
            sizes = [int(d) for d in np.asarray(vals[3]).reshape(-1).tolist()]
        elif len(vals) > 2 and vals[2] is not None and np.asarray(vals[2]).size:
            scales = np.asarray(vals[2], dtype=np.float64).reshape(-1).tolist()
        mode = str(attrs.get("mode", "nearest"))
        ct = str(attrs.get("coordinate_transformation_mode", "half_pixel"))
        out_shape = sizes if sizes is not None else [int(round(s * sc)) for s, sc in zip(x.shape, scales)]
        def pos_arr(o, i):
            if ct == "align_corners":
                p = np.linspace(0, i - 1, o) if o > 1 else np.zeros(1)
            elif ct == "half_pixel":
                p = np.maximum((np.arange(o) + 0.5) * (i / float(o)) - 0.5, 0.0)
            else:
                p = np.arange(o) * (i / float(o))
            return np.clip(p, 0.0, float(i - 1))
        if mode == "nearest":
            out = x
            for d in range(x.ndim):
                if x.shape[d] != out_shape[d]:
                    ix = np.floor(pos_arr(out_shape[d], x.shape[d])).astype(int)
                    out = np.take(out, ix, axis=d)
            return out
        h0, w0, oh, ow = x.shape[-2], x.shape[-1], out_shape[-2], out_shape[-1]
        py, px = pos_arr(oh, h0), pos_arr(ow, w0)
        y0, y1 = np.floor(py).astype(int), np.minimum(np.floor(py).astype(int) + 1, h0 - 1)
        x0, x1 = np.floor(px).astype(int), np.minimum(np.floor(px).astype(int) + 1, w0 - 1)
        wy = (py - y0)[:, None]
        wx = (px - x0)[None, :]
        xf = x.reshape((-1, h0, w0))
        Ia = xf[:, y0[:, None], x0[None, :]]
        Ib = xf[:, y0[:, None], x1[None, :]]
        Ic = xf[:, y1[:, None], x0[None, :]]
        Id = xf[:, y1[:, None], x1[None, :]]
        out = Ia * (1 - wy) * (1 - wx) + Ib * (1 - wy) * wx + Ic * wy * (1 - wx) + Id * wy * wx
        return out.reshape(tuple(out_shape)).astype(x.dtype)
    if op == "Where":
        return np.where(vals[0], vals[1], vals[2])
    if op == "Equal":
        return np.equal(vals[0], vals[1])
    if op == "NotEqual":
        return np.not_equal(vals[0], vals[1])
    if op == "Less":
        return np.less(vals[0], vals[1])
    if op == "Greater":
        return np.greater(vals[0], vals[1])
    if op == "LessOrEqual":
        return np.less_equal(vals[0], vals[1])
    if op == "GreaterOrEqual":
        return np.greater_equal(vals[0], vals[1])
    if op == "And":
        return np.logical_and(vals[0], vals[1])
    if op == "Or":
        return np.logical_or(vals[0], vals[1])
    if op == "Xor":
        return np.logical_xor(vals[0], vals[1])
    if op == "Not":
        return np.logical_not(vals[0])
    if op == "ConstantOfShape":
        shp = [int(d) for d in np.asarray(vals[0]).tolist()]
        fill = attrs.get("fill_value", 0.0)
        dtype = np.int64 if isinstance(fill, int) and not isinstance(fill, bool) else np.float32
        return np.full(shp, fill, dtype=dtype)
    if op == "Erf":
        # Abramowitz & Stegun 7.1.26 error function approximation (|err| <= 1.5e-7), vectorized numpy
        x = np.asarray(vals[0], dtype=np.float64)
        sign = np.sign(x)
        ax = np.abs(x)
        t = 1.0 / (1.0 + 0.3275911 * ax)
        poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t
        y = 1.0 - poly * np.exp(-ax * ax)
        return (sign * y).astype(np.float32)
    if op == "Gelu":
        x = vals[0]
        c = 0.7978845608028654 * (x + 0.044715 * (x * x * x))
        return 0.5 * x * (1.0 + np.tanh(c))
    if op == "ReduceMax":
        axes = attrs.get("axes")
        keepdims = bool(attrs.get("keepdims", 1))
        if len(vals) > 1 and vals[1] is not None:
            axes = np.asarray(vals[1]).tolist()
        axes_t = tuple(int(a) for a in axes) if axes is not None else None
        return np.max(vals[0], axis=axes_t, keepdims=keepdims)
    if op == "Pad":
        x = vals[0]
        pads = attrs.get("pads")
        if len(vals) > 1 and vals[1] is not None:
            pads = np.asarray(vals[1]).tolist()
        const_val = attrs.get("constant_value", 0.0)
        if len(vals) > 2 and vals[2] is not None:
            const_val = vals[2].item() if vals[2].size == 1 else vals[2]
        n = len(pads) // 2
        pw = [(int(pads[i]), int(pads[i + n])) for i in range(n)]
        return np.pad(x, pw, mode="constant", constant_values=const_val)
    if op == "Tile":
        reps = np.asarray(vals[1]).tolist() if len(vals) > 1 else attrs.get("repeats", [1])
        return np.tile(vals[0], [int(r) for r in reps])
    if op == "Split":
        x = vals[0]
        axis = int(attrs.get("axis", 0))
        n_out = int(attrs.get("num_outputs", len(x) and x.shape[axis] or 0))
        split_attr = attrs.get("split")
        if len(vals) > 1 and vals[1] is not None:
            splits = np.asarray(vals[1]).tolist()
        elif split_attr:
            splits = [int(s) for s in split_attr]
        else:
            total = x.shape[axis]
            k = int(attrs.get("num_outputs", 1))
            splits = [total // k] * k
        offsets = np.cumsum([0] + [int(s) for s in splits])[:-1]
        return [np.take(x, range(off, off + int(s)), axis=axis) for off, s in zip(offsets, splits)]
    if op == "Mean":
        return sum(vals) / float(len(vals))
    if op == "Sum":
        out = vals[0]
        for v in vals[1:]:
            out = out + v
        return out
    if op == "CumSum":
        axis = attrs.get("axis", 0)
        if len(vals) > 1 and vals[1] is not None:
            axis = int(np.asarray(vals[1]).reshape(-1)[0])
        return np.cumsum(vals[0], axis=int(axis))
    raise NotImplementedError(f"CPU operator not implemented: {op}")
