# vnpu：面向全志 A733（Vivante VIP9000）的模型通用 NPU 推理引擎

`vnpu` 是一个面向香橙派 4 Pro（全志 A733，Vivante VIP9000 NANODI+）的**模型无关**混合推理引擎原型，包含：

1. **PC 端自动切图与并行编译器（`compiler/`）**：输入一个固定 batch=1、静态形状的 ONNX 模型，自动完成：
   - 常量折叠（含用 ORT 实测值消除带符号维度名的 `Shape→Gather→Concat` 动态形状链）与恒等 `Identity/Cast` 旁路、死代码消除；
   - 自动识别残差流连接（`x + F(x)`，兼容 Pre-LN 与 Post-LN）与分解式 RMSNorm 结构；
   - 根据模型校准样本的残差激活统计，在两种策略中**自动选择**（也可手动指定）：
     - `greedy`：适合普通编码器（如 MiniLM/BERT）。把所有连续 NPU 算子合并成最少的大子图，几乎整张图上 NPU；
     - `residual_hybrid`：适合残差流含巨激活值（~6500）的模型（如 Qwen 系）。自动把主层 RMSNorm 和残差 `Add` 留给 CPU FP32 执行，切出纯矩阵段交给 NPU；
   - 在 PC 端用 **onnxruntime 跑原始 FP32 模型**，自动截取每个 NPU 子图的边界输入张量作为 ACUITY 量化校准集，并保存模型期望输出供板端精度核验；
   - **多进程并行**调用 ACUITY `pegasus` 编译所有子图 NBG（支持 `int16 dynamic_fixed_point` 或 `uint8 asymmetric_affine`）。
2. **板端通用执行引擎（`runtime/`）**：完全模型无关，不针对任何特定模型写死层数或形状：
   - 通用 C 运行库 `libvnpu.so`（基于 VIPLite）：加载任意 `.nb`（支持 **1～16 个输入、1～16 个输出**），自动查询 `FP32 / FP16 / INT16 / INT8 / UINT8` 格式、定点位置 `fl`、仿射 `scale / zero_point`，在 C 层完成 buffer 分配、prepare 与执行；
   - Python 图执行器 `GraphEngine`（仅需 `numpy` + 标准库 `ctypes`，板端无需 PyTorch / onnxruntime）：按 manifest 拓扑计划执行子图，自动在 NPU 边界做输入量化与输出反量化；CPU 节点由内置 numpy 算子解释器执行（支持 `RMSNorm`、`LayerNormalization`、`Add/Sub/Mul/Div`、`MatMul/Gemm`、`Softmax`、`Slice/Concat/Reshape/Gather/Transpose`、`Cast/Shape` 等常用编码器算子）。

## 预编译成品下载（免 ACUITY、免 x86 编译）

已经帮你把 ARM64 引擎和 3 个常用模型编译打包好放在 **[GitHub Releases](https://github.com/myxxr/vnpu-generic/releases/tag/v1.0.0-prebuilt)**：

1. **[vnpu-engine-arm64-prebuilt.tar.gz](https://github.com/myxxr/vnpu-generic/releases/download/v1.0.0-prebuilt/vnpu-engine-arm64-prebuilt.tar.gz)**：预编译板端运行库 `libvnpu.so` + `engine.py` + `benchmark.py`。
2. **[minilm-l12-int16-prebuilt.tar.gz](https://github.com/myxxr/vnpu-generic/releases/download/v1.0.0-prebuilt/minilm-l12-int16-prebuilt.tar.gz)**：MiniLM-L12 int16 成品包（自带精度自检基准，约 37MB）。
3. **[resnet18-uint8-prebuilt.tar.gz](https://github.com/myxxr/vnpu-generic/releases/download/v1.0.0-prebuilt/resnet18-uint8-prebuilt.tar.gz)**：ResNet-18 uint8 成品包（约 8MB，自带 Top-1 对比）。
4. **[bge-m3-int16-prebuilt.tar.gz](https://github.com/myxxr/vnpu-generic/releases/download/v1.0.0-prebuilt/bge-m3-int16-prebuilt.tar.gz)**：BGE-M3 int16 成品包（约 1.3GB，已含嵌入常量表，无需另下 2.2GB 权重）。

在香橙派 4 Pro 上解压后**直接一键自检精度与速度**（以 MiniLM 为例，其他换包名即可）：

```bash
sudo apt-get install -y python3-numpy
tar -xzf vnpu-engine-arm64-prebuilt.tar.gz
tar -xzf minilm-l12-int16-prebuilt.tar.gz
python3 runtime/benchmark.py ./minilm --lib runtime/libvnpu.so --loops 20

# ResNet-18 加 --classify 查看 Top-1 分类一致率：
python3 runtime/benchmark.py ./resnet18 --lib runtime/libvnpu.so --classify --loops 50
# BGE-M3：
python3 runtime/benchmark.py ./bge_m3 --lib runtime/libvnpu.so --loops 10
```

若跨系统版本导致预编译 `.so` 不能加载，运行 `runtime/build.sh` 可在 1 秒内用本机 gcc 重新编译。在自己的 Python 代码中调用：`from engine import GraphEngine`（把 `runtime/` 加入 `PYTHONPATH`）。

## 实测效果（同一套板端引擎二进制与 Python 代码，零模型专属修改）

| 模型 | 自动策略 | NPU 子图数 | 与 FP32 余弦相似度 | 延迟 |
|---|---|---|---|---|
| `paraphrase-multilingual-MiniLM-L12-v2`（seq=128，BERT 架构） | `greedy`（残差极值约 202 < 阈值） | **1**（整图一个 NBG，37.1MB） | **均值 0.9980**（0.9978–0.9983） | **约 74 ms/条** |
| `Qwen/Qwen3-Embedding-0.6B`（seq=512，RMSNorm/SwiGLU/GQA） | `residual_hybrid`（残差极值约 6848 > 阈值，自动隔离 57 个 RMSNorm + 56 个残差 Add 到 CPU） | **56**（共 815.8MB） | **last-token 句向量余弦均值约 0.9965**（0.9950–0.9971）；官方 2×2 矩阵 `[[0.7621,0.1526],[0.1428,0.5933]]` | **约 10.1～11.0 s/512-token 窗口**（加载 56 NBG 仅 2s） |

> 注：Qwen 的 56 个子图由编译器从**单份完整 28 层 ONNX** 自动切出，6 路并行编译耗时约 7.5 分钟。`benchmark.py` 默认计算模型全输出张量余弦，传入 `--pool last` 可对 `[1, seq, hidden]` 输出取最后一行句向量评估余弦（短文本因大量 pad 行，整行全张量余弦约 0.91 而 last-token 句向量余弦约 0.9965）。

## 已验证模型矩阵（同一套引擎代码，跨架构实测）

| 模型 | 架构族 | 输入 | 量化/策略 | 精度（vs FP32） | 延迟（128-token / 224x224） |
|---|---|---|---|---|---|
| **BGE-M3** (`BAAI/bge-m3`) | XLM-RoBERTa-large（24 层，1024 维） | `input_ids`, `attention_mask`（官方 ONNX 直接输出 `sentence_embedding`） | int16，`greedy`（1 主模型 NBG + 3 小 NBG） | CLS 句向量余弦 **0.969–0.986**（均值 ~0.98） | **约 518 ms/条** |
| **ResNet-18**（`Xenova/resnet-18`） | 视觉 CNN 分类 | `pixel_values` [1,3,224,224] | **uint8** `asymmetric_affine`，2 子图 | logits 余弦 **0.9975**，Top-1 全中 | **平均 4.89 ms/张** |
| **MiniLM-L6**（`all-MiniLM-L6-v2`） | BERT 6 层 | `input_ids` 等标准 HF 输入 | int16，自动切分 | 隐藏态余弦 **0.9845** | **约 28.6 ms/条** |
| **multilingual-e5-small** | XLM-RoBERTa 12 层 | `input_ids` 等标准 HF 输入 | int16，1 个 NPU 子图 | 隐藏态余弦 **0.9943** | **约 43.7 ms/条** |
| **MiniLM-L12** | BERT 12 层 | `emb` 特征输入 | int16，1 个 NPU 子图 | 余弦 **0.9980** | **约 74 ms/条** |
| **Qwen3-Embedding-0.6B** | Qwen3 28 层 | `emb` 特征输入 | 自动切 `residual_hybrid`（56 子图） | last-token 余弦 **0.9963** | 约 10 s / 512-token 窗口 |

以上结果均已在香橙派 4 Pro（全志 A733）上实测。通用引擎还支持处理标准 HuggingFace 导出的 `input_ids`/`attention_mask` ONNX（嵌入 `Gather` 与布尔掩码节点自动留 CPU 执行，超大负掩码常数如 `-3.4e38` 自动等价规整为 `-10000` 以保护 int16 量化刻度）。

## 目录结构

```text
compiler/
  onnx_partition.py    # ONNX 简化/常量折叠/残差与 RMSNorm 结构识别
  build_pipeline.py    # 策略选择、连续拓扑段切分、ORT 校准与期望输出生成、manifest 生成
  acuity_compile.py    # 子图 NBG 多进程并行编译（ACUITY pegasus）
runtime/
  vnpu_runtime.c       # 通用 VIPLite C 运行库源码
  build.sh             # 板端 gcc 编译脚本 -> libvnpu.so
  engine.py            # 通用 numpy 图执行器 + 自动 NPU 量化边界转换
  benchmark.py         # 通用基准测试（自动对比 expected_outputs.npz 并测延迟）
```

## 快速开始

### 1. PC 端生成模型包（在 ACUITY 6.30.22 容器或 chroot 内执行）

准备一个 `.npz` 校准输入文件（键名为模型 ONNX 输入名，值为按第 0 维堆叠的多个校准样本数组），例如文本模型用 `(emb, add_mask)` 或 `(emb, attn_mask)` 的校准输入。

```bash
# 1) 自动切图与校准数据生成
python3 compiler/build_pipeline.py \
  --model your_model.onnx \
  --cal-inputs your_cal_inputs.npz \
  --out-dir bundle_out \
  --policy auto --max-cal 8 --qtype int16

# 2) 并行编译全部子图 NBG（环境变量 ACUITY_PATH、VIV_SDK 指向 SDK）
export ACUITY_PATH=/root/acuity-toolkit-whl-6.30.22/bin
export VIV_SDK=/root/Vivante_IDE/VivanteIDE5.11.0/cmdtools
python3 compiler/acuity_compile.py --bundle bundle_out --workers 6 --iterations 8
```

编译完成后 `bundle_out/` 里包含：
- `manifest.json`、`constants.npz`
- `nbg/sg*.nb`
- `cal_inputs.npz`、`expected_outputs.npz`（用于在板端一键自检精度与速度）

### 2. 开发板运行

把 `bundle_out` 整个目录传到开发板（如 `~/vnpu_models/my_model`），并在开发板编译一次通用 C 库：

```bash
cd runtime && bash build.sh
python3 benchmark.py ~/vnpu_models/my_model --lib ./libvnpu.so --loops 20
```

在 Python 中直接调用（`feeds` 的键与原始 ONNX 输入名一致，值为 numpy 数组）：

```python
from engine import GraphEngine
eng = GraphEngine("/home/myxxr/vnpu_models/my_model", lib_path="./libvnpu.so")
outputs = eng.run({"emb": emb_np, "attn_mask": mask_np})
```

## 设计要点与已知边界

- **ACUITY 命名坑规避**：切图后子图的输入/输出统一重命名为 `vn_in_0`、`vn_out_0`（实测 ACUITY 匹配器对 `in0` 这类名称存在匹配异常），每个子图独立目录保存内联权重 ONNX，避免外部权重文件相互覆盖。
- **重复输入槽**：同一张量同时作为某节点两个输入（如 `x*x`）的子图片段由原始连续段切分保留，仅去除无关紧要的中间插入节点，避免打断 ACUITY 的 LayerNorm 融合模式识别。
- **精度敏感节点保护**：单张量单尺度 int16 无法兼顾 ~6500 的残差巨激活和 ~0.4 的正常残差信号；`residual_hybrid` 通过 CPU FP32 传递残差主干解决。
- **适用模型范围**：当前针对**静态形状、固定序列长度的一次前向模型**（文本编码器、Embedding、分类模型等）。不内置自回归 KV-cache 解码器；对超长文本的分块池化由上层应用自行处理。

## 许可

MIT License。Qwen 模型权重遵循 Apache-2.0，MiniLM 模型权重遵循其上游 Apache-2.0，Allwinner ACUITY 工具链遵循全志专有许可，均不包含在本仓库内。
