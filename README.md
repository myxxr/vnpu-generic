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

## 场景预编译成品包 v1.1.0（NPU 真正擅长的场景，解压零参数直接跑）

在 **[v1.1.0-prebuilt Release](https://github.com/myxxr/vnpu-generic/releases/tag/v1.1.0-prebuilt)** 中我们提供了一批 NPU 优势场景的端到端自包含预编译包（每个包解压后都自带 `runtime/`、`examples/`、`models/`、`assets/`）：

| 预编译包 | 场景与模型 | 实测延迟（香橙派 4 Pro） | 端到端业务实测指标 |
|---|---|---|---|
| [vnpu-engine-arm64-prebuilt-v1.1.tar.gz](https://github.com/myxxr/vnpu-generic/releases/download/v1.1.0-prebuilt/vnpu-engine-arm64-prebuilt-v1.1.tar.gz) | 仅通用引擎 + 全部示例脚本（约 26KB） | — | 配合其他模型包或自编译模型使用 |
| [yolov8n-uint8-prebuilt.tar.gz](https://github.com/myxxr/vnpu-generic/releases/download/v1.1.0-prebuilt/yolov8n-uint8-prebuilt.tar.gz) | YOLOv8n COCO 80 类目标检测（uint8，**1 个 NBG 3.7MB**） | **约 31 ms/张** | 测试图检出 bus+person，命中类别全对、框 IoU 约 0.88–0.93 |
| [yolov8n-pose-uint8-prebuilt.tar.gz](https://github.com/myxxr/vnpu-generic/releases/download/v1.1.0-prebuilt/yolov8n-pose-uint8-prebuilt.tar.gz) | YOLOv8n-pose 17 关键点姿态估计（uint8，**1 个 NBG 3.1MB**） | **约 33–37 ms/张** | 输出余弦 0.9998，关键点像素位置与 FP32 高度吻合 |
| [face-gate-int16-prebuilt.tar.gz](https://github.com/myxxr/vnpu-generic/releases/download/v1.1.0-prebuilt/face-gate-int16-prebuilt.tar.gz) | SCRFD-2.5G 人脸检测 + MobileFaceNet 识别 1:N 门禁（int16，各 **1 个 NBG**） | 检测 **约 26–29 ms** + 特征 **约 5.3 ms/脸** | 特征向量余弦 **0.99999**；两张 6 人合照均 **6/6 人脸检出且识别身份与 FP32 完全一致** |
| [clip-vision-int16-prebuilt.tar.gz](https://github.com/myxxr/vnpu-generic/releases/download/v1.1.0-prebuilt/clip-vision-int16-prebuilt.tar.gz) | CLIP ViT-B/32 视觉编码器（int16，2 个 NBG） | **约 68–70 ms/张** | 图像向量余弦 **0.99997**，零样本分类 Top-1 **6/6 与 FP32 一致**；支持以图搜图 |
| [bge-base-zh-int16-prebuilt.tar.gz](https://github.com/myxxr/vnpu-generic/releases/download/v1.1.0-prebuilt/bge-base-zh-int16-prebuilt.tar.gz) | bge-base-zh-v1.5 中文语义向量（int16，**1 个 NBG 137.8MB**） | **约 116–124 ms/条**（seq=128） | 中文检索 Top-1 **5/5 与 FP32 一致**，第一名与第二名相似度差距大（0.55–0.74 vs 0.27–0.42） |
| [ocr-det-uint8-prebuilt.tar.gz](https://github.com/myxxr/vnpu-generic/releases/download/v1.1.0-prebuilt/ocr-det-uint8-prebuilt.tar.gz) | PP-OCRv4 文字行检测 DBNet（uint8，**1 个 NBG 2.2MB**，输入 480×480） | **约 20–23 ms/张** | 产品标签图 **16/16** 文字区域检出、合成页面 **4/4** 文字行检出 |
| [silero-vad-int16-prebuilt.tar.gz](https://github.com/myxxr/vnpu-generic/releases/download/v1.1.0-prebuilt/silero-vad-int16-prebuilt.tar.gz) | Silero-VAD 流式语音活动检测（int16，3 个 NBG，**实验性**） | **约 1.3 ms / 32ms 音频帧**（约 24 倍实时余量） | 测试信号概率与 FP32 平均绝对误差约 0.0004（详见下方已知边界说明） |
| [SHA256SUMS.txt](https://github.com/myxxr/vnpu-generic/releases/download/v1.1.0-prebuilt/SHA256SUMS.txt) | 校验和 | | |

在香橙派 4 Pro 上一键体验（以人脸门禁为例，其他脚本同理见 `examples/README.md`）：

```bash
sudo apt-get install -y python3-numpy python3-opencv python3-pil
tar -xzf face-gate-int16-prebuilt.tar.gz -C face_demo
cd face_demo
python3 examples/face_gate.py

# 其他模型包同理：
# python3 examples/yolo_detect.py
# python3 examples/yolo_pose.py
# python3 examples/clip_zeroshot.py
# python3 examples/bge_zh_search.py --query "怎么做红烧肉"
# python3 examples/ocr_detect.py
```

> 许可提示：SCRFD / MobileFaceNet 权重源自 InsightFace，仅限**非商业研究用途**；YOLOv8 权重遵循 Ultralytics 许可证（AGPL-3.0 等）。详见仓库 `NOTICE` 和各包内 `assets/LICENSE_NOTE.txt`。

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

## 通用编译器与运行时改进（v1.1）

为了让视觉/音频/多模态模型也能零手工切图运行，本版本对通用编译器与运行时做了以下增强：

- **ORT 精确常量折叠**：纯常量输入的算子 DAG（`Where/Equal/ConstantOfShape/Range/Concat/Slice/Cast` 等）统一在编译期交给 onnxruntime 精确计算并写回常量，不再依赖手写 numpy 模拟形状表达式；每次形状推导前清理陈旧 `value_info`，并自动将 `Reshape` shape 槽、`Unsqueeze/Squeeze` axes 槽、`Range` 输入规范为 `int64`。
- **极端负掩码双阶段清洗**：常量折叠前后各清洗一次 `< -1e5` 及 `-inf` 常量为 `-10000`，防止折叠后新生成的掩码常数污染量化 scale。
- **ORT 参考会话防污染**：规避 `onnx 1.12` `save_as_external_data=True` 在某些模型上写坏权重的问题——ORT 参考/校准会话全部使用独立全新临时目录（<1.4GB 直接内联保存、清除 `external_data` 字段）。
- **末端 `Concat` / `Softmax` 解耦**：直接产出模型输出的末端 `Concat`（如 YOLO 拼接 0–640 的框坐标与 0–1 的类别概率）和末端 `Softmax` 自动留在 CPU FP32 执行，保证异构分支各自独立量化精度。
- **更多算子上 NPU**：`NPU_OPS` 扩充 `Split`、`Flatten`、`Resize`、`ConvTranspose`、`HardSigmoid`、`PRelu`、`LeakyRelu`、`BatchNormalization`、`LayerNormalization`、`Gelu` 等，使 YOLOv8n / pose / SCRFD / MobileFaceNet / PP-OCR det 都能收进 **1 个 NBG**。CPU numpy 解释器同步补齐 `ArgMax/ArgMin`、`Resize`（nearest/bilinear）、`LeakyRelu`、`BatchNormalization`、`InstanceNormalization`、`Range`、`Log` 等算子并修复 `Transpose`/`Flatten`/`ArgMax` 兼容性。
- **校准输入 dtype 映射**：支持 `int64 / int32 / bool / float16` 多种模型输入类型。

## 已知边界与选型建议（诚实说明）

- **OCR 识别头（SVTR `ocr_rec`）与 CLIP 文本塔（`clip_text`）**：目前 per-tensor int16/uint8 量化下，CTC 尖锐 logits 峰值与 CLIP 文本向量精度在 A733 NPU 上未达标（尽管整图 FP32 子图与参考余弦 1.0）。因此：
  - CLIP 零样本场景的标签文本向量采用离线预计算（实际业务中候选标签通常固定，图像编码完全在 NPU 上以约 70ms/张运行）；
  - OCR 场景本仓库提供 NPU 文字区域检测（约 20ms/张），若需完整文字识别建议识别头跑 CPU RapidOCR/PaddleOCR。
- **Silero-VAD**：板端推理极快（约 1.3ms/32ms 帧）且与 FP32 子图对齐良好，但在我们抽取的固定分支模型与测试音频上整体语音概率偏低（FP32 原模型同样约 0.03），因此标注为**实验性示例**，供需要低延迟前级门控的用户自行验证。
- **大型生成式 LLM / 0.6B 级向量模型**：这类模型在这颗标称 3 TOPS（int16 实测有效约 25–30 GMAC/s）的 NPU 上受固定窗口填充和有效算力限制；在同一块香橙派 4 Pro 上，CPU `llama.cpp` Q8_0 动态长度推理跑 `Qwen3-Embedding-0.6B` 短查询约 0.27s/条（缓存命中约 0.09s），比 NPU `seq=128` 窗口（约 0.62s）或 `seq=512` 窗口（约 10s）更实用。NPU 的主场是 CNN、ViT 视觉编码器、人脸/OCR 检测和 BERT 系中型向量模型。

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
examples/
  yolo_detect.py       # YOLOv8n 目标检测端到端示例（含 COCO 标签、NMS 和画框）
  yolo_pose.py         # YOLOv8n-pose 17 关键点姿态估计与骨骼绘制
  face_gate.py         # SCRFD + MobileFaceNet 1:N 人脸库比对门禁
  clip_zeroshot.py     # CLIP 零样本图像分类 / 以图搜图
  bge_zh_search.py     # bge-base-zh-v1.5 中文句库检索
  ocr_detect.py        # PP-OCRv4 文字区域检测外框绘制
  vad_stream.py        # Silero-VAD 流式 WAV 语音活动检测（实验性）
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
