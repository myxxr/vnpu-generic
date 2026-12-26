# 场景示例（香橙派 4 Pro / 全志 A733 NPU 实测）

所有示例脚本只依赖 `numpy` + `opencv-python`（文本检索额外需要 `tokenizers`），**不需要 PyTorch 或 onnxruntime**。

## 依赖安装（在开发板上执行）

```bash
sudo apt-get install -y python3-numpy python3-opencv python3-pil
# bge_zh 中文向量示例需要 tokenizers：
pip3 install tokenizers --break-system-packages   # 或在已装 tokenizers 的环境运行
```

## 一键运行（预编译包解压后直接跑）

每个场景预编译 tar 包解压后都自带 `runtime/`（含预编译 `libvnpu.so` 和 `engine.py`）、`models/`、`assets/` 和 `examples/`：

```bash
tar -xzf <某个场景预编译包>.tar.gz -C ./my_scene
cd ./my_scene

python3 examples/yolo_detect.py        # YOLOv8n 目标检测
python3 examples/yolo_pose.py          # YOLOv8n-pose 人体姿态
python3 examples/face_gate.py          # SCRFD + MobileFaceNet 1:N 人脸门禁
python3 examples/clip_zeroshot.py      # CLIP 零样本图像分类（也支持 --query-image 以图搜图）
python3 examples/bge_zh_search.py      # bge-base-zh-v1.5 中文向量检索（--query "你的问题"）
python3 examples/ocr_detect.py         # PP-OCRv4 文字区域检测（画文字行外框）
python3 examples/vad_stream.py --wav your.wav   # Silero-VAD 语音活动检测（实验性）
```

也可以克隆本仓库后把示例指向自己的模型目录：

```bash
python3 examples/yolo_detect.py --model /path/to/yolov8n_bundle --image my_photo.jpg --save out.jpg
```

## 关于模型权重许可

本仓库代码使用 MIT 许可证；预编译 NBG 是由第三方公开 ONNX 模型转换而来，请遵守各原模型许可：

- **YOLOv8n / YOLOv8n-pose**：Ultralytics（AGPL-3.0 / 企业许可）。
- **SCRFD-2.5G / MobileFaceNet (buffalo_s 系)**：InsightFace 模型权重限**非商业研究用途**（non-commercial research use only）。测试人脸图片来自 InsightFace/Radxa 公开示例。
- **PP-OCRv4**：PaddleOCR / RapidAI（Apache-2.0）。
- **CLIP ViT-B/32**：OpenAI / HuggingFace（MIT）。
- **bge-base-zh-v1.5**：BAAI（MIT）。
- **Silero-VAD**：Silero Team（MIT）。
