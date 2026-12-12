# 模型权重目录

把 YOLOv8 导出的 ONNX 权重文件放在本目录，命名为 `yolov8n.onnx`（默认路径），即可启用目标检测：

```bash
python video_recognition.py
```

也可以用 `--model` 参数指定任意路径：

```bash
python video_recognition.py --model path/to/your_model.onnx
```

## 如何获取 yolov8n.onnx

### 方式一：直接下载（推荐，已实测）

GitHub 直连常超时，用 HuggingFace 镜像下载现成的 ONNX 权重（约 13MB）：

```bash
curl -L -o models/yolov8n.onnx \
  "https://hf-mirror.com/flightsnotights/yolov8n_onnx/resolve/main/yolov8n.onnx"
```

该模型为 320×320 输入、输出 `[1, 84, 2100]`（80 类 COCO + 4 框参数）。

### 方式二：用 ultralytics 自行导出

```bash
pip install ultralytics
yolo export model=yolov8n.pt format=onnx
# 生成的 yolov8n.onnx（默认 640 输入，输出 [1,84,8400]）放到本目录
```

本项目会从模型 shape **动态读取输入尺寸**，因此 320 和 640 导出的权重都能用；后处理兼容 `[1,84,N]` 与 `[1,N,84]` 两种布局。

## 说明

- `.onnx` 权重文件体积较大，已在 `.gitignore` 中排除，不会进入版本控制。
- 未放置权重时，程序会提示并运行无识别管线（视频照常显示，无检测框）。
- 本项目已用上述方式一下载的权重 + YOLO 官方 `bus.jpg` 端到端验证通过：识别出 bus 与 3 个 person，检测框精准贴合目标。
