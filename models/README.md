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

用 ultralytics 导出（需安装 `ultralytics`）：

```bash
pip install ultralytics
yolo export model=yolov8n.pt format=onnx
# 生成的 yolov8n.onnx 放到本目录
```

导出的模型输出应为 `[1, 84, 8400]`（80 类 COCO + 4 框参数），本项目的后处理已针对该格式实现，并兼容 `[1, 8400, 84]` 布局。

## 说明

- `.onnx` 权重文件体积较大，已在 `.gitignore` 中排除，不会进入版本控制。
- 未放置权重时，程序会提示并运行无识别管线（视频照常显示，无检测框）。
