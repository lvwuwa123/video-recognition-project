# video-recognition-project

摄像头采集与拍照工具 + ONNX 目标检测管线。

当前仓库包含两部分：一是已验证可运行的摄像头采集程序（实时预览、空格拍照、ESC 退出）；二是完整的 ONNX 目标检测管线（视频流读取、预处理、推理、NMS 后处理、结果绘制）。**推理代码已实现并用真实 YOLOv8n 权重端到端验证通过**；并提供**自包含单文件 exe（`视频识别.exe`，内置权重与运行时，双击即用）**。源码运行时权重缺失会优雅降级为无识别管线。

## 功能

**采集程序（`camera_capture.py`，已完成）**
- 调用本机默认摄像头，实时预览画面
- 按空格键抓拍当前帧，自动以时间戳命名
- 照片统一保存到桌面 `CameraPhotos` 文件夹
- 提供 PyInstaller 打包配置，可生成单文件 exe，双击即用

**ONNX 目标检测（`video_recognition.py`，真实权重验证通过）**
- 视频源读取：支持摄像头索引或视频文件
- 完整推理链：letterbox 预处理 → BGR/RGB 转换与归一化 → ONNX 推理 → 置信度过滤 + NMS → 坐标还原
- 支持 YOLOv8 输出格式 `[1,84,8400]` 与 `[1,8400,84]`，内置 COCO 80 类标签
- 权重缺失时优雅降级：提示后继续运行无识别管线，不崩溃
- 可调参数：`--model` / `--conf` / `--iou`
- **自包含 exe**：内置权重与 onnxruntime，无需 Python 环境，双击实时识别并画框

## 快速开始

### 方式一：直接运行 exe（推荐）

双击 `dist/视频识别.exe`，弹出预览窗口后，画面中的人/物会被实时画框，按 **ESC** 退出。

- **约 102MB 单文件**，内置 YOLOv8n 权重与 onnxruntime，**无需安装 Python 或任何依赖**，也不依赖外部 `models/` 目录。
- 首次启动需解压内置资源，约等待数秒；CPU 实时推理（本机实测约 95 FPS）。
- 若想识别视频文件，可用命令行：`视频识别.exe --source path/to/video.mp4`。

> 另附 `dist/摄像头拍照.exe`（约 65MB）：仅拍照，不识别，按空格抓拍、ESC 退出。

### 方式二：源码运行

需要 Python 3.13 环境，依赖 OpenCV 与 numpy。

```bash
# 安装依赖（国内网络建议使用阿里云镜像源）
python -m pip install opencv-python -i https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com --timeout 120 --retries 5

# 运行
python camera_capture.py
```

### 方式三：运行 ONNX 目标检测

先准备 YOLOv8 导出的 ONNX 权重，放到 `models/yolov8n.onnx`（或用 `--model` 指定路径）。

```bash
pip install onnxruntime -i https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com

# 用默认摄像头 + 默认权重
python video_recognition.py

# 用视频文件 + 自定义权重和阈值
python video_recognition.py --source path/to/video.mp4 --model path/to/model.onnx --conf 0.3 --iou 0.5
```

按 ESC 退出。若未找到权重文件，程序会提示并运行无识别管线（视频照常显示，只是没有检测框）。

### 方式四：自行打包 exe

```bash
python -m pip install pyinstaller -i https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com

# 视频识别 exe（内置权重 + onnxruntime，约 102MB，双击即用）
python -m PyInstaller --onefile --name "视频识别" --clean \
  --add-data "models/yolov8n.onnx;models" --collect-all onnxruntime video_recognition.py
# 产物在 dist/视频识别.exe

# 摄像头拍照 exe（仅采集，约 65MB）
python -m PyInstaller --onefile --name "摄像头拍照" --clean camera_capture.py
```

> `--add-data` 把权重塞进包，`--collect-all onnxruntime` 全量收集推理动态库；两者缺一 exe 就无法独立运行。代码中的 `resource_path()` 负责在打包后从临时解压目录定位权重。

## 操作说明

| 按键 | 作用 |
|------|------|
| 空格 | 拍照，保存到 `桌面/CameraPhotos/photo_YYYYMMDD_HHMMSS.jpg` |
| ESC | 退出程序 |

## 项目结构

```
.
├── camera_capture.py      # 摄像头预览 + 拍照主程序（已完成）
├── video_recognition.py   # ONNX 目标检测（真实权重验证通过；含 resource_path 兼容打包）
├── test_detection.py      # 单图检测验证工具（输出检测结果 + 带框图）
├── models/                # 权重目录，下载方式见 models/README.md（exe 已内置，无需此目录）
├── dist/                  # 构建产物（不入库）
│   ├── 视频识别.exe       # 自包含单文件，双击实时识别画框（约 102MB）
│   └── 摄像头拍照.exe     # 自包含单文件，双击拍照（约 65MB）
├── 打包说明.html          # 打包与验证的一页说明（可浏览器打开）
├── docs/
│   └── 设计说明.md        # 架构、技术选型、验证与已知事项
├── .gitignore             # 排除构建产物
└── README.md              # 本文件
```

## 技术栈

- Python 3.13
- OpenCV 5.1.0（图像采集、letterbox、绘制）
- numpy 2.5.5（数值计算）
- onnxruntime 1.32.0（ONNX 模型推理）
- PyInstaller 6.22.3（单文件 exe 打包）

## 已知事项

- exe 为构建产物，未纳入版本控制，需要时按上文命令生成。
- `视频识别.exe` 已验证自包含：在无 `models/` 目录的隔离目录运行仍能加载权重并推理。
- 打包时的 `multiprocessing`、`collections.abc` 等 `missing module` 提示是 PyInstaller 静态分析盲区，属于已知误报，不影响运行。
- `libpng warning: iCCP/tRNS` 来自 OpenCV 内置图标，无害，可忽略。
- **关闭方式**：按 ESC、点预览窗口 ×、点控制台黑框 × 三者均可优雅退出，窗口不会闪烁。原理：注册了 `CTRL_CLOSE_EVENT` 处理器置位关闭标志，主循环在下一检查点 break，正常释放摄像头并销毁窗口；预览窗口 × 则通过 `getWindowProperty(...WND_PROP_VISIBLE)` 检测。切勿用任务管理器强杀，那会跳过清理。
- 若预览画面全黑，优先检查摄像头是否被其他程序占用。

详见 [设计说明](docs/设计说明.md) 与 [打包说明](打包说明.html)。

## 路线图

- [x] 摄像头采集与拍照
- [x] 视频流读取与逐帧处理管线
- [x] ONNX 目标检测推理（预处理 / NMS / 坐标还原）
- [x] 真实权重端到端验证（YOLOv8n 识别 bus 与 person，检测框已可视化确认）
- [x] 识别结果绘制
- [x] 自包含 exe（内置权重 + onnxruntime，双击实时识别画框）
- [ ] 识别结果持久化与导出
