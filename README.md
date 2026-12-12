# video-recognition-project

摄像头采集与拍照工具 + 视频识别管线骨架。

当前仓库包含两部分：一是已验证可运行的摄像头采集程序（实时预览、空格拍照、ESC 退出）；二是视频识别管线骨架（视频流读取、逐帧处理、识别接入点）。**识别逻辑尚未实现**，骨架中的 `recognize_frame()` 为占位桩，等待接入模型。

## 功能

**采集程序（`camera_capture.py`，已完成）**
- 调用本机默认摄像头，实时预览画面
- 按空格键抓拍当前帧，自动以时间戳命名
- 照片统一保存到桌面 `CameraPhotos` 文件夹
- 提供 PyInstaller 打包配置，可生成单文件 exe，双击即用

**识别骨架（`video_recognition.py`，识别逻辑待实现）**
- 视频源读取：支持摄像头索引或视频文件
- 逐帧处理管线：读取 → 识别 → 绘制 → 显示
- 识别接入点：`recognize_frame()` 为占位桩，含四步 TODO
- 结果结构 `Detection` 与绘制函数已就绪，接入模型后可直接使用

## 快速开始

### 方式一：直接运行 exe

下载 `dist/摄像头拍照.exe`（如有提供），双击运行，按空格拍照、ESC 退出。

### 方式二：源码运行

需要 Python 3.13 环境，依赖 OpenCV 与 numpy。

```bash
# 安装依赖（国内网络建议使用阿里云镜像源）
python -m pip install opencv-python -i https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com --timeout 120 --retries 5

# 运行
python camera_capture.py
```

### 方式三：运行识别骨架（识别逻辑待实现）

```bash
# 用默认摄像头
python video_recognition.py

# 用视频文件
python video_recognition.py --source path/to/video.mp4
```

管线会完整跑通（读帧、绘制、显示），但识别结果为空——`recognize_frame()` 目前是占位桩。按 ESC 退出。

### 方式四：自行打包 exe

```bash
python -m pip install pyinstaller -i https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com

python -m PyInstaller --onefile --name "摄像头拍照" --clean camera_capture.py
# 产物在 dist/摄像头拍照.exe
```

## 操作说明

| 按键 | 作用 |
|------|------|
| 空格 | 拍照，保存到 `桌面/CameraPhotos/photo_YYYYMMDD_HHMMSS.jpg` |
| ESC | 退出程序 |

## 项目结构

```
.
├── camera_capture.py      # 摄像头预览 + 拍照主程序（已完成）
├── video_recognition.py   # 视频识别骨架，识别逻辑待实现
├── 打包说明.html          # 打包与验证的一页说明（可浏览器打开）
├── docs/
│   └── 设计说明.md        # 架构、技术选型、验证与已知事项
├── .gitignore             # 排除构建产物
└── README.md              # 本文件
```

## 技术栈

- Python 3.13
- OpenCV 5.1.0（图像采集与窗口预览）
- numpy 2.5.5（OpenCV 依赖）
- PyInstaller 6.22.3（单文件 exe 打包）

## 已知事项

- exe 为构建产物，未纳入版本控制，需要时按上文命令生成。
- 打包时的 `multiprocessing` 警告是 PyInstaller 已知误报，不影响运行。
- 若预览画面全黑，优先检查摄像头是否被其他程序占用。

详见 [设计说明](docs/设计说明.md) 与 [打包说明](打包说明.html)。

## 路线图

- [x] 摄像头采集与拍照
- [x] 视频流读取与逐帧处理骨架
- [x] 识别结果结构与绘制函数
- [ ] **目标检测 / 识别模型接入**（`recognize_frame()` 待实现）
- [ ] 识别结果持久化与导出
