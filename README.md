# video-recognition-project

摄像头采集与拍照工具，可作为后续视频识别项目的采集端起点。

当前仓库"原样搬运"了一个已验证可运行的摄像头采集程序：实时预览、按空格拍照、按 ESC 退出。识别逻辑尚未实现，本仓库提供的是稳定可靠的**图像/视频帧采集底座**。

## 功能

- 调用本机默认摄像头，实时预览画面
- 按空格键抓拍当前帧，自动以时间戳命名
- 照片统一保存到桌面 `CameraPhotos` 文件夹
- 提供 PyInstaller 打包配置，可生成单文件 exe，双击即用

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

### 方式三：自行打包 exe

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
├── camera_capture.py      # 摄像头预览 + 拍照主程序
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

本项目定位为采集底座，后续可在其基础上扩展：

- [ ] 视频流读取与逐帧处理
- [ ] 目标检测 / 识别模型接入
- [ ] 识别结果可视化与导出
