"""视频识别：ONNX 目标检测（YOLOv8 风格）+ 逐帧处理管线。

识别逻辑已实现，需提供 YOLOv8 导出的 ONNX 权重（默认 models/yolov8n.onnx）。
权重缺失时优雅降级：识别返回空列表，管线其余部分照常运行。
"""

import argparse
import ctypes
import os
import sys
from dataclasses import dataclass

import cv2
import numpy as np

try:
    import onnxruntime as ort
except ImportError:  # 允许无运行时环境下导入模块（推理时才需要）
    ort = None


def resource_path(relative_path: str) -> str:
    """定位资源：打包后从临时解压目录(_MEIPASS)读取，源码运行时从脚本目录读取。"""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        base = sys._MEIPASS
    else:
        base = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base, relative_path)


# 控制台关闭标志：Windows 的 CTRL_CLOSE_EVENT 回调只置位，清理交给主循环完成。
_console_closing = False
# 必须在模块级持有回调引用，否则 ctypes 回调对象被 GC 后调用会崩溃。
_ctrl_handler_ref = None


def _handle_ctrl_event(ctrl_type: int) -> int:
    """控制台事件回调。点黑框 × 触发 CTRL_CLOSE_EVENT(2)，置位并返回 1 请求宽限。"""
    global _console_closing
    if ctrl_type == 2:  # CTRL_CLOSE_EVENT
        _console_closing = True
        return 1  # 拦截立即终止，给主循环时间清理
    return 0  # 其余事件（Ctrl+C 等）交还系统默认处理


def install_console_close_handler() -> None:
    """注册控制台关闭处理器，使点黑框 × 走优雅退出而非被强杀。"""
    global _ctrl_handler_ref
    if os.name != "nt":
        return
    try:
        # BOOL HandlerRoutine(DWORD dwCtrlType); 用 c_int 对应 Windows BOOL
        routine_type = ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_uint)
        _ctrl_handler_ref = routine_type(_handle_ctrl_event)
        ctypes.windll.kernel32.SetConsoleCtrlHandler(_ctrl_handler_ref, True)
    except Exception as exc:  # 非控制台环境（如 IDE）注册失败不影响主流程
        print(f"控制台关闭处理器注册失败（按 ESC 仍可退出）: {exc}")


DEFAULT_MODEL = resource_path(os.path.join("models", "yolov8n.onnx"))
IMG_SIZE = 640
CONF_THRES = 0.25
IOU_THRES = 0.45

COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]


@dataclass
class Detection:
    """一帧中的一个识别结果。

    label:      类别名称
    confidence: 置信度 0~1
    bbox:       边界框 (left, top, right, bottom)
    """

    label: str
    confidence: float
    bbox: tuple[int, int, int, int]


def letterbox(frame: np.ndarray, size: int = IMG_SIZE):
    """等比缩放并居中填充到 size×size，返回 (画布, 缩放比, (dw, dh))。"""
    h, w = frame.shape[:2]
    scale = min(size / h, size / w)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(frame, (new_w, new_h))
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    dw, dh = (size - new_w) // 2, (size - new_h) // 2
    canvas[dh:dh + new_h, dw:dw + new_w] = resized
    return canvas, scale, (dw, dh)


def compute_iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """计算一个框与一组框的 IoU。box/boxes 均为 (x1,y1,x2,y2)。"""
    xx1 = np.maximum(box[0], boxes[:, 0])
    yy1 = np.maximum(box[1], boxes[:, 1])
    xx2 = np.minimum(box[2], boxes[:, 2])
    yy2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
    area_box = (box[2] - box[0]) * (box[3] - box[1])
    area_boxes = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    union = area_box + area_boxes - inter
    return np.where(union > 0, inter / union, 0.0)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thres: float = IOU_THRES) -> list[int]:
    """非极大值抑制，返回保留框的索引。"""
    if len(boxes) == 0:
        return []
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        rest = order[1:]
        ious = compute_iou(boxes[i], boxes[rest])
        order = rest[ious <= iou_thres]
    return keep


def postprocess(
    output: np.ndarray,
    orig_shape: tuple,
    scale: float,
    pad: tuple[int, int],
    conf_thres: float = CONF_THRES,
    iou_thres: float = IOU_THRES,
) -> list[Detection]:
    """把模型原始输出转为 Detection 列表。

    output 支持 YOLOv8 常见的 [1,84,8400] 与已转置的 [1,8400,84]。
    """
    pred = output[0] if output.ndim == 3 else output
    if pred.shape[0] < pred.shape[1]:
        pred = pred.T  # [84,8400] -> [8400,84]

    boxes = pred[:, :4]
    class_scores = pred[:, 4:]
    class_ids = class_scores.argmax(axis=1)
    confs = class_scores.max(axis=1)

    mask = confs >= conf_thres
    boxes, confs, class_ids = boxes[mask], confs[mask], class_ids[mask]
    if len(boxes) == 0:
        return []

    # 把框从 letterbox 坐标还原到原图坐标
    dw, dh = pad
    x1 = (boxes[:, 0] - boxes[:, 2] / 2 - dw) / scale
    y1 = (boxes[:, 1] - boxes[:, 3] / 2 - dh) / scale
    x2 = (boxes[:, 0] + boxes[:, 2] / 2 - dw) / scale
    y2 = (boxes[:, 1] + boxes[:, 3] / 2 - dh) / scale
    h, w = orig_shape[:2]
    restored = np.stack(
        [np.clip(x1, 0, w), np.clip(y1, 0, h), np.clip(x2, 0, w), np.clip(y2, 0, h)],
        axis=1,
    )

    results: list[Detection] = []
    for cls in np.unique(class_ids):
        idx = np.where(class_ids == cls)[0]
        keep = nms(restored[idx], confs[idx], iou_thres)
        for k in keep:
            j = idx[k]
            bx = restored[j]
            if bx[2] <= bx[0] or bx[3] <= bx[1]:
                continue
            label = COCO_CLASSES[cls] if cls < len(COCO_CLASSES) else f"class{cls}"
            results.append(
                Detection(label, float(confs[j]), tuple(int(v) for v in bx))
            )
    results.sort(key=lambda d: d.confidence, reverse=True)
    return results


class YOLODetector:
    """封装 ONNX 推理会话，避免每帧重复加载模型。"""

    def __init__(
        self,
        model_path: str,
        conf_thres: float = CONF_THRES,
        iou_thres: float = IOU_THRES,
    ):
        if ort is None:
            raise RuntimeError("onnxruntime 未安装，请先 pip install onnxruntime")
        self.session = ort.InferenceSession(
            model_path, providers=["CPUExecutionProvider"]
        )
        input_shape = self.session.get_inputs()[0].shape
        # 从模型读取输入尺寸 (N,C,H,W)，动态适配 320/640 等导出尺寸
        self.img_size = int(input_shape[2]) if isinstance(input_shape[2], int) else IMG_SIZE
        self.input_name = self.session.get_inputs()[0].name
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres
        print(f"模型输入尺寸: {self.img_size}x{self.img_size}")

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """对单帧执行完整推理：letterbox → 归一化 → 推理 → 后处理。"""
        blob, scale, pad = letterbox(frame, self.img_size)
        # BGR -> RGB, HWC -> NCHW, 归一化到 0~1
        inp = (
            cv2.cvtColor(blob, cv2.COLOR_BGR2RGB)
            .transpose(2, 0, 1)[None]
            .astype(np.float32)
            / 255.0
        )
        output = self.session.run(None, {self.input_name: inp})[0]
        return postprocess(
            output, frame.shape, scale, pad, self.conf_thres, self.iou_thres
        )


def recognize_frame(frame: np.ndarray, detector: "YOLODetector | None") -> list[Detection]:
    """识别单帧。detector 为 None（权重未提供）时返回空列表，管线照常运行。"""
    if detector is None:
        return []
    return detector.detect(frame)


def draw_detections(frame: np.ndarray, detections: list[Detection]) -> np.ndarray:
    """在帧上绘制识别结果（边界框 + 类别 + 置信度）。"""
    for det in detections:
        left, top, right, bottom = det.bbox
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 212, 255), 2)
        text = f"{det.label} {det.confidence:.2f}"
        cv2.putText(
            frame,
            text,
            (left, max(top - 8, 0)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 212, 255),
            2,
        )
    return frame


def main():
    parser = argparse.ArgumentParser(description="视频识别：ONNX 目标检测")
    parser.add_argument(
        "--source",
        default="0",
        help="视频源：摄像头索引（如 0）或视频文件路径，默认 0",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"ONNX 权重路径，默认 {DEFAULT_MODEL}",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=CONF_THRES,
        help=f"置信度阈值，默认 {CONF_THRES}",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=IOU_THRES,
        help=f"NMS IoU 阈值，默认 {IOU_THRES}",
    )
    args = parser.parse_args()
    install_console_close_handler()

    detector = None
    if os.path.exists(args.model):
        try:
            detector = YOLODetector(args.model, args.conf, args.iou)
            print(f"模型已加载: {args.model}")
        except Exception as exc:
            print(f"模型加载失败: {exc}，将运行无识别管线。")
    else:
        print(f"未找到权重文件: {args.model}")
        print("将 yolov8n.onnx 放到 models/ 目录，或用 --model 指定路径。")
        print("当前运行无识别管线（检测结果为空），视频流处理照常工作。")

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"无法打开视频源: {args.source}")
        return

    print("按 ESC 退出；也可直接关闭预览窗口或本控制台窗口。")

    frame_count = 0
    detection_count = 0
    window_name = "Video Recognition (ONNX YOLO)"
    window_created = False

    while True:
        # 点黑框 × 触发的关闭信号（在下一帧检查点统一处理）
        if _console_closing:
            break

        ret, frame = cap.read()
        if not ret:
            print("视频流结束或读取失败。")
            break

        detections = recognize_frame(frame, detector)
        display = draw_detections(frame.copy(), detections)
        cv2.imshow(window_name, display)
        window_created = True

        frame_count += 1
        detection_count += len(detections)

        if cv2.waitKey(1) & 0xFF == 27:  # ESC
            break

        # 点预览窗口 × 后窗口被销毁，可见性 < 1；此时不要再 imshow，否则窗口重建闪烁
        if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
            break

    cap.release()
    if window_created:
        cv2.destroyAllWindows()
    print(
        f"已退出。处理 {frame_count} 帧，识别结果 {detection_count} 条"
        f"（{'模型已加载' if detector else '权重未提供，识别未启用'}）。"
    )


if __name__ == "__main__":
    main()
