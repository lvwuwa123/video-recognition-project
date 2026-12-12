"""视频识别骨架：视频流读取 + 逐帧处理管线 + 识别接入点。

识别逻辑尚未实现，recognize_frame() 为占位桩（返回空结果）。
本骨架用于搭好可扩展的管线，后续在 recognize_frame 中接入模型即可。
"""

import argparse
from dataclasses import dataclass

import cv2
import numpy as np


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


def recognize_frame(frame: np.ndarray) -> list[Detection]:
    """识别单帧中的目标 —— 待实现（接入点）。

    TODO: 在此接入识别模型，建议步骤：
      1. 加载模型权重（如 ONNX / OpenVINO / 自训练模型）
      2. 对 frame 做预处理（缩放、归一化、通道转换）
      3. 模型推理，得到原始输出
      4. 后处理（阈值过滤、NMS）并转换为 Detection 列表返回

    当前为占位实现：返回空列表，表示未检测到任何目标。
    返回值保持空列表可使整条管线跑通，便于后续逐层验证。
    """
    return []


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
    parser = argparse.ArgumentParser(description="视频识别骨架（识别逻辑待实现）")
    parser.add_argument(
        "--source",
        default="0",
        help="视频源：摄像头索引（如 0）或视频文件路径，默认 0",
    )
    args = parser.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"无法打开视频源: {args.source}")
        return

    print(f"视频识别骨架已启动，识别逻辑待实现。视频源: {args.source}")
    print("按 ESC 退出。")

    frame_count = 0
    detection_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("视频流结束或读取失败。")
            break

        # 识别接入点：替换为真实模型调用即可，管线其余部分无需改动
        detections = recognize_frame(frame)

        display = draw_detections(frame.copy(), detections)
        cv2.imshow("Video Recognition (skeleton)", display)

        frame_count += 1
        detection_count += len(detections)

        if cv2.waitKey(1) & 0xFF == 27:  # ESC
            break

    cap.release()
    cv2.destroyAllWindows()
    print(
        f"已退出。处理 {frame_count} 帧，识别结果 {detection_count} 条"
        f"（识别逻辑待实现）。"
    )


if __name__ == "__main__":
    main()
