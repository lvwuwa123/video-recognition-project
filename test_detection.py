"""端到端检测验证：对单张图片跑 ONNX 推理，输出检测结果并保存带框图片。

用法：python test_detection.py <图片路径> [模型路径]
"""

import os
import sys

import cv2

from video_recognition import YOLODetector, draw_detections, DEFAULT_MODEL


def main():
    if len(sys.argv) < 2:
        print("用法: python test_detection.py <图片路径> [模型路径]")
        return

    image_path = sys.argv[1]
    model_path = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_MODEL

    if not os.path.exists(image_path):
        print(f"图片不存在: {image_path}")
        return
    if not os.path.exists(model_path):
        print(f"模型不存在: {model_path}")
        return

    frame = cv2.imread(image_path)
    if frame is None:
        print(f"无法读取图片: {image_path}")
        return

    print(f"图片尺寸: {frame.shape[1]}x{frame.shape[0]}")
    print(f"加载模型: {model_path}")
    detector = YOLODetector(model_path)

    detections = detector.detect(frame)
    print(f"检测到 {len(detections)} 个目标:")
    for det in detections:
        print(f"  {det.label:20s} {det.confidence:.3f}  bbox={det.bbox}")

    output = draw_detections(frame.copy(), detections)
    out_path = os.path.splitext(image_path)[0] + "_detected.jpg"
    cv2.imwrite(out_path, output)
    print(f"带框图片已保存: {out_path}")


if __name__ == "__main__":
    main()
