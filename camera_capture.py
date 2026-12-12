"""调用摄像头实时预览，按空格拍照保存到桌面 CameraPhotos 文件夹，按 ESC 退出。"""

import os
from datetime import datetime

import cv2

SAVE_DIR = os.path.join(os.path.expanduser("~"), "Desktop", "CameraPhotos")


def main():
    os.makedirs(SAVE_DIR, exist_ok=True)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("无法打开摄像头，请检查设备是否被占用或已连接。")
        return

    print(f"预览已启动。按 空格 拍照，保存到 {SAVE_DIR}；按 ESC 退出。")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("读取摄像头画面失败。")
            break

        cv2.imshow("Camera - Space: capture / ESC: quit", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            break
        elif key == 32:  # 空格
            filename = "photo_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".jpg"
            path = os.path.join(SAVE_DIR, filename)
            cv2.imwrite(path, frame)
            print(f"已保存: {path}")

    cap.release()
    cv2.destroyAllWindows()
    print("已退出。")


if __name__ == "__main__":
    main()
