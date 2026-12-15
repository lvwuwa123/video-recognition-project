"""手势切水果：用摄像头运动检测追踪手的位置，切虚拟水果。

手部追踪采用纯 OpenCV 方案：帧间差分（确认"在动"）叠加背景差分（确认"手此刻在这"），
取最大运动轮廓的最顶端作为"刀尖"。不依赖任何新库。
优雅退出逻辑（ESC / 预览窗口 × / 控制台 ×）复用 video_recognition。
"""

import argparse
import math
import random
import time
from dataclasses import dataclass

import cv2
import numpy as np

import video_recognition as vr

WIDTH, HEIGHT = 1280, 720
LIVES = 3
GRAVITY = 1400.0  # 像素/秒²
COMBO_WINDOW = 0.35  # 秒：两次切中间隔在此之内算连击
TRAIL_LIFE = 0.25  # 秒：刀光保留时长
POPUP_LIFE = 0.8  # 秒：得分飘字保留时长
MIN_AREA = 3000  # 运动轮廓最小面积（像素），低于此值视为噪声
DIFF_THRES = 25  # 差分阈值
BG_ALPHA = 0.02  # 背景模型更新速率，越小背景越稳定

FRUIT_COLORS = [
    (0, 140, 255),  # 橙
    (60, 200, 60),  # 绿
    (60, 60, 230),  # 红
    (0, 220, 255),  # 黄
    (200, 80, 160),  # 紫
    (230, 200, 60),  # 青
]


@dataclass
class Fruit:
    x: float
    y: float
    vx: float
    vy: float
    gravity: float
    radius: int
    color: tuple
    is_bomb: bool = False


@dataclass
class Half:
    """被切开的水果的一半。side=1 右半，side=-1 左半。"""

    x: float
    y: float
    vx: float
    vy: float
    gravity: float
    radius: int
    color: tuple
    side: int


@dataclass
class Popup:
    x: int
    y: int
    text: str
    color: tuple
    born: float


class MotionTracker:
    """纯 OpenCV 运动检测：返回"刀尖"坐标（最大运动轮廓的最顶端）。

    判定条件是"在动"且"不同于背景"两者同时成立：
    - 只用帧间差分会把"手的旧位置"也当成运动（当前帧那里已恢复成背景）；
    - 只用背景差分则静止的手也会被追踪到，刀停住也能切，不符合挥刀玩法。
    """

    def __init__(self, min_area: int = MIN_AREA, diff_thres: int = DIFF_THRES):
        self.bg = None
        self.prev = None
        self.min_area = min_area
        self.diff_thres = diff_thres

    def get_blade_point(self, frame: np.ndarray):
        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (21, 21), 0)
        if self.bg is None:
            self.bg = gray.astype(np.float32)
            self.prev = gray
            return None

        moving = cv2.absdiff(gray, self.prev) > self.diff_thres
        foreground = cv2.absdiff(gray, self.bg.astype(np.uint8)) > self.diff_thres
        mask = (moving & foreground).astype(np.uint8) * 255
        self.prev = gray
        self.bg = cv2.accumulateWeighted(gray, self.bg, BG_ALPHA)

        mask = cv2.dilate(mask, None, iterations=2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) < self.min_area:
            return None
        top = largest[largest[:, :, 1].argmin()][0]  # 最顶端的那个点
        return int(top[0]), int(top[1])


def segment_hits_circle(p0, p1, cx: float, cy: float, radius: float) -> bool:
    """线段 p0-p1 是否与圆相交（点到线段的最短距离 <= 半径）。

    用线段而非单点判定，是为了避免"隧道效应"：手挥得快时相邻两帧的指尖
    可能都落在水果外，但连线其实穿过了水果。
    """
    x1, y1 = p0
    x2, y2 = p1
    dx, dy = x2 - x1, y2 - y1
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq == 0:
        return math.hypot(cx - x1, cy - y1) <= radius
    t = ((cx - x1) * dx + (cy - y1) * dy) / seg_len_sq
    t = max(0.0, min(1.0, t))
    return math.hypot(cx - (x1 + t * dx), cy - (y1 + t * dy)) <= radius


class Game:
    """游戏状态与规则。update() 推进物理与判定，render() 负责绘制。"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.fruits: list[Fruit] = []
        self.halves: list[Half] = []
        self.popups: list[Popup] = []
        self.score = 0
        self.lives = LIVES
        self.combo = 0
        self.last_slice = -1.0
        self.elapsed = 0.0
        self.next_spawn = 0.5
        self.over = False

    def spawn(self):
        """在底部随机位置抛出一个水果（或炸弹）。难度随 elapsed 升高。"""
        gravity = GRAVITY * (1 + 0.4 * min(1.0, self.elapsed / 90))
        radius = random.randint(45, 70)
        start_y = HEIGHT + radius
        peak_y = random.uniform(140, 400)  # 期望的最高点，保证水果始终在画面内
        vy = -math.sqrt(2 * gravity * (start_y - peak_y))
        airtime = 2 * abs(vy) / gravity
        # 起点与落点都取在画面内，再反推横向速度：水果不会飘出左右两侧
        x_start = random.uniform(220, WIDTH - 220)
        x_end = random.uniform(220, WIDTH - 220)
        is_bomb = random.random() < min(0.3, 0.08 + self.elapsed * 0.003)
        color = (40, 40, 40) if is_bomb else random.choice(FRUIT_COLORS)
        self.fruits.append(
            Fruit(
                x=x_start,
                y=start_y,
                vx=(x_end - x_start) / airtime,
                vy=vy,
                gravity=gravity,
                radius=radius,
                color=color,
                is_bomb=is_bomb,
            )
        )

    def update(self, dt: float, prev_tip, tip):
        """推进一帧。prev_tip/tip 为上一帧与本帧刀尖，两者都存在时才判定切割。"""
        if self.over:
            return
        self.elapsed += dt

        if self.elapsed >= self.next_spawn:
            self.spawn()
            self.next_spawn = self.elapsed + max(0.45, 1.3 - self.elapsed * 0.01)

        for fruit in self.fruits:
            fruit.vy += fruit.gravity * dt
            fruit.x += fruit.vx * dt
            fruit.y += fruit.vy * dt

        # 落出屏幕底部：漏掉水果扣 1 条命，炸弹落地不扣
        for fruit in [f for f in self.fruits if f.vy > 0 and f.y - f.radius > HEIGHT]:
            self.fruits.remove(fruit)
            if not fruit.is_bomb:
                self.lives -= 1

        if prev_tip is not None and tip is not None:
            for fruit in [f for f in self.fruits if segment_hits_circle(prev_tip, tip, f.x, f.y, f.radius)]:
                self.fruits.remove(fruit)
                self.slice(fruit)

        for half in self.halves:
            half.vy += half.gravity * dt
            half.x += half.vx * dt
            half.y += half.vy * dt
        self.halves = [h for h in self.halves if h.y - h.radius < HEIGHT]
        self.popups = [p for p in self.popups if self.elapsed - p.born < POPUP_LIFE]

        if self.lives <= 0:
            self.lives = 0
            self.over = True

    def slice(self, fruit: Fruit):
        if fruit.is_bomb:
            self.lives -= 1
            self.combo = 0
            self.popups.append(Popup(int(fruit.x), int(fruit.y), "-1 LIFE", (0, 0, 255), self.elapsed))
            return

        self.combo = self.combo + 1 if self.elapsed - self.last_slice <= COMBO_WINDOW else 1
        self.last_slice = self.elapsed
        gain = 1 + min(self.combo - 1, 3)  # 连击加成，单次最多 +4
        self.score += gain
        self.popups.append(Popup(int(fruit.x), int(fruit.y), f"+{gain}", (255, 255, 255), self.elapsed))
        for side in (1, -1):
            self.halves.append(
                Half(
                    x=fruit.x,
                    y=fruit.y,
                    vx=side * random.uniform(120, 220),
                    vy=fruit.vy * 0.3 - 100,
                    gravity=fruit.gravity,
                    radius=fruit.radius,
                    color=fruit.color,
                    side=side,
                )
            )

    def render(self, frame: np.ndarray) -> np.ndarray:
        """摄像头画面压暗做底，叠加水果、刀光飘字与 HUD。"""
        display = cv2.convertScaleAbs(frame, alpha=0.55)

        for fruit in self.fruits:
            center = (int(fruit.x), int(fruit.y))
            cv2.circle(display, center, fruit.radius, fruit.color, -1)
            if fruit.is_bomb:
                cv2.circle(display, center, fruit.radius, (0, 0, 200), 3)
                tip = (center[0] + fruit.radius // 2, center[1] - fruit.radius - 18)
                cv2.line(display, (center[0], center[1] - fruit.radius), tip, (140, 140, 140), 3)
                cv2.circle(display, tip, 6, (0, 140, 255), -1)  # 引信火花
            else:
                cv2.circle(display, center, fruit.radius, (255, 255, 255), 2)

        for half in self.halves:
            start = 0 if half.side > 0 else 180
            cv2.ellipse(
                display,
                (int(half.x), int(half.y)),
                (half.radius, half.radius),
                0,
                start,
                start + 180,
                half.color,
                -1,
            )

        for popup in self.popups:
            age = self.elapsed - popup.born
            cv2.putText(
                display,
                popup.text,
                (popup.x, popup.y - int(60 * age)),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                popup.color,
                2,
            )

        cv2.putText(display, f"SCORE: {self.score}", (24, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        cv2.putText(display, f"LIVES: {self.lives}", (WIDTH - 190, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        if self.combo >= 2:
            cv2.putText(display, f"COMBO x{self.combo}", (24, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 220, 255), 2)

        if self.over:
            cv2.putText(display, "GAME OVER", (WIDTH // 2 - 190, HEIGHT // 2 - 20), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 255), 4)
            cv2.putText(display, f"Final score: {self.score}", (WIDTH // 2 - 170, HEIGHT // 2 + 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            cv2.putText(display, "Press R to restart", (WIDTH // 2 - 160, HEIGHT // 2 + 90), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 200, 200), 2)
        return display


def draw_trail(display: np.ndarray, trail: list, now: float):
    """绘制刀光：越新的线段越粗。trail 元素为 (x, y, 时间戳)。"""
    for i in range(1, len(trail)):
        freshness = 1 - (now - trail[i][2]) / TRAIL_LIFE
        thickness = max(1, int(10 * freshness))
        cv2.line(display, trail[i - 1][:2], trail[i][:2], (255, 255, 255), thickness, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser(description="手势切水果：摄像头运动检测 + 虚拟水果")
    parser.add_argument("--source", default="0", help="视频源：摄像头索引（如 0）或视频文件路径，默认 0")
    args = parser.parse_args()
    vr.install_console_close_handler()

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"无法打开视频源: {args.source}")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

    tracker = MotionTracker()
    game = Game()
    trail: list = []
    prev_tip = None
    last = time.time()
    window_name = "Fruit Slicer"
    window_created = False

    print("挥手切水果。按 ESC 退出；游戏结束后按 R 重开。")
    print("提示：手静止时刀会消失——运动检测只追踪'在动'的东西。")

    while True:
        if vr._console_closing:
            break

        ret, frame = cap.read()
        if not ret:
            print("视频流结束或读取失败。")
            break

        frame = cv2.flip(frame, 1)  # 镜像：手往右挥，刀往右走
        if frame.shape[1] != WIDTH or frame.shape[0] != HEIGHT:
            frame = cv2.resize(frame, (WIDTH, HEIGHT))

        now = time.time()
        dt = min(now - last, 0.05)
        last = now

        tip = tracker.get_blade_point(frame)
        game.update(dt, prev_tip, tip)
        prev_tip = tip

        if tip is not None:
            trail.append((tip[0], tip[1], now))
        trail = [p for p in trail if now - p[2] <= TRAIL_LIFE]

        display = game.render(frame)
        draw_trail(display, trail, now)
        cv2.imshow(window_name, display)
        window_created = True

        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            break
        if key in (ord("r"), ord("R")) and game.over:
            game.reset()
            trail.clear()

        # 点预览窗口 × 后窗口被销毁，可见性 < 1；此时不要再 imshow，否则窗口重建闪烁
        if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
            break

    cap.release()
    if window_created:
        cv2.destroyAllWindows()
    print(f"已退出。最终得分 {game.score}。")


if __name__ == "__main__":
    main()
