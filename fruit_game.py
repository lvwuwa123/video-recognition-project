"""手势切水果：用摄像头运动检测追踪手的位置，切虚拟水果。

手部追踪采用纯 OpenCV 方案：帧间差分（确认"在动"）叠加背景差分（确认"手此刻在这"），
取最大运动轮廓的最顶端作为"刀尖"。不依赖任何新库。
优雅退出逻辑（ESC / 预览窗口 × / 控制台 ×）复用 video_recognition。

规则参考手机版水果忍者：
- "一刀"= 刀尖连续存在的一串帧；一刀切中 3 个及以上水果，整刀得分翻倍；
- 会心一击：刀锋离圆心很近时额外加分；
- 经典模式：3 条命，漏果或切到炸弹各扣 1 命，每满 100 分补 1 命；
- 禅模式：90 秒，没有炸弹，不会失败。
界面文字用 PIL 渲染中文；找不到中文字体时自动回退为英文。
"""

import argparse
import math
import os
import random
import sys
import time
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import video_recognition as vr

WIDTH, HEIGHT = 1280, 720
LIVES = 3
GRAVITY = 1400.0  # 像素/秒²
TRAIL_LIFE = 0.25  # 秒：刀光保留时长
POPUP_LIFE = 0.8  # 秒：得分飘字保留时长
STROKE_GAP = 0.12  # 秒：刀尖消失超过此时长，当前这一刀结束
COMBO_MIN = 3  # 一刀切中几个起算连击
CRITICAL_RATIO = 0.35  # 会心一击：刀锋离圆心 <= 半径 × 该比例
CRITICAL_BONUS = 10
ZEN_TIME = 90.0  # 秒：禅模式时长
LIFE_BONUS_STEP = 100  # 经典模式每满多少分补 1 条命
MIN_AREA = 3000  # 运动轮廓最小面积（像素），低于此值视为噪声
DIFF_THRES = 25  # 差分阈值
BG_ALPHA = 0.02  # 背景模型更新速率，越小背景越稳定

BEST_FILE = "fruit_best.txt"

FONT_CANDIDATES = [
    "C:/Windows/Fonts/msyhbd.ttc",
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "/System/Library/Fonts/PingFang.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
]

FRUIT_COLORS = [
    (0, 140, 255),  # 橙
    (60, 200, 60),  # 绿
    (60, 60, 230),  # 红
    (0, 220, 255),  # 黄
    (200, 80, 160),  # 紫
    (230, 200, 60),  # 青
]

_font_path = None  # None 表示尚未查找；"" 表示未找到
_font_cache: dict = {}


def find_font() -> str:
    """返回第一个可用的中文字体路径，找不到返回空串。"""
    for path in FONT_CANDIDATES:
        if os.path.exists(path):
            return path
    return ""


def get_font(size: int):
    """按字号取字体；无中文字体时返回 None，由调用方回退到英文。"""
    global _font_path
    if _font_path is None:
        _font_path = find_font()
    if not _font_path:
        return None
    if size not in _font_cache:
        try:
            _font_cache[size] = ImageFont.truetype(_font_path, size)
        except OSError:
            _font_path = ""
            return None
    return _font_cache[size]


def draw_texts(display: np.ndarray, items: list) -> np.ndarray:
    """批量绘制文字。items 元素为 (中文, 英文, (x, y), 字号, BGR 颜色, 锚点)。

    锚点为 PIL 的两字符写法，如 "lm"（左中）、"mm"（居中）、"rm"（右中）。
    有中文字体时画中文，否则用 OpenCV 画英文。
    """
    if not items:
        return display
    if get_font(20) is None:
        for _, en, (x, y), size, color, anchor in items:
            scale = size / 32.0
            (w, h), _ = cv2.getTextSize(en, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
            if anchor[0] == "m":
                x -= w // 2
            elif anchor[0] == "r":
                x -= w
            cv2.putText(display, en, (x, y + h // 2), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)
        return display

    pil = Image.fromarray(cv2.cvtColor(display, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    for cn, _, (x, y), size, color, anchor in items:
        draw.text((x, y), cn, font=get_font(size), fill=(color[2], color[1], color[0]), anchor=anchor)
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def data_path(name: str) -> str:
    """可写数据文件的位置：打包后放在 exe 同目录，否则放在脚本同目录。"""
    if getattr(sys, "frozen", False):
        base = os.path.dirname(sys.executable)
    else:
        base = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base, name)


def load_best() -> int:
    try:
        with open(data_path(BEST_FILE), encoding="utf-8") as f:
            return int(f.read().strip() or 0)
    except (OSError, ValueError):
        return 0


def save_best(value: int) -> None:
    try:
        with open(data_path(BEST_FILE), "w", encoding="utf-8") as f:
            f.write(str(value))
    except OSError:
        pass  # 目录不可写时放弃持久化，不影响游戏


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
    text_en: str
    color: tuple
    born: float
    size: int = 28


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


def segment_point_distance(p0, p1, cx: float, cy: float) -> float:
    """圆心到线段 p0-p1 的最短距离。"""
    x1, y1 = p0
    x2, y2 = p1
    dx, dy = x2 - x1, y2 - y1
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq == 0:
        return math.hypot(cx - x1, cy - y1)
    t = ((cx - x1) * dx + (cy - y1) * dy) / seg_len_sq
    t = max(0.0, min(1.0, t))
    return math.hypot(cx - (x1 + t * dx), cy - (y1 + t * dy))


def segment_hits_circle(p0, p1, cx: float, cy: float, radius: float) -> bool:
    """线段 p0-p1 是否与圆相交。

    用线段而非单点判定，是为了避免"隧道效应"：手挥得快时相邻两帧的指尖
    可能都落在水果外，但连线其实穿过了水果。
    """
    return segment_point_distance(p0, p1, cx, cy) <= radius


class Game:
    """游戏状态与规则。update() 推进物理与判定，render() 负责绘制。

    state: "menu" 开始页 → "playing" 游戏中 → "over" 结算页。
    """

    def __init__(self, best=None):
        self.best = load_best() if best is None else best
        self.mode = "classic"
        self.state = "menu"
        self._reset_round()

    @property
    def over(self) -> bool:
        return self.state == "over"

    def _reset_round(self):
        self.fruits: list[Fruit] = []
        self.halves: list[Half] = []
        self.popups: list[Popup] = []
        self.score = 0
        self.lives = LIVES
        self.elapsed = 0.0
        self.next_spawn = 0.5
        self.time_left = ZEN_TIME
        self.stroke_hits = 0  # 当前这一刀已切中的水果数
        self.stroke_gap = 0.0  # 刀尖已消失多久
        self.banner = ("", "")
        self.banner_until = 0.0
        self.sliced = 0
        self.best_stroke = 0
        self.next_life_bonus = LIFE_BONUS_STEP
        self.new_best = False
        self.paused = False

    def start(self, mode: str = "classic"):
        self.mode = mode
        self._reset_round()
        self.state = "playing"

    def to_menu(self):
        self._reset_round()
        self.state = "menu"

    def end_stroke(self):
        self.stroke_hits = 0
        self.stroke_gap = 0.0

    def spawn(self):
        """在底部随机位置抛出一个水果（经典模式还可能抛炸弹）。难度随 elapsed 升高。"""
        gravity = GRAVITY * (1 + 0.4 * min(1.0, self.elapsed / 90))
        radius = random.randint(45, 70)
        start_y = HEIGHT + radius
        peak_y = random.uniform(140, 400)  # 期望的最高点，保证水果始终在画面内
        vy = -math.sqrt(2 * gravity * (start_y - peak_y))
        airtime = 2 * abs(vy) / gravity
        # 起点与落点都取在画面内，再反推横向速度：水果不会飘出左右两侧
        x_start = random.uniform(220, WIDTH - 220)
        x_end = random.uniform(220, WIDTH - 220)
        is_bomb = self.mode == "classic" and random.random() < min(0.3, 0.08 + self.elapsed * 0.003)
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
        if self.state != "playing" or self.paused:
            return
        self.elapsed += dt
        if self.mode == "zen":
            self.time_left -= dt

        if self.elapsed >= self.next_spawn:
            self.spawn()
            self.next_spawn = self.elapsed + max(0.45, 1.3 - self.elapsed * 0.01)

        for fruit in self.fruits:
            fruit.vy += fruit.gravity * dt
            fruit.x += fruit.vx * dt
            fruit.y += fruit.vy * dt

        # 落出屏幕底部：经典模式漏掉水果扣 1 条命，炸弹落地不扣，禅模式不扣
        for fruit in [f for f in self.fruits if f.vy > 0 and f.y - f.radius > HEIGHT]:
            self.fruits.remove(fruit)
            if not fruit.is_bomb and self.mode == "classic":
                self.lives -= 1
                self.popups.append(Popup(int(fruit.x), HEIGHT - 40, "漏果 -1 命", "MISS -1 LIFE", (0, 0, 255), self.elapsed))

        # 刀尖消失超过 STROKE_GAP，当前这一刀结束
        if tip is None:
            self.stroke_gap += dt
            if self.stroke_hits > 0 and self.stroke_gap > STROKE_GAP:
                self.end_stroke()
        else:
            self.stroke_gap = 0.0

        if prev_tip is not None and tip is not None:
            for fruit in [f for f in self.fruits if segment_hits_circle(prev_tip, tip, f.x, f.y, f.radius)]:
                self.fruits.remove(fruit)
                self.slice(fruit, segment_point_distance(prev_tip, tip, fruit.x, fruit.y))

        for half in self.halves:
            half.vy += half.gravity * dt
            half.x += half.vx * dt
            half.y += half.vy * dt
        self.halves = [h for h in self.halves if h.y - h.radius < HEIGHT]
        self.popups = [p for p in self.popups if self.elapsed - p.born < POPUP_LIFE]

        if self.mode == "classic" and self.lives <= 0:
            self.lives = 0
            self.finish()
        elif self.mode == "zen" and self.time_left <= 0:
            self.time_left = 0.0
            self.finish()

    def slice(self, fruit: Fruit, dist: float):
        """切中一个水果。dist 为刀锋线段到圆心的最短距离，用于判定会心一击。"""
        if fruit.is_bomb:
            self.lives -= 1
            self.end_stroke()
            self.popups.append(Popup(int(fruit.x), int(fruit.y), "-1 命", "-1 LIFE", (0, 0, 255), self.elapsed))
            return

        self.stroke_hits += 1
        self.stroke_gap = 0.0
        self.sliced += 1
        self.best_stroke = max(self.best_stroke, self.stroke_hits)

        # 一刀切中 3 个起整刀翻倍：达到 3 的那一刻把前 3 个的差额一次补足
        if self.stroke_hits < COMBO_MIN:
            gain = 1
        elif self.stroke_hits == COMBO_MIN:
            gain = 1 + COMBO_MIN
        else:
            gain = 2

        critical = dist <= fruit.radius * CRITICAL_RATIO
        if critical:
            gain += CRITICAL_BONUS

        self.score += gain
        self.popups.append(Popup(int(fruit.x), int(fruit.y), f"+{gain}", f"+{gain}", (255, 255, 255), self.elapsed))
        if critical:
            self.popups.append(
                Popup(int(fruit.x), int(fruit.y) - 44, "会心一击", "CRITICAL", (0, 220, 255), self.elapsed, 22)
            )
        if self.stroke_hits >= COMBO_MIN:
            self.banner = (f"{self.stroke_hits} 连切", f"{self.stroke_hits} FRUIT COMBO")
            self.banner_until = self.elapsed + 1.0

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

        while self.mode == "classic" and self.score >= self.next_life_bonus:
            self.next_life_bonus += LIFE_BONUS_STEP
            if self.lives < LIVES:
                self.lives += 1
                self.popups.append(Popup(int(fruit.x), int(fruit.y) + 44, "+1 命", "+1 LIFE", (60, 220, 60), self.elapsed, 22))

    def finish(self):
        self.state = "over"
        self.new_best = self.score > self.best
        if self.new_best:
            self.best = self.score
            save_best(self.best)

    def _draw_lives(self, display: np.ndarray):
        """右上角用 X 图形表示生命：失去的命显示为红色。"""
        for i in range(LIVES):
            cx = WIDTH - 60 - (LIVES - 1 - i) * 36
            cy = 46
            color = (60, 60, 230) if i >= self.lives else (200, 200, 200)
            cv2.line(display, (cx - 11, cy - 11), (cx + 11, cy + 11), color, 4, cv2.LINE_AA)
            cv2.line(display, (cx + 11, cy - 11), (cx - 11, cy + 11), color, 4, cv2.LINE_AA)

    def _render_menu(self, display: np.ndarray) -> np.ndarray:
        cx = WIDTH // 2
        return draw_texts(
            display,
            [
                ("手势切水果", "FRUIT SLICER", (cx, 170), 64, (255, 255, 255), "mm"),
                (
                    "1　经典模式　3 条命 · 漏果或切到炸弹扣 1 命 · 每满 100 分补 1 命",
                    "1  CLASSIC  3 lives, miss or bomb costs 1 life",
                    (cx, 300),
                    24,
                    (230, 230, 230),
                    "mm",
                ),
                ("2　禅模式　90 秒 · 没有炸弹 · 不会失败", "2  ZEN  90 seconds, no bombs", (cx, 350), 24, (230, 230, 230), "mm"),
                (f"最高分 {self.best}", f"BEST {self.best}", (cx, 430), 26, (0, 220, 255), "mm"),
                ("按 1 或 2 开始　ESC 退出", "press 1 or 2 to start, ESC to quit", (cx, 500), 22, (160, 160, 160), "mm"),
                ("挥手切水果：手静止时刀会消失", "wave to slice: the blade only tracks motion", (cx, 560), 18, (140, 140, 140), "mm"),
            ],
        )

    def _over_texts(self) -> list:
        cx = WIDTH // 2
        title = ("游戏结束", "GAME OVER") if self.mode == "classic" else ("时间到", "TIME UP")
        best_text = f"最高分 {self.best}" + ("　新纪录！" if self.new_best else "")
        return [
            (title[0], title[1], (cx, 200), 60, (60, 60, 230), "mm"),
            (f"得分 {self.score}", f"SCORE {self.score}", (cx, 290), 40, (255, 255, 255), "mm"),
            (best_text, f"BEST {self.best}", (cx, 350), 26, (0, 220, 255) if self.new_best else (170, 170, 170), "mm"),
            (
                f"切中 {self.sliced} 个　最大一刀 {self.best_stroke} 连",
                f"sliced {self.sliced}  best stroke {self.best_stroke}",
                (cx, 410),
                24,
                (200, 200, 200),
                "mm",
            ),
            ("按 R 重开　按 M 回开始页　ESC 退出", "R restart  M menu  ESC quit", (cx, 490), 22, (160, 160, 160), "mm"),
        ]

    def render(self, frame: np.ndarray) -> np.ndarray:
        """摄像头画面压暗做底，叠加水果、飘字与 HUD。"""
        display = cv2.convertScaleAbs(frame, alpha=0.5)
        if self.state == "menu":
            return self._render_menu(display)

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

        texts = []
        for popup in self.popups:
            age = self.elapsed - popup.born
            texts.append((popup.text, popup.text_en, (popup.x, popup.y - int(60 * age)), popup.size, popup.color, "mm"))

        texts.append((str(self.score), str(self.score), (78, 46), 44, (255, 255, 255), "lm"))
        texts.append((f"最高分 {self.best}", f"BEST {self.best}", (30, 92), 20, (170, 170, 170), "lm"))
        if self.mode == "classic":
            self._draw_lives(display)
            texts.append(("生命", "LIVES", (WIDTH - 150, 92), 20, (170, 170, 170), "rm"))
        else:
            texts.append((f"{self.time_left:04.1f} 秒", f"{self.time_left:04.1f}s", (WIDTH - 30, 46), 40, (255, 255, 255), "rm"))
        if self.elapsed < self.banner_until:
            texts.append((self.banner[0], self.banner[1], (WIDTH // 2, 46), 30, (0, 220, 255), "mm"))
        texts.append(("P 暂停", "P pause", (30, HEIGHT - 30), 18, (150, 150, 150), "lm"))
        if self.paused:
            texts.append(("已暂停", "PAUSED", (WIDTH // 2, HEIGHT // 2), 56, (255, 255, 255), "mm"))
        if self.state == "over":
            texts.extend(self._over_texts())
        return draw_texts(display, texts)


def draw_trail(display: np.ndarray, trail: list, now: float):
    """绘制刀光：越新的线段越粗。trail 元素为 (x, y, 时间戳)。"""
    for i in range(1, len(trail)):
        freshness = 1 - (now - trail[i][2]) / TRAIL_LIFE
        thickness = max(1, int(10 * freshness))
        cv2.line(display, trail[i - 1][:2], trail[i][:2], (255, 255, 255), thickness, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser(description="手势切水果：摄像头运动检测 + 虚拟水果")
    parser.add_argument("--source", default="0", help="视频源：摄像头索引（如 0）或视频文件路径，默认 0")
    parser.add_argument("--mode", choices=["classic", "zen"], help="直接进入指定模式，跳过开始页")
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
    if args.mode:
        game.start(args.mode)
    trail: list = []
    prev_tip = None
    last = time.time()
    window_name = "Fruit Slicer"
    window_created = False

    print("挥手切水果。按 ESC 退出；P 暂停；游戏结束后按 R 重开、M 回开始页。")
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

        tip = None
        if game.state == "playing" and not game.paused:
            tip = tracker.get_blade_point(frame)
            game.update(dt, prev_tip, tip)
        prev_tip = tip

        if tip is not None:
            trail.append((tip[0], tip[1], now))
        trail = [p for p in trail if now - p[2] <= TRAIL_LIFE]

        display = game.render(frame)
        if game.state != "menu":
            draw_trail(display, trail, now)
        cv2.imshow(window_name, display)
        window_created = True

        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            break
        if key in (ord("p"), ord("P")) and game.state == "playing":
            game.paused = not game.paused
        elif game.state == "menu":
            if key == ord("1"):
                game.start("classic")
                trail.clear()
            elif key == ord("2"):
                game.start("zen")
                trail.clear()
        elif game.state == "over":
            if key in (ord("r"), ord("R")):
                game.start(game.mode)
                trail.clear()
            elif key in (ord("m"), ord("M")):
                game.to_menu()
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
