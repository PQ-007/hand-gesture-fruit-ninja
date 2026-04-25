import math
import json
import os
import random
import time
import urllib.request
from collections import deque
from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np


WIDTH = 1280
HEIGHT = 720
GRAVITY = 850.0
SPAWN_EVERY = 0.85
GAME_TIME = 30
SLASH_SPEED_THRESHOLD = 900.0
MAX_LEADERBOARD_ENTRIES = 8
MAX_NAME_LENGTH = 10

DETECT_W = 640
DETECT_H = 360

# ── Palette ───────────────────────────────────────────────────────────────────
C_BG        = (10,   8,  20)       # near-black purple
C_PANEL     = (28,  22,  50)       # dark panel
C_BORDER    = (90,  60, 180)       # purple border
C_GOLD      = (30, 210, 255)       # BGR gold
C_SILVER    = (200, 200, 200)
C_BRONZE    = (60, 130, 210)       # BGR bronze
C_WHITE     = (255, 255, 255)
C_DIM       = (160, 140, 180)
C_GREEN     = (80, 230, 80)
C_TIMER_LO  = (60,  60, 255)      # red when low
C_TIMER_MID = (0,  200, 255)      # yellow mid
C_TIMER_HI  = (0,  200, 100)      # green high
C_ACCENT    = (200, 80, 255)      # hot magenta accent


def blend(frame, color, alpha, rect):
    """Fill a rect on frame with color at given alpha."""
    x1, y1, x2, y2 = rect
    sub = frame[y1:y2, x1:x2]
    colored = np.full_like(sub, color[::-1] if len(color) == 3 else color)
    cv2.addWeighted(colored, alpha, sub, 1 - alpha, 0, sub)
    frame[y1:y2, x1:x2] = sub


def rounded_rect(frame, x1, y1, x2, y2, r, color, thickness=-1):
    """Draw a rounded rectangle."""
    if thickness == -1:
        cv2.rectangle(frame, (x1 + r, y1), (x2 - r, y2), color, -1)
        cv2.rectangle(frame, (x1, y1 + r), (x2, y2 - r), color, -1)
        for cx, cy in [(x1+r, y1+r), (x2-r, y1+r), (x1+r, y2-r), (x2-r, y2-r)]:
            cv2.circle(frame, (cx, cy), r, color, -1)
    else:
        cv2.rectangle(frame, (x1 + r, y1), (x2 - r, y1), color, thickness)
        cv2.rectangle(frame, (x1 + r, y2), (x2 - r, y2), color, thickness)
        cv2.rectangle(frame, (x1, y1 + r), (x1, y2 - r), color, thickness)
        cv2.rectangle(frame, (x2, y1 + r), (x2, y2 - r), color, thickness)
        for cx, cy, a1, a2 in [
            (x1+r, y1+r, 180, 270), (x2-r, y1+r, 270, 360),
            (x1+r, y2-r,  90, 180), (x2-r, y2-r,   0,  90),
        ]:
            cv2.ellipse(frame, (cx, cy), (r, r), 0, a1, a2, color, thickness)


def put_text_centered(frame, text, cx, y, font, scale, color, thickness=1):
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    cv2.putText(frame, text, (cx - tw // 2, y), font, scale, color, thickness, cv2.LINE_AA)


def put_text_shadow(frame, text, x, y, font, scale, color, thickness=2):
    cv2.putText(frame, text, (x+2, y+2), font, scale, (0,0,0), thickness+1, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_B = cv2.FONT_HERSHEY_DUPLEX


@dataclass
class Fruit:
    kind: str
    x: float
    y: float
    vx: float
    vy: float
    radius: int
    alive: bool = True


@dataclass
class Particle:
    x: float
    y: float
    vx: float
    vy: float
    life: float
    max_life: float
    color: tuple


class HandGestureFruitNinja:
    def __init__(self):
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.cap.set(cv2.CAP_PROP_FPS, 60)

        self.tracker_mode = None
        self.mp_hands = None
        self.hands = None
        self.hand_landmarker = None

        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            self.mp_hands = mp.solutions.hands
            self.hands = self.mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=1,
                model_complexity=0,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self.tracker_mode = "solutions"
        else:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            model_path = self.ensure_hand_landmarker_model()
            options = mp_vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=model_path),
                running_mode=mp_vision.RunningMode.VIDEO,
                num_hands=1,
                min_hand_detection_confidence=0.5,
                min_hand_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self.hand_landmarker = mp_vision.HandLandmarker.create_from_options(options)
            self.tracker_mode = "tasks"

        self.fruits = []
        self.particles = []
        self.slash_points = deque(maxlen=20)
        self.last_tip = None
        self.tip_velocity = (0.0, 0.0)
        self.smoothed_tip = None

        self.score = 0
        self.game_over = False
        self.game_over_at = None
        self.started_at = time.time()
        self.last_spawn = 0.0
        self.score_pops = []
        self.score_recorded = False
        self.name_input_active = False
        self.name_buffer = ""
        self.latest_saved_name = ""
        self.latest_saved_score = -1

        # Cursor blink
        self.cursor_blink_t = 0.0

        self.leaderboard_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "leaderboard.json")
        self.leaderboard = self.load_leaderboard()

    # ── Leaderboard I/O ───────────────────────────────────────────────────────

    def load_leaderboard(self):
        if not os.path.exists(self.leaderboard_path):
            return []
        try:
            with open(self.leaderboard_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            cleaned = []
            for item in data:
                if not isinstance(item, dict):
                    continue
                name = str(item.get("name", "ANON")).strip().upper() or "ANON"
                score = int(item.get("score", 0))
                at = str(item.get("at", ""))
                cleaned.append({"name": name[:MAX_NAME_LENGTH], "score": score, "at": at})
            cleaned.sort(key=lambda x: x["score"], reverse=True)
            return cleaned[:MAX_LEADERBOARD_ENTRIES]
        except Exception:
            return []

    def save_leaderboard(self):
        os.makedirs(os.path.dirname(self.leaderboard_path), exist_ok=True)
        with open(self.leaderboard_path, "w", encoding="utf-8") as f:
            json.dump(self.leaderboard, f, indent=2)

    def record_score(self, name):
        if self.score_recorded:
            return
        safe_name = name.strip().upper() or "ANON"
        self.score_recorded = True
        self.latest_saved_name = safe_name[:MAX_NAME_LENGTH]
        self.latest_saved_score = self.score
        entry = {"name": self.latest_saved_name, "score": self.score, "at": time.strftime("%Y-%m-%d %H:%M")}
        self.leaderboard.append(entry)
        self.leaderboard.sort(key=lambda x: x["score"], reverse=True)
        self.leaderboard = self.leaderboard[:MAX_LEADERBOARD_ENTRIES]
        self.save_leaderboard()

    def handle_name_key(self, key):
        if not self.name_input_active:
            return
        if key in (13, 10):                      # Enter → save
            self.record_score(self.name_buffer if self.name_buffer else "ANON")
            self.name_input_active = False
        elif key == 8:                            # Backspace
            self.name_buffer = self.name_buffer[:-1]
        elif key != 255 and chr(key).isalnum() and len(self.name_buffer) < MAX_NAME_LENGTH:
            self.name_buffer += chr(key).upper()

    # ── MediaPipe helpers ─────────────────────────────────────────────────────

    @staticmethod
    def ensure_hand_landmarker_model():
        assets_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
        os.makedirs(assets_dir, exist_ok=True)
        model_path = os.path.join(assets_dir, "hand_landmarker.task")
        if os.path.exists(model_path):
            return model_path
        urllib.request.urlretrieve(
            "https://storage.googleapis.com/mediapipe-models/"
            "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
            model_path,
        )
        return model_path

    def smooth_tip(self, raw_tip):
        if self.smoothed_tip is None:
            self.smoothed_tip = raw_tip
            return raw_tip
        dx = raw_tip[0] - self.smoothed_tip[0]
        dy = raw_tip[1] - self.smoothed_tip[1]
        self.tip_velocity = (
            dx * 0.7 + self.tip_velocity[0] * 0.3,
            dy * 0.7 + self.tip_velocity[1] * 0.3,
        )
        self.smoothed_tip = (
            int(raw_tip[0] + self.tip_velocity[0] * 0.4),
            int(raw_tip[1] + self.tip_velocity[1] * 0.4),
        )
        return self.smoothed_tip

    def reset_tip(self):
        self.last_tip = None
        self.smoothed_tip = None
        self.tip_velocity = (0.0, 0.0)

    # ── Game logic ────────────────────────────────────────────────────────────

    def set_game_over(self):
        if not self.game_over:
            self.game_over = True
            self.game_over_at = time.time()
            self.name_input_active = True
            self.name_buffer = ""

    def spawn_fruit(self):
        kind_roll = random.random()
        if kind_roll < 0.15:
            kind, radius = "bomb", random.randint(24, 30)
        elif kind_roll < 0.65:
            kind, radius = "pineapple", random.randint(28, 36)
        else:
            kind = random.choice(["apple", "orange", "watermelon"])
            radius = random.randint(26, 38)
        x = random.randint(120, WIDTH - 120)
        y = HEIGHT + random.randint(30, 120)
        self.fruits.append(Fruit(kind=kind, x=x, y=y,
                                  vx=random.uniform(-220, 220),
                                  vy=random.uniform(-1020, -860),
                                  radius=radius))

    def update_fruits(self, dt):
        for f in self.fruits:
            if not f.alive:
                continue
            f.vy += GRAVITY * dt
            f.x  += f.vx * dt
            f.y  += f.vy * dt
        self.fruits = [f for f in self.fruits if f.alive and f.y - f.radius <= HEIGHT + 8]

    def spawn_splash(self, x, y, base_color):
        for _ in range(18):
            angle = random.uniform(0, math.tau)
            speed = random.uniform(120, 440)
            life  = random.uniform(0.22, 0.55)
            color = tuple(int(c) for c in np.clip(np.array(base_color) + random.randint(-25, 25), 0, 255))
            self.particles.append(Particle(x=x, y=y,
                vx=math.cos(angle)*speed, vy=math.sin(angle)*speed,
                life=life, max_life=life, color=color))

    def update_particles(self, dt):
        alive = []
        for p in self.particles:
            p.life -= dt
            if p.life <= 0:
                continue
            p.vy += GRAVITY * 0.45 * dt
            p.x  += p.vx * dt
            p.y  += p.vy * dt
            alive.append(p)
        self.particles = alive

    @staticmethod
    def dist_pt_seg(px, py, ax, ay, bx, by):
        abx, aby = bx-ax, by-ay
        ab2 = abx*abx + aby*aby
        if ab2 == 0:
            return math.hypot(px-ax, py-ay)
        t = max(0.0, min(1.0, ((px-ax)*abx + (py-ay)*aby) / ab2))
        return math.hypot(px-(ax+t*abx), py-(ay+t*aby))

    def process_slice(self, tip, dt):
        if self.last_tip is None:
            self.last_tip = tip
            return
        x0, y0 = self.last_tip
        x1, y1 = tip
        speed = math.hypot(x1-x0, y1-y0) / max(dt, 1e-6)
        self.last_tip = tip
        if speed < SLASH_SPEED_THRESHOLD:
            return
        for fruit in self.fruits:
            if not fruit.alive:
                continue
            if self.dist_pt_seg(fruit.x, fruit.y, x0, y0, x1, y1) <= fruit.radius + 6:
                fruit.alive = False
                if fruit.kind == "bomb":
                    self.spawn_splash(fruit.x, fruit.y, (30, 30, 30))
                else:
                    pts = 12 if fruit.kind == "pineapple" else 8
                    self.score += pts
                    self.score_pops.append((f"+{pts}", int(fruit.x), int(fruit.y), time.time()))
                    juice = {"pineapple":(80,210,255),"apple":(70,200,70),
                             "orange":(50,165,255),"watermelon":(90,110,245)}.get(fruit.kind,(120,220,255))
                    self.spawn_splash(fruit.x, fruit.y, juice)

    # ── Drawing ───────────────────────────────────────────────────────────────

    def draw_fruit(self, frame, fruit):
        cx, cy, r = int(fruit.x), int(fruit.y), int(fruit.radius)
        if fruit.kind == "bomb":
            cv2.circle(frame, (cx, cy), r, (25,25,25), -1)
            cv2.circle(frame, (cx, cy), r, (80,80,80), 2)
            cv2.circle(frame, (cx-8, cy-8), r//3, (65,65,65), -1)
            cv2.line(frame, (cx, cy-r), (cx+7, cy-r-14), (70,70,70), 3)
            # spark
            cv2.circle(frame, (cx+7, cy-r-14), 3, (40,180,255), -1)
            return
        if fruit.kind == "pineapple":
            cv2.ellipse(frame, (cx,cy), (r-2,r+8), 0, 0, 360, (0,210,250), -1)
            cv2.ellipse(frame, (cx,cy), (r-2,r+8), 0, 0, 360, (0,170,210), 2)
            for off in range(-r, r+1, 9):
                cv2.line(frame, (cx-r+3,cy+off),(cx+r-3,cy+off+8),(10,170,210),2)
                cv2.line(frame, (cx-r+3,cy+off+8),(cx+r-3,cy+off),(10,170,210),2)
            for i in range(-2,3):
                cv2.line(frame,(cx,cy-r-5),(cx+i*8,cy-r-25-abs(i)*3),(40,200,60),3)
            return
        pal = {"apple":(70,80,230),"orange":(40,170,255),"watermelon":(80,180,40)}
        fill = pal.get(fruit.kind, (180,180,180))
        cv2.circle(frame, (cx,cy), r, fill, -1)
        cv2.circle(frame, (cx,cy), r, tuple(max(0,c-40) for c in fill), 2)
        cv2.circle(frame, (cx-r//3, cy-r//3), r//4, (255,255,255), -1)
        cv2.line(frame, (cx,cy-r),(cx+5,cy-r-10),(30,100,40),3)

    def draw_particles(self, frame):
        for p in self.particles:
            a = p.life / p.max_life
            cv2.circle(frame,(int(p.x),int(p.y)),max(2,int(5*a)),
                       tuple(int(c*a) for c in p.color),-1)

    def draw_slash(self, frame):
        if len(self.slash_points) < 2:
            return
        overlay = frame.copy()
        pts = list(self.slash_points)
        for i in range(1, len(pts)):
            t = i / len(pts)
            th = max(1, int(16*t))
            cv2.line(overlay, pts[i-1], pts[i], (255,210,80), th)
            cv2.line(overlay, pts[i-1], pts[i], (255,255,255), max(1,th//3))
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    def draw_score_pops(self, frame):
        now = time.time()
        alive = []
        for text, x, y, born in self.score_pops:
            age = now - born
            if age > 0.8:
                continue
            a = 1.0 - age / 0.8
            col = tuple(int(c*a) for c in (80,255,80))
            put_text_shadow(frame, text, x-10, y-int(age*90), FONT_B, 1.1, col, 2)
            alive.append((text, x, y, born))
        self.score_pops = alive

    def draw_timer_bar(self, frame, now):
        elapsed   = now - self.started_at
        remaining = max(0.0, GAME_TIME - elapsed)
        frac      = remaining / GAME_TIME

        bx, by, bw, bh = 24, HEIGHT-40, WIDTH-48, 22
        # background track
        rounded_rect(frame, bx, by, bx+bw, by+bh, 6, (40,35,60))

        # fill color
        if frac > 0.5:   col = C_TIMER_HI
        elif frac > 0.25: col = C_TIMER_MID
        else:             col = C_TIMER_LO

        fw = int(bw * frac)
        if fw > 8:
            rounded_rect(frame, bx, by, bx+fw, by+bh, 6, col)

        # border
        rounded_rect(frame, bx, by, bx+bw, by+bh, 6, (100,80,160), 2)

        # pulsing low-time warning
        if frac < 0.25 and int(now*4) % 2 == 0:
            rounded_rect(frame, bx-2, by-2, bx+bw+2, by+bh+2, 7, C_TIMER_LO, 2)

        label = f"{int(remaining)}s"
        put_text_centered(frame, label, WIDTH//2, by-6, FONT_B, 0.8, (220,220,220), 2)

    def draw_ingame_hud(self, frame, now):
        # Score badge top-left
        put_text_shadow(frame, f"Score: {self.score}", 24, 52, FONT_B, 1.4, C_WHITE, 2)
        self.draw_timer_bar(frame, now)

    # ── Game-over / Leaderboard overlay ──────────────────────────────────────

    def draw_game_over(self, frame, now):
        # Full dark overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (0,0),(WIDTH,HEIGHT),(0,0,0),-1)
        cv2.addWeighted(overlay, 0.62, frame, 0.38, 0, frame)

        # ── Left panel: result ───────────────────────────────────────────────
        lx1, ly1, lx2, ly2 = 60, 80, 560, HEIGHT-60
        rounded_rect(frame, lx1, ly1, lx2, ly2, 18, (22,16,45))
        rounded_rect(frame, lx1, ly1, lx2, ly2, 18, C_BORDER, 2)

        # Title
        put_text_centered(frame, "TIME'S UP!", (lx1+lx2)//2, ly1+74, FONT_B, 2.0, C_ACCENT, 4)

        # Score
        put_text_centered(frame, "YOUR SCORE", (lx1+lx2)//2, ly1+130, FONT, 0.75, C_DIM, 1)
        score_str = str(self.score)
        put_text_centered(frame, score_str, (lx1+lx2)//2, ly1+210, FONT_B, 3.5, C_GOLD, 5)

        # Rank achieved
        rank = next((i+1 for i, e in enumerate(self.leaderboard)
                     if e["name"] == self.latest_saved_name and e["score"] == self.latest_saved_score), None)
        if rank and self.score_recorded:
            rank_col = [C_GOLD, C_SILVER, C_BRONZE][min(rank-1,2)] if rank<=3 else C_WHITE
            medal = ["🥇","🥈","🥉"][rank-1] if rank<=3 else f"#{rank}"
            put_text_centered(frame, f"Rank  {medal}", (lx1+lx2)//2, ly1+270, FONT_B, 1.1, rank_col, 2)

        # ── Name input or restart prompt ─────────────────────────────────────
        if self.name_input_active:
            put_text_centered(frame, "ENTER YOUR NAME", (lx1+lx2)//2, ly1+340, FONT, 0.75, C_DIM, 1)

            # input box
            ibx1, iby1, ibx2, iby2 = lx1+50, ly1+355, lx2-50, ly1+405
            rounded_rect(frame, ibx1, iby1, ibx2, iby2, 8, (40,30,70))
            rounded_rect(frame, ibx1, iby1, ibx2, iby2, 8, C_ACCENT, 2)

            # blinking cursor
            self.cursor_blink_t += 0.016
            show_cursor = int(self.cursor_blink_t * 2) % 2 == 0
            display = self.name_buffer + ("|" if show_cursor else " ")
            put_text_centered(frame, display, (ibx1+ibx2)//2, iby2-10, FONT_B, 1.1, C_WHITE, 2)

            put_text_centered(frame, "Press ENTER to save", (lx1+lx2)//2, ly1+430, FONT, 0.68, C_DIM, 1)

        elif self.score_recorded:
            put_text_centered(frame, "Score saved!", (lx1+lx2)//2, ly1+360, FONT_B, 0.9, C_GREEN, 2)
            put_text_centered(frame, "R  to play again    Q  to quit",
                              (lx1+lx2)//2, ly1+430, FONT, 0.75, (255,220,80), 2)
        else:
            put_text_centered(frame, "R  to play again    Q  to quit",
                              (lx1+lx2)//2, ly1+390, FONT, 0.75, (255,220,80), 2)

        # ── Right panel: leaderboard ─────────────────────────────────────────
        rx1, ry1, rx2, ry2 = 600, 80, WIDTH-60, HEIGHT-60
        rounded_rect(frame, rx1, ry1, rx2, ry2, 18, (22,16,45))
        rounded_rect(frame, rx1, ry1, rx2, ry2, 18, C_BORDER, 2)

        # Header
        cx = (rx1+rx2)//2
        put_text_centered(frame, "LEADERBOARD", cx, ry1+52, FONT_B, 1.1, C_GOLD, 2)
        # Divider
        cv2.line(frame, (rx1+30, ry1+65), (rx2-30, ry1+65), C_BORDER, 1)

        if not self.leaderboard:
            put_text_centered(frame, "No scores yet!", cx, ry1+140, FONT, 0.85, C_DIM, 1)
        else:
            row_h = 52
            for i, entry in enumerate(self.leaderboard):
                ey = ry1 + 95 + i * row_h

                # Highlight current entry
                is_me = (self.score_recorded
                         and entry["name"] == self.latest_saved_name
                         and entry["score"] == self.latest_saved_score)
                if is_me:
                    rounded_rect(frame, rx1+18, ey-32, rx2-18, ey+16, 8, (55,35,100))

                # Rank badge color
                rank_col = [C_GOLD, C_SILVER, C_BRONZE][i] if i < 3 else C_DIM
                rank_str = ["1st","2nd","3rd"][i] if i < 3 else f"{i+1}th"

                # Rank
                put_text_shadow(frame, rank_str, rx1+32, ey, FONT_B, 0.72, rank_col, 1)

                # Name
                name_col = C_WHITE if not is_me else C_GREEN
                put_text_shadow(frame, entry["name"], rx1+105, ey, FONT_B, 0.85, name_col, 2)

                # Score (right-aligned)
                score_str = str(entry["score"])
                (sw,_),_ = cv2.getTextSize(score_str, FONT_B, 0.95, 2)
                put_text_shadow(frame, score_str, rx2-sw-30, ey, FONT_B, 0.95, C_GOLD if is_me else C_WHITE, 2)

                # Date (small, below name)
                if entry.get("at"):
                    cv2.putText(frame, entry["at"], (rx1+105, ey+18),
                                FONT, 0.45, C_DIM, 1, cv2.LINE_AA)

    # ── Reset ─────────────────────────────────────────────────────────────────

    def reset(self):
        self.fruits.clear()
        self.particles.clear()
        self.slash_points.clear()
        self.score_pops.clear()
        self.reset_tip()
        self.score = 0
        self.score_recorded = False
        self.name_input_active = False
        self.name_buffer = ""
        self.latest_saved_name = ""
        self.latest_saved_score = -1
        self.cursor_blink_t = 0.0
        self.game_over = False
        self.game_over_at = None
        self.started_at = time.time()
        self.last_spawn = 0.0

    # ── Main loop ─────────────────────────────────────────────────────────────

    def run(self):
        prev = time.time()
        while True:
            ok, frame = self.cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            frame = cv2.resize(frame, (WIDTH, HEIGHT))

            now = time.time()
            dt  = min(0.033, now - prev)
            prev = now

            # Hand tracking on half-res
            small = cv2.resize(frame, (DETECT_W, DETECT_H))
            rgb   = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

            tip = None
            if self.tracker_mode == "solutions":
                result = self.hands.process(rgb)
                if result.multi_hand_landmarks:
                    lm = result.multi_hand_landmarks[0].landmark[self.mp_hands.HandLandmark.INDEX_FINGER_TIP]
                    raw = (int(lm.x * WIDTH), int(lm.y * HEIGHT))
                    tip = self.smooth_tip(raw)
                    self.slash_points.append(tip)
                    if not self.game_over:
                        self.process_slice(tip, dt)
                else:
                    self.reset_tip()
            else:
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = self.hand_landmarker.detect_for_video(mp_img, int(now*1000))
                if result.hand_landmarks:
                    lm = result.hand_landmarks[0][8]
                    raw = (int(lm.x * WIDTH), int(lm.y * HEIGHT))
                    tip = self.smooth_tip(raw)
                    self.slash_points.append(tip)
                    if not self.game_over:
                        self.process_slice(tip, dt)
                else:
                    self.reset_tip()

            # Timer
            if not self.game_over and (now - self.started_at) >= GAME_TIME:
                self.set_game_over()

            # Spawn & physics
            if not self.game_over:
                if now - self.last_spawn > SPAWN_EVERY:
                    self.spawn_fruit()
                    self.last_spawn = now
                self.update_fruits(dt)

            self.update_particles(dt)

            # Draw game world
            for f in self.fruits:
                if f.alive:
                    self.draw_fruit(frame, f)
            self.draw_particles(frame)
            self.draw_slash(frame)
            self.draw_score_pops(frame)

            # Finger cursor
            if tip is not None:
                cv2.circle(frame, tip, 6,  (255,255,255), -1)
                cv2.circle(frame, tip, 14, (255,220,80),   2)

            # HUD
            if not self.game_over:
                self.draw_ingame_hud(frame, now)
            else:
                self.draw_ingame_hud(frame, now)   # keep score/bar visible under overlay
                self.draw_game_over(frame, now)

            cv2.imshow("Fruit Ninja", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

            if self.game_over:
                if not self.score_recorded:
                    self.handle_name_key(key)
                can_restart = not self.name_input_active
                if key == ord("r") and can_restart:
                    self.reset()

        self.cap.release()
        if self.hands:
            self.hands.close()
        if self.hand_landmarker:
            self.hand_landmarker.close()
        cv2.destroyAllWindows()


def main():
    game = HandGestureFruitNinja()
    game.run()


if __name__ == "__main__":
    main()