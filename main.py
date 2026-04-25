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
MAX_LEADERBOARD_ENTRIES = 5
MAX_NAME_LENGTH = 10

DETECT_W = 640
DETECT_H = 360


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
        self.latest_saved_at = ""

        self.leaderboard_path = os.path.join(os.path.dirname(__file__), "assets", "leaderboard.json")
        self.leaderboard = self.load_leaderboard()

    def load_leaderboard(self):
        if not os.path.exists(self.leaderboard_path):
            return []
        try:
            with open(self.leaderboard_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, list):
                return []
            cleaned = []
            for item in data:
                if not isinstance(item, dict):
                    continue
                name = str(item.get("name", "ANON")).strip().upper()
                if not name:
                    name = "ANON"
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

    def record_score_to_leaderboard(self, name):
        if self.score_recorded:
            return
        safe_name = str(name).strip().upper()
        if not safe_name:
            safe_name = "ANON"
        self.score_recorded = True
        self.latest_saved_at = time.strftime("%Y-%m-%d %H:%M:%S")
        entry = {
            "name": safe_name[:MAX_NAME_LENGTH],
            "score": int(self.score),
            "at": self.latest_saved_at,
        }
        self.leaderboard.append(entry)
        self.leaderboard.sort(key=lambda x: x["score"], reverse=True)
        self.leaderboard = self.leaderboard[:MAX_LEADERBOARD_ENTRIES]
        self.save_leaderboard()

    def handle_name_input_key(self, key):
        if not self.name_input_active:
            return

        # Enter key saves current score with typed name.
        if key in (13, 10):
            self.record_score_to_leaderboard(self.name_buffer)
            self.name_input_active = False
            return

        if key == 8:
            self.name_buffer = self.name_buffer[:-1]
            return

        if key == 255:
            return

        ch = chr(key)
        if ch.isalnum() and len(self.name_buffer) < MAX_NAME_LENGTH:
            self.name_buffer += ch.upper()

    @staticmethod
    def ensure_hand_landmarker_model():
        assets_dir = os.path.join(os.path.dirname(__file__), "assets")
        os.makedirs(assets_dir, exist_ok=True)
        model_path = os.path.join(assets_dir, "hand_landmarker.task")
        if os.path.exists(model_path):
            return model_path
        model_url = (
            "https://storage.googleapis.com/mediapipe-models/"
            "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
        )
        urllib.request.urlretrieve(model_url, model_path)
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

    def set_game_over(self):
        if not self.game_over:
            self.game_over = True
            self.game_over_at = time.time()
            self.name_input_active = True
            self.name_buffer = ""

    def spawn_fruit(self):
        kind_roll = random.random()
        if kind_roll < 0.15:
            kind = "bomb"
            radius = random.randint(24, 30)
        elif kind_roll < 0.65:
            kind = "pineapple"
            radius = random.randint(28, 36)
        else:
            kind = random.choice(["apple", "orange", "watermelon"])
            radius = random.randint(26, 38)

        x = random.randint(120, WIDTH - 120)
        y = HEIGHT + random.randint(30, 120)
        vx = random.uniform(-220, 220)
        vy = random.uniform(-1020, -860)
        self.fruits.append(Fruit(kind=kind, x=x, y=y, vx=vx, vy=vy, radius=radius))

    def update_fruits(self, dt):
        for fruit in self.fruits:
            if not fruit.alive:
                continue
            fruit.vy += GRAVITY * dt
            fruit.x += fruit.vx * dt
            fruit.y += fruit.vy * dt
        self.fruits = [f for f in self.fruits if f.alive and f.y - f.radius <= HEIGHT + 8]

    def spawn_splash(self, x, y, base_color):
        for _ in range(16):
            angle = random.uniform(0, math.tau)
            speed = random.uniform(120, 420)
            life = random.uniform(0.22, 0.5)
            color = tuple(
                int(c)
                for c in np.clip(np.array(base_color) + random.randint(-20, 20), 0, 255)
            )
            self.particles.append(Particle(
                x=x, y=y,
                vx=math.cos(angle) * speed,
                vy=math.sin(angle) * speed,
                life=life, max_life=life, color=color,
            ))

    def update_particles(self, dt):
        alive = []
        for p in self.particles:
            p.life -= dt
            if p.life <= 0:
                continue
            p.vy += GRAVITY * 0.45 * dt
            p.x += p.vx * dt
            p.y += p.vy * dt
            alive.append(p)
        self.particles = alive

    @staticmethod
    def distance_point_to_segment(px, py, ax, ay, bx, by):
        abx, aby = bx - ax, by - ay
        apx, apy = px - ax, py - ay
        ab_len_sq = abx * abx + aby * aby
        if ab_len_sq == 0:
            return math.hypot(px - ax, py - ay)
        t = max(0.0, min(1.0, (apx * abx + apy * aby) / ab_len_sq))
        return math.hypot(px - (ax + t * abx), py - (ay + t * aby))

    def process_slice(self, current_tip, dt):
        if self.last_tip is None:
            self.last_tip = current_tip
            return
        x0, y0 = self.last_tip
        x1, y1 = current_tip
        speed = math.hypot(x1 - x0, y1 - y0) / max(dt, 1e-6)
        self.last_tip = current_tip
        if speed < SLASH_SPEED_THRESHOLD:
            return
        for fruit in self.fruits:
            if not fruit.alive:
                continue
            dist = self.distance_point_to_segment(fruit.x, fruit.y, x0, y0, x1, y1)
            if dist <= fruit.radius + 6:
                fruit.alive = False
                if fruit.kind == "bomb":
                    self.spawn_splash(fruit.x, fruit.y, (30, 30, 30))
                    # Bomb just vanishes — no penalty, no game over
                else:
                    points = 12 if fruit.kind == "pineapple" else 8
                    self.score += points
                    self.score_pops.append((f"+{points}", int(fruit.x), int(fruit.y), time.time()))
                    juice_color = {
                        "pineapple": (80, 210, 255),
                        "apple": (70, 200, 70),
                        "orange": (50, 165, 255),
                        "watermelon": (90, 110, 245),
                    }.get(fruit.kind, (120, 220, 255))
                    self.spawn_splash(fruit.x, fruit.y, juice_color)

    def draw_fruit(self, frame, fruit):
        cx, cy, r = int(fruit.x), int(fruit.y), int(fruit.radius)
        if fruit.kind == "bomb":
            cv2.circle(frame, (cx, cy), r, (30, 30, 30), -1)
            cv2.circle(frame, (cx - 8, cy - 8), r // 3, (70, 70, 70), -1)
            cv2.line(frame, (cx, cy - r), (cx + 7, cy - r - 12), (80, 80, 80), 3)
            return
        if fruit.kind == "pineapple":
            cv2.ellipse(frame, (cx, cy), (r - 2, r + 8), 0, 0, 360, (0, 210, 250), -1)
            for offset in range(-r, r + 1, 9):
                cv2.line(frame, (cx - r + 3, cy + offset), (cx + r - 3, cy + offset + 8), (10, 170, 210), 2)
                cv2.line(frame, (cx - r + 3, cy + offset + 8), (cx + r - 3, cy + offset), (10, 170, 210), 2)
            for i in range(-2, 3):
                cv2.line(frame, (cx, cy - r - 5), (cx + i * 8, cy - r - 25 - abs(i) * 3), (40, 190, 60), 3)
            return
        palette = {"apple": (70, 80, 230), "orange": (40, 170, 255), "watermelon": (80, 180, 40)}
        fill = palette.get(fruit.kind, (180, 180, 180))
        cv2.circle(frame, (cx, cy), r, fill, -1)
        cv2.circle(frame, (cx - r // 3, cy - r // 3), r // 4, (255, 255, 255), -1)
        cv2.line(frame, (cx, cy - r), (cx + 5, cy - r - 10), (30, 100, 40), 3)

    def draw_particles(self, frame):
        for p in self.particles:
            alpha = p.life / p.max_life
            color = tuple(int(ch * alpha) for ch in p.color)
            cv2.circle(frame, (int(p.x), int(p.y)), max(2, int(5 * alpha)), color, -1)

    def draw_slash(self, frame):
        if len(self.slash_points) < 2:
            return
        overlay = frame.copy()
        points = list(self.slash_points)
        for i in range(1, len(points)):
            t = i / len(points)
            thickness = max(1, int(16 * t))
            cv2.line(overlay, points[i - 1], points[i], (255, 210, 80), thickness)
            cv2.line(overlay, points[i - 1], points[i], (255, 255, 255), max(1, thickness // 3))
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    def draw_score_pops(self, frame):
        now = time.time()
        alive = []
        for text, x, y, born in self.score_pops:
            age = now - born
            if age > 0.8:
                continue
            alpha = 1.0 - age / 0.8
            color = tuple(int(c * alpha) for c in (80, 255, 80))
            cv2.putText(frame, text, (x - 10, y - int(age * 80)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 3)
            alive.append((text, x, y, born))
        self.score_pops = alive

    def draw_timer_bar(self, frame, now):
        elapsed = now - self.started_at
        remaining = max(0.0, GAME_TIME - elapsed)
        frac = remaining / GAME_TIME

        bar_x, bar_y, bar_w, bar_h = 24, HEIGHT - 36, WIDTH - 48, 18
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (50, 50, 50), -1)

        # Color shifts green → yellow → red as time runs out
        if frac > 0.5:
            color = (0, 220, 80)
        elif frac > 0.25:
            color = (0, 200, 255)
        else:
            color = (60, 60, 255)

        fill_w = int(bar_w * frac)
        if fill_w > 0:
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), color, -1)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (120, 120, 120), 2)

        # Seconds label
        cv2.putText(frame, f"{int(remaining)}s", (bar_x + bar_w // 2 - 16, bar_y - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (220, 220, 220), 2)

    def draw_hud(self, frame, now):
        cv2.putText(frame, f"Score: {self.score}", (24, 48),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 2)
        self.draw_timer_bar(frame, now)

        if self.game_over:
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (WIDTH, HEIGHT), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

            cv2.putText(frame, "TIME'S UP!", (410, HEIGHT // 2 - 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 2.2, (70, 70, 255), 5)
            cv2.putText(frame, f"Final Score: {self.score}", (455, HEIGHT // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)

            board_x = 420
            board_y = HEIGHT // 2 + 85
            cv2.putText(frame, "Leaderboard", (board_x, board_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 220, 80), 2)
            if not self.leaderboard:
                cv2.putText(frame, "No scores yet", (board_x, board_y + 34),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (210, 210, 210), 2)
            else:
                for i, entry in enumerate(self.leaderboard, start=1):
                    line_y = board_y + 30 + i * 28
                    line = f"{i}. {entry['name']:<10} {entry['score']:>4}  {entry['at']}"
                    is_latest = entry["at"] == self.latest_saved_at and entry["score"] == self.score
                    color = (140, 255, 140) if is_latest else (255, 255, 255)
                    cv2.putText(frame, line, (board_x, line_y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2)

            if self.game_over_at:
                if self.name_input_active:
                    shown_name = self.name_buffer if self.name_buffer else "_"
                    cv2.putText(frame, "Enter Name (A-Z, 0-9):", (430, HEIGHT // 2 + 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (210, 210, 210), 2)
                    cv2.putText(frame, shown_name, (560, HEIGHT // 2 + 78),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
                    cv2.putText(frame, "Press ENTER to save score", (450, HEIGHT // 2 + 110),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 220, 80), 2)
                else:
                    cv2.putText(frame, "Press  R  to play again   |   Q  to quit",
                                (270, HEIGHT // 2 + 60),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 220, 80), 2)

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
        self.latest_saved_at = ""
        self.game_over = False
        self.game_over_at = None
        self.started_at = time.time()
        self.last_spawn = 0.0

    def run(self):
        prev = time.time()
        while True:
            ok, frame = self.cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            frame = cv2.resize(frame, (WIDTH, HEIGHT))

            now = time.time()
            dt = min(0.033, now - prev)
            prev = now

            small = cv2.resize(frame, (DETECT_W, DETECT_H))
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

            tip = None
            if self.tracker_mode == "solutions":
                result = self.hands.process(rgb)
                if result.multi_hand_landmarks:
                    hand = result.multi_hand_landmarks[0]
                    idx = hand.landmark[self.mp_hands.HandLandmark.INDEX_FINGER_TIP]
                    raw_tip = (int(idx.x * WIDTH), int(idx.y * HEIGHT))
                    tip = self.smooth_tip(raw_tip)
                    self.slash_points.append(tip)
                    if not self.game_over:
                        self.process_slice(tip, dt)
                else:
                    self.reset_tip()
            else:
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = self.hand_landmarker.detect_for_video(mp_image, int(now * 1000))
                if result.hand_landmarks:
                    idx = result.hand_landmarks[0][8]
                    raw_tip = (int(idx.x * WIDTH), int(idx.y * HEIGHT))
                    tip = self.smooth_tip(raw_tip)
                    self.slash_points.append(tip)
                    if not self.game_over:
                        self.process_slice(tip, dt)
                else:
                    self.reset_tip()

            if not self.game_over and (now - self.started_at) >= GAME_TIME:
                self.set_game_over()

            if not self.game_over:
                if now - self.last_spawn > SPAWN_EVERY:
                    self.spawn_fruit()
                    self.last_spawn = now
                self.update_fruits(dt)

            self.update_particles(dt)

            for fruit in self.fruits:
                if fruit.alive:
                    self.draw_fruit(frame, fruit)
            self.draw_particles(frame)
            self.draw_slash(frame)
            self.draw_score_pops(frame)

            if tip is not None:
                cv2.circle(frame, tip, 6, (255, 255, 255), -1)
                cv2.circle(frame, tip, 14, (255, 220, 80), 2)

            self.draw_hud(frame, now)
            cv2.imshow("Hand Gesture Fruit Ninja", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

            if self.game_over and not self.score_recorded:
                self.handle_name_input_key(key)

            can_restart = (
                self.game_over
                and self.game_over_at is not None
                and not self.name_input_active
            )
            if key == ord("r") and can_restart:
                self.reset()

        self.cap.release()
        if self.hands is not None:
            self.hands.close()
        if self.hand_landmarker is not None:
            self.hand_landmarker.close()
        cv2.destroyAllWindows()


def main():
    game = HandGestureFruitNinja()
    game.run()


if __name__ == "__main__":
    main()