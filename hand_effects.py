import colorsys
import math
import random
import time
from collections import Counter, deque

import os
import urllib.request

import cv2
import mediapipe as mp
import numpy as np


MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def ensure_model():
    if not os.path.exists(MODEL_PATH):
        print("Mengunduh model hand_landmarker.task (sekali saja)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Selesai.")


def draw_hand(frame, lm, w, h):
    pts = [(int(p.x * w), int(p.y * h)) for p in lm]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (0, 255, 0), 2)
    for p in pts:
        cv2.circle(frame, p, 4, (0, 0, 255), -1)


def px(lm, i, w, h):
    return np.array([lm[i].x * w, lm[i].y * h])


def dist(a, b):
    return float(np.linalg.norm(a - b))


def finger_extended(lm, tip, pip, w, h):
    wrist = px(lm, 0, w, h)
    return dist(px(lm, tip, w, h), wrist) > dist(px(lm, pip, w, h), wrist) * 1.05


def hand_state(lm, w, h):
    wrist = px(lm, 0, w, h)
    pinky_mcp = px(lm, 17, w, h)
    thumb = dist(px(lm, 4, w, h), pinky_mcp) > dist(px(lm, 3, w, h), pinky_mcp) * 1.05
    return {
        "thumb": thumb,
        "index": finger_extended(lm, 8, 6, w, h),
        "middle": finger_extended(lm, 12, 10, w, h),
        "ring": finger_extended(lm, 16, 14, w, h),
        "pinky": finger_extended(lm, 20, 18, w, h),
    }


def hand_size(lm, w, h):
    return dist(px(lm, 0, w, h), px(lm, 9, w, h))


def is_thumbs_down(lm, w, h):
    s = hand_state(lm, w, h)
    fingers_folded = not (s["index"] or s["middle"] or s["ring"] or s["pinky"])
    thumb_tip_y = px(lm, 4, w, h)[1]
    lowest_other = max(px(lm, i, w, h)[1] for i in (0, 5, 9, 13, 17))
    return s["thumb"] and fingers_folded and thumb_tip_y > lowest_other


def is_rock(lm, w, h):
    s = hand_state(lm, w, h)
    return s["index"] and s["pinky"] and not s["middle"] and not s["ring"]


def is_finger_heart(lm, w, h):
    s = hand_state(lm, w, h)
    close = dist(px(lm, 4, w, h), px(lm, 8, w, h)) < hand_size(lm, w, h) * 0.50
    others_folded = not (s["middle"] or s["ring"] or s["pinky"])
    return close and others_folded


def is_two_hand_heart(hands, w, h):
    if len(hands) < 2:
        return False
    a, b = hands[0], hands[1]
    hs = (hand_size(a, w, h) + hand_size(b, w, h)) / 2
    thumb_d = dist(px(a, 4, w, h), px(b, 4, w, h))
    index_d = dist(px(a, 8, w, h), px(b, 8, w, h))
    index_above = (px(a, 8, w, h)[1] < px(a, 4, w, h)[1]) and (
        px(b, 8, w, h)[1] < px(b, 4, w, h)[1]
    )
    return thumb_d < hs * 0.9 and index_d < hs * 0.9 and index_above


def detect_gestures(hands, w, h):
    active = {"rain": False, "love": False, "disco": False}
    if not hands:
        return active

    for lm in hands:
        if is_rock(lm, w, h):
            active["disco"] = True
        if is_thumbs_down(lm, w, h):
            active["rain"] = True
        if is_finger_heart(lm, w, h):
            active["love"] = True

    if is_two_hand_heart(hands, w, h):
        active["love"] = True

    return active


rain_drops = []
hearts = []
lightning_timer = 0
cloud_offset = 0


def effect_rain_brutal(frame):
    global lightning_timer, cloud_offset
    h, w = frame.shape[:2]
    
    tint = np.full_like(frame, (255, 200, 150))
    frame = cv2.addWeighted(frame, 0.7, tint, 0.3, 0)

    # AWAN PUTIH BERGERAK DI ATAS
    cloud_offset = (cloud_offset + 2) % w
    cloud_layer = frame.copy()
    for i in range(-1, int(w / 80) + 2):
        cx_cloud = (i * 90 + cloud_offset) % (w + 100) - 50
        cv2.circle(cloud_layer, (cx_cloud, int(h * 0.12)), 65, (245, 245, 245), -1)
        cv2.circle(cloud_layer, (cx_cloud + 35, int(h * 0.14)), 55, (230, 230, 230), -1)
        cv2.circle(cloud_layer, (cx_cloud - 35, int(h * 0.14)), 50, (240, 240, 240), -1)
    
    frame = cv2.addWeighted(cloud_layer, 0.55, frame, 0.45, 0)

    # HUJAN DERAS
    for _ in range(65):
        rain_drops.append(
            {
                "x": random.randint(0, w + 100),
                "y": random.randint(-h, 0),
                "speed": random.randint(38, 65),
                "len": random.randint(25, 55),
            }
        )

    for d in rain_drops:
        d["y"] += d["speed"]
        d["x"] -= 5
        cv2.line(
            frame,
            (int(d["x"]), int(d["y"])),
            (int(d["x"] + 4), int(d["y"] + d["len"])),
            (255, 230, 200),
            2,
        )
    rain_drops[:] = [d for d in rain_drops if d["y"] < h + 50]

    # PETIR KUNING MENYAMBAR
    current_time = time.time()
    if current_time - lightning_timer > random.uniform(1.2, 2.5):
        lightning_timer = current_time

    if current_time - lightning_timer < 0.2:
        if random.random() < 0.8:
            start_x = random.randint(int(w * 0.2), int(w * 0.8))
            pts_bolt = [(start_x, int(h * 0.22))]
            curr_x, curr_y = start_x, int(h * 0.22)
            while curr_y < h:
                curr_x += random.randint(-40, 40)
                curr_y += random.randint(30, 80)
                pts_bolt.append((curr_x, curr_y))
            
            for i in range(len(pts_bolt) - 1):
                cv2.line(frame, pts_bolt[i], pts_bolt[i+1], (0, 255, 255), 5)
                cv2.line(frame, pts_bolt[i], pts_bolt[i+1], (255, 255, 255), 2)

    return frame


def draw_heart(img, cx, cy, size, color):
    pts = []
    for t in np.linspace(0, 2 * math.pi, 40):
        x = 16 * math.sin(t) ** 3
        y = 13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t)
        pts.append([cx + x * size / 16, cy - y * size / 16])
    cv2.fillPoly(img, [np.array(pts, dtype=np.int32)], color)


def effect_love(frame):
    h, w = frame.shape[:2]
    t = time.time()
    tint = np.full_like(frame, (120, 60, 255))
    frame = cv2.addWeighted(frame, 0.85, tint, 0.15, 0)

    # LOVE JEDAG-JEDUG (Berdenyut mengikuti irama)
    beat_pulse = 1.0 + 0.25 * math.sin(t * 15)

    for _ in range(6):
        hearts.append(
            {
                "x": random.randint(0, w),
                "y": h + 30,
                "base_size": random.randint(22, 55),
                "speed": random.uniform(3.5, 7),
                "phase": random.uniform(0, 6.28),
                "color": random.choice(
                    [(120, 80, 255), (180, 105, 255), (147, 20, 255), (200, 130, 255), (255, 150, 200)]
                ),
            }
        )
    layer = frame.copy()
    for ht in hearts:
        ht["y"] -= ht["speed"]
        sway = math.sin(t * 3 + ht["phase"]) * 25
        current_size = ht["base_size"] * beat_pulse
        draw_heart(layer, ht["x"] + sway, ht["y"], current_size, ht["color"])
    frame = cv2.addWeighted(layer, 0.8, frame, 0.2, 0)
    hearts[:] = [ht for ht in hearts if ht["y"] > -60]
    return frame


def effect_disco(frame):
    h, w = frame.shape[:2]
    t = time.time()

    hue = (t * 1.5) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 1, 1)
    flash = np.full_like(frame, (int(b * 255), int(g * 255), int(r * 255)))
    beat = math.sin(t * 22) > 0
    frame = cv2.addWeighted(frame, 0.55 if beat else 0.8, flash, 0.45 if beat else 0.2, 0)

    beams = np.zeros_like(frame)
    n = 6
    for i in range(n):
        x0 = int(w * (i + 0.5) / n)
        x1 = x0 + int(math.sin(t * 4 + i) * w * 0.25)
        r, g, b = colorsys.hsv_to_rgb((hue + i / n) % 1.0, 1, 1)
        col = (int(b * 255), int(g * 255), int(r * 255))
        tri = np.array([[x0, 0], [x1 - 70, h], [x1 + 70, h]], dtype=np.int32)
        cv2.fillPoly(beams, [tri], col)
    frame = cv2.addWeighted(frame, 1.0, beams, 0.35, 0)

    for _ in range(25):
        cx, cy = random.randint(0, w), random.randint(0, h)
        cv2.circle(frame, (cx, cy), random.randint(2, 6), (255, 255, 255), -1)

    cv2.circle(frame, (w // 2, 40), 30, (230, 230, 230), -1)
    for _ in range(8):
        a = random.uniform(0, 6.28)
        rr = random.randint(0, 24)
        cv2.circle(
            frame,
            (int(w // 2 + math.cos(a) * rr), int(40 + math.sin(a) * rr)),
            3,
            (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)),
            -1,
        )
    return frame


def main():
    ensure_model()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Kamera tidak bisa dibuka.")
        return

    history_rain = deque(maxlen=6)
    history_love = deque(maxlen=6)
    history_disco = deque(maxlen=6)

    current_locked_effect = None

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    DISPLAY_WIDTH = 1100

    start = time.time()
    with mp.tasks.vision.HandLandmarker.create_from_options(options) as hands:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)  # mirror
            
            fh, fw = frame.shape[:2]
            if fw != DISPLAY_WIDTH:
                frame = cv2.resize(frame, (DISPLAY_WIDTH, int(fh * DISPLAY_WIDTH / fw)))

            h, w = frame.shape[:2]
            current_time = time.time()

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
            )
            timestamp_ms = int((current_time - start) * 1000)
            result = hands.detect_for_video(mp_image, timestamp_ms)
            hand_list = result.hand_landmarks or []

            current_active = detect_gestures(hand_list, w, h)

            history_rain.append(current_active["rain"])
            history_love.append(current_active["love"])
            history_disco.append(current_active["disco"])

            stable_rain = sum(history_rain) >= 3
            stable_love = sum(history_love) >= 3
            stable_disco = sum(history_disco) >= 3

            detected_new_gesture = None
            if stable_rain:
                detected_new_gesture = "rain"
            elif stable_love:
                detected_new_gesture = "love"
            elif stable_disco:
                detected_new_gesture = "disco"

            if detected_new_gesture and detected_new_gesture != current_locked_effect:
                current_locked_effect = detected_new_gesture
                rain_drops.clear()
                hearts.clear()

            active_text = "STANDBY"
            symbol_icon = "✋ [SIAP]"

            if current_locked_effect == "rain":
                frame = effect_rain_brutal(frame)
                active_text = "HUJAN + AWAN PUTIH BERGERAK + PETIR KUNING"
                symbol_icon = "🌧️ [JEMPOL BAWAH]"
            elif current_locked_effect == "love":
                frame = effect_love(frame)
                active_text = "LOVE JEDAG-JEDUG AKTIF"
                symbol_icon = "❤️ [LOVE]"
            elif current_locked_effect == "disco":
                frame = effect_disco(frame)
                active_text = "DISKO AKTIF"
                symbol_icon = "🎸 [ROCK/METAL]"

            for lm in hand_list:
                draw_hand(frame, lm, w, h)

            cv2.putText(frame, f"Simbol Status: {symbol_icon}", (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
            cv2.putText(frame, f"Simbol Status: {symbol_icon}", (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

            text = f"Status: {active_text} (Bebas Joget! Ganti gestur untuk perintah lain)"
            cv2.putText(frame, text, (15, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
            cv2.putText(frame, text, (15, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            cv2.imshow("Gesture Effects (q = keluar)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()