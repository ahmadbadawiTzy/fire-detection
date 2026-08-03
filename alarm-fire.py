#!/usr/bin/env python3
"""
webcam.py
======================================================================
Sistem Deteksi Api ASLI Real-Time (Anti-Spoofing) - YOLO26n
======================================================================
"""

import os
import sys
import time
import queue
import threading
from collections import deque
import subprocess  # <-- Ditambahkan untuk mengontrol proses audio

import cv2
import numpy as np
import torch
from ultralytics import YOLO
import pyttsx3


# ======================================================================
# KONFIGURASI
# ======================================================================

MODEL_PATH = "models/best(3).pt"
CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

# --- Deteksi YOLO ---
YOLO_CONF_THRESHOLD = 0.45
FIRE_KEYWORDS = ["fire", "api", "flame"]

# --- Anti-spoofing ---
FLICKER_HISTORY_LEN = 20
FLICKER_MIN_FRAMES = 8
FLICKER_STD_THRESHOLD = 3.0
MOIRE_SCORE_THRESHOLD = 0.045
GLARE_RATIO_THRESHOLD = 0.12
SATURATION_MIN = 60

# --- Keputusan akhir ---
LIVENESS_SCORE_THRESHOLD = 0.62
CONFIRM_WINDOW = 15
CONFIRM_RATIO = 0.6

# --- Tracking sederhana ---
IOU_MATCH_THRESHOLD = 0.3
TRACK_EXPIRE_SECONDS = 1.5

# --- Voice alert ---
VOICE_TEXT = "Peringatan, kebakaran terdeteksi"
VOICE_COOLDOWN_SECONDS = 8
DEBUG_MODE_DEFAULT = True


# ======================================================================
# ANTI-SPOOFING & TRACKING
# ======================================================================

def brightness_of(roi_bgr):
    if roi_bgr is None or roi_bgr.size == 0:
        return 0.0
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    return float(np.mean(gray))

def flicker_score(history):
    if len(history) < FLICKER_MIN_FRAMES:
        return None
    return float(np.std(history))

def moire_score(gray_roi):
    if gray_roi is None or gray_roi.size == 0:
        return 0.0
    roi = cv2.resize(gray_roi, (128, 128)).astype(np.float32)
    f = np.fft.fft2(roi)
    fshift = np.fft.fftshift(f)
    magnitude = np.log(np.abs(fshift) + 1.0)
    h, w = magnitude.shape
    cy, cx = h // 2, w // 2
    r = 12
    mask = np.ones((h, w), dtype=bool)
    mask[max(0, cy - r):cy + r, max(0, cx - r):cx + r] = False
    high_freq = magnitude[mask]
    thresh = high_freq.mean() + 2.2 * high_freq.std()
    peak_ratio = float(np.sum(high_freq > thresh)) / float(high_freq.size + 1e-6)
    return peak_ratio

def glare_score(roi_bgr):
    if roi_bgr is None or roi_bgr.size == 0:
        return 0.0
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    glare_mask = (v > 235) & (s < 40)
    return float(np.sum(glare_mask)) / float(glare_mask.size + 1e-6)

def saturation_score(roi_bgr):
    if roi_bgr is None or roi_bgr.size == 0:
        return 0.0
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    return float(np.mean(hsv[:, :, 1]))

def evaluate_liveness(roi_bgr, brightness_history):
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY) if roi_bgr.size else None
    raw = {
        "flicker": flicker_score(brightness_history),
        "moire": moire_score(gray),
        "glare": glare_score(roi_bgr),
        "saturation": saturation_score(roi_bgr),
    }

    checks = []

    # Perbaikan Logika: Jika flicker belum ada datanya, turunkan skor batas lolosnya (lebih ketat)
    if raw["flicker"] is not None:
        checks.append((raw["flicker"] >= FLICKER_STD_THRESHOLD, 0.40))
    else:
        # Jika frame awal belum cukup (flicker belum ada), berikan penalti agar tidak mudah langsung dianggap api asli
        checks.append((False, 0.40))

    checks.append((raw["moire"] <= MOIRE_SCORE_THRESHOLD, 0.35))
    checks.append((raw["glare"] <= GLARE_RATIO_THRESHOLD, 0.15))
    checks.append((raw["saturation"] >= SATURATION_MIN, 0.10))

    total_weight = sum(w for _, w in checks)
    passed_weight = sum(w for passed, w in checks if passed)
    score = (passed_weight / total_weight) if total_weight > 0 else 0.0

    return score, raw

def iou(box_a, box_b):
    xa1, ya1, xa2, ya2 = box_a
    xb1, yb1, xb2, yb2 = box_b
    xi1, yi1 = max(xa1, xb1), max(ya1, yb1)
    xi2, yi2 = min(xa2, xb2), min(ya2, yb2)
    inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    area_a = max(0, xa2 - xa1) * max(0, ya2 - ya1)
    area_b = max(0, xb2 - xb1) * max(0, yb2 - yb1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0

class FireTrack:
    _next_id = 1
    def __init__(self, box, conf):
        self.id = FireTrack._next_id
        FireTrack._next_id += 1
        self.box = box
        self.last_conf = conf
        self.brightness_history = deque(maxlen=FLICKER_HISTORY_LEN)
        self.vote_history = deque(maxlen=CONFIRM_WINDOW)
        self.last_update = time.time()
        self.confirmed = False
        self.last_scores = {}

    def update(self, box, conf, roi_bgr):
        self.box = box
        self.last_conf = conf
        self.last_update = time.time()
        self.brightness_history.append(brightness_of(roi_bgr))

        score, raw = evaluate_liveness(roi_bgr, self.brightness_history)
        self.last_scores = dict(raw)
        self.last_scores["liveness"] = score

        is_real_this_frame = score >= LIVENESS_SCORE_THRESHOLD
        self.vote_history.append(is_real_this_frame)

        # Butuh minimal setengah frame window terpenuhi agar bisa diputuskan
        if len(self.vote_history) >= max(5, int(CONFIRM_WINDOW * 0.5)):
            ratio = sum(self.vote_history) / len(self.vote_history)
            self.confirmed = ratio >= CONFIRM_RATIO
        else:
            self.confirmed = False

    def vote_ratio(self):
        if not self.vote_history:
            return 0.0
        return sum(self.vote_history) / len(self.vote_history)

    def is_expired(self):
        return (time.time() - self.last_update) > TRACK_EXPIRE_SECONDS

def match_tracks(tracks, detections):
    unmatched = list(range(len(detections)))
    matched = {}
    for track in tracks:
        best_iou, best_idx = 0.0, -1
        for di in unmatched:
            score = iou(track.box, detections[di][:4])
            if score > best_iou:
                best_iou, best_idx = score, di
        if best_iou >= IOU_MATCH_THRESHOLD:
            matched[track.id] = best_idx
            unmatched.remove(best_idx)
    return matched, unmatched

class VoiceAlert:
    def __init__(self, cooldown=VOICE_COOLDOWN_SECONDS):
        self.cooldown = cooldown
        self.last_alert = 0.0
        self.q = queue.Queue()
        self.enabled = True
        try:
            self.engine = pyttsx3.init()
            self.engine.setProperty("rate", 165)
        except Exception as exc:
            print(f"[VoiceAlert] TTS dinonaktifkan: {exc}")
            self.enabled = False
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def _worker(self):
        while True:
            text = self.q.get()
            if text is None:
                break
            if not self.enabled:
                continue
            try:
                self.engine.say(text)
                self.engine.runAndWait()
            except Exception:
                pass

    def trigger(self, text=VOICE_TEXT):
        now = time.time()
        if now - self.last_alert >= self.cooldown:
            self.last_alert = now
            self.q.put(text)

    def stop(self):
        self.q.put(None)

def resolve_fire_class_ids(model_names):
    ids = []
    for idx, name in model_names.items():
        if any(kw in str(name).lower() for kw in FIRE_KEYWORDS):
            ids.append(idx)
    if not ids and len(model_names) == 1:
        ids = list(model_names.keys())
    return ids


# ======================================================================
# MAIN
# ======================================================================

def main():
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Model tidak ditemukan di '{MODEL_PATH}'.")
        sys.exit(1)

    use_cuda = torch.cuda.is_available()
    device = 0 if use_cuda else "cpu"

    model = YOLO(MODEL_PATH)
    fire_class_ids = resolve_fire_class_ids(model.names)

    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    voice = VoiceAlert()
    tracks = []
    debug_mode = DEBUG_MODE_DEFAULT
    prev_time = time.time()

    alarm_process = None  # <-- Menyimpan proses audio alarm

    print("[INFO] Sistem berjalan. Tekan 'q' = keluar, 'd' = toggle mode debug.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok: break

            frame = cv2.flip(frame, 1)
            results = model.predict(frame, conf=YOLO_CONF_THRESHOLD, verbose=False, device=device)[0]

            detections = []
            if results.boxes is not None:
                for b in results.boxes:
                    cls_id = int(b.cls[0])
                    if fire_class_ids and cls_id not in fire_class_ids:
                        continue
                    conf = float(b.conf[0])
                    x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
                    if x2 <= x1 or y2 <= y1:
                        continue
                    detections.append((x1, y1, x2, y2, conf))

            tracks = [t for t in tracks if not t.is_expired()]
            matched, unmatched_idx = match_tracks(tracks, detections)

            for t in tracks:
                if t.id in matched:
                    det = detections[matched[t.id]]
                    box, conf = det[:4], det[4]
                    roi = frame[box[1]:box[3], box[0]:box[2]]
                    t.update(box, conf, roi)

            for di in unmatched_idx:
                det = detections[di]
                box, conf = det[:4], det[4]
                roi = frame[box[1]:box[3], box[0]:box[2]]
                new_track = FireTrack(box, conf)
                new_track.update(box, conf, roi)
                tracks.append(new_track)

            any_confirmed = False
            for t in tracks:
                x1, y1, x2, y2 = t.box
                vr = t.vote_ratio()

                if t.confirmed:
                    any_confirmed = True
                    color = (0, 0, 255)
                    label = f"API ASLI {t.last_conf:.2f} ({vr*100:.0f}%)"
                elif vr >= 0.3:
                    color = (0, 165, 255)
                    label = f"menganalisis {t.last_conf:.2f} ({vr*100:.0f}%)"
                else:
                    color = (255, 0, 0)
                    label = f"palsu/foto {t.last_conf:.2f}"

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, max(20, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

                if debug_mode:
                    dy = y2 + 18
                    for key in ("liveness", "flicker", "moire", "glare", "saturation"):
                        val = t.last_scores.get(key)
                        val_str = f"{val:.3f}" if isinstance(val, (int, float)) else "WAIT"
                        cv2.putText(frame, f"{key}: {val_str}", (x1, dy),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
                        dy += 15

            # ==========================================
            # PERBAIKAN LOGIKA ALARM AUDIO
            # ==========================================
            if any_confirmed:
                voice.trigger()
                cv2.putText(frame, "!!! KEBAKARAN TERDETEKSI !!!", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)

                # Mainkan suara alarm jika belum menyala
                if alarm_process is None or alarm_process.poll() is not None:
                    try:
                        alarm_process = subprocess.Popen(["paplay", "/usr/share/sounds/freedesktop/stereo/alarm-clock-elapsed.oga"])
                    except Exception:
                        pass
            else:
                # Matikan suara secara instan jika api tidak terdeteksi
                if alarm_process is not None:
                    alarm_process.terminate()
                    alarm_process = None

            now = time.time()
            fps = 1.0 / max(1e-6, (now - prev_time))
            prev_time = now
            cv2.putText(frame, f"FPS: {fps:.1f}", (frame.shape[1] - 150, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            cv2.imshow("Deteksi Api made ahmadbadawitzy", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('d'):
                debug_mode = not debug_mode

    finally:
        cap.release()
        cv2.destroyAllWindows()
        voice.stop()
        if alarm_process is not None:
            alarm_process.terminate()
        print("[INFO] Program selesai.")

if __name__ == "__main__":
    main()
