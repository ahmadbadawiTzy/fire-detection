#!/usr/bin/env python3

import os
import sys
import time

import cv2
import numpy as np

from fire_detector.config import (
    MODEL_PATH, FRAME_WIDTH, FRAME_HEIGHT,
    YOLO_CONF_THRESHOLD_DEFAULT, TOAST_DURATION,
    ANALYZING_VOTE_RATIO, SPLASH_DURATION,
    thresholds
)
from fire_detector.camera import CameraCapture, FrameProcessor
from fire_detector.detector import FireDetector
from fire_detector.audio import VoiceAlert, AlarmPlayer
from fire_detector.hud import (
    draw_hud, HudData, draw_splash, draw_alert_banner,
    draw_help_overlay, draw_toast,
    draw_detection, draw_debug_panel, DebugScores, format_metric
)
from fire_detector.state import ApplicationState, TrackManager
from fire_detector.utils import save_screenshot, clip_confidence
from fire_detector.logger import get_logger

logger = get_logger(__name__)

WINDOW_NAME = "Deteksi Api made ahmadbadawitzy"

COLOR_CONFIRMED = (255, 0, 0)      # merah (RGB)
COLOR_ANALYZING = (255, 165, 0)    # oranye (RGB)
COLOR_FAKE = (0, 0, 255)           # biru (RGB)


class FireDetectionApp:
    def __init__(self):
        self.state = ApplicationState()
        self.camera = CameraCapture()
        self.detector = FireDetector(confidence=YOLO_CONF_THRESHOLD_DEFAULT)
        self.voice = VoiceAlert()
        self.alarm = AlarmPlayer()
        self.tracks = TrackManager()
        self._last_frame = None
        self._fps = 0.0

    def initialize(self) -> bool:
        if not os.path.exists(MODEL_PATH):
            logger.error(f"Model tidak ditemukan di '{MODEL_PATH}'")
            return False

        if not self.camera.open():
            return False

        if not self.detector.load():
            self.camera.release()
            return False

        logger.info("Sistem berjalan. Tekan 'q' = keluar, 'd' = toggle mode debug.")
        return True

    def _update_status(self, any_confirmed: bool,
                       frame: np.ndarray):
        if any_confirmed:
            self.state.last_status = "FIRE!"
            if self.state.fire_detected_time == 0.0:
                self.state.fire_detected_time = time.time()
            if not self.state.muted:
                self.voice.trigger()
            if not self.alarm.is_playing():
                self.alarm.play()
            draw_alert_banner(frame, max(0, time.time() - self.state.fire_detected_time))
        else:
            self.state.fire_detected_time = 0.0
            if sum(1 for t in self.tracks.tracks if t.vote_ratio() >= ANALYZING_VOTE_RATIO) == 0:
                self.state.last_status = "SAFE"
            else:
                self.state.last_status = "ANALYZING"
            self.alarm.stop()

    def _pick_dominant_track(self):
        tracks = self.tracks.tracks
        if not tracks:
            return None
        for t in tracks:
            if t.confirmed:
                return t
        for t in tracks:
            if t.vote_ratio() >= ANALYZING_VOTE_RATIO:
                return t
        return tracks[0]

    def _build_debug_scores(self, dominant):
        scores = dominant.last_scores
        missing = [k for k in ("liveness", "flicker", "moire", "glare", "saturation")
                   if scores.get(k) is None]
        if missing:
            logger.warning(
                "Metric belum tersedia track#%d: %s (analisis ROI belum selesai)",
                dominant.id, ", ".join(missing),
            )
        return DebugScores(
            liveness=scores.get("liveness"),
            flicker=scores.get("flicker"),
            moire=scores.get("moire"),
            glare=scores.get("glare"),
            saturation=scores.get("saturation"),
            vote_ratio=dominant.vote_ratio(),
            conf=dominant.last_conf,
            confirmed=dominant.confirmed,
        )

    def handle_key(self, key: int) -> bool:
        if key == ord('q'):
            return False
        elif key == ord('d'):
            self.state.toggle_debug()
        elif key == ord('m'):
            self.state.toggle_mute()
        elif key == ord('s'):
            if self._last_frame is not None:
                fn = save_screenshot(self._last_frame)
                self.state.toast_msg = f"Saved: {os.path.basename(fn)}"
                self.state.toast_expire = time.time() + TOAST_DURATION
        elif key == ord('p'):
            self.state.toggle_pause()
        elif key == ord('h'):
            self.state.toggle_help()
        elif key == ord('+') or key == ord('['):
            self.state.conf_threshold = clip_confidence(
                self.state.conf_threshold + 0.05,
                thresholds.min, thresholds.max
            )
            self.state.toast_msg = f"Conf: {format_metric(self.state.conf_threshold, 2)}"
            self.state.toast_expire = time.time() + TOAST_DURATION
        elif key == ord('-') or key == ord(']'):
            self.state.conf_threshold = clip_confidence(
                self.state.conf_threshold - 0.05,
                thresholds.min, thresholds.max
            )
            self.state.toast_msg = f"Conf: {format_metric(self.state.conf_threshold, 2)}"
            self.state.toast_expire = time.time() + TOAST_DURATION
        return True

    def run(self):
        prev_time = time.time()
        
        try:
            while True:
                if self.state.paused:
                    blank = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
                    cv2.putText(blank, "PAUSED - Press 'p' to resume",
                               (FRAME_WIDTH // 2 - 150, FRAME_HEIGHT // 2),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                    cv2.imshow(WINDOW_NAME, blank)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('p'):
                        self.state.paused = False
                    elif key == ord('q'):
                        break
                    continue

                ok, frame = self.camera.read()
                if not ok:
                    break

                self._last_frame = frame
                
                frame = FrameProcessor.flip_horizontal(frame)
                detections = self.detector.infer(frame)

                self.tracks.update_from_detections(detections, frame)

                any_confirmed = False
                n_confirmed = 0

                for t in self.tracks.tracks:
                    vr = t.vote_ratio()
                    conf_str = format_metric(t.last_conf, 2)
                    vr_str = format_metric(vr, 0, factor=100, suffix="%")

                    if t.confirmed:
                        any_confirmed = True
                        n_confirmed += 1
                        color = COLOR_CONFIRMED
                        label = f"API ASLI {conf_str} ({vr_str})"
                    elif vr >= ANALYZING_VOTE_RATIO:
                        color = COLOR_ANALYZING
                        label = f"menganalisis {conf_str} ({vr_str})"
                    else:
                        color = COLOR_FAKE
                        label = f"palsu/foto {conf_str}"

                    draw_detection(frame, t.box, label, color, vr)

                if self.state.debug_mode and self.tracks.tracks:
                    dominant = self._pick_dominant_track()
                    if dominant is not None:
                        debug = self._build_debug_scores(dominant)
                        draw_debug_panel(frame, debug)

                now = time.time()
                self._fps = 1.0 / max(1e-6, (now - prev_time))
                prev_time = now
                elapsed = now - self.state.splash_time

                if elapsed < SPLASH_DURATION:
                    draw_splash(frame, elapsed)
                else:
                    self._update_status(any_confirmed, frame)

                hud_data = HudData(
                    fps=self._fps,
                    elapsed=elapsed,
                    conf=self.state.conf_threshold,
                    status=self.state.last_status,
                    n_tracks=len(self.tracks.tracks),
                    n_confirmed=n_confirmed,
                    model_name=self.detector.model_name,
                    muted=self.state.muted
                )
                draw_hud(frame, hud_data)

                if self.state.toast_msg and now < self.state.toast_expire:
                    draw_toast(frame, self.state.toast_msg)
                elif self.state.toast_msg:
                    self.state.toast_msg = ""

                if self.state.help_visible:
                    draw_help_overlay(frame)

                cv2.imshow(WINDOW_NAME, frame)

                key = cv2.waitKey(1) & 0xFF
                if not self.handle_key(key):
                    break

        finally:
            self.cleanup()

    def cleanup(self):
        self.camera.release()
        cv2.destroyAllWindows()
        self.voice.stop()
        self.alarm.cleanup()
        logger.info("Program selesai.")


def main():
    app = FireDetectionApp()
    if not app.initialize():
        sys.exit(1)
    app.run()


if __name__ == "__main__":
    main()