import queue
import subprocess
import threading
import time
from typing import Optional

import pyttsx3

from .config import VOICE_TEXT, VOICE_COOLDOWN_SECONDS
from .logger import get_logger

logger = get_logger(__name__)


class VoiceAlert:
    def __init__(self, cooldown: float = VOICE_COOLDOWN_SECONDS):
        self.cooldown = cooldown
        self.last_alert = 0.0
        self.q = queue.Queue()
        self.enabled = True
        self._lock = threading.Lock()

        try:
            self.engine = pyttsx3.init()
            self.engine.setProperty("rate", 165)
        except Exception as exc:
            logger.warning(f"TTS dinonaktifkan: {exc}")
            self.enabled = False
            self.engine = None

        self.thread = threading.Thread(target=self._worker, name="voice-worker", daemon=True)
        self.thread.start()
        logger.debug("VoiceAlert worker thread dimulai")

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

    def trigger(self, text: str = VOICE_TEXT):
        now = time.time()
        if now - self.last_alert >= self.cooldown:
            self.last_alert = now
            self.q.put(text)

    def stop(self):
        self.q.put(None)
        if self.thread.is_alive():
            self.thread.join(timeout=1.0)


class AlarmPlayer:
    ALARM_SOUND_PATH = "/usr/share/sounds/freedesktop/stereo/alarm-clock-elapsed.oga"

    def __init__(self):
        self._process: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()

    def play(self):
        if self.is_playing():
            return
        try:
            self._process = subprocess.Popen(
                ["paplay", self.ALARM_SOUND_PATH],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )
        except Exception as exc:
            logger.warning(f"Gagal memutar alarm: {exc}")
            self._process = None

    def stop(self):
        if self._process is not None:
            try:
                self._process.terminate()
            except Exception:
                pass
            self._process = None

    def is_playing(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def cleanup(self):
        self.stop()