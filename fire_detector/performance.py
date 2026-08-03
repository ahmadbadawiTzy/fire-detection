import time

from .logger import get_logger

logger = get_logger(__name__)


class FPSScorer:
    _instance = None
    _initialized = False

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if not FPSScorer._initialized:
            self._prev_time: float = time.time()
            self._current_fps: float = 0.0
            FPSScorer._initialized = True

    def update(self) -> float:
        now = time.time()
        dt = now - self._prev_time
        self._prev_time = now
        self._current_fps = 1.0 / max(1e-6, dt)
        return self._current_fps

    @property
    def fps(self) -> float:
        return self._current_fps


class Timer:
    def __init__(self):
        self._start_time: float = time.time()
        self._elapsed: float = 0.0

    def update(self) -> float:
        self._elapsed = time.time() - self._start_time
        return self._elapsed

    @property
    def elapsed(self) -> float:
        return self._elapsed

    def reset(self) -> float:
        self._start_time = time.time()
        self._elapsed = 0.0
        return self._elapsed


class CooldownTimer:
    def __init__(self, cooldown: float):
        self.cooldown = cooldown
        self._last_trigger: float = 0.0

    def can_trigger(self) -> bool:
        return (time.time() - self._last_trigger) >= self.cooldown

    def trigger(self):
        self._last_trigger = time.time()

    @property
    def remaining(self) -> float:
        remaining = self.cooldown - (time.time() - self._last_trigger)
        return max(0.0, remaining)