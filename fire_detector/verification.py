from collections import deque
from typing import Deque, Dict, List, Optional, Tuple
import time
import numpy as np

from .config import (
    FLICKER_HISTORY_LEN, FLICKER_MIN_FRAMES, FLICKER_STD_THRESHOLD,
    MOIRE_SCORE_THRESHOLD, GLARE_RATIO_THRESHOLD, SATURATION_MIN,
    LIVENESS_SCORE_THRESHOLD, CONFIRM_WINDOW, CONFIRM_RATIO,
    IOU_MATCH_THRESHOLD, TRACK_EXPIRE_SECONDS,
    LIVENESS_WEIGHT_FLICKER, LIVENESS_WEIGHT_MOIRE,
    LIVENESS_WEIGHT_GLARE, LIVENESS_WEIGHT_SATURATION
)
from .logger import get_logger

logger = get_logger(__name__)

Box = Tuple[int, int, int, int]
Detection = Tuple[int, int, int, int, float]


def brightness_of(roi_bgr: Optional[np.ndarray]) -> float:
    if roi_bgr is None or roi_bgr.size == 0:
        return 0.0
    gray = cv2_color_to_gray(roi_bgr)
    return float(np.mean(gray))


def cv2_color_to_gray(roi_bgr: np.ndarray) -> np.ndarray:
    import cv2
    return cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)


def flicker_score(history: Deque) -> Optional[float]:
    if len(history) < FLICKER_MIN_FRAMES:
        return None
    return float(np.std(history))


def moire_score(gray_roi: Optional[np.ndarray]) -> float:
    import cv2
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


def glare_score(roi_bgr: Optional[np.ndarray]) -> float:
    import cv2
    if roi_bgr is None or roi_bgr.size == 0:
        return 0.0
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    glare_mask = (v > 235) & (s < 40)
    return float(np.sum(glare_mask)) / float(glare_mask.size + 1e-6)


def saturation_score(roi_bgr: Optional[np.ndarray]) -> float:
    import cv2
    if roi_bgr is None or roi_bgr.size == 0:
        return 0.0
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    return float(np.mean(hsv[:, :, 1]))


def evaluate_liveness(roi_bgr: np.ndarray, brightness_history: Deque) -> Tuple[float, Dict[str, float]]:
    import cv2
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY) if roi_bgr.size else None
    raw = {
        "flicker": flicker_score(brightness_history),
        "moire": moire_score(gray),
        "glare": glare_score(roi_bgr),
        "saturation": saturation_score(roi_bgr),
    }

    checks = []

    if raw["flicker"] is not None:
        checks.append((raw["flicker"] >= FLICKER_STD_THRESHOLD, LIVENESS_WEIGHT_FLICKER))
    else:
        checks.append((False, LIVENESS_WEIGHT_FLICKER))

    checks.append((raw["moire"] <= MOIRE_SCORE_THRESHOLD, LIVENESS_WEIGHT_MOIRE))
    checks.append((raw["glare"] <= GLARE_RATIO_THRESHOLD, LIVENESS_WEIGHT_GLARE))
    checks.append((raw["saturation"] >= SATURATION_MIN, LIVENESS_WEIGHT_SATURATION))

    total_weight = sum(w for _, w in checks)
    passed_weight = sum(w for passed, w in checks if passed)
    score = (passed_weight / total_weight) if total_weight > 0 else 0.0

    return score, raw


def iou(box_a: Box, box_b: Box) -> float:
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

    def __init__(self, box: Box, conf: float):
        self.id: int = FireTrack._next_id
        FireTrack._next_id += 1
        self.box: Box = box
        self.last_conf: float = conf
        self.brightness_history: Deque = deque(maxlen=FLICKER_HISTORY_LEN)
        self.vote_history: Deque = deque(maxlen=CONFIRM_WINDOW)
        self.last_update: float = time.time()
        self.confirmed: bool = False
        self.last_scores: Dict[str, float] = {}

    def update(self, box: Box, conf: float, roi_bgr: np.ndarray):
        self.box = box
        self.last_conf = conf
        self.last_update = time.time()
        self.brightness_history.append(brightness_of(roi_bgr))

        score, raw = evaluate_liveness(roi_bgr, self.brightness_history)
        self.last_scores = dict(raw)
        self.last_scores["liveness"] = score

        is_real_this_frame = score >= LIVENESS_SCORE_THRESHOLD
        self.vote_history.append(is_real_this_frame)

        if len(self.vote_history) >= max(5, int(CONFIRM_WINDOW * 0.5)):
            ratio = sum(self.vote_history) / len(self.vote_history)
            self.confirmed = ratio >= CONFIRM_RATIO
        else:
            self.confirmed = False

    def vote_ratio(self) -> float:
        if not self.vote_history:
            return 0.0
        return sum(self.vote_history) / len(self.vote_history)

    def is_expired(self) -> bool:
        return (time.time() - self.last_update) > TRACK_EXPIRE_SECONDS


def match_tracks(tracks: List[FireTrack], detections: List[Detection]) -> Tuple[Dict[int, int], List[int]]:
    unmatched = list(range(len(detections)))
    matched: Dict[int, int] = {}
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