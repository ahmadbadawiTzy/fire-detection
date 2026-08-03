import os
import time
from typing import Optional
import numpy as np
import cv2

from .config import SCRSHOTS_DIR
from .logger import get_logger

logger = get_logger(__name__)


def clip_confidence(val: float, min_val: float = 0.3, max_val: float = 0.8) -> float:
    return max(min_val, min(max_val, val))


def save_screenshot(frame: np.ndarray, idx: Optional[int] = None,
                    dest_dir: str = SCRSHOTS_DIR) -> str:
    os.makedirs(dest_dir, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    fn = f"{dest_dir}/screenshot_{ts}.png"
    cv2.imwrite(fn, frame)
    logger.info(f"Screenshot disimpan: {fn}")
    return fn