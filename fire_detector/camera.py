from typing import Optional, Tuple
import cv2
import numpy as np

from .config import CAMERA_INDEX, FRAME_WIDTH, FRAME_HEIGHT
from .logger import get_logger

logger = get_logger(__name__)


class CameraCapture:
    def __init__(self, camera_index: int = CAMERA_INDEX, 
                 width: int = FRAME_WIDTH, height: int = FRAME_HEIGHT):
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self._cap: Optional[cv2.VideoCapture] = None
        self._opened = False
        logger.info(f"Membuka kamera {camera_index} dengan resolusi {width}x{height}")
    
    def open(self) -> bool:
        self._cap = cv2.VideoCapture(self.camera_index)
        if not self._cap.isOpened():
            logger.error(f"Gagal membuka kamera index {self.camera_index}")
            self._opened = False
            return False
        
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._opened = True
        logger.debug("Kamera berhasil dibuka")
        return True
    
    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if not self._opened or self._cap is None:
            return False, None
        return self._cap.read()
    
    def release(self):
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._opened = False
        logger.debug("Kamera dilepaskan")
    
    def is_opened(self) -> bool:
        return self._opened and self._cap is not None and self._cap.isOpened()


class FrameProcessor:
    @staticmethod
    def flip_horizontal(frame: np.ndarray) -> np.ndarray:
        return cv2.flip(frame, 1)
    
    @staticmethod
    def create_blank_frame(height: int, width: int) -> np.ndarray:
        return np.zeros((height, width, 3), dtype=np.uint8)