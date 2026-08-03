from typing import List, Tuple, Optional
import numpy as np
import torch
from ultralytics import YOLO

from .config import (
    MODEL_PATH,
    YOLO_CONF_THRESHOLD_DEFAULT, FIRE_KEYWORDS
)
from .logger import get_logger

logger = get_logger(__name__)


class FireDetector:
    def __init__(self, model_path: str = MODEL_PATH, 
                 confidence: float = YOLO_CONF_THRESHOLD_DEFAULT,
                 device: str = None):
        self.model_path = model_path
        self.confidence = confidence
        self._model: Optional[YOLO] = None
        self._device = device
        self._fire_class_ids: List[int] = []
    
    def load(self) -> bool:
        try:
            self._device = 0 if torch.cuda.is_available() else "cpu"
            logger.info(f"Loading YOLO model from {self.model_path} on {self._device}")
            self._model = YOLO(self.model_path)
            self._fire_class_ids = self._resolve_fire_class_ids(self._model.names)
            logger.debug(f"Fire class IDs: {self._fire_class_ids}")
            return True
        except Exception as e:
            logger.error(f"Gagal memuat model: {e}")
            return False
    
    def _resolve_fire_class_ids(self, model_names) -> List[int]:
        ids = []
        for idx, name in model_names.items():
            if any(kw in str(name).lower() for kw in FIRE_KEYWORDS):
                ids.append(idx)
        if not ids and len(model_names) == 1:
            ids = list(model_names.keys())
        return ids
    
    @property
    def model_name(self) -> str:
        import os
        return os.path.basename(self.model_path)
    
    @property
    def model(self) -> YOLO:
        if self._model is None:
            raise RuntimeError("Model belum dimuat. Panggil load() terlebih dahulu.")
        return self._model
    
    @property
    def device(self) -> str:
        if self._device is None:
            self._device = 0 if torch.cuda.is_available() else "cpu"
        return self._device
    
    def infer(self, frame: np.ndarray) -> List[Tuple[int, int, int, int, float]]:
        results = self.model.predict(frame, conf=self.confidence, verbose=False, device=self.device)[0]
        detections = []
        
        if results.boxes is None:
            return detections
        
        for b in results.boxes:
            cls_id = int(b.cls[0])
            if self._fire_class_ids and cls_id not in self._fire_class_ids:
                continue
            
            conf = float(b.conf[0])
            x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
            
            if x2 <= x1 or y2 <= y1:
                continue
            detections.append((x1, y1, x2, y2, conf))
        
        return detections
    
    def update_confidence(self, new_conf: float):
        self.confidence = new_conf
        logger.debug(f"Confidence threshold diubah ke {new_conf}")