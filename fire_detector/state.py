from dataclasses import dataclass, field
from typing import List, Optional
import time
import numpy as np

from .config import YOLO_CONF_THRESHOLD_DEFAULT, IOU_MATCH_THRESHOLD
from .verification import FireTrack, Detection, iou as compute_iou
from .logger import get_logger

logger = get_logger(__name__)

COLOR_CONFIRMED = (0, 0, 255)
COLOR_ANALYZING = (0, 165, 255)
COLOR_FAKE = (255, 0, 0)


@dataclass
class ApplicationState:
    muted: bool = False
    paused: bool = False
    help_visible: bool = False
    debug_mode: bool = True
    conf_threshold: float = YOLO_CONF_THRESHOLD_DEFAULT
    
    splash_time: float = field(default_factory=time.time)
    elapsed: float = 0.0
    
    fire_detected_time: float = 0.0
    last_status: str = "SAFE"
    
    toast_msg: str = ""
    toast_expire: float = 0.0
    
    alarm_process: Optional[object] = None
    
    def toggle_mute(self) -> bool:
        self.muted = not self.muted
        logger.debug(f"Mute ditoggle: {'ON' if self.muted else 'OFF'}")
        return self.muted
    
    def toggle_pause(self) -> bool:
        self.paused = not self.paused
        logger.debug(f"Pause ditoggle: {'ON' if self.paused else 'OFF'}")
        return self.paused
    
    def toggle_help(self) -> bool:
        self.help_visible = not self.help_visible
        return self.help_visible
    
    def toggle_debug(self) -> bool:
        self.debug_mode = not self.debug_mode
        return self.debug_mode


class TrackManager:
    def __init__(self):
        self.tracks: List[FireTrack] = []

    def cleanup(self):
        self.tracks = [t for t in self.tracks if not t.is_expired()]

    def update_from_detections(self, detections: List[Detection], frame: np.ndarray):
        self.cleanup()

        unmatched = set(range(len(detections)))
        matched: dict = {}

        for track in self.tracks:
            best_iou, best_idx = 0.0, -1
            for di in unmatched:
                score = compute_iou(track.box, detections[di][:4])
                if score > best_iou:
                    best_iou, best_idx = score, di
            if best_iou >= IOU_MATCH_THRESHOLD:
                matched[track.id] = best_idx
                unmatched.discard(best_idx)

        for t in self.tracks:
            if t.id in matched:
                det = detections[matched[t.id]]
                box, conf = det[:4], det[4]
                roi = frame[box[1]:box[3], box[0]:box[2]]
                t.update(box, conf, roi)

        for di in unmatched:
            det = detections[di]
            box, conf = det[:4], det[4]
            roi = frame[box[1]:box[3], box[0]:box[2]]
            new_track = FireTrack(box, conf)
            new_track.update(box, conf, roi)
            self.tracks.append(new_track)