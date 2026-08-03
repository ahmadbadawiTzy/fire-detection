import os
from dataclasses import dataclass
from typing import Tuple

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "best(3).pt")
CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

YOLO_CONF_THRESHOLD_DEFAULT = 0.45
YOLO_CONF_MIN = 0.3
YOLO_CONF_MAX = 0.8

FIRE_KEYWORDS = ["fire", "api", "flame"]

FLICKER_HISTORY_LEN = 20
FLICKER_MIN_FRAMES = 8
FLICKER_STD_THRESHOLD = 3.0

MOIRE_SCORE_THRESHOLD = 0.045
GLARE_RATIO_THRESHOLD = 0.12
SATURATION_MIN = 60

LIVENESS_SCORE_THRESHOLD = 0.62
CONFIRM_WINDOW = 15
CONFIRM_RATIO = 0.6

IOU_MATCH_THRESHOLD = 0.3
TRACK_EXPIRE_SECONDS = 1.5

ANALYZING_VOTE_RATIO = 0.3
SPLASH_DURATION = 3.5

LIVENESS_WEIGHT_FLICKER = 0.40
LIVENESS_WEIGHT_MOIRE = 0.35
LIVENESS_WEIGHT_GLARE = 0.15
LIVENESS_WEIGHT_SATURATION = 0.10

VOICE_TEXT = "Peringatan, kebakaran terdeteksi"
VOICE_COOLDOWN_SECONDS = 8
DEBUG_MODE_DEFAULT = True

SCRSHOTS_DIR = os.path.join(PROJECT_ROOT, "screenshots")
TOAST_DURATION = 2.0


@dataclass
class UITheme:
    """Palet warna modern untuk seluruh tampilan."""
    bg_dark: Tuple[int, int, int] = (24, 24, 28)
    bg_panel_alpha: float = 0.6
    white: Tuple[int, int, int] = (245, 245, 245)
    gray: Tuple[int, int, int] = (150, 150, 160)
    gray_dim: Tuple[int, int, int] = (105, 105, 115)
    green: Tuple[int, int, int] = (76, 217, 100)
    orange: Tuple[int, int, int] = (255, 159, 28)
    red: Tuple[int, int, int] = (255, 59, 48)
    blue: Tuple[int, int, int] = (0, 122, 255)
    cyan: Tuple[int, int, int] = (90, 200, 250)
    shadow: Tuple[int, int, int] = (0, 0, 0)


@dataclass
class BannerConfig:
    """Banner peringatan kebakaran di bagian atas frame."""
    height: int = 50
    alpha: float = 0.65
    color: Tuple[int, int, int] = UITheme().red
    text: str = "!!! KEBAKARAN TERDETEKSI !!!"
    text_scale: float = 0.72
    text_thickness: int = 2
    sub_scale: float = 0.42
    sub_thickness: int = 1


@dataclass
class HUDConfig:
    """Panel dashboard status di pojok kiri atas (di bawah banner)."""
    margin: int = 10
    padding: int = 12
    banner_reserve: int = 50
    panel_width: int = 265
    corner_radius: int = 12
    panel_alpha: float = 0.6

    title_text: str = "FIRE DETECTOR SYSTEM"
    title_scale: float = 0.55
    title_thickness: int = 2

    body_scale: float = 0.42
    body_thickness: int = 1
    small_scale: float = 0.38
    small_thickness: int = 1

    row_gap: int = 17
    col_gap: int = 16

    status_pill_scale: float = 0.5
    status_pill_thickness: int = 2


@dataclass
class DebugPanelConfig:
    """Panel metrics anti-spoofing di pojok kanan bawah."""
    margin: int = 10
    padding: int = 12
    width: int = 225
    corner_radius: int = 12
    alpha: float = 0.6
    title: str = "ANTI-SPOOFING"
    title_scale: float = 0.45
    title_thickness: int = 2
    row_scale: float = 0.38
    row_thickness: int = 1
    row_gap: int = 15


@dataclass
class SplashConfig:
    duration: float = SPLASH_DURATION
    bg_alpha: float = 0.7
    text_color: Tuple[int, int, int] = UITheme().white
    text_color_light: Tuple[int, int, int] = UITheme().gray
    text_color_dim: Tuple[int, int, int] = UITheme().gray_dim
    text_color_cyan: Tuple[int, int, int] = UITheme().cyan
    text_scale_title: float = 0.9
    text_scale_sub: float = 0.5
    text_scale_hint: float = 0.42
    text_thickness_title: int = 2
    text_thickness_sub: int = 1
    text_thickness_hint: int = 2
    text_thickness_small: int = 1


@dataclass
class ToastConfig:
    duration: float = TOAST_DURATION
    padding: int = 10
    alpha: float = 0.8
    corner_radius: int = 10
    bg_color: Tuple[int, int, int] = UITheme().bg_dark
    text_color: Tuple[int, int, int] = UITheme().white
    text_scale: float = 0.45
    text_thickness: int = 1


@dataclass
class HelpConfig:
    panel_height: int = 70
    alpha: float = 0.75
    bg_color: Tuple[int, int, int] = UITheme().bg_dark
    text_color: Tuple[int, int, int] = UITheme().gray
    text_scale: float = 0.4
    text_thickness: int = 1
    padding: int = 10


@dataclass
class ColorConfig:
    fps_corner_color: Tuple[int, int, int] = UITheme().white
    fps_corner_scale: float = 0.6
    fps_corner_thickness: int = 2


HUD = HUDConfig()
BANNER = BannerConfig()
THEME = UITheme()
DEBUG = DebugPanelConfig()
SPLASH = SplashConfig()
TOAST = ToastConfig()
HELP = HelpConfig()
COLORS = ColorConfig()


@dataclass
class DetectionThresholds:
    min: float = YOLO_CONF_MIN
    max: float = YOLO_CONF_MAX
    
    def clip(self, val: float) -> float:
        return max(self.min, min(self.max, val))


thresholds = DetectionThresholds()