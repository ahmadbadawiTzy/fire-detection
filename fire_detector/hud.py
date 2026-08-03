from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

import cv2
import numpy as np

from .config import (
    HUD, BANNER, THEME, DEBUG, SPLASH, TOAST, HELP,
    LIVENESS_SCORE_THRESHOLD,
)

FONT_TITLE = cv2.FONT_HERSHEY_DUPLEX
FONT_BODY = cv2.FONT_HERSHEY_SIMPLEX


def _bgr(rgb):
    """Konversi warna RGB (manusia) ke BGR (OpenCV)."""
    r, g, b = rgb
    return (b, g, r)


def _safe_float(value) -> Optional[float]:
    """Normalisasi nilai ke float. None/NaN/bukan-angka/inf → None."""
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if np.isfinite(num) else None


def format_metric(value, decimals: int = 3, placeholder: str = "--",
                  factor: float = 1.0, suffix: str = "") -> str:
    """Format nilai tampilan yang aman.

    None/NaN/non-numerik menghasilkan `placeholder` (tidak crash).
    Nilai valid diformat dengan jumlah digit desimal, opsional dikalikan
    `factor` dan diberi `suffix` (mis. persen).
    """
    num = _safe_float(value)
    if num is None:
        return placeholder
    return f"{num * factor:.{decimals}f}{suffix}"


@dataclass
class HudData:
    fps: float
    elapsed: float
    conf: float
    status: str
    n_tracks: int
    n_confirmed: int
    model_name: str
    muted: bool


@dataclass
class DebugScores:
    liveness: float = 0.0
    flicker: float = 0.0
    moire: float = 0.0
    glare: float = 0.0
    saturation: float = 0.0
    vote_ratio: float = 0.0
    conf: float = 0.0
    confirmed: bool = False


# ======================================================================
# PRIMITIVES DRAWING
# ======================================================================

@lru_cache(maxsize=64)
def _rounded_mask(w: int, h: int, radius: int) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.float32)
    cv2.rectangle(mask, (radius, 0), (w - radius - 1, h - 1), 1, -1)
    cv2.rectangle(mask, (0, radius), (w - 1, h - radius - 1), 1, -1)
    cv2.circle(mask, (radius, radius), radius, 1, -1)
    cv2.circle(mask, (w - radius - 1, radius), radius, 1, -1)
    cv2.circle(mask, (radius, h - radius - 1), radius, 1, -1)
    cv2.circle(mask, (w - radius - 1, h - radius - 1), radius, 1, -1)
    return mask


def _draw_rounded(frame: np.ndarray, pt1, pt2, radius: int, color, alpha: float):
    x1, y1 = int(pt1[0]), int(pt1[1])
    x2, y2 = int(pt2[0]), int(pt2[1])
    w, h = x2 - x1, y2 - y1
    if w <= 2 or h <= 2:
        return
    radius = max(1, min(int(radius), w // 2, h // 2))
    mask = _rounded_mask(w, h, radius)
    roi = frame[y1:y2, x1:x2]
    mask3 = mask[..., None]
    color = _bgr(color)
    if alpha >= 1.0:
        fill = np.array(color, dtype=np.float32)
        roi[:] = (fill * mask3 + roi.astype(np.float32) * (1 - mask3)).astype(np.uint8)
    else:
        panel = np.full_like(roi, color)
        blended = cv2.addWeighted(panel, alpha, roi, 1 - alpha, 0)
        roi[:] = (blended.astype(np.float32) * mask3 + roi.astype(np.float32) * (1 - mask3)).astype(np.uint8)


def _blend_rect(frame: np.ndarray, pt1, pt2, color, alpha: float):
    x1, y1 = int(pt1[0]), int(pt1[1])
    x2, y2 = int(pt2[0]), int(pt2[1])
    roi = frame[y1:y2, x1:x2]
    panel = np.full_like(roi, _bgr(color))
    cv2.addWeighted(panel, alpha, roi, 1 - alpha, 0, roi)


def _text(frame: np.ndarray, text: str, org, scale: float, color,
          thickness: int = 1, font: int = FONT_BODY, shadow: bool = True):
    x, y = int(org[0]), int(org[1])
    color = _bgr(color)
    if shadow:
        cv2.putText(frame, text, (x + 1, y + 1), font, scale, THEME.shadow,
                    thickness, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


def _text_size(text: str, scale: float, thickness: int = 1,
               font: int = FONT_BODY):
    return cv2.getTextSize(text, font, scale, thickness)[0]


def _pill(frame: np.ndarray, cx: int, top_y: int, text: str, bg_color,
          scale: float = 0.5, thickness: int = 2):
    tw, th = _text_size(text, scale, thickness)
    pad_x, pad_y = 8, 4
    w, h = tw + pad_x * 2, th + pad_y * 2
    x1 = int(cx - w / 2)
    x2 = int(cx + w / 2)
    y1 = int(top_y)
    y2 = int(top_y + h)
    _draw_rounded(frame, (x1, y1), (x2, y2), h // 2, bg_color, 1.0)
    _text(frame, text, (x1 + pad_x, y1 + pad_y + th), scale, THEME.white,
          thickness, shadow=False)
    return x1, y1, x2, y2


def _progress_bar(frame: np.ndarray, x1: int, y1: int, ratio: float, max_w: int = 90):
    bar_h = 6
    bar_x = int(x1)
    bar_y = int(y1) + 6
    bar_w = max(1, int(max_w * ratio))
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + max_w, bar_y + bar_h),
                  _bgr(THEME.gray_dim), -1, cv2.LINE_AA)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h),
                  _bgr(THEME.green), -1, cv2.LINE_AA)


def _status_style(status: str):
    if status in ("FIRE!", "DANGER"):
        return "DANGER", THEME.red
    if status == "ANALYZING":
        return "ANALYZING", THEME.orange
    return "SAFE", THEME.green


# ======================================================================
# TOP ALERT BANNER
# ======================================================================

def draw_alert_banner(frame: np.ndarray, elapsed_sec: float):
    h, w = frame.shape[:2]
    bh = min(BANNER.height, h // 8)
    _blend_rect(frame, (0, 0), (w, bh), BANNER.color, BANNER.alpha)
    cv2.line(frame, (0, bh - 1), (w, bh - 1), (255, 255, 255), 1, cv2.LINE_AA)

    text = BANNER.text
    tw, th = _text_size(text, BANNER.text_scale, BANNER.text_thickness, FONT_TITLE)
    tx = (w - tw) // 2
    ty = (bh + th) // 2
    _text(frame, text, (tx, ty), BANNER.text_scale, THEME.white,
          BANNER.text_thickness, FONT_TITLE)

    sec = int(elapsed_sec) % 60
    sub = f"DETECTIONS: {sec}s"
    sw, sh = _text_size(sub, BANNER.sub_scale, BANNER.sub_thickness)
    _text(frame, sub, (w - sw - HUD.margin, (bh + sh) // 2), BANNER.sub_scale,
          THEME.gray, BANNER.sub_thickness)


# ======================================================================
# DASHBOARD PANEL (KIRI ATAS, DI BAWAH BANNER)
# ======================================================================

def _build_rows(data: HudData):
    elapsed = _safe_float(data.elapsed) or 0.0
    mins = int(elapsed // 60)
    secs = int(elapsed % 60)
    voice = "ON" if not data.muted else "OFF"
    return [
        ("FPS", format_metric(data.fps, 1), THEME.white),
        ("CONF", format_metric(data.conf, 2), THEME.gray),
        ("TRACKS", f"{data.n_tracks} | {data.n_confirmed} conf", THEME.white),
        ("UPTIME", f"{mins:02d}:{secs:02d}", THEME.gray),
        ("VOICE", f"{voice} | {data.model_name}", THEME.white),
    ]


def draw_hud(frame: np.ndarray, data: HudData):
    h, w = frame.shape[:2]
    pad = HUD.padding
    px = HUD.margin
    py = HUD.banner_reserve + HUD.margin
    x_label = px + pad
    x_value = px + HUD.panel_width - pad

    title = HUD.title_text
    tw, th = _text_size(title, HUD.title_scale, HUD.title_thickness, FONT_TITLE)
    status_text, _ = _status_style(data.status)
    sw, sh = _text_size(status_text, HUD.status_pill_scale, HUD.status_pill_thickness)
    pill_h = sh + 12
    rows = _build_rows(data)
    rows_h = len(rows) * HUD.row_gap

    panel_h = pad + th + 6 + 10 + pill_h + 8 + rows_h + pad
    panel_x2 = px + HUD.panel_width
    panel_y2 = py + panel_h

    _draw_rounded(frame, (px, py), (panel_x2, panel_y2),
                  HUD.corner_radius, THEME.bg_dark, HUD.panel_alpha)
    cv2.rectangle(frame, (px, py), (panel_x2, panel_y2),
                  _bgr(THEME.gray_dim), 1, cv2.LINE_AA)

    y = py + pad + th
    _text(frame, title, (x_label, y), HUD.title_scale, THEME.white,
          HUD.title_thickness, FONT_TITLE)

    sep_y = y + 6
    cv2.line(frame, (x_label, sep_y), (panel_x2 - pad, sep_y),
             _bgr(THEME.gray_dim), 1, cv2.LINE_AA)

    pill_y = sep_y + 10
    _pill(frame, x_label + (sw // 2) + 6, pill_y, status_text, _status_style(data.status)[1],
          scale=HUD.status_pill_scale, thickness=HUD.status_pill_thickness)

    ry = pill_y + pill_h + 8
    for label, value, color in rows:
        lw, lh = _text_size(label, HUD.small_scale, HUD.small_thickness)
        vw, vh = _text_size(value, HUD.body_scale, HUD.body_thickness)
        _text(frame, label, (x_label, ry + lh), HUD.small_scale, THEME.gray,
              HUD.small_thickness)
        _text(frame, value, (x_value - vw, ry + vh), HUD.body_scale, color,
              HUD.body_thickness)
        ry += HUD.row_gap


# ======================================================================
# BOUNDING BOX & LABEL BADGE
# ======================================================================

def draw_detection(frame: np.ndarray, box, label: str, color, vote_ratio: float):
    x1, y1, x2, y2 = [int(v) for v in box]
    cv2.rectangle(frame, (x1, y1), (x2, y2), _bgr(color), 2, cv2.LINE_AA)

    tw, th = _text_size(label, 0.45, 2)
    pad_x, pad_y = 8, 4
    pw, ph = tw + pad_x * 2, th + pad_y * 2
    cx = (x1 + x2) // 2
    pill_x1 = max(0, cx - pw // 2)
    pill_x2 = min(frame.shape[1], cx + pw // 2)
    pill_y1 = max(0, y1 - ph - 2)
    pill_y2 = pill_y1 + ph
    _draw_rounded(frame, (pill_x1, pill_y1), (pill_x2, pill_y2),
                  ph // 2, color, 1.0)
    _text(frame, label, (pill_x1 + pad_x, pill_y1 + pad_y + th), 0.45,
          THEME.white, 2, shadow=False)

    _progress_bar(frame, x1, y2, vote_ratio)


# ======================================================================
# DEBUG PANEL (KANAN BAWAH)
# ======================================================================

def _debug_rows(debug: DebugScores):
    liveness = _safe_float(debug.liveness)
    if liveness is None:
        liveness_color = THEME.gray
    else:
        liveness_color = THEME.green if liveness >= LIVENESS_SCORE_THRESHOLD else THEME.red
    status_color = THEME.green if debug.confirmed else THEME.orange
    return [
        ("LIVENESS", format_metric(debug.liveness, 3), liveness_color),
        ("FLICKER", format_metric(debug.flicker, 3), THEME.gray),
        ("MOIRE", format_metric(debug.moire, 3), THEME.gray),
        ("GLARE", format_metric(debug.glare, 3), THEME.gray),
        ("SATURATION", format_metric(debug.saturation, 0), THEME.gray),
        ("VOTE RATIO", format_metric(debug.vote_ratio, 0, factor=100, suffix="%"), status_color),
        ("CONF", format_metric(debug.conf, 2), THEME.white),
    ]


def draw_debug_panel(frame: np.ndarray, debug: DebugScores):
    h, w = frame.shape[:2]
    pad = DEBUG.padding
    pw = DEBUG.width
    x1 = w - pw - DEBUG.margin
    x2 = x1 + pw

    tw, th = _text_size(DEBUG.title, DEBUG.title_scale, DEBUG.title_thickness)
    rows = _debug_rows(debug)
    rows_h = len(rows) * DEBUG.row_gap

    panel_h = pad + th + 6 + 10 + rows_h + pad
    y1 = h - panel_h - DEBUG.margin
    y2 = h - DEBUG.margin

    _draw_rounded(frame, (x1, y1), (x2, y2), DEBUG.corner_radius,
                  THEME.bg_dark, DEBUG.alpha)
    border_color = THEME.green if debug.confirmed else THEME.orange
    cv2.rectangle(frame, (x1, y1), (x2, y2), _bgr(border_color), 1, cv2.LINE_AA)

    y = y1 + pad + th
    _text(frame, DEBUG.title, (x1 + pad, y), DEBUG.title_scale, THEME.white,
          DEBUG.title_thickness)

    sep_y = y + 6
    cv2.line(frame, (x1 + pad, sep_y), (x2 - pad, sep_y),
             _bgr(THEME.gray_dim), 1, cv2.LINE_AA)

    ry = sep_y + 10
    for label, value, color in rows:
        lw, lh = _text_size(label, DEBUG.row_scale, DEBUG.row_thickness)
        vw, vh = _text_size(value, DEBUG.row_scale, DEBUG.row_thickness)
        _text(frame, label, (x1 + pad, ry + lh), DEBUG.row_scale, THEME.gray,
              DEBUG.row_thickness)
        _text(frame, value, (x2 - pad - vw, ry + vh), DEBUG.row_scale, color,
              DEBUG.row_thickness)
        ry += DEBUG.row_gap


# ======================================================================
# TOAST, HELP, SPLASH
# ======================================================================

def draw_toast(frame: np.ndarray, msg: str):
    h, w = frame.shape[:2]
    pad = TOAST.padding
    tw, th = _text_size(msg, TOAST.text_scale, TOAST.text_thickness)
    bw, bh = tw + pad * 2, th + pad * 2
    x1 = (w - bw) // 2
    y1 = h - 70
    _draw_rounded(frame, (x1, y1), (x1 + bw, y1 + bh), TOAST.corner_radius,
                  TOAST.bg_color, TOAST.alpha)
    _text(frame, msg, (x1 + pad, y1 + pad + th), TOAST.text_scale,
          TOAST.text_color, TOAST.text_thickness)


def draw_help_overlay(frame: np.ndarray):
    h, w = frame.shape[:2]
    y1 = h - HELP.panel_height
    _blend_rect(frame, (0, y1), (w, h), HELP.bg_color, HELP.alpha)

    lines = [
        "KEYS: q=quit   d=debug   m=mute   s=screenshot   h=help   p=pause   +/-=conf",
        "Detections: red=CONFIRMED   orange=ANALYZING   blue=FAKE",
    ]
    base_y = y1 + HELP.panel_height // 2 - 8
    for i, line in enumerate(lines):
        tw, th = _text_size(line, HELP.text_scale, HELP.text_thickness)
        x = (w - tw) // 2
        _text(frame, line, (x, base_y + i * 18), HELP.text_scale,
              HELP.text_color, HELP.text_thickness)


def draw_splash(frame: np.ndarray, elapsed: float) -> bool:
    if elapsed >= SPLASH.duration:
        return False

    h, w = frame.shape[:2]
    _blend_rect(frame, (0, 0), (w, h), (10, 10, 10), SPLASH.bg_alpha)
    cx = w // 2

    text1 = "FIRE DETECTION SYSTEM"
    tw1, th1 = _text_size(text1, SPLASH.text_scale_title, SPLASH.text_thickness_title, FONT_TITLE)
    _text(frame, text1, (cx - tw1 // 2, h // 2 - 40), SPLASH.text_scale_title,
          SPLASH.text_color, SPLASH.text_thickness_title, FONT_TITLE)

    text2 = "Sistem Deteksi Api Real-Time"
    tw2, th2 = _text_size(text2, SPLASH.text_scale_sub, SPLASH.text_thickness_sub)
    _text(frame, text2, (cx - tw2 // 2, h // 2 + 10), SPLASH.text_scale_sub,
          SPLASH.text_color_light, SPLASH.text_thickness_sub)

    text3 = "Tekan 'q' untuk keluar, 'd' untuk debug mode"
    tw3, th3 = _text_size(text3, SPLASH.text_scale_hint, SPLASH.text_thickness_small)
    _text(frame, text3, (cx - tw3 // 2, h // 2 + 40), SPLASH.text_scale_hint,
          SPLASH.text_color_dim, SPLASH.text_thickness_small)

    text4 = "Starting..."
    tw4, th4 = _text_size(text4, SPLASH.text_scale_sub, SPLASH.text_thickness_hint)
    _text(frame, text4, (cx - tw4 // 2, h // 2 + 75), SPLASH.text_scale_sub,
          SPLASH.text_color_cyan, SPLASH.text_thickness_hint)

    return True
