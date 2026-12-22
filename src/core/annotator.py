"""OpenCV 画面标注工具：支持中文标签、HUD 面板、目标框与统计线绘制。"""

from __future__ import annotations

import os
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# 类别配色（BGR）
CLASS_COLORS = {
    "car": (86, 196, 92),
    "motorcycle": (60, 190, 240),
    "bus": (230, 160, 60),
    "truck": (70, 120, 235),
}
DEFAULT_COLOR = (200, 200, 200)
FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\msyhbd.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\simsun.ttc",
]


def _find_font() -> str | None:
    for p in FONT_CANDIDATES:
        if os.path.exists(p):
            return p
    return None


class TextPainter:
    """把中文文本渲染到 OpenCV 图像上，带位图缓存避免重复排版。"""

    def __init__(self) -> None:
        self.font_path = _find_font()
        self._cache: dict[tuple, np.ndarray] = {}
        self._fonts: dict[int, ImageFont.FreeTypeFont] = {}

    def _font(self, size: int):
        if size not in self._fonts:
            self._fonts[size] = (ImageFont.truetype(self.font_path, size)
                                 if self.font_path else ImageFont.load_default())
        return self._fonts[size]

    def _render(self, text: str, size: int, color: tuple, bold: bool) -> np.ndarray:
        key = (text, size, color, bold)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        font = self._font(size)
        stroke = 1 if bold else 0
        probe = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
        box = probe.textbbox((0, 0), text, font=font, stroke_width=stroke)
        w = max(box[2] - box[0], 1) + 4
        h = max(box[3] - box[1], 1) + 4
        canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        ImageDraw.Draw(canvas).text((-box[0] + 2, -box[1] + 2), text, font=font,
                                    fill=tuple(int(c) for c in color) + (255,),
                                    stroke_width=stroke, stroke_fill=(0, 0, 0, 210))
        img = np.array(canvas)
        if len(self._cache) > 3000:
            self._cache.clear()
        self._cache[key] = img
        return img

    def text(self, img: np.ndarray, text: str, org: tuple[int, int], size: int = 22,
             color: tuple = (255, 255, 255), bold: bool = True) -> np.ndarray:
        """org 为文本左上角坐标。"""
        glyph = self._render(str(text), size, color, bold)
        h, w = glyph.shape[:2]
        x, y = int(org[0]), int(org[1])
        H, W = img.shape[:2]
        x0, y0 = max(x, 0), max(y, 0)
        x1, y1 = min(x + w, W), min(y + h, H)
        if x1 <= x0 or y1 <= y0:
            return img
        sub = glyph[y0 - y:y1 - y, x0 - x:x1 - x]
        roi = img[y0:y1, x0:x1].astype(np.float32)
        alpha = (sub[:, :, 3:4].astype(np.float32) / 255.0)
        rgb = sub[:, :, 2::-1].astype(np.float32)  # RGBA -> BGR
        img[y0:y1, x0:x1] = (roi * (1 - alpha) + rgb * alpha).astype(np.uint8)
        return img

    def size(self, text: str, size: int = 22) -> tuple[int, int]:
        g = self._render(str(text), size, (255, 255, 255), True)
        return g.shape[1], g.shape[0]


def draw_panel(img: np.ndarray, x: int, y: int, w: int, h: int, alpha: float = 0.55) -> None:
    """半透明圆角面板。"""
    overlay = img.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), (18, 22, 28), -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    cv2.rectangle(img, (x, y), (x + w, y + h), (70, 80, 92), 1, cv2.LINE_AA)


def draw_stat_line(img: np.ndarray, p1: tuple, p2: tuple, counts: dict, painter: TextPainter,
                   down_label: str = "下行", up_label: str = "上行") -> None:
    """绘制虚拟统计线，两侧标注方向与计数。"""
    cv2.line(img, p1, p2, (0, 235, 255), 3, cv2.LINE_AA)
    cv2.circle(img, p1, 6, (0, 235, 255), -1, cv2.LINE_AA)
    cv2.circle(img, p2, 6, (0, 235, 255), -1, cv2.LINE_AA)
    mid_x = (p1[0] + p2[0]) // 2
    down_txt = f"{down_label}  {counts['down']['total']}"
    up_txt = f"{up_label}  {counts['up']['total']}"
    w1, h1 = painter.size(down_txt, 24)
    w2, h2 = painter.size(up_txt, 24)
    painter.text(img, down_txt, (mid_x - w1 // 2, p1[1] + 10), 24, (0, 235, 255))
    painter.text(img, up_txt, (mid_x - w2 // 2, p1[1] - h2 - 12), 24, (0, 235, 255))


def draw_roi(img: np.ndarray, polygons) -> None:
    """polygons 可以是单个多边形，也可以是多边形列表。"""
    polys = polygons if isinstance(polygons, (list, tuple)) else [polygons]
    overlay = img.copy()
    cv2.fillPoly(overlay, [np.asarray(p, np.int32) for p in polys], (140, 90, 40))
    cv2.addWeighted(overlay, 0.10, img, 0.90, 0, img)
    for p in polys:
        cv2.polylines(img, [np.asarray(p, np.int32)], True, (120, 170, 255), 1, cv2.LINE_AA)


def draw_tracks(img: np.ndarray, tracks: list[dict], painter: TextPainter,
                speed_limit: float = 100.0) -> None:
    """绘制目标框、类别、ID、速度与告警。"""
    for t in tracks:
        x1, y1, x2, y2 = [int(v) for v in t["box"]]
        color = CLASS_COLORS.get(t["name"], DEFAULT_COLOR)
        speeding = t.get("speed_kmh", 0) > speed_limit
        wrong = t.get("wrong_way", False)
        if speeding or wrong:
            color = (40, 40, 235)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        label = f"#{t['tid']} {t['cn']}"
        if t.get("speed_kmh"):
            label += f" {t['speed_kmh']:.0f}km/h"
        painter.text(img, label, (x1 + 2, max(y1 - 24, 0)), 20, color)
        # 轨迹尾迹
        pts = t.get("trail") or []
        for i in range(1, len(pts)):
            cv2.line(img, pts[i - 1], pts[i], color, 1, cv2.LINE_AA)
        if wrong:
            painter.text(img, "逆行", (x1 + 2, y2 + 2), 20, (40, 40, 235))
        elif speeding:
            painter.text(img, "超速", (x1 + 2, y2 + 2), 20, (40, 40, 235))


def draw_hud(img: np.ndarray, m: dict, painter: TextPainter) -> None:
    """左上角指标面板。"""
    x, y, w, h = 14, 14, 372, 236
    draw_panel(img, x, y, w, h)
    painter.text(img, "交通流量智能分析", (x + 14, y + 10), 24, (0, 235, 255))
    lines = [
        ("总过车数", f"{m['total']}"),
        ("当前车辆", f"{m['active']}"),
        ("平均车速", f"{m['avg_speed']:.1f} km/h"),
        ("车道占有率", f"{m['density'] * 100:.1f} %"),
        ("拥堵指数", f"{m['ci']:.0f}  [{m['level']}]"),
        ("推理帧率", f"{m['fps']:.1f} FPS"),
    ]
    yy = y + 46
    for k, v in lines:
        painter.text(img, k, (x + 16, yy), 19, (185, 195, 205), bold=False)
        vw, _ = painter.size(v, 19)
        painter.text(img, v, (x + w - 16 - vw, yy), 19, (255, 255, 255))
        yy += 27
    if m.get("alarm_text"):
        painter.text(img, m["alarm_text"], (x + 14, y + h - 30), 17, (80, 80, 245))
