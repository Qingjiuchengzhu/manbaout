"""车道虚线自动测量工具。

沿给定车道线采样亮度剖面，识别「实线—间隔」边界，从而得到虚线周期在图像中的位置，
用于把像素距离标定为真实世界距离（纵向尺度）。

用法：
    python scripts/measure_dashes.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def bright_profile(gray: np.ndarray, p0: tuple[float, float], p1: tuple[float, float],
                   half_width: int = 5, samples: int = 600) -> np.ndarray:
    h, w = gray.shape[:2]
    pts = np.linspace(0, 1, samples)
    prof = np.zeros(samples, np.float32)
    d = np.array([p1[1] - p0[1], -(p1[0] - p0[0])], np.float32)
    d /= (np.linalg.norm(d) + 1e-6)
    for i, t in enumerate(pts):
        x = p0[0] + (p1[0] - p0[0]) * t
        y = p0[1] + (p1[1] - p0[1]) * t
        vals = []
        for o in range(-half_width, half_width + 1):
            xi = int(round(x + d[0] * o))
            yi = int(round(y + d[1] * o))
            if 0 <= xi < w and 0 <= yi < h:
                vals.append(gray[yi, xi])
        prof[i] = max(vals) if vals else 0
    return prof


def find_runs(prof: np.ndarray, thresh: float) -> list[tuple[int, int, bool]]:
    mask = prof > thresh
    runs, start = [], 0
    for i in range(1, len(mask)):
        if mask[i] != mask[start]:
            runs.append((start, i - 1, bool(mask[start])))
            start = i
    runs.append((start, len(mask) - 1, bool(mask[start])))
    return runs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="data/videos/vehicles.mp4")
    ap.add_argument("--frame", type=int, default=200)
    ap.add_argument("--outdir", default="outputs/frames")
    args = ap.parse_args()

    cap = cv2.VideoCapture(str(ROOT / args.source))
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
    ok, frame = cap.read()
    cap.release()
    frame = cv2.resize(frame, (1280, 720))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)

    # 候选车道线：端点用归一化坐标描述（沿画面向上）
    lines = {
        "左幅-左侧实线": ((0.135, 0.985), (0.325, 0.55)),
        "左幅-车道虚线1": ((0.255, 0.985), (0.315, 0.75)),
        "右幅-车道虚线1": ((0.700, 0.985), (0.640, 0.75)),
    }
    vis = frame.copy()
    for name, (a, b) in lines.items():
        p0 = (a[0] * 1280, a[1] * 720)
        p1 = (b[0] * 1280, b[1] * 720)
        prof = bright_profile(gray, p0, p1)
        thr = float(np.percentile(prof, 65))
        runs = find_runs(prof, thr)
        n = len(prof)
        print(f"\n[{name}]  阈值={thr:.0f}")
        for s, e, bright in runs:
            if (e - s) < 6:
                continue
            t0, t1 = s / n, e / n
            y0 = (p0[1] + (p1[1] - p0[1]) * t0) / 720
            y1 = (p0[1] + (p1[1] - p0[1]) * t1) / 720
            kind = "亮(实线/虚线)" if bright else "暗(间隔)"
            print(f"   {kind}: t={t0:.3f}~{t1:.3f}  y={y0:.3f}~{y1:.3f}  长度={e - s}采样点")
        cv2.line(vis, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), (0, 0, 255), 1)
        cv2.putText(vis, name, (int(p1[0]), int(p1[1]) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

    out = ROOT / args.outdir / "dash_measure.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), vis)
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
