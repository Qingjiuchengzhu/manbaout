"""按行扫描亮度峰值，定位车道实线/虚线的精确 x 坐标，用于透视标定取点。

用法：
    python scripts/row_scan.py --source data/videos/vehicles.mp4 --frame 200
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ROWS = [0.98, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45, 0.40]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="data/videos/vehicles.mp4")
    ap.add_argument("--frame", type=int, default=200)
    ap.add_argument("--xrange", default="0.0,0.62")
    args = ap.parse_args()

    cap = cv2.VideoCapture(str(ROOT / args.source))
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
    ok, frame = cap.read()
    cap.release()
    frame = cv2.resize(frame, (1280, 720))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8)).apply(gray)
    x0, x1 = [float(v) for v in args.xrange.split(",")]

    for ry in ROWS:
        y = int(ry * 720)
        row = gray[y, int(x0 * 1280):int(x1 * 1280)].astype(np.float32)
        # 平滑后找亮峰
        sm = np.convolve(row, np.ones(9) / 9, mode="same")
        peaks = []
        for i in range(6, len(sm) - 6):
            if sm[i] > 150 and sm[i] >= sm[i - 5:i + 6].max() - 1e-6:
                if not peaks or i - peaks[-1] > 12:
                    peaks.append(i)
        xs = [(int(x0 * 1280) + p) / 1280 for p in peaks]
        print(f"y={ry:.2f} (px {y:3d}) -> x: " + "  ".join(f"{v:.3f}" for v in xs))


if __name__ == "__main__":
    main()
