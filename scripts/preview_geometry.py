"""几何标定可视化：把统计线、ROI、透视标定四边形叠加到参考帧上，便于人工核对坐标。

用法：
    python scripts/preview_geometry.py --source data/videos/vehicles.mp4 --frame 200
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.pipeline import load_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="data/videos/vehicles.mp4")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--frame", type=int, default=200)
    ap.add_argument("--out", default="outputs/frames/geometry_preview.png")
    args = ap.parse_args()

    cfg = load_config(str(ROOT / args.config))
    w, h = cfg["display"]["resize"]

    cap = cv2.VideoCapture(str(ROOT / args.source))
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit("读取帧失败")
    img = cv2.resize(frame, (w, h))

    # 网格
    for i in range(1, 10):
        cv2.line(img, (int(w * i / 10), 0), (int(w * i / 10), h), (120, 120, 120), 1)
        cv2.line(img, (0, int(h * i / 10)), (w, int(h * i / 10)), (120, 120, 120), 1)
        cv2.putText(img, f"{i/10:.1f}", (int(w * i / 10) + 2, 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)

    for poly in cfg["roi"]["polygons"]:
        roi = np.array([[int(p[0] * w), int(p[1] * h)] for p in poly], np.int32)
        cv2.polylines(img, [roi], True, (0, 255, 0), 2)

    p1 = (int(cfg["line"]["p1"][0] * w), int(cfg["line"]["p1"][1] * h))
    p2 = (int(cfg["line"]["p2"][0] * w), int(cfg["line"]["p2"][1] * h))
    cv2.line(img, p1, p2, (0, 235, 255), 2)

    quad = np.array([[int(p[0] * w), int(p[1] * h)] for p in cfg["calibration"]["src_quad"]], np.int32)
    cv2.polylines(img, [quad], True, (255, 0, 255), 2)
    for j, pt in enumerate(quad):
        cv2.circle(img, tuple(pt), 4, (255, 0, 255), -1)
        cv2.putText(img, f"calib-{j}", (pt[0] + 4, pt[1] - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 1)

    colors = [(255, 128, 0), (0, 128, 255)]
    for z, c in zip(cfg["flow_zones"], colors):
        poly = np.array([[int(p[0] * w), int(p[1] * h)] for p in z["polygon"]], np.int32)
        cv2.polylines(img, [poly], True, c, 2)
        cv2.putText(img, f"{z['name']} flow={z.get('flow', '')}", (poly[0][0] + 4, poly[0][1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, c, 2)

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), img)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
