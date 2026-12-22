"""把 4K 源视频转成 720p 版本，用于加速离线批处理与网页端低延迟推流。"""

from __future__ import annotations

import cv2
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
src = ROOT / "data" / "videos" / "vehicles.mp4"
dst = ROOT / "data" / "videos" / "vehicles_720p.mp4"

cap = cv2.VideoCapture(str(src))
fps = cap.get(cv2.CAP_PROP_FPS)
n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1280, 720))
i = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    writer.write(cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA))
    i += 1
cap.release()
writer.release()
print(f"done: {dst}  {i} frames @ {fps:.2f} fps -> {(dst.stat().st_size/1e6):.1f} MB")
