"""诊断：列出所有轨迹的起止位置，判断哪些车辆在越线时未被计入以及原因。"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.pipeline import TrafficAnalyzer  # noqa: E402

analyzer = TrafficAnalyzer(str(ROOT / "configs/default.yaml"))
cap = cv2.VideoCapture(str(ROOT / "data/videos/vehicles_720p.mp4"))
fps = cap.get(cv2.CAP_PROP_FPS)
idx = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    analyzer.process(frame, idx / fps)
    idx += 1
cap.release()

line_y = analyzer.line_p1[1]
print(f"帧数={idx} 线y={line_y} 轨迹数={len(analyzer.tracks)}")
print("tid  cls      帧段        更新  起点(x,y)     终点(x,y)    跨线  zone")
for tid, tr in sorted(analyzer.tracks.items()):
    if tr.updates < 2:
        continue
    fa = tr.first_anchor
    la = tr.anchor
    crossed = "Y" if tr.counted else "-"
    print(f"{tid:3d}  {tr.name:<8} {tr.first_frame:>3d}-{tr.last_frame:<3d} {tr.updates:5d}  "
          f"({fa[0]:6.0f},{fa[1]:5.0f})  ({la[0]:6.0f},{la[1]:5.0f})   {crossed}   {tr.zone}")
print("\n统计线穿越事件:", len(analyzer.events))
