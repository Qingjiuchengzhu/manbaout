"""基于像素虚拟线圈的独立计数（用于评估检测计数准确率）。

思路
----
相机固定不动，因此可以对统计线所在的窄带做「背景差分」：
    1) 用全片中位数建立背景（路面、标线，不含车辆）
    2) 逐帧在统计线上下各若干像素的窄带内做差分 + 阈值 + 连通域
    3) 统计左右两幅内「有车」的连续帧段，一段即一辆车

该结果不依赖检测模型，可作为人工复核前的独立真值参考，并输出时空图(time-space image)。

用法：
    python scripts/virtual_loop_gt.py --source data/videos/vehicles_720p.mp4
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.pipeline import load_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="data/videos/vehicles_720p.mp4")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--band", type=int, default=14, help="统计线上下采样像素")
    ap.add_argument("--thresh", type=int, default=28, help="差分阈值")
    ap.add_argument("--gap", type=int, default=3, help="允许的帧间中断")
    ap.add_argument("--min-frames", type=int, default=3, help="车辆最少持续帧数")
    ap.add_argument("--out", default="outputs/gt_virtual_loop.json")
    args = ap.parse_args()

    cfg = load_config(str(ROOT / args.config))
    w, h = cfg["display"]["resize"]
    line_y = int(cfg["line"]["p1"][1] * h)
    left_span = (int(0.05 * w), int(0.46 * w))
    right_span = (int(0.60 * w), int(0.96 * w))

    cap = cv2.VideoCapture(str(ROOT / args.source))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(cv2.resize(f, (w, h)), cv2.COLOR_BGR2GRAY))
    cap.release()
    n = len(frames)
    stack = np.stack(frames, axis=0)
    bg = np.median(stack, axis=0).astype(np.uint8)
    band = slice(max(line_y - args.band, 0), min(line_y + args.band, h))

    signals = {"left": np.zeros(n, np.int32), "right": np.zeros(n, np.int32)}
    blobs = {"left": [[] for _ in range(n)], "right": [[] for _ in range(n)]}
    ts_rows = []
    for i, g in enumerate(frames):
        diff = cv2.absdiff(g, bg)
        m = (diff[band, :] > args.thresh).astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 9), np.uint8))
        for key, (x0, x1) in (("left", left_span), ("right", right_span)):
            sub = m[:, x0:x1]
            nn, _, stats, _ = cv2.connectedComponentsWithStats(sub, 8)
            valid = [(s[0] + x0, s[0] + s[2] + x0) for s in stats[1:] if s[4] >= 120 and s[2] >= 10]
            valid.sort()
            blobs[key][i] = valid
            signals[key][i] = len(valid)
        ts_rows.append(m.max(axis=0))

    def track_blobs(key: str) -> list[dict]:
        """把窄带内的连通域按 x 重叠关联成"车辆"，跨帧合并，得到独立车辆数。"""
        active: list[dict] = []   # {x0,x1,last,start,frames}
        done: list[dict] = []
        for i, items in enumerate(blobs[key]):
            used = set()
            for tr in active:
                if i - tr["last"] > args.gap:
                    continue
                best, best_ov = None, 0
                for j, (bx0, bx1) in enumerate(items):
                    if j in used:
                        continue
                    ov = min(bx1, tr["x1"]) - max(bx0, tr["x0"])
                    if ov > best_ov:
                        best_ov, best = ov, j
                if best is not None and best_ov > 0:
                    bx0, bx1 = items[best]
                    tr.update(x0=bx0, x1=bx1, last=i, frames=tr["frames"] + 1,
                              xmax=max(tr["xmax"], bx1), xmin=min(tr["xmin"], bx0))
                    used.add(best)
            for j, (bx0, bx1) in enumerate(items):
                if j not in used:
                    active.append({"x0": bx0, "x1": bx1, "xmin": bx0, "xmax": bx1,
                                   "start": i, "last": i, "frames": 1})
            still = []
            for tr in active:
                if i - tr["last"] > args.gap:
                    done.append(tr)
                else:
                    still.append(tr)
            active = still
        done.extend(active)
        return [t for t in done if t["frames"] >= args.min_frames]

    left_tracks = track_blobs("left")
    right_tracks = track_blobs("right")
    left_n, right_n = len(left_tracks), len(right_tracks)
    print(f"帧数 {n}   统计线 y={line_y}")
    print(f"左幅(下行) 车辆数: {left_n}")
    for t in left_tracks:
        print(f"   frames {t['start']:3d}-{t['last']:3d}  x {t['xmin']:4d}-{t['xmax']:4d}  持续{t['frames']}帧")
    print(f"右幅(上行) 车辆数: {right_n}")
    for t in right_tracks:
        print(f"   frames {t['start']:3d}-{t['last']:3d}  x {t['xmin']:4d}-{t['xmax']:4d}  持续{t['frames']}帧")
    print(f"合计: {left_n + right_n}")

    ts = np.stack(ts_rows, axis=0)
    ts = cv2.resize(ts, (w, n * 2), interpolation=cv2.INTER_NEAREST)
    ts = cv2.applyColorMap(ts, cv2.COLORMAP_INFERNO)
    cv2.line(ts, (left_span[0], 0), (left_span[0], n * 2), (0, 255, 0), 1)
    cv2.line(ts, (left_span[1], 0), (left_span[1], n * 2), (0, 255, 0), 1)
    cv2.line(ts, (right_span[0], 0), (right_span[0], n * 2), (0, 255, 0), 1)
    cv2.line(ts, (right_span[1], 0), (right_span[1], n * 2), (0, 255, 0), 1)
    out_img = ROOT / "outputs" / "figures" / "virtual_loop_timespace.png"
    out_img.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_img), ts)

    result = {
        "source": args.source,
        "frames": n,
        "line_y": line_y,
        "left_count": left_n,
        "right_count": right_n,
        "total": left_n + right_n,
        "left_segments": [(t["start"], t["last"]) for t in left_tracks],
        "right_segments": [(t["start"], t["last"]) for t in right_tracks],
        "params": {"band": args.band, "thresh": args.thresh, "gap": args.gap},
    }
    out_json = ROOT / args.out
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"saved -> {out_json}\n         {out_img}")


if __name__ == "__main__":
    main()
