"""视频离线分析入口。

用法：
    python src/run_video.py --source data/videos/vehicles.mp4
    python src/run_video.py --source data/videos/vehicles.mp4 --limit 200 --snapshot-every 60
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.pipeline import TrafficAnalyzer  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="交通流量智能分析 - 离线视频分析")
    p.add_argument("--source", default="data/videos/vehicles.mp4", help="输入视频路径")
    p.add_argument("--config", default="configs/default.yaml", help="配置文件")
    p.add_argument("--model", default=None, help="覆盖检测模型，如 models/yolo11n.pt")
    p.add_argument("--imgsz", type=int, default=None, help="覆盖推理分辨率")
    p.add_argument("--conf", type=float, default=None, help="覆盖置信度阈值")
    p.add_argument("--device", default=None, help="覆盖推理设备，0 或 cpu")
    p.add_argument("--limit", type=int, default=0, help="仅处理前 N 帧，0 表示全部")
    p.add_argument("--snapshot-every", type=int, default=90, help="每隔多少帧保存一张截图")
    p.add_argument("--outdir", default="outputs", help="输出目录")
    p.add_argument("--no-video", action="store_true", help="不写出标注视频")
    p.add_argument("--trajectory-map", action="store_true", help="额外输出轨迹热力图")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    root = Path.cwd()
    src_path = root / args.source
    outdir = root / args.outdir
    (outdir / "videos").mkdir(parents=True, exist_ok=True)
    (outdir / "frames").mkdir(parents=True, exist_ok=True)

    overrides = {}
    if args.model:
        overrides["model"] = args.model
    if args.imgsz:
        overrides["imgsz"] = args.imgsz
    if args.conf is not None:
        overrides["conf"] = args.conf
    if args.device:
        overrides["device"] = args.device
    analyzer = TrafficAnalyzer(str(root / args.config), overrides)

    cap = cv2.VideoCapture(str(src_path))
    if not cap.isOpened():
        raise SystemExit(f"无法打开视频: {src_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    n_limit = args.limit if args.limit > 0 else total
    w, h = analyzer.size

    stem = src_path.stem
    writer = None
    if not args.no_video:
        out_video = outdir / "videos" / f"{stem}_annotated.mp4"
        writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        print(f"[输出] 标注视频: {out_video}")

    traj_canvas = np.zeros((h, w, 3), np.uint8) if args.trajectory_map else None
    frame_rows: list[dict] = []
    t_begin = time.perf_counter()

    idx = 0
    while idx < n_limit:
        ok, frame = cap.read()
        if not ok:
            break
        ts = idx / fps
        vis, m = analyzer.process(frame, ts)
        if writer is not None:
            writer.write(vis)

        frame_rows.append({
            "frame": m["frame"], "time": m["time"], "total": m["total"],
            "active": m["active"], "avg_speed": m["avg_speed"],
            "density": m["density"], "ci": m["ci"], "level": m["level"],
            "fps": m["fps"],
        })

        if traj_canvas is not None:
            for tr in m["tracks"]:
                pts = tr["trail"]
                if len(pts) > 1:
                    cv2.polylines(traj_canvas, [np.array(pts, np.int32)], False, (60, 200, 255), 1, cv2.LINE_AA)

        if args.snapshot_every > 0 and idx % args.snapshot_every == 0:
            cv2.imwrite(str(outdir / "frames" / f"{stem}_f{idx:04d}.jpg"), vis)
        if idx % 25 == 0:
            print(f"  帧 {idx}/{n_limit}  过车 {m['total']}  当前 {m['active']}  "
                  f"车速 {m['avg_speed']:.1f}  拥堵 {m['ci']:.0f}({m['level']})  "
                  f"推理 {m['fps']:.1f} FPS")
        idx += 1

    cap.release()
    if writer is not None:
        writer.release()
    elapsed = time.perf_counter() - t_begin

    with open(outdir / f"{stem}_events.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer_csv = csv.DictWriter(f, fieldnames=["frame", "time", "track_id", "class", "class_cn",
                                                   "direction", "direction_cn", "speed_kmh", "x", "y"])
        writer_csv.writeheader()
        writer_csv.writerows(analyzer.events)

    with open(outdir / f"{stem}_frame_metrics.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer_csv = csv.DictWriter(f, fieldnames=list(frame_rows[0].keys()) if frame_rows else [])
        writer_csv.writeheader()
        writer_csv.writerows(frame_rows)

    summary = analyzer.summary()
    summary.update({
        "source": str(src_path),
        "model": analyzer.cfg["model"],
        "imgsz": analyzer.cfg["imgsz"],
        "conf": analyzer.cfg["conf"],
        "frames_processed": idx,
        "video_fps": round(fps, 2),
        "wall_time_s": round(elapsed, 2),
        "throughput_fps": round(idx / max(elapsed, 1e-6), 1),
        "events": analyzer.events,
    })
    with open(outdir / f"{stem}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    if traj_canvas is not None:
        cv2.imwrite(str(outdir / "frames" / f"{stem}_trajectory.png"), traj_canvas)

    print("\n===== 分析摘要 =====")
    print(f"处理帧数     : {idx}  (视频 {fps:.1f} FPS, 处理吞吐 {idx / max(elapsed, 1e-6):.1f} FPS)")
    print(f"总过车数     : {summary['total_pass']}  (下行 {summary['down_total']} / 上行 {summary['up_total']})")
    for cn, v in summary["by_class"].items():
        print(f"  - {cn:<6}: {v['total']:>3}  (下 {v['down']} / 上 {v['up']})")
    print(f"平均车速     : {summary['avg_speed_kmh']} km/h   最高 {summary['max_speed_kmh']} km/h")
    print(f"告警数量     : {len(summary['alarms'])}")
    print(f"结果目录     : {outdir}")


if __name__ == "__main__":
    main()
