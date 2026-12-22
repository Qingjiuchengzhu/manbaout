"""实验评估脚本：模型对比、阈值敏感性、计数准确率、运行效率。

用法：
    python src/evaluate.py --source data/videos/vehicles_720p.mp4
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.pipeline import TrafficAnalyzer  # noqa: E402


def run_config(video: str, overrides: dict, max_frames: int = 0) -> dict:
    analyzer = TrafficAnalyzer(str(ROOT / "configs/default.yaml"), overrides)
    cap = cv2.VideoCapture(str(ROOT / video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    idx, t0 = 0, time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok or (max_frames and idx >= max_frames):
            break
        analyzer.process(frame, idx / fps)
        idx += 1
    cap.release()
    wall = time.perf_counter() - t0
    s = analyzer.summary()
    return {
        "model": Path(analyzer.cfg["model"]).stem,
        "imgsz": analyzer.cfg["imgsz"],
        "conf": analyzer.cfg["conf"],
        "frames": idx,
        "total_pass": s["total_pass"],
        "down": s["down_total"],
        "up": s["up_total"],
        "truck": s["by_class"].get("货车", {}).get("total", 0),
        "bus": s["by_class"].get("大型客车", {}).get("total", 0),
        "car": s["by_class"].get("小型车", {}).get("total", 0),
        "avg_speed": s["avg_speed_kmh"],
        "tracks": len(analyzer.tracks),
        "wall_s": round(wall, 2),
        "throughput_fps": round(idx / max(wall, 1e-6), 1),
        "infer_fps": round(analyzer.fps, 1),
        "events": analyzer.events,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="data/videos/vehicles_720p.mp4")
    ap.add_argument("--outdir", default="outputs")
    args = ap.parse_args()

    outdir = ROOT / args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    # ---------- 1. 模型对比 ----------
    model_rows = []
    for m in ["yolo11n", "yolo11s", "yolo11m"]:
        for size in [960, 1280]:
            try:
                r = run_config(args.source, {"model": f"models/{m}.pt", "imgsz": size})
            except Exception as e:  # 模型缺失等
                print(f"[skip] {m}@{size}: {e}")
                continue
            model_rows.append(r)
            print(f"[模型] {m:<8} imgsz={size:<5} 过车={r['total_pass']:<3} "
                  f"轨迹={r['tracks']:<3} 吞吐={r['throughput_fps']:<5} FPS")

    with open(outdir / "eval_model_compare.json", "w", encoding="utf-8") as f:
        json.dump(model_rows, f, ensure_ascii=False, indent=2)
    with open(outdir / "eval_model_compare.csv", "w", newline="", encoding="utf-8-sig") as f:
        keys = [k for k in model_rows[0] if k != "events"]
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(model_rows)

    # ---------- 2. 置信度阈值敏感性 ----------
    conf_rows = []
    for conf in [0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60]:
        r = run_config(args.source, {"conf": conf})
        conf_rows.append(r)
        print(f"[阈值] conf={conf:<5} 过车={r['total_pass']:<3} 轨迹={r['tracks']:<3} "
              f"货车={r['truck']} 吞吐={r['throughput_fps']} FPS")
    with open(outdir / "eval_conf_sweep.json", "w", encoding="utf-8") as f:
        json.dump(conf_rows, f, ensure_ascii=False, indent=2)

    # ---------- 3. 计数准确率（与虚拟线圈真值比较） ----------
    gt_path = outdir / "gt_virtual_loop.json"
    if gt_path.exists():
        gt = json.loads(gt_path.read_text(encoding="utf-8"))
        best = max(model_rows, key=lambda r: r["total_pass"]) if model_rows else None
        base = run_config(args.source, {})
        rows = []
        for name, pred, truth in [
            ("下行(左幅)", base["down"], gt["left_count"]),
            ("上行(右幅)", base["up"], gt["right_count"]),
            ("合计", base["total_pass"], gt["total"]),
        ]:
            err = pred - truth
            rows.append({
                "方向": name, "人工/虚拟线圈真值": truth, "系统计数": pred,
                "绝对误差": err, "准确率(%)": round((1 - abs(err) / max(truth, 1)) * 100, 1),
            })
        with open(outdir / "eval_accuracy.json", "w", encoding="utf-8") as f:
            json.dump({"gt": gt, "rows": rows, "events": base["events"]}, f,
                      ensure_ascii=False, indent=2)
        print("\n[计数准确率]")
        for r in rows:
            print(f"  {r['方向']:<8} 真值={r['人工/虚拟线圈真值']:<3} 系统={r['系统计数']:<3} "
                  f"误差={r['绝对误差']:<3} 准确率={r['准确率(%)']}%")

    # ---------- 4. CPU / GPU 效率对比 ----------
    perf = []
    for dev in ["0", "cpu"]:
        r = run_config(args.source, {"device": dev}, max_frames=150)
        perf.append({"device": "GPU(RTX4050)" if dev == "0" else "CPU", **r})
        print(f"[设备] {perf[-1]['device']:<12} 前150帧吞吐={r['throughput_fps']} FPS  "
              f"纯推理={r['infer_fps']} FPS")
    with open(outdir / "eval_device.json", "w", encoding="utf-8") as f:
        json.dump(perf, f, ensure_ascii=False, indent=2)

    print("\n评估完成，结果写入", outdir)


if __name__ == "__main__":
    main()
