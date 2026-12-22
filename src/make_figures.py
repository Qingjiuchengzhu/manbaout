"""生成实验报告所需的全部图表（读取 outputs 下的实验结果）。"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
matplotlib.rcParams["figure.dpi"] = 160
matplotlib.rcParams["axes.edgecolor"] = "#c8d2de"
matplotlib.rcParams["axes.labelcolor"] = "#22303f"
matplotlib.rcParams["text.color"] = "#22303f"
matplotlib.rcParams["xtick.color"] = "#4a5a6a"
matplotlib.rcParams["ytick.color"] = "#4a5a6a"

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

C_CYAN, C_BLUE, C_GREEN, C_AMBER, C_RED = "#0ea5e9", "#3b82f6", "#10b981", "#f59e0b", "#ef4444"


def load_frame_metrics() -> list[dict]:
    p = OUT / "vehicles_720p_frame_metrics.csv"
    if not p.exists():
        return []
    with open(p, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def fig_timeseries(rows: list[dict]) -> None:
    if not rows:
        return
    t = np.array([float(r["time"]) for r in rows])
    total = np.array([float(r["total"]) for r in rows])
    speed = np.array([float(r["avg_speed"]) for r in rows])
    ci = np.array([float(r["ci"]) for r in rows])
    dens = np.array([float(r["density"]) for r in rows]) * 100

    fig, axes = plt.subplots(3, 1, figsize=(9, 7.6), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1.1, 1.1]})
    ax = axes[0]
    ax.plot(t, total, color=C_CYAN, lw=2)
    ax.fill_between(t, total, color=C_CYAN, alpha=0.12)
    ax.set_ylabel("累计过车数 / 辆")
    ax.set_title("视频流实时指标曲线（21.5 s，538 帧）", fontsize=12, loc="left")
    ax.grid(alpha=0.25, ls="--")

    ax = axes[1]
    ax.plot(t, speed, color=C_BLUE, lw=1.6, label="平均车速")
    ax.axhline(120, color=C_RED, ls="--", lw=1, label="超速阈值 120 km/h")
    ax.set_ylabel("平均车速 / (km/h)")
    ax.legend(loc="lower right", fontsize=8, framealpha=0.8)
    ax.set_ylim(0, 140)
    ax.grid(alpha=0.25, ls="--")

    ax = axes[2]
    ax.plot(t, ci, color=C_AMBER, lw=1.8, label="拥堵指数")
    ax.fill_between(t, 0, 35, color=C_GREEN, alpha=0.10)
    ax.fill_between(t, 35, 65, color=C_AMBER, alpha=0.10)
    ax.fill_between(t, 65, 100, color=C_RED, alpha=0.10)
    ax.axhline(35, color=C_GREEN, ls=":", lw=1)
    ax.axhline(65, color=C_RED, ls=":", lw=1)
    ax.set_ylabel("拥堵指数")
    ax.set_xlabel("时间 / s")
    ax.set_ylim(0, 100)
    ax.text(0.2, 17, "畅通", color=C_GREEN, fontsize=9)
    ax.text(0.2, 50, "缓行", color=C_AMBER, fontsize=9)
    ax.text(0.2, 82, "拥堵", color=C_RED, fontsize=9)
    ax.grid(alpha=0.25, ls="--")
    ax2 = ax.twinx()
    ax2.plot(t, dens, color="#94a3b8", lw=1, ls="-.", alpha=0.9)
    ax2.set_ylabel("车道占有率 / %", color="#64748b")
    ax2.tick_params(colors="#64748b")

    fig.tight_layout()
    fig.savefig(FIG / "fig1_timeseries.png", bbox_inches="tight")
    plt.close(fig)


def fig_speed_hist() -> None:
    p = OUT / "vehicles_720p_events.csv"
    if not p.exists():
        return
    with open(p, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    speeds = [float(r["speed_kmh"]) for r in rows if float(r["speed_kmh"]) > 0]
    if not speeds:
        return
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    bins = np.arange(60, 140, 5)
    ax.hist(speeds, bins=bins, color=C_BLUE, alpha=0.85, edgecolor="white")
    ax.axvline(np.mean(speeds), color=C_RED, ls="--", lw=1.4,
               label=f"均值 {np.mean(speeds):.1f} km/h")
    ax.set_xlabel("通过统计线时的车速 / (km/h)")
    ax.set_ylabel("车辆数")
    ax.set_title("越线车辆车速分布（IPM 标定测速）", fontsize=11, loc="left")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25, ls="--", axis="y")
    fig.tight_layout()
    fig.savefig(FIG / "fig2_speed_hist.png", bbox_inches="tight")
    plt.close(fig)


def fig_model_compare() -> None:
    p = OUT / "eval_model_compare.json"
    if not p.exists():
        return
    rows = json.loads(p.read_text(encoding="utf-8"))
    labels = [f"{r['model'].replace('yolo11', 'YOLO11')}\n{r['imgsz']}px" for r in rows]
    fps = [r["throughput_fps"] for r in rows]
    cnt = [r["total_pass"] for r in rows]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    bars = ax.bar(x - 0.2, fps, width=0.38, color=C_CYAN, label="处理吞吐 (FPS)")
    ax.set_ylabel("吞吐 / FPS")
    ax.set_xticks(x, labels, fontsize=8)
    for b, v in zip(bars, fps):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.0f}", ha="center", fontsize=8)
    ax2 = ax.twinx()
    bars2 = ax2.bar(x + 0.2, cnt, width=0.38, color=C_GREEN, alpha=0.9, label="检出过车数")
    ax2.set_ylabel("过车数 / 辆")
    ax2.set_ylim(0, max(cnt) * 1.5 + 1)
    for b, v in zip(bars2, cnt):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v}", ha="center", fontsize=8)
    ax.set_title("不同模型与推理分辨率的效率-计数对比", fontsize=11, loc="left")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left")
    ax.grid(alpha=0.2, ls="--", axis="y")
    fig.tight_layout()
    fig.savefig(FIG / "fig3_model_compare.png", bbox_inches="tight")
    plt.close(fig)


def fig_conf_sweep() -> None:
    p = OUT / "eval_conf_sweep.json"
    if not p.exists():
        return
    rows = json.loads(p.read_text(encoding="utf-8"))
    conf = [r["conf"] for r in rows]
    cnt = [r["total_pass"] for r in rows]
    trk = [r["tracks"] for r in rows]
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    ax.plot(conf, cnt, "o-", color=C_CYAN, lw=1.8, label="过车计数")
    ax.set_xlabel("检测置信度阈值 conf")
    ax.set_ylabel("过车数 / 辆", color=C_CYAN)
    ax.tick_params(axis="y", colors=C_CYAN)
    ax2 = ax.twinx()
    ax2.plot(conf, trk, "s--", color=C_AMBER, lw=1.4, label="轨迹总数")
    ax2.set_ylabel("轨迹数（碎片化程度）", color=C_AMBER)
    ax2.tick_params(axis="y", colors=C_AMBER)
    ax.set_title("置信度阈值敏感性", fontsize=11, loc="left")
    ax.grid(alpha=0.25, ls="--")
    fig.tight_layout()
    fig.savefig(FIG / "fig4_conf_sweep.png", bbox_inches="tight")
    plt.close(fig)


def fig_accuracy() -> None:
    p = OUT / "eval_accuracy.json"
    if not p.exists():
        return
    data = json.loads(p.read_text(encoding="utf-8"))
    rows = data["rows"]
    names = [r["方向"] for r in rows]
    gt = [r["人工/虚拟线圈真值"] for r in rows]
    pred = [r["系统计数"] for r in rows]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    b1 = ax.bar(x - 0.19, gt, width=0.36, color="#94a3b8", label="虚拟线圈真值")
    b2 = ax.bar(x + 0.19, pred, width=0.36, color=C_CYAN, label="系统计数")
    for bs in (b1, b2):
        for b in bs:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.15,
                    f"{int(b.get_height())}", ha="center", fontsize=9)
    ax.set_xticks(x, names)
    ax.set_ylabel("车辆数")
    ax.set_ylim(0, max(max(gt), max(pred)) * 1.35 + 0.5)
    ax.legend(fontsize=8)
    ax.set_title("虚拟线圈真值与系统计数对比", fontsize=11, loc="left")
    ax.grid(alpha=0.2, ls="--", axis="y")
    fig.tight_layout()
    fig.savefig(FIG / "fig5_accuracy.png", bbox_inches="tight")
    plt.close(fig)


def fig_architecture() -> None:
    fig, ax = plt.subplots(figsize=(9.2, 3.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis("off")
    blocks = [
        ("视频输入\n720p/25fps", 1.5, C_BLUE),
        ("YOLO11 检测\n(车辆 4 类)", 17.5, C_CYAN),
        ("ByteTrack\n多目标跟踪", 33.5, C_CYAN),
        ("虚拟线圈\n双向计数", 49.5, C_GREEN),
        ("IPM 标定\n车速估计", 65.5, C_GREEN),
        ("拥堵指数\n分级预警", 81.5, C_AMBER),
    ]
    for i, (txt, x, color) in enumerate(blocks):
        box = FancyBboxPatch((x, 15), 14, 12, boxstyle="round,pad=0.4,rounding_size=1.6",
                             linewidth=1.4, edgecolor=color, facecolor=color + "18")
        ax.add_patch(box)
        ax.text(x + 7, 21, txt, ha="center", va="center", fontsize=9.2, color="#1f2d3d")
        if i < len(blocks) - 1:
            ax.annotate("", xy=(x + 16.2, 21), xytext=(x + 14.4, 21),
                        arrowprops=dict(arrowstyle="-|>", color="#64748b", lw=1.3))
    ax.text(1.5, 34, "系统总体流程（在原 Ultralytics 推理接口之上扩展的四个业务模块）",
            fontsize=11, color="#22303f")
    ax.text(1.5, 8, "输出：标注视频 / 过车事件 CSV / 逐帧指标 CSV / 汇总 JSON / Web 实时仪表盘",
            fontsize=9, color="#5b6b7f")
    fig.tight_layout()
    fig.savefig(FIG / "fig0_architecture.png", bbox_inches="tight")
    plt.close(fig)


def fig_events() -> None:
    """把每次过车事件的车辆截图拼成证据图，便于人工复核计数是否正确。"""
    import cv2

    p = OUT / "vehicles_720p_events.csv"
    video = ROOT / "data" / "videos" / "vehicles_720p.mp4"
    if not p.exists() or not video.exists():
        return
    with open(p, encoding="utf-8-sig") as f:
        events = list(csv.DictReader(f))
    if not events:
        return
    cap = cv2.VideoCapture(str(video))
    crops = []
    for e in events:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(int(e["frame"]) - 2, 0))
        ok, frame = cap.read()
        if not ok:
            continue
        x, y = int(e["x"]), int(e["y"])
        hw, hh = 150, 95
        x0, x1 = max(x - hw, 0), min(x + hw, frame.shape[1])
        y0, y1 = max(y - 2 * hh, 0), min(y + 20, frame.shape[0])
        crop = frame[y0:y1, x0:x1].copy()
        crop = cv2.resize(crop, (300, 190), interpolation=cv2.INTER_CUBIC)
        cv2.rectangle(crop, (0, 0), (299, 189), (60, 200, 255), 2)
        cv2.putText(crop, f"#{e['track_id']} {e['class']} {e['speed_kmh']}km/h", (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(crop, f"frame {e['frame']} {e['direction']}", (8, 178),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        crops.append(crop)
    cap.release()
    if not crops:
        return
    cols = 3
    rows = (len(crops) + cols - 1) // cols
    canvas = np.full((rows * 190, cols * 300, 3), 20, np.uint8)
    for i, c in enumerate(crops):
        r, cc = divmod(i, cols)
        canvas[r * 190:(r + 1) * 190, cc * 300:(cc + 1) * 300] = c
    cv2.imwrite(str(FIG / "fig6_events.png"), canvas)


if __name__ == "__main__":
    fig_architecture()
    fig_timeseries(load_frame_metrics())
    fig_speed_hist()
    fig_model_compare()
    fig_conf_sweep()
    fig_accuracy()
    fig_events()
    print("figures ->", FIG)
    for p in sorted(FIG.glob("*.png")):
        print("  ", p.name, f"{p.stat().st_size/1024:.0f} KB")
