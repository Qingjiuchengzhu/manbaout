"""透视标定求解工具。

原理
----
单目图像的地平面存在「纵向尺度不可知」问题：只由车道宽度只能确定横向比例，
景深方向的绝对尺度必须借助一个已知长度的参考物。本工具用车行道虚线作为纵向参考：

    设标定区域映射到 W × h 的世界矩形（W 由车道宽度已知），
    把两段相邻虚线的端点映射到世界坐标，得到 ΔX、ΔY(单位量纲)，
    由 sqrt(ΔX² + (ΔY·h)²) = 虚线周期 解出 h。

同时输出「虚线段长度」作为独立校验：若标定正确，虚线段应接近 6 m 标准长度。

用法：
    python scripts/calibrate.py --cycle 18.0
    python scripts/calibrate.py --cycle 15.0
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

# 相邻虚线段在画面中的位置（由 scripts/measure_dashes.py 自动测量得到）
DASH_TOP_FAR = (0.2938, 0.7306)
DASH_END_FAR = (0.2828, 0.7764)
DASH_TOP_NEAR = (0.2547, 0.9014)


def homography(quad_norm, size, world_w, world_h):
    w, h = size
    src = np.float32([[p[0] * w, p[1] * h] for p in quad_norm])
    dst = np.float32([[0, 0], [world_w, 0], [world_w, world_h], [0, world_h]])
    return cv2.getPerspectiveTransform(src, dst)


def to_world(H, pt_norm, size):
    w, h = size
    p = np.float32([[[pt_norm[0] * w, pt_norm[1] * h]]])
    return cv2.perspectiveTransform(p, H)[0][0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--zone", type=int, default=0, help="第几个标定区域")
    ap.add_argument("--cycle", type=float, default=18.0, help="虚线周期(米)：线长+间隔")
    args = ap.parse_args()

    cfg = load_config(str(ROOT / args.config))
    size = tuple(cfg["display"]["resize"])
    zone = cfg["calibration"]["zones"][args.zone]
    quad = zone["src_quad"]
    world_w = float(zone["lanes"] * zone["lane_width_m"])

    # 单位单应（world_h=1）下的世界坐标
    H1 = homography(quad, size, world_w, 1.0)
    a = to_world(H1, DASH_TOP_FAR, size)
    b = to_world(H1, DASH_TOP_NEAR, size)
    dx = abs(float(b[0] - a[0]))
    dy_unit = abs(float(b[1] - a[1]))

    world_h = float(np.sqrt(max(args.cycle ** 2 - dx ** 2, 1e-6)) / dy_unit)

    H = homography(quad, size, world_w, world_h)
    a2 = to_world(H, DASH_TOP_FAR, size)
    end2 = to_world(H, DASH_END_FAR, size)
    b2 = to_world(H, DASH_TOP_NEAR, size)
    dash_len = float(np.linalg.norm(end2 - a2))
    gap_len = float(np.linalg.norm(b2 - end2))
    px_per_m = (quad[1][0] - quad[0][0]) * size[0] / world_w

    print(f"标定区域        : {zone['name']}  {zone['lanes']} 车道 × {zone['lane_width_m']}m = {world_w}m 宽")
    print(f"两虚线端点(单位): {a.round(4)} -> {b.round(4)}   ΔX={dx:.3f}m  ΔY={dy_unit:.4f}(×h)")
    print(f"假定虚线周期    : {args.cycle} m")
    print(f"=> world_h      : {world_h:.1f} m   ← 写入 zones[{args.zone}].world_h")
    print(f"校验 虚线段长度 : {dash_len:.2f} m   (标准 6 m)")
    print(f"校验 虚线间隔   : {gap_len:.2f} m   (标准 {args.cycle - 6:.0f} m)")
    print(f"校验 近端分辨率 : {1 / px_per_m:.3f} m/px")


if __name__ == "__main__":
    main()
