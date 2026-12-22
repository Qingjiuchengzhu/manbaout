"""交通流量分析核心引擎。

在 Ultralytics YOLO 检测/跟踪的基础上扩展了：
  1) 虚拟线圈双向越线计数（带轨迹年龄与位移滞回，抑制重复计数）
  2) 车型分类统计（小型车 / 摩托车 / 大型客车 / 货车）
  3) 逆透视变换(IPM)标定后的真实世界测速
  4) 基于车道占有率与平均车速的拥堵指数分级
  5) 超速 / 逆行告警
"""

from __future__ import annotations

import math
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

from . import annotator as ann

VEHICLE_CLASSES = {
    2: ("car", "小型车"),
    3: ("motorcycle", "摩托车"),
    5: ("bus", "大型客车"),
    7: ("truck", "货车"),
}

# 各类车辆的典型车长(米)，用于把检测框宽度换算成物理占用面积
VEHICLE_LENGTH_M = {"car": 4.6, "motorcycle": 2.0, "bus": 12.0, "truck": 12.0}


def load_config(path: str, overrides: dict | None = None) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if overrides:
        _deep_update(cfg, overrides)
    return cfg


def _deep_update(base: dict, extra: dict) -> None:
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v


class CameraModel:
    """路面单应矩阵：图像坐标 -> 俯视世界坐标(米)。

    横向尺度由车道宽度给定，纵向尺度由车道虚线周期标定，见 scripts/calibrate.py。
    """

    def __init__(self, cfg: dict, size: tuple[int, int]) -> None:
        w, h = size
        quad = np.float32([[p[0] * w, p[1] * h] for p in cfg["src_quad"]])
        self.world_w = float(cfg["lanes"] * cfg["lane_width_m"])
        self.world_h = float(cfg["world_h"])
        dst = np.float32([[0, 0], [self.world_w, 0],
                          [self.world_w, self.world_h], [0, self.world_h]])
        self.H = cv2.getPerspectiveTransform(quad, dst)
        self.quad = quad
        self.poly = cv2.convexHull(quad.astype(np.int32))

    def to_world(self, pt: tuple[float, float]) -> tuple[float, float]:
        p = cv2.perspectiveTransform(np.float32([[pt]]), self.H)[0][0]
        return float(p[0]), float(p[1])

    def inside(self, pt: tuple[float, float]) -> bool:
        return cv2.pointPolygonTest(self.poly, (float(pt[0]), float(pt[1])), False) >= 0


class FlowZone:
    """车流分区：用于判定车辆所属车流方向、检测逆行。"""

    def __init__(self, cfg: dict, size: tuple[int, int]) -> None:
        self.name = cfg["name"]
        self.flow = cfg.get("flow", "")
        w, h = size
        pts = np.array([[p[0] * w, p[1] * h] for p in cfg["polygon"]], np.int32)
        self.poly = pts

    def contains(self, pt: tuple[float, float]) -> bool:
        return cv2.pointPolygonTest(self.poly, (float(pt[0]), float(pt[1])), False) >= 0


def congestion_level(density: float, avg_speed: float, cfg: dict) -> tuple[float, str]:
    """拥堵指数与等级。density 为物理占用率(0~1)，avg_speed 单位 km/h。

    CI = 100 * ((1-w) * min(occupancy/cap, 1) + w * (1 - min(v/free, 1)))
    """
    d_cap = float(cfg["congestion"]["density_cap"])
    free = float(cfg["calibration"]["free_flow_kmh"])
    w_speed = float(cfg["congestion"]["free_cap"])
    d_n = min(density / max(d_cap, 1e-6), 1.0)
    v_n = min(avg_speed / free, 1.0) if avg_speed > 0 else 1.0
    ci = 100.0 * ((1 - w_speed) * d_n + w_speed * (1 - v_n))
    level = "畅通" if ci < 35 else ("缓行" if ci < 65 else "拥堵")
    return ci, level


@dataclass
class TrackInfo:
    tid: int
    cls_id: int
    name: str
    cn: str
    first_frame: int
    last_frame: int = 0
    updates: int = 0
    conf: float = 0.0
    box: tuple = (0, 0, 0, 0)
    anchor: tuple = (0.0, 0.0)
    first_anchor: tuple = (0.0, 0.0)
    speed_kmh: float = 0.0
    zone: str = ""
    side: int = 0                 # 相对统计线的侧别（+-1），用于滞回穿越判定
    world_hist: deque = field(default_factory=lambda: deque(maxlen=16))
    trail: deque = field(default_factory=lambda: deque(maxlen=36))
    counted: set = field(default_factory=set)
    flags: set = field(default_factory=set)

    def as_dict(self) -> dict:
        return {
            "tid": self.tid,
            "box": [float(v) for v in self.box],
            "name": self.name,
            "cn": self.cn,
            "conf": float(self.conf),
            "speed_kmh": float(self.speed_kmh),
            "anchor": [float(self.anchor[0]), float(self.anchor[1])],
            "trail": [(int(p[0]), int(p[1])) for p in self.trail],
            "wrong_way": "wrong_way" in self.flags,
            "zone": self.zone,
        }


class TrafficAnalyzer:
    def __init__(self, config_path: str = "configs/default.yaml", overrides: dict | None = None) -> None:
        self.cfg = load_config(config_path, overrides)
        self.size = (int(self.cfg["display"]["resize"][0]), int(self.cfg["display"]["resize"][1]))
        self.model = YOLO(self.cfg["model"])
        self.painter = ann.TextPainter()
        self.camera = CameraModel(self.cfg["calibration"], self.size)
        self.flow_zones = [FlowZone(z, self.size) for z in self.cfg["flow_zones"]]

        w, h = self.size
        roi_polys = [np.array([[p[0] * w, p[1] * h] for p in poly], np.int32)
                     for poly in self.cfg["roi"]["polygons"]]
        self.roi_poly = roi_polys
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, roi_polys, 255)
        self.roi_mask = mask
        self.roi_area = float(cv2.countNonZero(mask))
        # ROI 在世界坐标下的物理面积(平方米)：占用率按物理面积而非像素面积统计，
        # 否则近景车辆框会被透视放大，稀疏车流也会被误判为拥堵
        self.roi_world_area = 0.0
        for poly in roi_polys:
            pts = [self.camera.to_world((float(x), float(y))) for x, y in poly]
            self.roi_world_area += 0.5 * abs(sum(
                pts[i][0] * pts[(i + 1) % len(pts)][1] - pts[(i + 1) % len(pts)][0] * pts[i][1]
                for i in range(len(pts))))

        lp = self.cfg["line"]
        self.line_p1 = (int(lp["p1"][0] * w), int(lp["p1"][1] * h))
        self.line_p2 = (int(lp["p2"][0] * w), int(lp["p2"][1] * h))
        self.line_vec = np.array(self.line_p2, np.float32) - np.array(self.line_p1, np.float32)
        self.line_len = float(np.linalg.norm(self.line_vec)) + 1e-6

        self.reset_state()

    # ------------------------------------------------------------------ 状态
    def reset_state(self) -> None:
        self.tracks: dict[int, TrackInfo] = {}
        self.events: list[dict] = []
        self.alarms: list[dict] = []
        self.counts = {"down": defaultdict(int), "up": defaultdict(int)}
        self.frame_idx = 0
        self.ci_hist = deque(maxlen=int(self.cfg["congestion"]["level_smooth"]))
        self.speed_hist: deque = deque(maxlen=40)
        self.fps = 0.0
        self.infer_ms = 0.0
        self.last_metrics: dict = {}
        if getattr(self.model, "predictor", None) is not None:
            for tr in getattr(self.model.predictor, "trackers", []) or []:
                try:
                    tr.reset()
                except Exception:
                    pass

    # ------------------------------------------------------------------ 几何
    def signed_dist(self, pt: tuple[float, float]) -> float:
        """点到统计线的带符号距离（正侧 = 线段右侧）。"""
        v = np.array(pt, np.float32) - np.array(self.line_p1, np.float32)
        cross = self.line_vec[0] * v[1] - self.line_vec[1] * v[0]
        return float(cross / self.line_len)

    def flow_zone_of(self, pt: tuple[float, float]) -> FlowZone | None:
        for z in self.flow_zones:
            if z.contains(pt):
                return z
        return None

    # ------------------------------------------------------------------ 主流程
    def process(self, frame_bgr: np.ndarray, timestamp: float | None = None) -> tuple[np.ndarray, dict]:
        t_start = time.perf_counter()
        frame = cv2.resize(frame_bgr, self.size, interpolation=cv2.INTER_LINEAR)
        if timestamp is None:
            timestamp = self.frame_idx / float(self.cfg.get("fps_hint", 25))

        res = self.model.track(
            frame,
            persist=True,
            tracker=self.cfg["tracker"],
            conf=float(self.cfg["conf"]),
            iou=float(self.cfg["iou"]),
            imgsz=int(self.cfg["imgsz"]),
            classes=list(self.cfg["classes"]),
            device=self.cfg["device"],
            verbose=False,
        )[0]
        infer_ms = (time.perf_counter() - t_start) * 1000.0
        if self.infer_ms <= 0:
            self.infer_ms = infer_ms
        else:
            self.infer_ms = 0.8 * self.infer_ms + 0.2 * infer_ms
        self.fps = 1000.0 / max(self.infer_ms, 1e-3)

        boxes = res.boxes
        cur: list[TrackInfo] = []
        if boxes is not None and boxes.id is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            ids = boxes.id.int().cpu().numpy()
            clss = boxes.cls.int().cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            for (x1, y1, x2, y2), tid, cid, cf in zip(xyxy, ids, clss, confs):
                if int(cid) not in VEHICLE_CLASSES:
                    continue
                cur.append(self._update_track(int(tid), int(cid), float(cf),
                                             (x1, y1, x2, y2), float(timestamp)))

        metrics = self._aggregate(cur, timestamp)
        vis = self.render(frame, cur, metrics)
        self.frame_idx += 1
        self.last_metrics = metrics
        return vis, metrics

    # ------------------------------------------------------------------ 轨迹
    def _update_track(self, tid: int, cid: int, conf: float, box: tuple, t: float) -> TrackInfo:
        name, cn = VEHICLE_CLASSES[cid]
        info = self.tracks.get(tid)
        if info is None:
            info = TrackInfo(tid=tid, cls_id=cid, name=name, cn=cn, first_frame=self.frame_idx)
            self.tracks[tid] = info

        x1, y1, x2, y2 = box
        anchor = ((x1 + x2) / 2.0, y2)          # 车轮着地点：比质心更贴近路面
        if info.updates == 0:
            info.first_anchor = anchor
        prev_anchor = info.anchor if info.updates > 0 else None

        info.updates += 1
        info.last_frame = self.frame_idx
        info.conf = conf
        info.box = (x1, y1, x2, y2)
        info.anchor = anchor
        info.trail.append((int(anchor[0]), int(anchor[1])))

        # ---- 测速：IPM 映射只在中近景(标定区域附近)有效，远景区像素抖动会被放大
        zone = self.flow_zone_of(anchor)
        if zone is not None:
            info.zone = zone.name
            if anchor[1] > float(self.cfg["calibration"].get("speed_min_y", 0.55)) * self.size[1]:
                wx, wy = self.camera.to_world(anchor)
                info.world_hist.append((t, wx, wy))
                while len(info.world_hist) > 2 and t - info.world_hist[0][0] > 0.60:
                    info.world_hist.popleft()
                self._update_speed(info)
        else:
            info.speed_kmh = 0.0

        # ---- 逆行判定：与所在车道区域标称车流方向相反
        if self.cfg["alarm"]["wrong_way"] and zone is not None and zone.flow and prev_anchor:
            dy = anchor[1] - prev_anchor[1]
            if (zone.flow == "down" and dy < -1.5) or (zone.flow == "up" and dy > 1.5):
                if info.updates > 4 and "wrong_way" not in info.flags:
                    info.flags.add("wrong_way")
                    self.alarms.append({
                        "frame": self.frame_idx, "time": round(t, 2), "tid": tid,
                        "type": "逆行", "detail": f"#{tid} {cn} 逆向行驶",
                    })

        # ---- 越线计数：侧别状态机 + 滞回，避免目标停在线上抖动造成重复计数
        d = self.signed_dist(anchor)
        margin = float(self.cfg["line"]["hysteresis_px"])
        if info.side == 0:
            info.side = 1 if d > 0 else -1
        elif abs(d) > margin:
            new_side = 1 if d > 0 else -1
            if new_side != info.side and info.updates >= int(self.cfg["line"]["min_track_age"]):
                direction = "down" if new_side > 0 else "up"
                info.side = new_side
                if direction not in info.counted:
                    info.counted.add(direction)
                    self.counts[direction][name] += 1
                    self.events.append({
                        "frame": self.frame_idx,
                        "time": round(t, 3),
                        "track_id": tid,
                        "class": name,
                        "class_cn": cn,
                        "direction": direction,
                        "direction_cn": self.cfg["line"]["down_label"] if direction == "down"
                        else self.cfg["line"]["up_label"],
                        "speed_kmh": round(info.speed_kmh, 1),
                        "x": int(anchor[0]),
                        "y": int(anchor[1]),
                    })

        # ---- 超速告警（每个轨迹只报一次）
        limit = float(self.cfg["alarm"]["speed_limit_kmh"])
        if info.speed_kmh > limit and "speeding" not in info.flags:
            info.flags.add("speeding")
            self.alarms.append({
                "frame": self.frame_idx, "time": round(t, 2), "tid": tid,
                "type": "超速", "detail": f"#{tid} {cn} {info.speed_kmh:.0f} km/h",
            })
        return info

    def _update_speed(self, info: TrackInfo) -> None:
        hist = info.world_hist
        if len(hist) < 2:
            return
        t0, x0, y0 = hist[0]
        t1, x1, y1 = hist[-1]
        dt = t1 - t0
        if dt < 0.15:
            return
        dist = math.hypot(x1 - x0, y1 - y0)
        if dist < 0.4:
            return
        v = dist / dt * 3.6
        if v > 400:                     # 明显不合理，视为标定/匹配噪声
            return
        info.speed_kmh = v if info.speed_kmh <= 0 else 0.55 * info.speed_kmh + 0.45 * v

    # ------------------------------------------------------------------ 统计
    def _aggregate(self, cur: list[TrackInfo], t: float) -> dict:
        active = [tr for tr in self.tracks.values() if self.frame_idx - tr.last_frame <= 4]
        in_roi = [tr for tr in active if self.roi_mask[
            min(max(int(tr.anchor[1]), 0), self.size[1] - 1),
            min(max(int(tr.anchor[0]), 0), self.size[0] - 1)] > 0]

        area = 0.0
        for tr in in_roi:
            x1, y1, x2, y2 = tr.box
            # 底边两端点均位于路面上，映射后得到真实车宽，再按车型典型车长换算物理占用面积
            pl = self.camera.to_world((x1, y2))
            pr = self.camera.to_world((x2, y2))
            width_m = min(max(abs(pr[0] - pl[0]), 1.2), 3.2)
            area += width_m * VEHICLE_LENGTH_M.get(tr.name, 5.0)
        density = min(area / max(self.roi_world_area, 1.0), 1.0)

        speeds = [tr.speed_kmh for tr in in_roi if tr.speed_kmh > 5]
        if speeds:
            self.speed_hist.append(float(np.mean(speeds)))
        avg_speed = float(np.mean(self.speed_hist)) if self.speed_hist else 0.0
        ci_raw, _ = congestion_level(density, avg_speed, self.cfg)
        self.ci_hist.append(ci_raw)
        ci = float(np.mean(self.ci_hist))
        level = "畅通" if ci < 35 else ("缓行" if ci < 65 else "拥堵")

        total = sum(self.counts["down"].values()) + sum(self.counts["up"].values())
        recent_alarms = [a for a in self.alarms if self.frame_idx - a["frame"] <= 50]
        alarm_text = f"告警 {recent_alarms[-1]['type']}: {recent_alarms[-1]['detail']}" if recent_alarms else ""

        return {
            "frame": self.frame_idx,
            "time": round(t, 3),
            "fps": round(self.fps, 1),
            "infer_ms": round(self.infer_ms, 1),
            "total": total,
            "active": len(active),
            "in_roi": len(in_roi),
            "avg_speed": round(avg_speed, 1),
            "density": round(density, 4),
            "ci": round(ci, 1),
            "level": level,
            "counts": {
                "down": {**dict(self.counts["down"]), "total": sum(self.counts["down"].values())},
                "up": {**dict(self.counts["up"]), "total": sum(self.counts["up"].values())},
            },
            "alarms": len(self.alarms),
            "alarm_text": alarm_text,
            "tracks": [tr.as_dict() for tr in cur],
        }

    # ------------------------------------------------------------------ 参数热更新
    def update_params(self, conf: float | None = None, hysteresis: float | None = None,
                      line_y: float | None = None, speed_limit: float | None = None) -> None:
        """网页端在线调参：置信度、越线滞回、统计线高度、超速阈值。"""
        if conf is not None:
            self.cfg["conf"] = float(np.clip(conf, 0.05, 0.95))
        if hysteresis is not None:
            self.cfg["line"]["hysteresis_px"] = float(np.clip(hysteresis, 1.0, 30.0))
        if speed_limit is not None:
            self.cfg["alarm"]["speed_limit_kmh"] = float(speed_limit)
        if line_y is not None:
            w, h = self.size
            y = int(np.clip(line_y, 0.2, 0.95) * h)
            self.line_p1 = (self.line_p1[0], y)
            self.line_p2 = (self.line_p2[0], y)
            self.line_vec = np.array(self.line_p2, np.float32) - np.array(self.line_p1, np.float32)
            self.line_len = float(np.linalg.norm(self.line_vec)) + 1e-6
            for tr in self.tracks.values():
                tr.side = 0

    # ------------------------------------------------------------------ 渲染
    def render(self, frame: np.ndarray, cur: list[TrackInfo], m: dict) -> np.ndarray:
        vis = frame.copy()
        ann.draw_roi(vis, self.roi_poly)
        cv2.polylines(vis, [self.camera.poly], True, (170, 170, 90), 1, cv2.LINE_AA)
        for z in self.flow_zones:
            cv2.polylines(vis, [z.poly], True, (90, 140, 200), 1, cv2.LINE_AA)
        ann.draw_stat_line(vis, self.line_p1, self.line_p2, m["counts"], self.painter,
                           self.cfg["line"]["down_label"], self.cfg["line"]["up_label"])
        ann.draw_tracks(vis, [tr.as_dict() for tr in cur], self.painter,
                        float(self.cfg["alarm"]["speed_limit_kmh"]))
        ann.draw_hud(vis, m, self.painter)
        return vis

    # ------------------------------------------------------------------ 导出
    def summary(self) -> dict:
        down = dict(self.counts["down"])
        up = dict(self.counts["up"])
        speeds = [e["speed_kmh"] for e in self.events if e["speed_kmh"] > 0]
        by_class = defaultdict(lambda: {"down": 0, "up": 0, "total": 0})
        for cls_name in VEHICLE_CLASSES.values():
            cn = cls_name[1]
            by_class[cn]["down"] = down.get(cls_name[0], 0)
            by_class[cn]["up"] = up.get(cls_name[0], 0)
            by_class[cn]["total"] = by_class[cn]["down"] + by_class[cn]["up"]
        return {
            "frames": self.frame_idx,
            "total_pass": sum(down.values()) + sum(up.values()),
            "down_total": sum(down.values()),
            "up_total": sum(up.values()),
            "by_class": dict(by_class),
            "avg_speed_kmh": round(float(np.mean(speeds)), 1) if speeds else 0.0,
            "max_speed_kmh": round(float(np.max(speeds)), 1) if speeds else 0.0,
            "alarms": self.alarms,
            "avg_fps": round(self.fps, 1),
        }
