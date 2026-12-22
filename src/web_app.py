"""Web 可视化仪表盘：实时 MJPEG 推流 + 指标面板 + 在线调参 + 数据导出。

用法：
    python src/web_app.py --source data/videos/vehicles_720p.mp4 --port 5000
    浏览器打开 http://127.0.0.1:5000
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request, send_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.pipeline import TrafficAnalyzer  # noqa: E402


class StreamEngine:
    """在后台线程里持续处理视频，向 Web 层暴露最新画面与指标。"""

    def __init__(self, source: str, config: str, speed: float = 1.0, loop: bool = True) -> None:
        self.source = str(ROOT / source) if not Path(source).is_absolute() else source
        self.speed = speed
        self.loop = loop
        self.analyzer = TrafficAnalyzer(str(ROOT / config))
        self.lock = threading.Lock()
        self.jpeg: bytes | None = None
        self.metrics: dict = {}
        self.alert_log: deque = deque(maxlen=60)
        self.running = True
        self.total_frames = 0
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        cap = cv2.VideoCapture(self.source)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        frame_delay = 1.0 / max(fps * self.speed, 1e-3)
        idx = 0
        while self.running:
            ok, frame = cap.read()
            if not ok:
                if not self.loop:
                    break
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                idx = 0
                continue
            t_begin = time.perf_counter()
            vis, m = self.analyzer.process(frame, idx / fps)
            ok, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            if ok:
                with self.lock:
                    self.jpeg = buf.tobytes()
                    self.metrics = {k: v for k, v in m.items() if k != "tracks"}
                    self.metrics["tracks"] = m["tracks"]
                    self.metrics["alarms_log"] = self.analyzer.alarms[-8:][::-1]
                    self.total_frames += 1
            idx += 1
            elapsed = time.perf_counter() - t_begin
            if frame_delay > elapsed:
                time.sleep(frame_delay - elapsed)
        cap.release()

    def snapshot(self) -> dict:
        with self.lock:
            m = dict(self.metrics)
        m["summary"] = self.analyzer.summary()
        m["events_preview"] = self.analyzer.events[-8:][::-1]
        m["params"] = {
            "conf": self.analyzer.cfg["conf"],
            "hysteresis_px": self.analyzer.cfg["line"]["hysteresis_px"],
            "line_y": round(self.analyzer.line_p1[1] / self.analyzer.size[1], 3),
            "speed_limit": self.analyzer.cfg["alarm"]["speed_limit_kmh"],
        }
        return m

    def frames(self):
        while True:
            with self.lock:
                buf = self.jpeg
            if buf is None:
                time.sleep(0.05)
                continue
            yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                   + str(len(buf)).encode() + b"\r\n\r\n" + buf + b"\r\n")
            time.sleep(0.03)

    def stop(self) -> None:
        self.running = False


def create_app(engine: StreamEngine) -> Flask:
    app = Flask(__name__, template_folder=str(ROOT / "templates"), static_folder=str(ROOT / "static"))

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/stream")
    def stream():
        return Response(engine.frames(), mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.route("/api/state")
    def state():
        return jsonify(engine.snapshot())

    @app.route("/api/config", methods=["POST"])
    def config():
        data = request.get_json(force=True) or {}
        engine.analyzer.update_params(
            conf=data.get("conf"),
            hysteresis=data.get("hysteresis_px"),
            line_y=data.get("line_y"),
            speed_limit=data.get("speed_limit"),
        )
        return jsonify({"ok": True, "params": engine.snapshot()["params"]})

    @app.route("/api/events.csv")
    def events_csv():
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=["frame", "time", "track_id", "class", "class_cn",
                                                 "direction", "direction_cn", "speed_kmh", "x", "y"])
        writer.writeheader()
        writer.writerows(engine.analyzer.events)
        data = ("\ufeff" + buf.getvalue()).encode("utf-8")
        return send_file(io.BytesIO(data), mimetype="text/csv",
                         as_attachment=True, download_name="crossing_events.csv")

    @app.route("/api/summary")
    def summary():
        return jsonify(engine.analyzer.summary())

    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="data/videos/vehicles_720p.mp4")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--speed", type=float, default=1.0, help="播放倍速")
    ap.add_argument("--no-loop", action="store_true")
    args = ap.parse_args()

    engine = StreamEngine(args.source, args.config, args.speed, not args.no_loop)
    app = create_app(engine)
    print(f"仪表盘已启动: http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, threaded=True, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()
