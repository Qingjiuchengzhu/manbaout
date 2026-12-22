"""拥堵分级逻辑验证：用合成输入覆盖畅通/缓行/拥堵三个等级。

本段示例视频为自由流状态（占有率 < 3%），无法自然出现拥堵，
因此用构造的占有率/车速输入验证分级函数是否符合设计预期。

用法：python scripts/verify_congestion.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.pipeline import congestion_level, load_config  # noqa: E402

cfg = load_config(str(ROOT / "configs/default.yaml"))
cases = [
    (0.010, 105.0, "畅通", "自由流：稀疏车流 + 高速"),
    (0.030, 98.0, "畅通", "实测视频峰值状态"),
    (0.080, 70.0, "缓行", "接近饱和：占有率上升、车速下降"),
    (0.120, 45.0, "拥堵", "过饱和：高占有率 + 低速"),
    (0.200, 25.0, "拥堵", "严重拥堵"),
    (0.000, 0.0, "畅通", "无车"),
]
rows, ok = [], True
for density, speed, expect, note in cases:
    ci, level = congestion_level(density, speed, cfg)
    hit = level == expect
    ok &= hit
    rows.append({"density": density, "speed": speed, "ci": round(ci, 1),
                 "level": level, "expect": expect, "pass": hit, "note": note})
    print(f"占有率={density:<6} 车速={speed:<6} CI={ci:5.1f}  等级={level}  "
          f"期望={expect}  {'通过' if hit else '不符'}")

out = ROOT / "outputs" / "congestion_level_check.json"
out.write_text(json.dumps({"rows": rows, "all_pass": ok}, ensure_ascii=False, indent=2),
               encoding="utf-8")
print(f"\n全部通过: {ok}   结果 -> {out}")
