# 交通流量智能分析系统（TrafficFlow Analytics）

> 计算机视觉课程大作业：在开源项目 [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) 基础上，
> 扩展出一套可落地的**双向车辆计数 + 交通流量分析**应用，而非仅运行原有示例。

---

## 1. 项目定位

原项目 Ultralytics 提供的是「检测 / 跟踪 / 分割」的通用推理能力，官方示例只做到
`results = model.track(frame)` 并在画面上画框。本项目在其之上补充了**交通业务闭环**：

| 模块 | 说明 | 相对原项目的扩展 |
| --- | --- | --- |
| 双向虚拟线圈计数 | 统计线 + 侧别状态机，按方向/车型分别计数，轨迹级去重 | 新增 |
| 车型分类统计 | car / truck / bus / motorcycle 四类聚合 | 新增 |
| 逆透视测速 | 车道宽度 + 虚线周期双约束标定，像素位移换算为真实车速 | 新增 |
| 拥堵指数分级 | 车道占有率 + 平均车速加权，输出畅通/缓行/拥堵三级 | 新增 |
| 超速 / 逆行告警 | 基于测速结果与车流方向判定，事件级留痕 | 新增 |
| Web 实时仪表盘 | MJPEG 实时流 + 指标看板 + 在线调参 + CSV 导出 | 新增 |
| 评估工具链 | 虚拟线圈真值、模型对比、阈值敏感性、GPU/CPU 效率 | 新增 |

## 2. 目录结构

```
traffic-vehicle-analytics/
├─ configs/default.yaml        # 全部几何、模型、业务阈值配置
├─ src/
│  ├─ core/
│  │  ├─ pipeline.py           # 核心引擎：检测→跟踪→计数→测速→拥堵→渲染
│  │  └─ annotator.py          # 中文标注渲染（PIL 位图缓存）
│  ├─ run_video.py             # 离线视频分析（标注视频 + CSV + JSON）
│  ├─ web_app.py               # Flask 实时仪表盘
│  ├─ evaluate.py              # 实验：模型/阈值/设备对比 + 计数准确率
│  └─ make_figures.py          # 报告图表生成
├─ scripts/
│  ├─ calibrate.py             # 透视标定求解（虚线周期反推纵向尺度）
│  ├─ preview_geometry.py      # 标定可视化核对
│  ├─ measure_dashes.py        # 虚线自动测量
│  ├─ virtual_loop_gt.py       # 像素级虚拟线圈（独立真值）
│  └─ make_720p.py             # 4K 源视频转 720p 预处理
├─ data/videos/                # 输入视频（vehicles.mp4 为 4K 原片）
├─ models/                     # YOLO11 权重
├─ outputs/                    # 标注视频、CSV、JSON、截图
└─ reports/                    # 实验报告与图表
```

## 3. 环境配置

```bash
# Python 3.10+，建议 CUDA 环境
pip install ultralytics flask opencv-python numpy pyyaml python-docx matplotlib
```

本项目实测环境：Windows 11 + Python 3.14 + PyTorch 2.14.1 (cu126) + ultralytics 8.4.253 + RTX 4050 Laptop。

权重放到 `models/`（脚本会按配置读取）：

```bash
# 例：下载 YOLO11s
curl -L -o models/yolo11s.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt
```

## 4. 快速开始

```bash
# 1) 离线分析整段视频：输出标注视频 / 事件 CSV / 逐帧指标 / 汇总 JSON
python src/run_video.py --source data/videos/vehicles_720p.mp4 --trajectory-map

# 2) 启动 Web 实时仪表盘，浏览器打开 http://127.0.0.1:5000
python src/web_app.py --source data/videos/vehicles_720p.mp4 --port 5000

# 3) 复现全部实验（模型对比 / 阈值敏感性 / 计数准确率 / 设备效率）
python scripts/virtual_loop_gt.py        # 先生成独立真值
python src/evaluate.py
python src/make_figures.py               # 生成报告图表
```

常用参数覆盖：

```bash
python src/run_video.py --model models/yolo11n.pt --imgsz 1280 --conf 0.25 --device 0
```

## 5. 关键实现说明

### 5.1 为什么要「双约束」标定

单目图像的地平面存在纵向尺度不可知问题：只用车宽/车道宽只能确定横向比例，
景深方向的绝对尺度必须引入一个已知长度的参考物。本项目用**高速虚线周期（6 m 线 + 12 m 间隔 = 18 m）**
作为纵向参考，与车道宽度（2 车道 × 3.5 m = 7 m）共同构成两个独立约束：

```bash
python scripts/calibrate.py --cycle 18.0
# => world_h = 140.1 m
# 校验：虚线段解算长度 5.94 m（标准 6 m），间隔 12.06 m（标准 12 m）
```

解算出的虚线段长度与道路标线规范吻合，反证了标定正确。标定结果通过
`scripts/preview_geometry.py` 叠加到画面上人工复核。

### 5.2 越线计数为什么用状态机而不是线段相交

最初用「前后两帧连线与统计线求交」判定，实测发现慢速车辆单帧位移可能仅 5～6 px，
低于最小位移阈值时会被漏计。改为**侧别状态机 + 滞回**：目标侧别只在越过
`hysteresis_px` 后才翻转，既解决慢速漏计，又避免车辆停在统计线附近抖动造成重复计数。

### 5.3 测速只在中近景生效

透视映射在远景会把 1 px 的框抖动放大成数米/秒。因此测速仅在统计线附近
（`speed_min_y` 以下）累计世界坐标轨迹，并用 0.6 s 时间窗 + EMA 平滑。

### 5.4 拥堵指数

```
CI = 100 × (0.65 × min(占有率/0.25, 1) + 0.35 × (1 − min(平均车速/100, 1)))
```

`CI < 35` 畅通，`35 ≤ CI < 65` 缓行，`CI ≥ 65` 拥堵。占有率由 ROI 内车辆框面积
与路面面积之比近似（非并集，存在轻微高估，已在报告中说明）。

## 6. 实验结果（vehicles.mp4，21.5 s / 538 帧）

| 指标 | 结果 |
| --- | --- |
| 计数结果 | 下行 7 辆 / 上行 2 辆，合计 9 辆 |
| 虚拟线圈真值 | 左幅 8 辆 / 右幅 2 辆，合计 10 辆 |
| 计数准确率 | 合计 90.0%（漏检 1 辆货车，成因见报告） |
| 平均车速 | ≈97 km/h，最高 ≈126 km/h（其中 1 辆超速触发告警） |
| 处理吞吐 | GPU 约 19～25 FPS（720p），纯推理约 45 FPS |

详细实验数据、图表与误差分析见 `reports/` 下的实验报告。

## 7. 数据来源

示例视频 `vehicles.mp4` 取自 Roboflow 公开示例素材（高速公路固定机位，4K）。
若用于论文或公开演示，请遵循原始素材的许可要求；本仓库仅作教学演示。

## 8. 已知局限

1. 远景小目标检测不稳定，会产生碎片化轨迹（`bus/truck` 误分类多发生在 100 m 外）；
2. 拥堵指数依赖单帧车辆框面积近似，密集遮挡场景会低估；
3 测速假设路面为平面，坡道或弯道会产生系统偏差；
4. 相机参数变化后必须重新标定（`scripts/calibrate.py`）。
