# 方案 B V3.1 · YOLO、OpenCV 与位置纠偏

这次只改视觉和控制链路。沿用 RDK X5、锁定的 IMX219 云台、STM32F407VET6、编码器与陀螺仪。V2 的串口格式、机械尺寸、轮速 PI 和位置环增益保持不变。

**当前没有实车权重。** 放入兼容的棋子模型后优先走 YOLO。未放模型时，实拍流程自动走 OpenCV，日志给出 `no_model`。代码和交付包不含训练脚本、模型或上车授权。离线示例中的模拟检测框只在明确运行示例时使用。

## 1　无需硬件即可检查

在本目录执行，Python 3.10 以上，安装 NumPy、OpenCV。若使用 ONNX，再在桌面 Python 环境安装 `onnxruntime`。X5 保留板卡系统的相机和推理依赖。

```powershell
python -B rdk_camera.py --demo --pose 1020 485 0.030
python -B rdk_camera.py --demo --cv-only
python -B feedback_demo.py
python -B -m unittest -v test_feedback
```

| 观察项 | 预期 |
|---|---|
| `vision.backend` | 首条命令显示 `mock-boxes`。第二条显示 `opencv` |
| 漏检 | [模拟器](demo_fixture.py) 只给出三个带偏差的框。OpenCV 补回一枚，`cv_added=1`，最终得到帅、卒、马、兵 |
| `pose_preview` | 识别到东、北两面固定墙。单图残差约为 −21 mm、+14 mm、−30 mrad，`applied=false` |
| [闭环回放](feedback_demo.py) | 连续 3 帧同一组墙且残差稳定，第 3 包模式为 0x82。下一心跳回复 0x02，年龄从 30 增到 50 ms |
| 失效保护 | 无位置回传、过期、时钟断裂或未授权均无法继续发有效运动目标。没有可信墙时只跳过全局校正，仍可依靠新鲜的里程计在外部安全许可下行驶 |

示例图和相机参数保存在 `fixtures/`。两平面被特意设为相同，便于人工复核像素位置。真实相机要分两次测量。命令行拒绝把这份合成标定用在实时相机上。离线程序只打印报文，不访问电机。

## 2　接入真实模型

[rdk_camera.py](rdk_camera.py) 保留 `Pipeline(calib, team, max_labels).infer(img)` 的返回格式。检测结果附加 `source`、`refined`、`confidence`、`label_source`。运行时查看 `pipe.vision.status`，对手车接地点在 `pipe.vision.robots`。单独用 [vision.py](vision.py) 仍可调试传统检测。

自动查找顺序为 `models/chess.bin`、`models/chess.onnx`、OpenCV。使用 `--model` 时只尝试指定的模型，失败就降级并报告原因。每次更换模型后重新启动。连续推理报错 3 次就先跑 10 帧 OpenCV 再自动尝试 YOLO。`consecutive_errors` 和 `retry_after_frames` 分别显示连续故障数和剩余等待帧。空场或低置信度不触发故障等待。输入为未去畸变的 BGR 图，模型框应标在棋子顶面，避免把侧壁和阴影算入中心。

```sh
# 电脑实拍回放，两类模型。若 ONNX 自带匹配的类别名可省去 --classes
python -B rdk_camera.py --calib car.json --image test.png --model models/chess.onnx --classes red_piece white_piece
# X5 三类模型，按真实输入边长、类别顺序和相机分辨率修改
python3 -B rdk_camera.py --calib car.json --model models/chess.bin --classes red_piece white_piece opponent --size 640 --wh 1632 1232 --count 100
```

- [ONNX 路径](yolo_detector.py) 接受 YOLOv8 Detect，方形 RGB、NCHW、float32、除以 255，batch 为 1。输出为 `[1,4+C,N]` 或转置，框为输入像素下的中心、宽、高，类别值为概率，步长 8、16、32。使用已解码且未做 NMS 的输出。带 objectness、内置 NMS、分割和任意 COCO 权重均不适用。[Ultralytics ONNX 导出说明](https://docs.ultralytics.com/integrations/onnx/)
- X5 路径使用单输入紧密排列 NV12，读取六路分类和回归输出。每个尺度需要 C 个原始分类 logits 和 64 个 DFL 回归通道，支持 NCHW 与 NHWC，整数输出需要正确的量化参数。新接口使用 `hbm_runtime`，未安装该模块时尝试 `hobot_dnn.pyeasy_dnn`。不同工具链可能改变输出节点，须用同一帧比对实际输出。[官方推理接口对照](https://developer.d-robotics.cc/model_zoo_doc/en/infer_api_ref) 和 [X5 BPU API](https://developer.d-robotics.cc/rdk_x_doc/Basic_Application/multi_media_sp_dev_api/RDK_X5/pydev_multimedia_api_x5/ai-python-api)
- 两类或三类用 `red_piece white_piece`，可加 `opponent`。近场字种通过原有 `glyphs.npz` 判断。若模型能直接判断 14 种棋面，使用 [类别表](models/README.md) 中的名称和模型真实顺序，可另加对手车。模型输出有效字种时优先采用，颜色冲突时清空分数。
- 默认置信度 0.55，NMS 的 IoU 门限 0.45。先取消缩放和补边，再做镜头去畸变、顶面或地面投影。模型出错、低分、无有效框、数量下降时全图检测。正常帧只在候选附近找圆，默认每 3 帧全图查漏，连续补检直至模型重新覆盖。需要每帧全扫时设 `--scan-every 1`。
- [融合逻辑](perception.py) 在 30 mm 内一对一配对。圆心能精修时 `refined=true`。红白冲突或落入对手车框时标记 `unknown`，保留占位。只有模型粗框的目标可以进入地图，不能单凭粗框前进接触。对手车框底部中心给出地面接点估算，车体中心和安全半径另需标定。`opponent_supported=false` 或空检测均不能证明通道畅通。

## 3　全局定位与最后一段对齐

**全局位置环**　F407 按编码器与陀螺仪积分。X5 在 `points0` 地面图上取固定围挡与地板的交界，通过已知墙编号、几何距离、方向、相机有效区域和两侧颜色确认。长直印刷线、棋子和车辆不能作为全局锚点。E/W 对应 X=±1500 mm，N/S 对应 Y=±1000 mm。要先给出有依据的起点及朝向，不能靠矩形猜出车在哪一边。

1. 参考 [原有双平面标定](运行与接入.md) 生成实际的 `car.json`。锁定云台、分辨率和曝光策略。用一张场地空图，记录地面和已知墙面的像素坐标。每个点取 15×15 像素，避免边缝、字、阴影与车体。
2. 以下命令演示两面墙的取样，坐标只对随附测试图有效。实拍时替换文件名、墙号和坐标。一次可提供多个 `--wall`，输出仅启用本次指定的墙。已有同名文件将拒绝覆盖。
3. 对实拍留出图运行 `--image` 和 `--pose`，给的是**曝光时**世界位姿，角度为 rad。核对正负号与量级后再用于闭环。采样时要验证墙面与地面在不同光线下仍有稳定对比，颜色接近时保持关闭。

```sh
python -B wall_profile.py --calib fixtures/sample_calib.json --image fixtures/sample_frame.png --floor 600 710 --wall E 500 420 --wall N 40 700 --tolerance 28 --out demo_wall.json
python -B rdk_camera.py --calib demo_wall.json --image fixtures/sample_frame.png --pose 1020 485 0.030 --cv-only
```

每条线沿法向两侧各检查 16 和 36 mm 两个位置。16 个横截面至少 13 个符合颜色条件。误差按“观测推算的本车位姿减里程计位姿”计算。单墙只修正法向和航向，双墙可同时修正两个平移分量。三帧需为同一组墙，间隔不超过 90 ms，平移残差不超过 90 mm、航向不超过 0.10 rad，相邻波动不超过 14 mm 和 0.020 rad。中位数残差同时小于 2 mm 和 0.003 rad 时跳过。均为初始门限，后续应按留出数据整定。

[feedback.py](feedback.py) 用曝光前后 60 ms 以内的位姿样本插值，航向跨 ±π 走短弧。将曝光后已走过的位移按残余航向差旋转，平移只保留可观测方向。角度到封包时才乘 1000。X5 每个修正只置位一次。F407 在 [motion.c](motion.c) 的 `receive` 中按原来的 0.30 比例更新位姿，目标点保持不动。回传按序号分两种情况处理。

- **收到修正包的准确序号**　X5 把修正前的位姿样本和跟踪点统一换算到新坐标系，再插值。只改变主机历史记录，F407 只执行原来那次修正。旧点绕发包前最近的回传位置转动，平移与角度均乘 0.30。这个转动中心是对实际收包位置的近似，传输延迟过大时要重新测量。若改变 [motion.h](motion.h) 的 `POSE_GAIN`，必须同步改 [protocol.py](protocol.py)。
- **回传序号跳过修正包**　无法确认这一包是否执行。清掉不确定的位姿和目标锁定，等待新回传与新帧，不猜测修正量。
- 收到正确回传后，曝光早于回传、处理完成晚于回传的新图只更新跟踪与实际图龄，不参与第二次纠偏，也不允许立即贴近目标。重复时间戳不续期。位置环原有平移死区为 12 mm，航向死区为 0.025 rad，这两项没有经过实车整定。

**局部对齐**　由任务层选择已确认的己方 `uid`。近场使用 `points17` 上精修的圆心，把曝光后的车身运动扣掉，再调用 `planner.align`。只有纵向 150–340 mm、横偏小于 10 mm、航向误差小于 0.07 rad 时才允许前进，对准的目标中心距车体原点 168.5 mm。丢锁、颜色冲突、多子歧义或未精修时只给零速度。零速度会按原控制斜坡减速，紧急停止用模式 0 和硬件禁能。该阶段不会把可能移动的棋子用于世界坐标校正。

## 4　接入已有的 RDK 主程序

完整可执行回放见 [feedback_demo.py](feedback_demo.py)。它用模拟时钟和回传。以下为三个调用位置，串口、调度、硬件授权、场景检查和目标选择由实车应用提供。在控制线程中串行调用 `feed`、`accept` 和 `packet`。

```python
import json
from pathlib import Path
from rdk_camera import Pipeline
from vehicle_link import VehicleLink
from vision_worker import VisionWorker

cfg = json.loads(Path("car_wall.json").read_text(encoding="utf-8-sig"))
pipe = Pipeline(cfg, team="red", classes=("red_piece", "white_piece", "opponent"))
profile = cfg.get("wall_profile")
link = VehicleLink("red", profile, tx_ms=measured_tx_budget_ms)

# 初始化一次。只让这一个视觉线程使用 pipe
worker = VisionWorker(pipe, walls=bool(profile))

# 相机回调，每帧二选一
worker.submit(bgr, exposure_ms)
# worker.submit_read(read_ns, bgr, camera_delay_ms=measured_camera_delay_ms)

# 控制线程，收到一段上行数据时
link.feed(uart_bytes, newest_report_sample_ms)
# 每个控制周期取一次最新结果。重复帧或位姿尚不完整时 accept 会返回 False
result = worker.latest()
if result is not None:
    accepted = link.accept(result, now_ms)

# 同一控制线程约每 20 ms 调用，现有 UART 发送端再写出这 21 字节
raw = link.packet(send_time_ms, target_mm_mm_mrad, permitted=safety_ok,
                  approach_uid=locked_uid_or_none)
```

- [VisionWorker](vision_worker.py) 为每帧复制相机缓存，只保留一个待处理帧。查看 `result.state["dropped"]` 和 `result.state["processing_ms"]` 可以判断是否积压。后者只计算程序处理时间。上电预热时可调用 `worker.wait_ready()`，控制周期中只调用非阻塞的 `worker.latest()`。出现工作线程异常时，应用应立即禁能并停车。退出时在 `finally` 里调用 `worker.close()`。实车授权前要确认已拿到新图和时间匹配的回传。
- `exposure_ms`、`newest_report_sample_ms`、`now_ms` 和 `send_time_ms` 共用 X5 单调毫秒。优先使用已同步的曝光时间戳。只能获得 `read_ns` 时先实测相机管线延迟与抖动，再用 `read_ns / 1e6 - 实测延迟毫秒`。无法可靠同步时停用运动中的视觉纠偏。回传使用最新完整包的 MCU 采样时刻换算到 X5 时轴，不能混用 MCU 开机时间与主机时间。
- 初次就绪后才按本地流程授权。保证首帧在 F407 的 120 ms 看门狗内到达。不要将图像推理放进定时发送函数。回传超过 55 ms 未更新，或图像年龄加发送裕量超过 110 ms，封包切换到锁存停车。一次校正后需收到回传再积累观测，重复心跳不能重置图像年龄。未授权、失联或超过时限后须按本地流程重新授权并重新创建 `VehicleLink`。
- `link.objects` 是同场跟踪目标，`link.opponents_world` 是估算的对手接地点。只在任务层已确认可行、场景可见、车身与推板扫掠安全、硬件联锁满足时传入布尔值 `permitted=True`。示例不会替你判断安全。进场用 `approach_uid=None`，近场用当前选中且持续确认的己方 ID。控制模式和本次校正原因见 `link.loop.last`。
- [V2 线协议与 F407 接入](运行与接入.md) 继续有效。用同一个发送方维护序号，禁止另一个心跳线程重复封装带修正的旧帧。当前交付不包含串口设备名、板级 DMA、真实时钟标定、场地颜色或自动发车配置。

## 5　上车前先测时间预算

在独立进程运行 [C 内核对照测试](test_bridge.py)。每 20 ms 交换一次真实协议报文，相机按 25 fps 模拟。设置 20、60 和 80 ms 三种延迟，脚本分别比较开、关位置修正。运行命令见 [运行与接入](运行与接入.md)。

每次发包的图龄取“当前主机时刻 − 该图曝光时刻 + 下行裕量”，向上取整。以 5 ms 下行裕量为例，在上面的固定时间安排中，三组最大图龄为 45、85、105 ms。80 ms 延迟只剩 5 ms 余量，不宜据此断定真机一定可靠。若每 60 ms 才出图且处理延迟达 80 ms，第 120 ms 的图龄为 125 ms，会触发保护。实车应统计曝光到发包的分布、最坏图龄、连续丢帧和制动距离。
