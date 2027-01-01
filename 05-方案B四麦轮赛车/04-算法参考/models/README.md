# 模型放置与类别顺序

本目录只提供接口说明。没有模型时默认运行 OpenCV，无需下载通用权重。

- X5 模型命名为 `chess.bin`，默认顺序是红棋、白棋、对手车。只有红白两类时必须明确传 `--classes red_piece white_piece`。
- 桌面模型命名为 `chess.onnx`。优先读取 ONNX 元数据的类别名。无类别元数据时必须传 `--classes`。类别名与下表不同时，按原模型 ID 顺序给出对应的本项目名称。
- 也可在 [取图程序](../rdk_camera.py) 中使用 `--model 路径`。加载失败检查 `vision.reason`。保留原始 BGR 输入和训练时的类别顺序，不能随意交换红白。

| 模型输出 | 可接受的类别名 |
|---|---|
| 两阵营 | `red_piece white_piece` |
| 逐棋面 | `red_帅 red_车 red_马 red_炮 red_相 red_仕 red_兵 white_将 white_车 white_马 white_炮 white_象 white_士 white_卒` |
| 可选额外类 | `opponent`，适用于上述两种模型 |

每种命名集合可按模型实际顺序排列。两种棋面粒度不能混合使用。赛题同名的“车”“马”“炮”需要带阵营前缀。每种模型的输入、输出形状和查错说明见 [V3 接入说明](../V3-YOLO与位置纠偏.md)。
