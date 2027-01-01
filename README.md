# Light Elec · 光电象棋四麦轮赛车

方案 B 的源码、离线测试与技术记录。项目围绕一辆使用 RDK X5、STM32F407、四个编码器电机和麦克纳姆轮的小车展开。桌面上可以从合成相机帧一直检查到推棋决策、C99 控制器和双车仿真。

当前基线为 [V7.0 期望得分与动态深度](05-方案B四麦轮赛车/04-算法参考/V7.0-期望得分与动态深度.md)。[版本记录](CHANGELOG.md) · [开发与回退](CONTRIBUTING.md) · [全部标签](https://github.com/Pluto-KCL/light-elec/tags)

## 在桌面跑第一局

以下命令适用于 Windows PowerShell。推荐 64 位 Python 3.13 和可在终端运行的 GCC。仅看单场可以使用 Python 底盘。开发依赖放进独立环境，避免影响 X5 系统相机环境。

```powershell
git clone https://github.com/Pluto-KCL/light-elec.git
Set-Location light-elec
python -m venv .venv
$py = (Resolve-Path .venv\Scripts\python.exe).Path
& $py -m pip install -r requirements-dev.txt
Set-Location '05-方案B四麦轮赛车/04-算法参考'
& $py -B arena70.py --matchup guard62 --drive python --open
& $py -B rdk_camera.py --demo
```

完整检查在仓库根目录执行 `python -B tools/check_build.py`，请先激活上述环境，或者直接用 `& $py -B tools/check_build.py`。完整检查需要 GCC。只跑控制器、视觉与决策示例可加 `--quick`。

| 想了解的内容 | 入口 |
|---|---|
| 接线、机械布局和控制信号 | [F407 接线](05-方案B四麦轮赛车/05-F407接线与上电.md) · [机械布局](05-方案B四麦轮赛车/03-机械布局/装配与打样说明.md) · [PCB 引脚表](05-方案B四麦轮赛车/07-PCB电源与驱动载板/02-F407引脚与网络.csv) |
| 视觉和位置纠偏 | [YOLO 与 OpenCV](05-方案B四麦轮赛车/04-算法参考/V3-YOLO与位置纠偏.md) · [模型接口](05-方案B四麦轮赛车/04-算法参考/models/README.md) |
| 接近路线、动态避障与推棋 | [V5 规划](05-方案B四麦轮赛车/04-算法参考/V5-安全距离与多步动态规划.md) · [联合推送](05-方案B四麦轮赛车/04-算法参考/V6.2-联合推送设计与复现.md) |
| 验证结果与局限 | [V7.0 策略对照](05-方案B四麦轮赛车/04-算法参考/V7.0-策略对照分析.md) · [验证记录](05-方案B四麦轮赛车/06-验证记录.md) |

## 公开版边界

- 只包含技术资料和可复现代码。采购预算、询价、比赛原件、完整设计包、加工文件、模型权重、字模、实车日志、预编译依赖及批量回放留在本机。旧文档里指向这些本机文件的相对链接，在源码克隆中不可用。可以从相应的 `arena*` 和 `mc*` 入口重新生成实验。
- 合成画面的演示在没有 `glyphs.npz` 时只用该样例中的四个裁片检查数据通路。同一张图取样和测试无法评价识别精度。真实相机需要另行准备标定、字模和权重。拥有本地材料时可用 `python -B recognize.py --build "本地规则摘录.pdf"` 生成完整字模，再运行 `selftest.py`。
- 所有比分和时延均来自桌面实验。示例不会连接电机，项目没有提供已验证的整车固件。
