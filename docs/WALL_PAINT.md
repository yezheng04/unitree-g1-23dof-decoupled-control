# 连续下蹲刷墙 Demo

使用 **IsaacLab 22000 checkpoint** 在 MuJoCo 中涂刷 **60×48 cm** 区域（距地面 0.70–1.18 m）。机器人从面向墙面的左上方开始，沿每列连续向下刷，同时逐渐下蹲；刷到底后脱离墙面、收臂、站起换列。整列中途不再起身或换区，没有重新训练模型。

[![连续下蹲刷墙](media/wall_paint.png)](https://github.com/yezheng04/unitree-g1-23dof-decoupled-control/releases/tag/v0.2.0-wall-paint)

[完整视频](https://github.com/yezheng04/unitree-g1-23dof-decoupled-control/releases/download/v0.2.0-wall-paint/wall_paint_1.mp4) · [完整视频（含俯视地图）](https://github.com/yezheng04/unitree-g1-23dof-decoupled-control/releases/download/v0.2.0-wall-paint/wall_paint_2.mp4)。也可通过 `python scripts/setup/download_assets.py --videos` 下载到 `artifacts/videos/`。

## 运行

完成[项目安装](INSTALL.md)后，从仓库根目录执行：

```bash
conda activate g1-23dof
python -m pip install -r requirements-demo.txt
python -m deploy.export_policy --checkpoint artifacts/checkpoints/model_22000.pt
MUJOCO_GL=egl python -m deploy.wall_paint --record --output outputs/wall_paint/continuous_demo
```

输出 `wall_paint_1.mp4`、带俯视地图的 `wall_paint_2.mp4`，以及 `preview.png`、`result.json` 和 `trace.npz`。视频默认 1280×720、25 fps、2 倍速；`--viewer` 可实时观看，省略 `--record` 则只运行物理仿真。

## 滚筒与控制

- **滚筒**：胶囊形，总宽 **20 cm**、直径 **4 cm**，其中中间直段长 16 cm。仿真滚筒质量 0.18 kg，刷柄 0.04 kg。几何、接触、惯量和覆盖统计均使用新尺寸。
- **涂刷路径**：默认六列，列间保留重叠。面向墙面时从左向右（世界坐标 Y 从大到小），每列从上到下。规划同时选择墙距与横向站位，并检查下降过程中的手臂可达性、滚筒方向及关节余量。
- **连续升降**：向下的刷头轨迹与 0.78→0.50 m 骨盆高度指令同步推进。原策略负责腿部和腰部，手臂 IK 持续根据机身实际姿态更新。
- **力与位置同时控制**：墙面法向维持约 3 N 接触力，墙面内跟踪刷头位置与下降速度，并调平滚筒。接触力不足、跟踪误差过大或滚筒歪斜时暂停下降；持续无法恢复则中止。
- **真实覆盖**：约 2 mm 网格，要求刷头/墙面接触力超过 0.3 N，且该网格位于滚筒与墙面平面的几何交叠内。不会因为滚筒一端接触，就把整段宽度算作已涂刷。

接触力超过 10 N、右臂距机械限位不足约 20° 或换位时刷头未离墙，会中止任务。机器人是自由浮动基座，通过关节力矩运动，规划不会直接改写执行中的机器人位姿。

原策略在短时测试中能蹲姿横移，但存在明显向前漂移。本流程按“刷到底再站起换列”执行；接触阶段的连续运动是下蹲与手臂下降，没有宣称已验证贴墙横向行走。

## 参数与结果

```bash
# 默认连续下刷
python -m deploy.wall_paint --patch-width .60 --patch-height .48 --patch-z .94
# 之前的小滚筒分区模式，用于对照
python -m deploy.wall_paint --mode tiled
# 运行检查
python -m unittest discover -s deploy/tests -v
```

`--patch-y`、`--patch-z` 调整区域中心，单位为米；不可达路径会拒绝执行。坐标来自仿真，本 Demo 尚未验证真机。

默认连续任务完整仿真约 **299 秒**、覆盖率 **100%**、接触力峰值 **5.35 N**、右臂最小限位余量约 **29°**。相较此前约 809 秒的分区任务，用时减少约 **63%**，这是滚筒尺寸和控制流程同时改变后的综合结果。见[运行记录](../results/wall_paint_continuous_22000.json)。

## 代码入口

| 文件 | 功能 |
|---|---|
| [wall_paint.py](../deploy/wall_paint.py) | 场景、接触覆盖、任务状态机、法向力与切向位置控制 |
| [wall_continuous.py](../deploy/wall_continuous.py) | 五自由度右臂 IK、滚筒调平、连续下降与下蹲同步 |
| [wall_planning.py](../deploy/wall_planning.py) | 可达性检查、站距规划、靠墙与横向换位 |
| [wall_paint_video.py](../deploy/wall_paint_video.py) | 仿真画面、接触力与覆盖率显示、双视图录像 |

任务输入为涂刷区域和仿真状态。下肢策略输出腿/腰的 13 维动作，右臂控制器输出 5 个关节力矩；左臂保持参考姿态。刷头位置、墙面几何和法向接触力使用仿真真值，覆盖率由接触几何计算，未接入图像识别或电机信号力估计。
