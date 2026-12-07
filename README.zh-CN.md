<div align="center">

# G1 23 自由度 · 解耦移动操作

**在 Isaac Lab 中训练行走，在 MuJoCo 中完成行走、下蹲与刷墙。**

面向 Unitree G1 的开源学习项目，包含训练源码、22000 checkpoint 和可复现演示。

[English](README.md) · 简体中文

[![源码检查](https://github.com/yezheng04/unitree-g1-23dof-decoupled-control/actions/workflows/source-checks.yml/badge.svg)](https://github.com/yezheng04/unitree-g1-23dof-decoupled-control/actions/workflows/source-checks.yml) [![版本 v0.2.0-wall-paint](docs/media/release.svg)](https://github.com/yezheng04/unitree-g1-23dof-decoupled-control/releases/tag/v0.2.0-wall-paint) [![许可：Apache-2.0 与 BSD-3-Clause](docs/media/license.svg)](THIRD_PARTY_NOTICES.md)

</div>

[安装](#安装) · [运行刷墙](#运行刷墙) · [部署](#deploy--部署) · [训练](#训练) · [文档导航](#文档导航)

## 连续下蹲刷墙

机器人从左上方开始，**边下蹲边连续向下刷**，刷到底后离墙、收臂、站起换列。使用 **20 cm 滚筒**涂刷 **60×48 cm** 区域，沿用原行走策略。

[![G1 在 MuJoCo 中边下蹲边连续向下刷墙](docs/media/wall_paint_preview.gif)](https://github.com/yezheng04/unitree-g1-23dof-decoupled-control/releases/tag/v0.2.0-wall-paint)

*从真实仿真录像中截取的 12 秒片段，保持原视频的 2 倍速。[查看静态画面](docs/media/wall_paint.png)。*

**观看完整流程：**[刷墙视图](https://github.com/yezheng04/unitree-g1-23dof-decoupled-control/releases/download/v0.2.0-wall-paint/wall_paint_1.mp4) · [含俯视地图](https://github.com/yezheng04/unitree-g1-23dof-decoupled-control/releases/download/v0.2.0-wall-paint/wall_paint_2.mp4)

两段完整视频均为 149.52 秒、2 倍速、1280×720、25 fps。墙面几何、机器人位姿和接触力来自 MuJoCo，当前使用仿真状态，未接入视觉输入。

<a id="工程内容"></a>

| 控制模块 | 作用 |
|---|---|
| **行走策略** | 通过 13 维动作控制腿和腰，训练中包含高度命令与独立手臂运动。 |
| **可达范围规划** | 根据涂刷区域选择离墙距离与横向站位。 |
| **右臂控制** | 实时 IK 与力位混合控制跟踪刷头轨迹，目标法向接触力约 3 N。 |
| **任务协调** | 同步刷头下降与下蹲；跟踪或接触条件不满足时暂停轨迹推进。 |

控制细节与源码入口见[刷墙说明](docs/WALL_PAINT.md)。

## 安装

克隆前，请先按 [Isaac Lab 官方指南](https://isaac-sim.github.io/IsaacLab/v2.3.0/source/setup/installation/pip_installation.html) 配置 **Isaac Sim 5.1.0、Isaac Lab 2.3.2 和 Python 3.11**，Isaac Lab 选择 [v2.3.2](https://github.com/isaac-sim/IsaacLab/tree/v2.3.2)。然后在 Isaac Lab 目录之外克隆：

```bash
git clone https://github.com/yezheng04/unitree-g1-23dof-decoupled-control.git
cd unitree-g1-23dof-decoupled-control
```

从已配置好的 Isaac Lab 环境创建项目环境，将 `env_isaaclab` 替换为实际环境名：

```bash
conda create -n g1-23dof --clone env_isaaclab -y
conda activate g1-23dof
python -m pip install -r requirements-runtime.txt -e .
python scripts/setup/download_assets.py
```

克隆包含全部源码。下载脚本补齐机器人资源、**22000 checkpoint** 及配套元数据，并校验 SHA256。完整视频可额外下载：

```bash
python scripts/setup/download_assets.py --videos
```

如果只运行 MuJoCo，也可按[部署说明](docs/DEPLOY.md#1-环境和模型导出)单独配置 Python 3.11 环境，无需安装 Isaac Sim。

## 运行刷墙

完成安装后，从仓库根目录执行：

```bash
python -m pip install -r requirements-demo.txt
python -m deploy.export_policy --checkpoint artifacts/checkpoints/model_22000.pt
MUJOCO_GL=egl python -m deploy.wall_paint --record \
  --output outputs/wall_paint/continuous_demo
```

程序运行完整任务，在输出目录生成**两段 MP4**、预览图、`result.json` 和 `trace.npz`。完成后，`result.json` 中会显示 `success: true` 和 `stage: DONE`。

运行 `python -m deploy.wall_paint --viewer` 可打开交互窗口。涂刷区域、滚筒参数与控制细节见[刷墙说明](docs/WALL_PAINT.md)。

## Deploy / 部署

完成上面的策略导出后，可先运行 **MuJoCo sim2sim** 行走：

```bash
python -m deploy.sim2sim --headless --vx 0.5 --duration 18
```

去掉 `--headless` 可打开可视化窗口。导出文件包含观测归一化后的 TorchScript 策略和控制参数；原始 `.pt` checkpoint 仍可用于恢复训练。

<details>
<summary><strong>G1 EDU 23 自由度真机控制入口</strong></summary>

仓库包含实验性 HG DDS 行走控制器，目前完成离线验证；刷墙控制器尚未部署真机。使用网络连接模式前，请先按[真机部署说明](docs/DEPLOY.md#3-sim2realg1-edu-23dof)配置。

```bash
# 离线推理，不连接机器人
python -m deploy.sim2real
# 安装 SDK，并确认实际网口与 IMU 坐标系后：
python -m deploy.sim2real --read-only --interface YOUR_ROBOT_NIC --imu-frame pelvis --duration 10
python -m deploy.sim2real --execute --interface YOUR_ROBOT_NIC --imu-frame pelvis
```

将 `YOUR_ROBOT_NIC` 替换为连接机器人的实际网口。按住 **L1 + Start** 进入默认姿态，继续按住 **L1** 并按 **A** 启动策略；松开 L1 或按 **B / Select** 请求锁存的阻尼停止。接管运动服务需要显式添加 `--release-mode`。

</details>

## 训练

训练需要 Isaac Lab 环境。在已激活的项目环境中运行：

```bash
# 两次更新，快速检查安装
python scripts/rsl_rl/train_duet.py --headless --num_envs 64 \
  --max_iterations 2 --offline --run_name smoke
# 完整训练，无需 W&B 账号
python scripts/rsl_rl/train_duet.py --headless --offline
```

如需在线记录，先运行 `wandb login`，再去掉 `--offline`。[恢复训练与播放命令](docs/INSTALL.md#training-and-playback)见安装说明。

<details>
<summary>任务与策略配置</summary>

任务 ID：`Unitree-G1-23dof-Duet-Velocity`。Actor 为 **71 维观测 / 13 维动作**，critic 为 **96 维观测**，均使用 `[512, 256, 128]` MLP、ELU 与观测归一化。训练包含速度、下蹲高度、手臂运动和推扰课程，以及对称增强和对称损失。详见[架构说明](docs/ARCHITECTURE.md)。

</details>

## 行走与下蹲演示

<details>
<summary>查看行走、下蹲与上肢扰动演示</summary>

![22000 checkpoint 行走与下蹲回放](docs/media/demo.gif)

这里是 **Isaac Lab / PhysX 记录轨迹的离线回放**；上方刷墙演示运行的是 MuJoCo 物理闭环。[下载模型与三段完整行走演示](https://github.com/yezheng04/unitree-g1-23dof-decoupled-control/releases/tag/v0.1.0-22000)。

</details>

## 文档导航

| 入口 | 内容 |
|---|---|
| [刷墙说明](docs/WALL_PAINT.md) | 任务参数、控制方式与代码入口 |
| [安装说明](docs/INSTALL.md) | 环境、训练、恢复与播放 |
| [部署说明](docs/DEPLOY.md) | 策略导出、MuJoCo 与 G1 EDU 真机接口 |
| [模型与视频](docs/ARTIFACTS.md) | Release 文件、校验值与可选下载 |
| [架构说明](docs/ARCHITECTURE.md) | 观测、动作划分与控制设计 |

继续查看[训练源码](source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/g1/duet_velocity)、[部署控制器](deploy)、[运行记录](results)或[更新日志](CHANGELOG.md)。使用问题或可复现错误可通过 [Issues](https://github.com/yezheng04/unitree-g1-23dof-decoupled-control/issues)反馈。

## 许可与致谢

<a id="致谢"></a>

各组件适用的 Apache-2.0 与 BSD-3-Clause 条款见 [LICENSE](LICENSE)、[第三方声明](THIRD_PARTY_NOTICES.md)及保留的[许可文本](licenses)。

感谢 [DUET](https://github.com/bae-air-lab/DUET) 和 [HOMIE](https://github.com/InternRobotics/OpenHomie) 项目的开源工作。
