<div align="center">

# G1 23DoF · Decoupled Loco-Manipulation

**Train locomotion in Isaac Lab. Walk, squat and paint a wall in MuJoCo.**

An open-source learning project for the Unitree G1, with training code, checkpoint 22000 and reproducible demos.

English · [简体中文](README.zh-CN.md)

[![Source checks](https://github.com/yezheng04/unitree-g1-23dof-decoupled-control/actions/workflows/source-checks.yml/badge.svg)](https://github.com/yezheng04/unitree-g1-23dof-decoupled-control/actions/workflows/source-checks.yml) [![Release v0.2.0-wall-paint](docs/media/release.svg)](https://github.com/yezheng04/unitree-g1-23dof-decoupled-control/releases/tag/v0.2.0-wall-paint) [![License: Apache-2.0 and BSD-3-Clause](docs/media/license.svg)](THIRD_PARTY_NOTICES.md)

</div>

[Installation](#installation) · [Run wall painting](#run-wall-painting) · [Deploy](#deploy) · [Training](#training) · [Documentation](#documentation)

## Continuous wall painting

The robot starts at the upper left, **squats through each downward stroke**, then withdraws the roller, stands and moves to the next column. A **20 cm roller** covers a **60 × 48 cm** region using the existing locomotion policy.

[![G1 squatting while painting a continuous downward stroke in MuJoCo](docs/media/wall_paint_preview.gif)](https://github.com/yezheng04/unitree-g1-23dof-decoupled-control/releases/tag/v0.2.0-wall-paint)

*12-second excerpt from the recorded simulation, at 2× speed. [Still frame](docs/media/wall_paint.png).*

**Watch the complete run:** [Painting view](https://github.com/yezheng04/unitree-g1-23dof-decoupled-control/releases/download/v0.2.0-wall-paint/wall_paint_1.mp4) · [With overhead map](https://github.com/yezheng04/unitree-g1-23dof-decoupled-control/releases/download/v0.2.0-wall-paint/wall_paint_2.mp4)

Both full videos are 149.52 seconds at 2× speed, 1280×720, 25 fps. Wall geometry, robot pose and contact force come from MuJoCo; this demo uses simulation state rather than camera input.

<a id="what-this-project-demonstrates"></a>

| Component | What it does |
|---|---|
| **Locomotion policy** | Controls the legs and waist with 13 actions; trained with height commands and independent arm motion. |
| **Reachability planning** | Selects the wall distance and lateral standing positions for the painting region. |
| **Right-arm controller** | Uses real-time IK and hybrid force/position control to follow the stroke and target approximately 3 N of normal contact force. |
| **Task coordination** | Synchronizes brush descent and squatting; pauses the stroke when tracking or contact conditions are not met. |

Controller details and source links: [Wall-painting guide](docs/WALL_PAINT.md).

## Installation

First configure **Isaac Sim 5.1.0, Isaac Lab 2.3.2 and Python 3.11**, following the [Isaac Lab installation guide](https://isaac-sim.github.io/IsaacLab/v2.3.0/source/setup/installation/pip_installation.html) and selecting [v2.3.2](https://github.com/isaac-sim/IsaacLab/tree/v2.3.2). Clone this repository outside the Isaac Lab directory:

```bash
git clone https://github.com/yezheng04/unitree-g1-23dof-decoupled-control.git
cd unitree-g1-23dof-decoupled-control
```

Create the project environment from your configured Isaac Lab environment. Replace `env_isaaclab` with its actual name:

```bash
conda create -n g1-23dof --clone env_isaaclab -y
conda activate g1-23dof
python -m pip install -r requirements-runtime.txt -e .
python scripts/setup/download_assets.py
```

The clone includes all source code. The script downloads robot assets, **checkpoint 22000** and its metadata, with SHA256 verification. Full videos are optional:

```bash
python scripts/setup/download_assets.py --videos
```

Only running MuJoCo? A standalone Python 3.11 setup is also documented in [Deploy](docs/DEPLOY.md#1-环境和模型导出); it does not require Isaac Sim.

## Run wall painting

After installation, run from the repository root:

```bash
python -m pip install -r requirements-demo.txt
python -m deploy.export_policy --checkpoint artifacts/checkpoints/model_22000.pt
MUJOCO_GL=egl python -m deploy.wall_paint --record \
  --output outputs/wall_paint/continuous_demo
```

The command runs the complete task and writes **two MP4s**, a preview image, `result.json` and `trace.npz` into the output directory. A completed run reports `success: true` and `stage: DONE` in `result.json`.

Use `python -m deploy.wall_paint --viewer` for an interactive window. Region dimensions, roller settings and control details are in the [demo guide](docs/WALL_PAINT.md).

## Deploy

After exporting the policy above, test locomotion in **MuJoCo sim2sim**:

```bash
python -m deploy.sim2sim --headless --vx 0.5 --duration 18
```

Omit `--headless` to open the viewer. The export produces a normalized TorchScript actor and control metadata; the original `.pt` checkpoint remains available for resumed training.

<details>
<summary><strong>G1 EDU 23DoF hardware controller</strong></summary>

An experimental HG DDS locomotion controller is included. It has offline validation; the wall-painting controller has not been deployed on hardware. Follow the [hardware setup guide](docs/DEPLOY.md#3-sim2realg1-edu-23dof) before using the networked modes.

```bash
# Offline inference; no robot connection.
python -m deploy.sim2real
# After installing the SDK and checking the actual network interface and IMU frame:
python -m deploy.sim2real --read-only --interface YOUR_ROBOT_NIC --imu-frame pelvis --duration 10
python -m deploy.sim2real --execute --interface YOUR_ROBOT_NIC --imu-frame pelvis
```

Replace `YOUR_ROBOT_NIC` with the robot-facing interface. Hold **L1 + Start** to enter the default pose, then keep **L1** held and press **A** to start the policy. Releasing L1 or pressing **B / Select** requests a latched damping stop. Motion-service takeover requires `--release-mode`.

</details>

## Training

The Isaac Lab environment is required for training. From the activated project environment:

```bash
# Two-update installation check.
python scripts/rsl_rl/train_duet.py --headless --num_envs 64 \
  --max_iterations 2 --offline --run_name smoke
# Full training without a W&B account.
python scripts/rsl_rl/train_duet.py --headless --offline
```

For online logging, run `wandb login` and omit `--offline`. [Resume and playback commands](docs/INSTALL.md#training-and-playback) are documented separately.

<a id="included-task"></a>

<details>
<summary>Task and policy configuration</summary>

Task ID: `Unitree-G1-23dof-Duet-Velocity`. The actor has **71 observations / 13 actions**; the critic has **96 observations**. Both use `[512, 256, 128]` MLPs with ELU and observation normalization. Training combines velocity, squat-height, arm-motion and push curricula with symmetry augmentation and loss. See [Architecture](docs/ARCHITECTURE.md).

</details>

## Locomotion preview

<details>
<summary>Watch walking, squatting and arm-disturbance examples</summary>

![Checkpoint 22000 locomotion and squat replay](docs/media/demo.gif)

This preview renders recorded **Isaac Lab / PhysX trajectories** offline; the wall-painting demo above runs a MuJoCo physics loop. [Checkpoint and three full locomotion videos](https://github.com/yezheng04/unitree-g1-23dof-decoupled-control/releases/tag/v0.1.0-22000).

</details>

## Documentation

| Start here | Contents |
|---|---|
| [Wall painting](docs/WALL_PAINT.md) | Task parameters, controller behavior and code entry points |
| [Installation](docs/INSTALL.md) | Environment, training, resume and playback |
| [Deployment](docs/DEPLOY.md) | Export, MuJoCo and the G1 EDU hardware interface |
| [Models and videos](docs/ARTIFACTS.md) | Release files, checksums and optional downloads |
| [Architecture](docs/ARCHITECTURE.md) | Observation/action layout and control design |

<a id="code-map"></a>
<a id="measured-results"></a>

Explore the [training source](source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/g1/duet_velocity), [deployment controllers](deploy), [recorded results](results) or [changelog](CHANGELOG.md). For questions or reproducible problems, [open an issue](https://github.com/yezheng04/unitree-g1-23dof-decoupled-control/issues).

## License and acknowledgments

<a id="acknowledgments"></a>

See [LICENSE](LICENSE), [third-party notices](THIRD_PARTY_NOTICES.md) and retained [license texts](licenses) for the Apache-2.0 and BSD-3-Clause terms that apply to the included components.

Thanks to [DUET](https://github.com/bae-air-lab/DUET) and [HOMIE](https://github.com/InternRobotics/OpenHomie) for their open-source work.
