# AquaMARL 与 HoloOcean｜自主水下航行器导航中的强化学习算法对比

[英文原文](README.md) · [macOS 上手指南（补充）](docs/QUICKSTART.zh-CN.md)

六种强化学习算法在水下导航和多艇协同覆盖任务中表现如何？在 AquaMARL 和 HoloOcean 中分别训练 PPO，效果又有什么差异？

## 1. 在 AquaMARL 中比较不同算法

项目团队将训练环境描述为**二维 AquaMARL**。两类任务的成功标准不同，因此应在下表的同一行内比较算法。

| 研究 | 参与训练的算法 | 任务目标 | 评价指标 |
|---|---|---|---|
| [单艇](studies/AUV_PPO_vs_D3QN.ipynb) | PPO、D3QN | 到达指定航点，并在海流干扰下保持位置 | 成功率、最终位置误差 |
| [三艇协作](studies/MARL_AUV_MAPPO_QMIX_VDN_IQL.ipynb) | MAPPO、QMIX、VDN、IQL | 三艘自主水下航行器（AUV）自行分配三个调查点，并持续覆盖这些点 | 团队成功率、目标点覆盖率 |

据课程报告，两个单智能体控制器的成功率均为 100%。PPO 的最终位置误差较小，为 1.3 厘米，D3QN 为 2.3 厘米。在协同覆盖任务中，VDN 的平均团队成功率为 94.7%，MAPPO 为 92.7%，QMIX 为 63.8%，IQL 为 46.5%。报告指出，VDN 与 MAPPO 的差异在统计上不显著。

## 2. 在两个仿真环境中比较 PPO

研究团队在两个仿真器中分别训练了 PPO，并将这项研究描述为**二维 AquaMARL 与三维 HoloOcean 的对比**。

| 比较项 | AquaMARL 研究 | [HoloOcean 实验](holoocean_experiments/README.md) |
|---|---|---|
| 任务目标 | 到达航点并保持位置 | 绕开移动障碍物，到达目标位置 |
| 控制方式 | 5 路连续推进器指令 | 7 个离散动作 |
| 结果依据 | 课程报告，100 个未参与训练的测试场景 | [定期评估日志](holoocean_experiments/results/ppo_dynamic/eval_log.csv)，每次评估 3 个回合 |
| PPO 表现 | 报告的成功率为 100% | 表现最好的一次评估成功 1/3，最后一次成功 0/3 |

**如何理解这些结果？** 两项研究的任务、控制方式、训练预算和评估流程均有差异。仅凭成功率无法单独判断维度的影响。要做受控对比，应保持上述条件一致，只改变航行器能否调节深度。

**版本说明。** 随项目提供的单智能体 Notebook 在三维立方体内采样目标位置，多智能体 Notebook 也会改变目标深度。仓库中的仿真器支持三维运动。从现有文件中无法确定团队开展二维实验时使用的具体定深配置。上述结果来自课程报告和随附日志，尚未经独立复现。

[研究细节与评估流程](docs/RESEARCH_STUDIES.md) · [PPO 诊断图](holoocean_experiments/results/ppo_dynamic/ppo_diagnostics.png)

## AquaMARL 仿真器与可视化控制台

AquaMARL 是面向单艇和多艇强化学习研究的仿真平台，主要包括以下部分。

- **物理引擎**统一使用 Girona500 六自由度动力学模型，支持批量计算，并通过 Numba 编译加速。
- **水下环境**包含海床地形、障碍物、海流、接触作用、声呐和水声通信。
- **Python 强化学习接口**兼容 PettingZoo，并支持 Stable-Baselines3。
- **六种学习算法**包括 PPO、D3QN、MAPPO、QMIX、VDN 和 IQL。
- **FastAPI 后端**提供 REST 和 WebSocket 接口。
- **React + Three.js 可视化控制台**在逼真的水下场景中渲染仿真器的实际状态。

AquaMARL 可以**直接在 Windows 上运行**，也支持 Linux 和 macOS。无需安装 Stonefish、Unreal 或 ROS。技术选型依据见[可行性分析与设计决策](docs/FEASIBILITY_AND_DECISIONS.md)。

![训练好的 MAPPO 艇队在岩礁场景中驻守三个调查点](docs/images/dashboard_mappo_rocky_reef.png)

| | |
|---|---|
| ![跟随 Girona500](docs/images/girona500_follow.png) | ![港口](docs/images/harbour.png) |
| ![沉船](docs/images/shipwreck.png) | ![海沟](docs/images/trench.png) |

---

## 快速开始（Windows 10/11）

确保已安装 **Python 3.10–3.13** 和 **Node.js 18 或更高版本**，并将其加入 `PATH`。无需独立显卡。物理仿真在 CPU 上运行，浏览器使用 GPU 渲染三维画面。

```bat
scripts\setup_windows.bat
scripts\start_windows.bat
```

首次运行时，第一条命令创建虚拟环境、安装 Python 依赖并构建控制台，原文预计约需 5 分钟。第二条命令启动仿真服务，随后打开 [http://localhost:8000](http://localhost:8000)。

- [交互式 API 文档](http://localhost:8000/docs)
- 开发模式支持热更新。运行 `scripts\dev_windows.bat`，然后打开 [http://localhost:5173](http://localhost:5173)。
- 运行测试可使用 `scripts\test_windows.bat`。

在 Linux、macOS 或 WSL 中，依次执行 `bash scripts/setup.sh` 和 `bash scripts/start.sh`。

### 试一试

1. 在 **Simulation（仿真）** 页面点击 **Start**。三艘 AUV 会在传统比例微分（PD）控制器的引导下驶向各自的调查点。
2. 打开 **AUVs（航行器）** 页面，在 **Trained policies（已训练策略）** 下找到 `mappo_rocky_reef_coverage_N3_seed0.pt`，点击 **Use**。训练好的多智能体强化学习策略将接管艇队，自主决定每艘艇负责哪个调查点。
3. 在 **Environment（环境）** 页面修改海床、海流、通信距离或障碍物，点击 **Apply to simulation**。仿真器将根据新配置重建仿真环境。
4. 在 **3D View（三维视图）** 页面选择跟随选中艇、跟随全队、俯视、侧视或正视等预设视角。可分别开关航迹、目标点、通信链路、声呐波束、海流箭头和碰撞几何体的显示。
5. 点击 **Stop** 保存本次运行记录。进入 **Scenarios（场景）** 页面，可将数据导出为 CSV、JSON 或 NumPy（`.npz`）格式。

---

## 系统架构

```mermaid
flowchart LR
  subgraph Engine["aquamarl（Python 包）— 统一的仿真内核"]
    P["Girona500 六自由度动力学<br/>批量计算、Numba 加速"] --> W["World<br/>地形 · 障碍物 · 接触<br/>海流 · 声呐 · 水声通信"]
    W --> T["AUVTaskEnv（向量化环境）<br/>航点任务 / 覆盖任务"]
    T --> PZ["PettingZoo ParallelEnv"]
    T --> SB["SB3 VecEnv"]
    T --> L["学习算法 PPO · D3QN · MAPPO · QMIX · VDN · IQL"]
  end
  L -- "models/*.pt 或 *.zip" --> M[(models)]
  subgraph Backend["backend（FastAPI）"]
    SM["SimulationManager<br/>后台线程，按设定倍速运行"] --> API["REST /api/*"]
    SM --> WS["WebSocket /ws/telemetry · /ws/simulation · /ws/environment"]
    SM --> DB[("SQLite + .npz<br/>运行记录 · 事件 · 遥测数据")]
  end
  T --> SM
  M --> SM
  subgraph Frontend["frontend（React · TypeScript · Three.js）"]
    UI["仿真 · 环境 · 航行器<br/>三维视图 · 遥测 · 场景"]
  end
  API <--> UI
  WS --> UI
```

**统一的物理模型。** 训练时可以无界面并行运行数千个回合，控制台则实时运行一个回合。两者都调用同一个 `World.step`。前端只在后端发送的帧之间进行插值，以保证画面流畅，所有物理计算均由后端完成。

更多细节见[架构](docs/ARCHITECTURE.md)、[物理模型](docs/PHYSICS.md)、[坐标系](docs/COORDINATES.md)和 [API](docs/API.md)。

## 项目结构

```text
AquaMARL/
├── aquamarl/                 Python 包（仿真与强化学习）
│   ├── dynamics/             girona500.py（六自由度模型）、params.py（可覆盖的 UWSim 参数）
│   ├── world/                world.py、terrain.py、obstacles.py、currents.py、comms.py、fastsim.py（Numba）、scenarios/*.json
│   ├── envs/                 tasks.py（向量化任务）、adapters.py（PettingZoo、SB3）
│   ├── controllers/          classical.py（PD、集中式全信息控制器）
│   └── learning/             marl.py、single.py、runner.py、evaluation.py、experiment.py、policies.py
├── backend/                  FastAPI 应用、仿真管理器、存储（SQLite）、控制器
├── frontend/                 React + TS + Vite + Three.js（R3F）+ Tailwind + Recharts
├── training/train.py         命令行训练入口
├── notebooks/                Colab 笔记本，研究一比较 PPO 与 D3QN，研究二比较 MAPPO、QMIX、VDN 和 IQL
├── models/                   训练好的策略、JSON 元数据和学习曲线
├── experiments/              运行数据，包括 aquamarl.db、runs/*.npz 和用户自定义场景
├── tests/                    pytest 测试（物理、世界、环境、API）及前端 Vitest 测试
├── scripts/                  Windows 和 Linux 下的安装、启动、开发、训练和测试脚本
└── docs/                     项目文档
```

## 训练

> **译注**　下方为原文的 Windows 示例。两条命令默认把结果写入 `models/`，会覆盖仓库自带的同名权重和 JSON 文件。建议加上 `--out experiments/my_models`，或参考[独立目录试跑步骤](docs/QUICKSTART.zh-CN.md)。

```bat
python training\train.py --algo mappo --scenario rocky_reef --steps 4000000 --seed 0
python training\train.py --algo ppo   --scenario rocky_reef --steps 1500000
```

`ppo`、`d3qn` 用于单艇航点任务，`mappo`、`qmix`、`vdn`、`iql` 用于三艇协同覆盖任务。内置场景有 `open_water_flat`、`rocky_reef`、`harbour_structures`、`shipwreck_site` 和 `trench_survey`。还可以使用在控制台保存的场景。

> **译注**　当前命令行训练器按名称检索时只查找内置场景。使用控制台保存的自定义场景时，请参阅[上手指南](docs/QUICKSTART.zh-CN.md)中的场景说明。

要开展多随机种子实验、统计分析或鲁棒性参数扫描，可使用 [notebooks/](notebooks/) 中的笔记本。既可在本机运行，也可将 `AquaMARL.zip` 上传至 Colab 后运行。

### 随项目提供的引擎历史结果（岩礁场景，随机种子 0，尚未经独立复现）

| 控制器 | 任务 | 成功率 | 其他指标或说明 |
|---|---|---|---|
| PPO（150 万步，3 分钟） | 单艇到达目标并保持在 0.25 米以内 | **100%** | 最终位置误差 2.3 厘米 |
| D3QN（150 万步，5 分钟） | 同上 | **100%**（学习曲线使用 32 个评估回合） | 最终位置误差 6.4 厘米 |
| MAPPO（400 万步，14 分钟） | 三艘 AUV 覆盖三个调查点 | **91%** | 覆盖率 96% |
| 贪心 PD（每艘 AUV 驶向最近的点） | 同上 | 8% | 平均每回合碰撞 2.5 次 |
| 集中式全信息控制器（匈牙利算法 + PD） | 同上 | 100% | 作为性能上限的参考 |

以上为项目附带的单随机种子结果，尚未经独立复现。D3QN 学习曲线中的数据取自 32 个回合。各项结果的评估流程和数据来源有差异，详见[研究说明](docs/RESEARCH_STUDIES.md)。

## Python API（接入外部训练器）

```python
from aquamarl.world.scenario import load_scenario
from aquamarl.envs.adapters import AquaMARLParallelEnv

env = AquaMARLParallelEnv(load_scenario("harbour_structures"), task="coverage", n_agents=3)
obs, infos = env.reset(seed=0)
while env.agents:
    actions = {a: env.action_space(a).sample() for a in env.agents}
    obs, rewards, terms, truncs, infos = env.step(actions)
state = env.state()            # 供集中式价值网络或混合网络使用的全局状态
links = env.comm_links()       # 当前时间步中，各艇分别收到了哪些艇的水声消息
```

若要提高训练速度，可直接使用向量化的 `AUVTaskEnv`，并行运行 B 个回合，每个回合包含 N 个智能体。

## 项目现状、近似处理与后续计划

完整清单见 [docs/STATUS.md](docs/STATUS.md)。

- **已实现并测试**的功能包括物理模型和引擎组件、多艇管理、控制台各页面、后端 API、存储与导出以及训练笔记本。
- **采用近似处理**的部分包括由 3 个球体组成的碰撞包络、罚函数接触模型、均匀水密度、圆盘式水声通信模型、通过程序生成的 Girona500 网格模型（未使用 CAD），以及仅作装饰的海草和粒子。视觉呈现追求游戏式的逼真效果，未模拟真实的水下光学过程。文档中已说明这些近似。
- **尚未集成**的功能包括相机和声呐成像仿真、波浪、ROS 2 桥接，以及 Stonefish 或 HoloOcean 后端。以后可考虑接入 HoloOcean，为训练好的策略制作高保真评估视频。

## 相关组件的引用来源

Girona500 模型参数取自 UWSim 的 `dynamics` 包（Prats 等）。其他参考包括 MAPPO（Yu 等，2022）、QMIX（Rashid 等，2018）、VDN（Sunehag 等，2018）和海洋航行器建模（Fossen，2011）。

## 贡献者

项目成员为 Suseegaran Murugan、Alamuri Maruthi Kaushik 和 Sirigiri Sahithi。指导教师为班加罗尔 Amrita 工程学院的 Sushma B 博士。

原始报告和演示文稿包含学生身份信息，未随项目再次分发。部分研究结论已另行记录。公开发布前，请核实项目团队和第三方的许可条款。
