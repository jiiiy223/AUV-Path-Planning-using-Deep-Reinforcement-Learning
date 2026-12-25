# 在 macOS 上运行 AquaMARL

[中文 README](../README.zh-CN.md) · [英文 README](../README.md)

第一次用，建议先看**三艇 MAPPO 演示**。仓库已经提供训练好的模型。三艘艇要自行分工，每艘艇到一个调查点附近抵抗海流、保持位置。这里的 `coverage` 指**调查点覆盖**，不衡量声呐扫过的海域面积。

| 想做什么 | 从哪里开始 |
|---|---|
| 在海流和障碍物环境中比较单艇区域搜索算法 | 第 1 节启动网页，再看[单艇区域搜索](#单艇区域搜索) |
| 看三维航迹，修改海流和通信条件 | 第 1、2 节，启动网页控制台 |
| 批量评估现成模型，得到成功率和覆盖率 | 第 1 节只装 Python 依赖，再运行第 3 节 |
| 自己训练或换算法 | 第 1 节只装 Python 依赖，再运行第 4 节 |
| 对照研究实验或修改代码 | 第 5 节列出了代码与笔记本入口 |

## 1. 准备运行环境

从包含本项目的 `discussion2/` 目录进入项目根目录。后续命令都从项目根目录执行。

```bash
cd AUV-Path-Planning-using-Deep-Reinforcement-Learning
python3 --version
```

使用 Python 3.10–3.13。首次运行时，创建虚拟环境并安装 [Python 依赖](../requirements.txt)。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

如果只评估或训练模型，到这里就可以转到第 3 或第 4 节。以后打开新终端时，进入项目根目录并运行 `source .venv/bin/activate` 即可。

**要打开网页**，还需要 Node.js 18 或更高版本和 npm。首次使用时构建前端。

```bash
node --version
npm --version
(cd frontend && npm ci && npm run build)
```

每次启动控制台只需运行下面的命令。脚本会自动激活 `.venv`。

```bash
bash scripts/start.sh
```

保持终端运行，等服务启动后打开 [控制台](http://127.0.0.1:8000/)。可通过 [状态接口](http://127.0.0.1:8000/api/status) 检查场景、艇数和当前策略，通过 [API 文档](http://127.0.0.1:8000/docs) 调试接口。结束使用时先在网页点击 **Stop** 保存记录，再回终端按 `Ctrl+C` 退出服务。

> 项目也提供 `bash scripts/setup.sh` 一键安装。它先从专用 CPU 软件源安装 PyTorch。上面的分步方式直接用 `requirements.txt` 安装 PyTorch，并按前端锁文件构建，二者选一种即可。当前仓库的脚本没有执行权限，使用 `bash` 调用即可。

### 单艇区域搜索

从顶栏打开 **单艇区域搜索**，也可以直接访问[单艇搜索页](http://127.0.0.1:8000/?page=search)。页面通过 `/ws/single-search` 调用同级目录中的 `single_UUV_simu`，读取它的 `config/main.json` 和冻结地图。单艇回合独立运行，AquaMARL 的 **Environment** 设置和预训练模型不会改变这里的任务。

已配置好环境时，更新前端后执行 `(cd frontend && npm run build)`。如果旧后端仍在运行，先保存原任务并按 `Ctrl+C` 停止旧服务，再执行 `bash scripts/start.sh`。若两个项目位于不同目录，可以在启动前执行 `export SINGLE_UUV_ROOT="/实际路径/single_UUV_simu"`。

1. 在 **任务设置** 中选地图。先用稀疏障碍 `map-00` 熟悉操作，也可切换到多障碍 `map-11` 或错位障碍墙 `map-25`。四种算法为往复式扫描（Lawn Mower + A*）、单步贪心（Greedy）、滚动时域规划（RHCP）和改进 RHCP。默认使用改进 RHCP。
2. 点 **单步** 前进一个决策周期，或点 **开始** 连续播放。默认 50×，选择 **最快** 会按规划器实际计算速度逐步显示。切换地图或算法前先暂停，切换后从起点重新搜索。切到其他 AquaMARL 页面会自动暂停，切回来可以继续。
3. 图上北向上、东向右，坐标单位为米。蓝色箭头表示实际海流，橙色斜线为障碍物，黄色线为航迹。点击下方图例可开关各图层。用右上角的定位按钮查看艇周围的栅格，放大后可以拖动地图。
4. 声呐实线圈表示几何探测半径（默认 220 m），虚线圈表示单次观测满足质量阈值的半径（约 152.4 m）。仿真从起点采样，之后默认每 50 秒采样一次。仅当自由格中心可见且观测质量达标才计入覆盖，绿色表示累计达标，浅绿色表示本次新增。**有效覆盖率 = 累计达标的不同自由格数 ÷ 全部自由格数**。航程、当地海流和电量随决策周期更新。

网页只保留当前连接的搜索进度，刷新或关闭页面会结束该回合。需要留存实验数据时，可在 AquaMARL 根目录运行下面的命令，在原仿真器的输出目录查看 `summary.csv` 和逐步记录。

```bash
(cd ../single_UUV_simu && python3 -B run.py --map map-00 --algorithm Greedy --no-plot)
```

按当前默认配置，Greedy 在 `map-00` 上会因无安全动作（`no_safe_action`）结束，累计覆盖 985 / 2,408 个自由格（40.91%）。这个结果可以用来核对网页与命令行的一致性。

## 2. 用预训练模型看一次三艇协作

1. 初次启动默认场景为岩礁 `rocky_reef`，有 3 艘艇。直接点 **Start** 会使用传统 PD 控制器。想从初始位置观察学习策略，请先进入 **AUVs**，在 **Trained policies (models/)** 中找到 `mappo_rocky_reef_coverage_N3_seed0.pt`，点 **Use**。
2. 回到 **Simulation → Start**。在 **Controller** 中核对策略文件名，在 **Survey coverage** 中看每个调查点最近的艇和距离。可以切换至 **3D View → Top**，打开 **Trails**、**Targets** 和 **Comms**，观察分工和航迹。**Telemetry** 页面可查看随时间变化的数据。
3. 观察约 20 秒仿真时间。**3/3** 表示此刻三个点附近各有艇，批量评估的成功判据见下一节。网页会继续运行，需要手动点击 **Stop**。
4. 进入 **Scenarios → Experiment runs**，必要时点 **Refresh**。选择某次运行的 **csv**、**json** 或 **npz** 下载数据。左侧场景的 **Export** 只导出场景配置。默认运行记录保存在 `experiments/aquamarl.db` 和 `experiments/runs/`。轨迹坐标 `x, y, z` 依次表示北、东和向下的深度，单位为米，见[坐标系说明](COORDINATES.md)。

可以对照项目自带的[策略选择截图](images/auv_page.png)和[三艇协作截图](images/dashboard_mappo_rocky_reef.png)。在协作截图左侧的 **Survey coverage 3/3** 中，0 号调查点由 `auv2` 驻守，1 号点由 `auv0` 驻守，2 号点由 `auv1` 驻守。艇的编号与调查点的编号无需一致。

想对比海流或通信的影响，先保存上轮记录，再在 **Environment** 修改参数，点 **Apply to simulation** 重建环境，开始新一轮。若停止后按钮仍显示运行中，刷新网页即可重新读取后端状态。

### 可直接选择的模型

| [models/](../models/) 中的文件 | 任务 | 控制方式 |
|---|---|---|
| `mappo_rocky_reef_coverage_N3_seed0.pt` | 3 艇协同驻守 3 个调查点 | 每艇从 15 个离散动作中选择 |
| `ppo_rocky_reef_waypoint_N1_seed0.zip` | 单艇到达并保持在指定航点附近 | 5 路连续推进器指令 |
| `d3qn_rocky_reef_waypoint_N1_seed0.pt` | 单艇到达并保持在指定航点附近 | 15 个离散动作 |

切换单艇和多艇策略时，后端会按模型的艇数、任务和控制周期重建会话。切回三艇时，建议先从 **Scenarios** 重新加载 `rocky_reef`，再选择 MAPPO，以恢复三个不同的起始位置和目标。QMIX、VDN、IQL 只有训练代码，需要自行训练权重。

## 3. 不开网页，直接评估 MAPPO

激活虚拟环境后，在项目根目录将整段复制到终端。它会读取自带权重，使用固定随机种子生成 32 个评估回合，无需训练。训练种子为 0，评估场景采样种子为 2026。

```bash
python3 -B - <<'PY'
from aquamarl.learning.experiment import eval_set, evaluate_policy, load_policy

scenario = "rocky_reef"
policy = load_policy("mappo", scenario, 0)
episodes = eval_set(scenario, "coverage", 3, 32, seed=2026)
result = evaluate_policy(policy, scenario, episodes)
print(f"团队成功 {result['success'].sum()}/{len(episodes)}，成功率 {result['success'].mean():.3%}")
print(f"目标点覆盖率 {result['coverage'].mean():.2%}")
print(f"每回合平均碰撞 {result['collisions'].mean():.2f} 次")
PY
```

按[评估代码](../aquamarl/learning/evaluation.py)，这套三艇模型每回合仿真 20 秒，每 0.2 秒决策一次。成功率和覆盖率只看最后 5 秒的驻守表现，碰撞则统计整个回合。

- **团队成功**要求每个调查点到最近一艘艇的平均距离都小于 0.5 米。成功率为成功回合占全部回合的比例。
- **目标点覆盖率**先在每个采样时刻检查每个点的 0.5 米内是否有艇，再对所有点、时刻和回合取平均。因此部分点失守的回合仍可能有较高覆盖率。

本机分别使用 NumPy 和 Numba 加速版物理引擎试跑上述命令，结果一致。32 个回合成功 29 个（90.625%），目标点覆盖率为 95.08%，每回合平均碰撞 0.34 次。这组数字用于核对运行流程。README 中的课程报告、单种子训练曲线和这里的评估使用了不同的测试样本或实验设置，请分开记录。

## 4. 训练自己的模型

网页用于加载和运行策略。训练从 [training/train.py](../training/train.py) 或 Notebook 启动。先用一个短批次验证训练、评估和保存流程。

```bash
python training/train.py --algo mappo --scenario rocky_reef \
  --steps 3200 --eval-every 3200 --seed 42 --out experiments/smoke
```

看到 `saved mappo_rocky_reef_coverage_N3_seed42` 后，检查 `experiments/smoke/` 下的 `.pt` 和同名 `.json`。默认 32 个并行环境，每回合 100 步，3,200 步只够一次批量更新，成功率为 0 也很正常。

正式训练可任选一条。下面沿用原 README 的训练步数，指定不同的输出目录以保留自带模型。

```bash
python training/train.py --algo mappo --scenario rocky_reef --steps 4000000 --seed 0 --out experiments/my_models
python training/train.py --algo ppo --scenario rocky_reef --steps 1500000 --seed 0 --out experiments/my_models
```

相同算法、场景、艇数和种子会产生相同的文件名。重复实验前更换 `--out` 或 `--seed`。在项目根目录执行 `python training/train.py --help` 可以查看全部参数。

| 参数 | 用法 |
|---|---|
| `--algo` | 单艇可选 `ppo`、`d3qn`。多艇可选 `mappo`、`qmix`、`vdn`、`iql` |
| `--agents` | 多艇默认 3 艘。单艇算法保持默认 1 艘 |
| `--n-envs` | 并行仿真环境数，默认 32，与每个环境中的艇数分开设置 |
| `--scenario` | 默认 `open_water_flat`。其他内置场景为 `rocky_reef`、`harbour_structures`、`shipwreck_site` 和 `trench_survey` |
| `--eval-every` | 默认每 250,000 步评估一次。短训练应相应调小，才能看到学习曲线数据 |

**加载自己训练的策略。** 先退出原服务，再用下面的命令让控制台从新目录读取权重和同名 JSON。只做了短训练时，将 `my_models` 换成 `smoke`。以后按第 1 节正常启动即可恢复到自带的 `models/`。

```bash
AQUAMARL_MODELS="$PWD/experiments/my_models" bash scripts/start.sh
```

**使用自定义场景。** 在 **Environment** 中应用修改后，使用 **Save current setup as scenario** 保存一个新名称，例如 `reef_demo`。网页默认写入 `experiments/scenarios/`，命令行按名称只搜索 [aquamarl/world/scenarios/](../aquamarl/world/scenarios/)。可以复制一份新场景，再按名称训练。建议使用简单的英文名并避免与内置场景重名。

```bash
cp -n experiments/scenarios/reef_demo.json aquamarl/world/scenarios/reef_demo.json
python training/train.py --algo mappo --scenario reef_demo --steps 3200 --eval-every 3200 --out experiments/reef_demo
```

训练会根据场景的 `spawn_region` 和 `task_region` 重新采样起点与目标。网页演示中的具体位置不会自动固定到每个训练回合中。

## 5. 继续读代码和做实验

| 想查看或修改的内容 | 入口 |
|---|---|
| 智能体观测、动作、奖励、目标生成和驻守半径 | [aquamarl/envs/tasks.py](../aquamarl/envs/tasks.py) |
| 海流、水声通信、障碍物和场景 | [aquamarl/world/](../aquamarl/world/) |
| MAPPO、QMIX、VDN、IQL 的网络与更新过程 | [aquamarl/learning/marl.py](../aquamarl/learning/marl.py) |
| 命令行默认参数、模型保存和评估 | [runner.py](../aquamarl/learning/runner.py)、[evaluation.py](../aquamarl/learning/evaluation.py) |
| 在 AquaMARL 引擎中比较算法 | [notebooks/](../notebooks/README.md)。可先改为 `PRESET = "QUICK"`，需要从头重训时把 `MODEL_DIR` 设为新目录，避免复用已有模型 |
| 阅读课程项目的独立实验实现 | [studies/](../studies/README.md)。两份笔记本使用各自的实验代码，结果需与引擎实验区分 |
| 在 HoloOcean 中做动态避障实验 | [holoocean_experiments/](../holoocean_experiments/README.md)。需另行安装 HoloOcean 客户端及配套场景资源，运行 AquaMARL 无需安装它们 |
