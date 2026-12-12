# Research studies and evidence

Course project: Multi-Agent Deep Reinforcement Learning for Path Planning of AUV in Dynamic Environments, 23ECE451 Reinforcement Learning, Amrita School of Engineering, Bengaluru, December 2026.

## Research questions

1. How do continuous policy optimization and discrete value learning compare in reaching and holding a waypoint under current?
2. How do centralized critics, value factorization and independent learning compare in cooperative target assignment?
3. Can learned controllers be deployed in the configurable full simulator and observed through live telemetry?
4. How does preliminary PPO behave in a separate HoloOcean obstacle-navigation environment?

## Algorithm comparison

| Algorithm | Type | Action / learning mechanism |
|---|---|---|
| PPO | On-policy | Continuous five-thruster commands in the single-agent Girona500 study |
| D3QN | Off-policy | Dueling Double DQN; 15 discrete manoeuvres |
| MAPPO | On-policy multi-agent | Centralized value estimation, decentralized actors |
| QMIX | Off-policy multi-agent | Monotonic mixing of individual action values |
| VDN | Off-policy multi-agent | Sum of individual action values |
| IQL | Off-policy multi-agent | Independent action-value learning |
| PD / greedy / oracle | Classical | Reference controllers, not trained RL policies |

## Reported course-report results — not independently reproduced

The supplied report describes the standalone single-agent comparison as 100% success for PPO and D3QN on 100 held-out scenarios, with final station-keeping error 1.3 cm versus 2.3 cm. Its multi-agent study reports three seeds at four million team steps each, evaluated on 200 held-out scenarios: MAPPO 92.7%, VDN 94.7%, QMIX 63.8%, IQL 46.5%. The report states no significant difference between MAPPO and VDN. The raw multi-seed study logs were not separately supplied; these figures are historical report claims, not verified benchmark results.

The full engine metadata and original README describe a separate rocky-reef study; they must not be pooled with the standalone notebook results. The original README reports MAPPO 91% versus greedy PD 8% and centralized oracle 100%, and supplies separate single-agent figures. The saved D3QN curve's final success estimate uses 32 episodes, despite the general table heading mentioning 100. Model metadata is included; do not treat it as independently validated evidence.

The separate HoloOcean experiment has a much lower success rate in its supplied logs and uses a different action space, observation and task. See its README.

## Reproducibility

Run fresh experiments and retain immutable logs, seeds, configuration, environment versions, checkpoints and evaluation scripts. Historical reports, plots, notebook outputs and checkpoints do not establish independently verified performance. Do not present generated or modified logs as live training evidence.

## Credits

- Suseegaran Murugan
- Alamuri Maruthi Kaushik
- Sirigiri Sahithi

Faculty guide: Dr. Sushma B. Course project, not asserted to be a published paper.
