# Agents

Every agent but `TDMPC2MultiTask` subclasses `ActorCritic`. Its constructor
takes the environment, the algorithm's own hyperparameters and
`extensions=()`; `train` runs one or more seeds at once. `TDMPC2MultiTask`
learns offline from a dataset and keeps its own `train`, with the same
seeds-at-once call.

Each agent's reference, with every constructor argument, is at the end of its
[algorithm page](../algorithms/index.md), next to the paper it follows and the
notes on using it:

| Agent | Class | Reference |
| --- | --- | --- |
| SAC | `ajax.agents.SAC.SAC.SAC` | [SAC](../algorithms/sac.md#api) |
| ASAC | `ajax.agents.ASAC.ASAC.ASAC` | [ASAC](../algorithms/asac.md#api) |
| RVISAC | `ajax.agents.RVISAC.RVISAC.RVISAC` | [RVI-SAC](../algorithms/rvisac.md#api) |
| REDQ | `ajax.agents.REDQ.REDQ.REDQ` | [REDQ](../algorithms/redq.md#api) |
| CrossQ | `ajax.agents.CrossQ.CrossQ.CrossQ` | [CrossQ](../algorithms/crossq.md#api) |
| TD3 | `ajax.agents.TD3.TD3.TD3` | [TD3](../algorithms/td3.md#api) |
| TQC | `ajax.agents.TQC.TQC.TQC` | [TQC](../algorithms/tqc.md#api) |
| IQL | `ajax.agents.IQL.IQL.IQL` | [IQL](../algorithms/iql.md#api) |
| TDJEPA | `ajax.agents.TDJEPA.TDJEPA.TDJEPA` | [TD-JEPA](../algorithms/tdjepa.md#api) |
| FB | `ajax.agents.FB.FB.FB` | [FB](../algorithms/fb.md#api) |
| AVG | `ajax.agents.AVG.AVG.AVG` | [AVG](../algorithms/avg.md#api) |
| DQN | `ajax.agents.DQN.DQN.DQN` | [DQN](../algorithms/dqn.md#api) |
| PQN | `ajax.agents.PQN.PQN.PQN` | [PQN](../algorithms/pqn.md#api) |
| PPO | `ajax.agents.PPO.PPO.PPO` | [PPO](../algorithms/ppo.md#api) |
| APO | `ajax.agents.APO.APO.APO` | [APO](../algorithms/apo.md#api) |
| REINFORCE | `ajax.agents.REINFORCE.REINFORCE.REINFORCE` | [REINFORCE](../algorithms/reinforce.md#api) |
| UDRL | `ajax.agents.UDRL.UDRL.UDRL` | [UDRL](../algorithms/udrl.md#api) |
| DAgger | `ajax.agents.DAgger.DAgger.DAgger` | [DAgger](../algorithms/dagger.md#api) |
| APG | `ajax.agents.APG.APG.APG` | [APG](../algorithms/apg.md#api) |
| DreamerV3 | `ajax.agents.DreamerV3.DreamerV3.DreamerV3` | [DreamerV3](../algorithms/dreamerv3.md#api) |
| TDMPC2 | `ajax.agents.TDMPC2.TDMPC2.TDMPC2` | [TD-MPC2](../algorithms/tdmpc2.md#api) |
| TDMPC2MultiTask | `ajax.agents.TDMPC2.TDMPC2MultiTask.TDMPC2MultiTask` | [TD-MPC2](../algorithms/tdmpc2.md#api) |

Every agent is also exported from `ajax` itself (`from ajax import SAC`).

Every agent but `TDMPC2MultiTask` is a declared agent: its
hyperparameters are the fields of a dataclass on a family of
`ajax.agents.families`, which builds its constructor (keyword-only after
`env_id`), run config and train function: a replay
(<!-- agents: replay -->SAC, TQC, REDQ, ASAC, RVISAC, CrossQ, TD3, IQL, DQN, DAgger, TD-JEPA, FB<!-- /agents -->: `ReplayAgent`), each
step as it comes (AVG: `IncrementalAgent`), rollouts (PPO, APO, REINFORCE, PQN:
`OnPolicyAgent`), an iteration of its own (UDRL, APG:
`OwnIterationAgent`) or a replay of its own (DreamerV3, TD-MPC2:
`OwnReplayAgent`); [Agent families](../algorithms/index.md#agent-families)
lists them. Its fields are fixed once built:
`dataclasses.replace(agent, gamma=0.9)` builds another.

::: ajax.agents.base.ActorCritic

::: ajax.agents.families

## Presets and sweeps

`Agent.preset(task, env_id)` builds an agent from its reference's settings
for one task, and `train(sweep=...)` trains several configurations in one
program. See [Presets](../guide/training.md#presets) and
[Hyperparameter sweeps](../guide/training.md#hyperparameter-sweeps).

::: ajax.agents.presets

::: ajax.agents.sweep

## Acting

A trained agent acts through its policy (`agent.policy`, `agent.predict`;
[Train, evaluate, deploy](../guide/deploy.md)).

::: ajax.policy

To act without Ajax installed, export the policy
([Run the policy without Ajax](../guide/deploy.md#run-the-policy-without-ajax)):

::: ajax.export

The policy, collection and evaluation act through one controller: the
features, the normaliser, the expert, the carry and the action transforms.
An extension author meets it in
[Writing an extension](../developer/writing-an-extension.md).

::: ajax.controller

PPO's update cuts its rollout into minibatches in one of three ways (its
minibatch scheme), which also says where the advantages are computed:
`"flat"`, ppo2's shuffled single steps,
GAE once on the rollout; `"time"`, brax's shuffled fragments of
`unroll_length` steps, GAE in each minibatch from the current critic;
`"recurrent"`, sequences of `bptt_length` steps, GAE once.

::: ajax.agents.minibatch.MinibatchScheme

::: ajax.agents.minibatch.choose_minibatch_scheme
