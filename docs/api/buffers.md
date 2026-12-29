# Buffers

Off-policy agents store transitions in a flashbax replay buffer, each
observation once (`successors`), in device or host memory (`host`), and
draw their rows uniformly or by priority (`priorities`). With
`memory=`, they store per-environment trajectories and replay sequences
R2D2-style. The world models keep their own replay
([DreamerV3](../algorithms/dreamerv3.md), [TD-MPC2](../algorithms/tdmpc2.md)).
Published datasets, such as ExORL's, load into transition datasets
(`ajax.datasets`).

::: ajax.buffers.utils

::: ajax.buffers.successors

::: ajax.buffers.host

::: ajax.buffers.priorities

::: ajax.buffers.dataset

::: ajax.agents.recurrent

::: ajax.datasets.exorl
