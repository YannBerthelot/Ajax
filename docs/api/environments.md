# Environments and wrappers

Agents take a gymnax, Brax or MuJoCo Playground environment, or its id, and
wrap it themselves; a Gymnasium environment, which steps in Python, comes in
through `"gymnasium:<id>"` or `GymnasiumEnv`, octax's arcade games through
`"octax:<game>"`, and Craftax's and Navix's tasks through `"craftax:<id>"` and
`"navix:<id>"`. Every continuous agent acts in `[-1, 1]`, and
`agent_action_to_env` maps its action onto the environment's bounds; an
expert speaks the environment's units, and the agent reads it through
`ExpertInAgentUnits`. See [Environments](../guide/environments.md) and
[Differentiable simulation](../guide/differentiable-simulation.md).

To check an environment of your own before training on it, see
[Checking one](../guide/environments.md#checking-one).

::: ajax.environments.check

::: ajax.environments.create

::: ajax.environments.gymnasium

::: ajax.environments.dmc

::: ajax.environments.octax

::: ajax.environments.craftax

::: ajax.environments.navix


::: ajax.wrappers

::: ajax.environments.obs_norm

::: ajax.environments.system_class

::: ajax.environments.model_reference

::: ajax.environments.pid_terms

::: ajax.environments.differentiable

## Action units

::: ajax.environments.utils.agent_action_to_env

::: ajax.environments.utils.env_action_to_agent

::: ajax.environments.utils.ExpertInAgentUnits

## Running a trained policy

::: ajax.environments.acting.get_pi
