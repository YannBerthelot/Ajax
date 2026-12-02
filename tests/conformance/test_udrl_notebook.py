"""UDRL against its original, the authors' LunarLander notebook (UDRL-demo.ipynb, which
Srivastava et al. link; benchmarks/reference/conformance_udrl.py runs it on torch 1.4 and
its records are committed: originals.committed), three Adam updates of the behaviour function.

From the notebook's parameters, Ajax's UDRL actor at its defaults (the bilinear command
layer of 64 units, then 128 and 128, ReLU, the output layer) reads each recorded batch
through UDRL's scale_command (the notebook's ScaledIntent: the return at most 300, the
horizon at least 1, scaled by 0.015 and 0.03), takes UDRL's loss (compute_actor_loss) and its
optimiser's step (Adam at 8.7096e-4, eps 1e-8): the first batch's action probabilities,
each update's loss and every parameter after each update conform to the notebook's.

Tolerances: the forward pass and the loss within 1e-5 relative (float32 rounding over a few
hundred-term sums); a parameter within 2e-6 of the notebook's after an update, a few
thousandths of the step Adam takes (the learning rate, 8.7e-4): float32 gradients from two
libraries differ in their last bits, and Adam's normalised step reads them through
m / sqrt(v).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import struct
from gymnax.environments import environment, spaces

from ajax.agents.UDRL import UDRL as udrl_file
from ajax.agents.UDRL.UDRL import UDRL
from tests.conformance import originals


@struct.dataclass
class _Params(environment.EnvParams):
    max_steps_in_episode: int = 8


class LunarShapes(environment.Environment):
    """The notebook's shapes: 8 observations, 4 actions. Its dynamics are never stepped."""

    @property
    def default_params(self) -> _Params:
        return _Params()

    def reset_env(self, key, params):
        state = environment.EnvState(time=0)
        return self.get_obs(state), state

    def step_env(self, key, state, action, params):
        state = environment.EnvState(time=state.time + 1)
        return self.get_obs(state), state, jnp.float32(0.0), state.time >= 8, {}

    def get_obs(self, state, params=None, key=None):
        return jnp.zeros(8, jnp.float32)

    def observation_space(self, params=None) -> spaces.Box:
        return spaces.Box(-jnp.inf, jnp.inf, (8,), jnp.float32)

    def action_space(self, params=None) -> spaces.Discrete:
        return spaces.Discrete(4)


#: Ajax's parameter path for each of the notebook's: torch's (out, in) weights transposed.
NAMES = {
    ("encoder", "context", "weights"): "net.layer1.Wlinear",
    ("encoder", "context", "bias"): "net.layer1.blinear",
    ("encoder", "network", "layers_0"): "net.hids.0",
    ("encoder", "network", "layers_2"): "net.hids.2",
    ("model", "layers_0"): "net.op",
}


def ajax_params(record: dict, prefix: str) -> dict:
    params: dict = {}
    for path, torch_name in NAMES.items():
        node = params
        for key in path:
            node = node.setdefault(key, {})
        node["kernel"] = jnp.asarray(record[f"{prefix}.{torch_name}.weight"].T)
        node["bias"] = jnp.asarray(record[f"{prefix}.{torch_name}.bias"])
    return {"params": params}


def read(agent: UDRL, rows: dict) -> jax.Array:
    command = np.concatenate([rows["desired_returns"], rows["horizons"]], axis=-1)
    obs = jnp.concatenate([jnp.asarray(rows["states"]), jnp.asarray(command)], axis=-1)
    return udrl_file.scale_command(
        obs, agent.command_scale_r, agent.command_scale_h, agent.command_return_max
    )


@pytest.fixture(scope="module")
def conformance() -> dict:
    record = dict(np.load(originals.committed("udrl_notebook") / "udrl.npz"))
    env = LunarShapes()
    agent = UDRL(
        env_id=env,
        env_params=env.default_params,
        replay_size=2,
        command_return_max=300.0,
    )
    actor = agent.init(jax.random.PRNGKey(0), agent.make_context(64)[1]).actor_state
    actor = actor.replace(params=ajax_params(record, "in"))
    out: dict = {"record": record, "losses": [], "params": []}
    for k in range(3):
        rows = {
            name: record[f"batch{k}.{name}"]
            for name in ("states", "desired_returns", "horizons", "actions")
        }
        obs, actions = read(agent, rows), jnp.asarray(rows["actions"])
        if k == 0:
            pi, _ = udrl_file.get_pi(actor, actor.params, obs)
            out["probs0"] = np.asarray(pi.probs)

        def loss(params, actor=actor, obs=obs, actions=actions):
            return udrl_file.compute_actor_loss(params, actor, obs, actions)

        value, grads = jax.value_and_grad(loss)(actor.params)
        actor = actor.apply_gradients(grads=grads)
        out["losses"].append(float(value))
        out["params"].append(actor.params)
    return out


def test_the_action_probabilities_before_training_are_the_notebooks(conformance):
    scores = conformance["record"]["scores0"]
    probs = np.exp(scores - scores.max(-1, keepdims=True))
    probs /= probs.sum(-1, keepdims=True)
    np.testing.assert_allclose(conformance["probs0"], probs, rtol=1e-5, atol=1e-7)


def test_each_updates_loss_is_the_notebooks(conformance):
    record = conformance["record"]
    want = [float(record[f"loss{k}"]) for k in range(3)]
    np.testing.assert_allclose(conformance["losses"], want, rtol=1e-5)


@pytest.mark.parametrize("update", [0, 1, 2])
def test_every_parameter_after_an_update_is_the_notebooks(conformance, update):
    want = ajax_params(conformance["record"], f"out{update}")
    got = conformance["params"][update]
    for (path, mine), theirs in zip(
        jax.tree_util.tree_leaves_with_path(got), jax.tree.leaves(want), strict=True
    ):
        np.testing.assert_allclose(
            mine, theirs, atol=2e-6, err_msg=jax.tree_util.keystr(path)
        )
